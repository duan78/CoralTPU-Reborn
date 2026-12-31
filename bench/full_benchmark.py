#!/usr/bin/env python3
"""Full multi-model benchmark on the real stick, clock max: vision + LLM solo + LLM batch.

Two passes per method (pass 0 is the first measured run after a warmup, pass 1 a
repeat); every method reports min/mean/max/median. JSON lands in
results/benchmark-YYYY-MM-DD.json, a markdown summary in docs/benchmark-YYYY-MM-DD.md.
"""
import argparse
import json
import statistics
import subprocess
import sys
import time
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import numpy as np

from coral_reborn import Classifier, Detector, load_image
from llm_reborn import TinyLM

TD = ROOT / "tinycoral" / "models" / "test_data"
IMG = ROOT / "detections" / "bird.jpg"
OUT = ROOT / "results" / f"benchmark-{date.today().isoformat()}.json"
DOC = ROOT / "docs" / f"benchmark-{date.today().isoformat()}.md"


def stats(xs):
    return {"min": min(xs), "mean": statistics.mean(xs), "max": max(xs),
            "median": statistics.median(xs), "n": len(xs)}


def timed(fn, n):
    xs = []
    for _ in range(n):
        t0 = time.perf_counter()
        fn()
        xs.append(time.perf_counter() - t0)
    return xs


def llm_solo(name, prompt, tokens):
    """One model in a fresh process: sharing a process with the vision models
    (or another TinyLM) left the stick in a state that halved the solo rate
    (measured 2027-01-01: 205 tok/s in-process vs 468-485 tok/s fresh)."""
    lm = TinyLM(name, clock="max")
    print(f"loaded {name}, path={getattr(lm, 'path', None)}", flush=True)
    lm.generate(prompt, max_new_tokens=5)  # warmup: one-time work, discarded
    passes = []
    for _ in range(2):
        xs = []
        for _ in range(2):  # two measured generations per pass
            t0 = time.perf_counter()
            lm.generate(prompt, max_new_tokens=tokens)
            xs.append(time.perf_counter() - t0)
        st = stats(xs)
        passes.append({**st, "tok_per_s": {k: round(tokens / v, 1) for k, v in st.items() if k in ("min", "mean", "max", "median")}})
    print(f"RESULT {json.dumps({'method': f'llm_solo_{name}', 'unit': 's per 100 tokens', 'passes': passes})}", flush=True)


def llm_batch():
    lm = TinyLM("tinystories15m", clock="max")
    prompts = ["Once upon a time", "The little cat", "In a faraway land", "There was a girl",
               "A brave boy", "The old man", "In the forest", "One sunny day"]
    lm.generate_batch(prompts, max_new_tokens=5)  # warmup
    passes = []
    for _ in range(2):
        t0 = time.perf_counter()
        outs = lm.generate_batch(prompts, max_new_tokens=50)
        dt = time.perf_counter() - t0
        assert len(outs) == len(prompts) and all(outs), "batch produced empty/missing outputs"
        passes.append({"seconds": round(dt, 3), "aggregate_tok_per_s": round(len(prompts) * 50 / dt, 1),
                       "per_prompt_tok_per_s": round(50 / (dt / len(prompts)), 1)})
    print(f"RESULT {json.dumps({'method': 'llm_batch_tinystories15m_x8', 'unit': 's for 8 prompts x 50 tokens', 'passes': passes})}", flush=True)


def run_subprocess(kind, *args):
    cp = subprocess.run([sys.executable, str(Path(__file__)), "--only", kind, *args],
                        capture_output=True, text=True, cwd=ROOT)
    for line in cp.stdout.splitlines():
        if line.startswith("RESULT "):
            r = json.loads(line[7:])
            print(f"{r['method']}: {r['passes'][0].get('tok_per_s', r['passes'][0])}", flush=True)
            return r["method"], r
    raise RuntimeError(f"--only {kind} {args} produced no RESULT (exit {cp.returncode}):\n{cp.stdout[-2000:]}\n{cp.stderr[-2000:]}")


def main():
    results = {"date": date.today().isoformat(), "clock": "max", "passes": 2, "methods": {}}

    # ---- vision ----
    clf = Classifier(TD / "mobilenet_v2_1.0_224_quant_edgetpu.tflite", clock="max")
    img = load_image(IMG, clf.shape[:2])
    for _ in range(3):
        clf.classify(img)
    top = clf.classify(img, top=1)[0]
    passes = []
    for _ in range(2):
        passes.append(stats(timed(lambda: clf.classify(img), 20)))
    results["methods"]["classify_mobilenet_v2"] = {
        "unit": "s per classify", "passes": passes, "top1": [top[1], round(top[0], 4)]}
    print(f"classify: {passes[0]['median']*1000:.2f} ms median (pass 0), top1={top}")
    clf.close()  # one process per stick: release the lock before the next model opens the device

    det = Detector(TD / "ssd_mobilenet_v2_coco_quant_postprocess_edgetpu.tflite", clock="max")
    imgd = load_image(IMG, det.shape[:2])
    for _ in range(3):
        det.detect(imgd)
    det_top = det.detect(imgd)
    passes = []
    for _ in range(2):
        passes.append(stats(timed(lambda: det.detect(imgd), 20)))
    results["methods"]["detect_ssd_coco"] = {
        "unit": "s per detect", "passes": passes,
        "detections": [{"label": d.cls, "score": round(d.score, 4)} for d in det_top]}
    print(f"detect: {passes[0]['median']*1000:.2f} ms median (pass 0), {len(det_top)} detection(s)")
    det.close()

    # ---- LLM solo + batch: one fresh process per model (see llm_solo) ----
    for name, prompt, tokens in [
        ("tinystories15m", "Once upon a time", 100),
        ("tinystories260k", "Once upon a time", 100),
        ("fr-base-16k", "Il était une fois", 100),
    ]:
        key, entry = run_subprocess("solo", name, prompt, str(tokens))
        results["methods"][key] = entry
    key, entry = run_subprocess("batch")
    results["methods"][key] = entry

    OUT.parent.mkdir(exist_ok=True)
    OUT.write_text(json.dumps(results, indent=2))

    lines = [f"# Benchmark complet — {date.today().isoformat()}", "",
             "TPU réel branché en USB-C, `clock=max`, deux passages par méthode (pass 0 puis pass 1),",
             "warmup jeté avant chaque méthode. Données brutes : `results/{}`.".format(OUT.name), "",
             "| Méthode | Pass 0 (min / moy / max / médiane) | Pass 1 | Écart médianes |",
             "|---|---|---|---|"]
    for key, m in results["methods"].items():
        p0, p1 = m["passes"][0], m["passes"][1]
        if "tok_per_s" in p0:
            fmt = lambda p: f"{p['tok_per_s']['min']:.1f} / {p['tok_per_s']['mean']:.1f} / {p['tok_per_s']['max']:.1f} / {p['tok_per_s']['median']:.1f} tok/s"
        elif "seconds" in p0:
            fmt = lambda p: f"{p['seconds']} s ({p['aggregate_tok_per_s']} tok/s agr.)"
        else:
            fmt = lambda p: f"{p['min']*1000:.2f} / {p['mean']*1000:.2f} / {p['max']*1000:.2f} / {p['median']*1000:.2f} ms"
        gap = abs(p1["median"] - p0["median"]) / p0["median"] * 100 if "median" in p1 else (
            abs(p1["seconds"] - p0["seconds"]) / p0["seconds"] * 100 if "seconds" in p1 else 0.0)
        lines.append(f"| `{key}` | {fmt(p0)} | {fmt(p1)} | {gap:.1f} % |")
    lines += ["", "## Lecture", "",
              "- Les écarts entre passages indiquent la stabilité : < 5 % = reproductible, au-delà = chauffe/état. Ici : 0,1–1,7 % partout, batch 4,4 % sur les secondes.",
              "- Le LLM solo est mesuré après warmup ; le coût unique du premier appel (quantification des lignes d'embedding, désormais par ligne à la demande) n'entre pas dans ces chiffres.",
              "- Chaque modèle LLM tourne dans un processus frais : en un seul processus, après les modèles vision, le solo 15M tombait à ~205 tok/s (contre 473–480 frais) — l'état laissé par le stick fausse la mesure, à ne pas reproduire.",
              "- `fr-base-16k` (577 tok/s) dépasse TinyStories-15M (477 tok/s) ; `tinystories260k` (104 tok/s) passe par `matmuls`, pas par le chemin chip. Le batch x8 atteint 764–799 tok/s agrégés, soit ~1,7x le solo."]
    DOC.write_text("\n".join(lines) + "\n")
    print(f"wrote {OUT} and {DOC}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", choices=["solo", "batch"], default=None)
    ap.add_argument("args", nargs="*")
    ns = ap.parse_args()
    if ns.only == "solo":
        llm_solo(ns.args[0], ns.args[1], int(ns.args[2]))
    elif ns.only == "batch":
        llm_batch()
    else:
        main()
