#!/usr/bin/env python3
"""Perf experiments in my power, 2027-01-01: keep on/off, token list on/off,
greedy vs sampling, batch scaling, FR-layers path, load_image resize cost,
prefetch on/off. Every TPU experiment runs in a fresh subprocess (one process
per stick, and shared processes fake the numbers). Results -> docs/exp-perf-2027-01-01.md
"""
import json, subprocess, sys, time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

PROMPT = "Once upon a time"


def solo(**kw):
    import llm_reborn as lr
    lm = lr.TinyLM("tinystories15m", clock="max", **kw)
    lm.generate(PROMPT, max_new_tokens=5)  # warmup
    xs = []
    for _ in range(2):
        t0 = time.perf_counter(); lm.generate(PROMPT, max_new_tokens=100); xs.append(time.perf_counter() - t0)
    return {"seconds": xs, "tok_per_s": [round(100 / x, 1) for x in xs]}


def batch_scaling():
    import llm_reborn as lr
    lm = lr.TinyLM("tinystories15m", clock="max")
    out = {}
    for B in (1, 2, 4, 8, 16, 32):
        prompts = [f"Once upon a time, story {i}" for i in range(B)]
        lm.generate_batch(prompts, max_new_tokens=5)  # warmup
        xs = []
        for _ in range(2):
            t0 = time.perf_counter(); lm.generate_batch(prompts, max_new_tokens=50); xs.append(time.perf_counter() - t0)
        out[f"B{B}"] = {"seconds": xs, "aggregate_tok_per_s": [round(B * 50 / x, 1) for x in xs]}
    return out


def fr_layers():
    import llm_reborn as lr
    lm = lr.TinyLM("tinystories-fr-11m-layers", clock="max")
    print("path:", lm.path, "residual:", lm.residual is not None)
    lm.generate("Il était une fois", max_new_tokens=5)
    xs = []
    for _ in range(2):
        t0 = time.perf_counter(); lm.generate("Il était une fois", max_new_tokens=100); xs.append(time.perf_counter() - t0)
    solo_r = {"seconds": xs, "tok_per_s": [round(100 / x, 1) for x in xs]}
    prompts = ["Il était une fois"] * 8
    lm.generate_batch(prompts, max_new_tokens=5)
    xs = []
    for _ in range(2):
        t0 = time.perf_counter(); lm.generate_batch(prompts, max_new_tokens=50); xs.append(time.perf_counter() - t0)
    return {"solo": solo_r, "batch_x8": {"seconds": xs, "aggregate_tok_per_s": [round(400 / x, 1) for x in xs]}}


def no_prefetch():
    import llm_reborn as lr
    lm = lr.TinyLM("tinystories15m", clock="max")
    lm.generate(PROMPT, max_new_tokens=5)
    xs = []
    for _ in range(2):
        t0 = time.perf_counter(); lm.generate(PROMPT, max_new_tokens=100); xs.append(time.perf_counter() - t0)
    with_prefetch = [round(100 / x, 1) for x in xs]
    lm.chip.prefetch = lambda P: None  # kill the look-ahead send
    xs = []
    for _ in range(2):
        t0 = time.perf_counter(); lm.generate(PROMPT, max_new_tokens=100); xs.append(time.perf_counter() - t0)
    return {"with_prefetch": with_prefetch, "without_prefetch": [round(100 / x, 1) for x in xs]}


def resize_cost():
    import numpy as np
    from PIL import Image
    img = Image.fromarray(np.random.randint(0, 255, (2000, 2000, 3), dtype=np.uint8))
    out = {}
    for name, resample in (("LANCZOS", Image.LANCZOS), ("BILINEAR", Image.BILINEAR), ("NEAREST", Image.NEAREST)):
        for _ in range(3):
            img.resize((224, 224), resample)
        t0 = time.perf_counter()
        for _ in range(20):
            img.resize((224, 224), resample)
        out[name] = round((time.perf_counter() - t0) / 20 * 1000, 2)
    return out


def run(kind, *args):
    cp = subprocess.run([sys.executable, str(Path(__file__)), "--only", kind, *args],
                        capture_output=True, text=True, cwd=ROOT)
    for line in cp.stdout.splitlines():
        if line.startswith("RESULT "):
            print(f"{kind} {args}: {line[7:]}")
            return json.loads(line[7:])
    raise RuntimeError(f"{kind} failed:\n{cp.stdout[-1500:]}\n{cp.stderr[-1500:]}")


def main():
    res = {"date": "2027-01-01", "clock": "max"}
    res["solo_keep_true"] = run("solo", json.dumps({"keep": True}))
    res["solo_keep_false"] = run("solo", json.dumps({"keep": False}))
    res["solo_tokens_true"] = run("solo", json.dumps({"tokens": True}))
    res["solo_tokens_false"] = run("solo", json.dumps({"tokens": False}))
    res["solo_no_prefetch"] = run("noprefetch")
    res["batch_scaling"] = run("scaling")
    res["fr_11m_layers"] = run("fr")
    res["resize_ms_per_image"] = run("resize")
    (ROOT / "results" / "exp-perf-2027-01-01.json").write_text(json.dumps(res, indent=2))

    def fmt_tps(d):
        return "/".join(f"{v}" for v in d["tok_per_s"]) if "tok_per_s" in d else str(d)
    L = ["# Expériences perf — 2027-01-01", "",
         "Processus frais par expérience, clock max, warmup jeté. Données brutes : `results/exp-perf-2027-01-01.json`.", "",
         "| Expérience | Résultat (tok/s, 2 passages) |",
         "|---|---|",
         f"| Solo 15M `keep=True` (défaut) | {fmt_tps(res['solo_keep_true'])} |",
         f"| Solo 15M `keep=False` (KV hôte) | {fmt_tps(res['solo_keep_false'])} |",
         f"| Solo 15M `tokens=True` (Restricted) | {fmt_tps(res['solo_tokens_true'])} |",
         f"| Solo 15M `tokens=False` (projection pleine) | {fmt_tps(res['solo_tokens_false'])} |",
         f"| Solo sans prefetch | {res['solo_no_prefetch']['without_prefetch']} (avec : {res['solo_no_prefetch']['with_prefetch']}) |",
         "", "## Batch (50 tokens/prompt, agrégé)", "",
         "| B | tok/s agrégés |", "|---|---|"]
    for k, v in res["batch_scaling"].items():
        L.append(f"| {k} | {' / '.join(map(str, v['aggregate_tok_per_s']))} |")
    L += ["", "## Autres", "",
          f"- FR-11M-layers : solo {fmt_tps(res['fr_11m_layers']['solo'])} tok/s ; batch ×8 {res['fr_11m_layers']['batch_x8']['aggregate_tok_per_s']} tok/s agrégés.",
          f"- Resize 2000×2000 → 224×224 (ms/image) : {res['resize_ms_per_image']}."]
    (ROOT / "docs" / "exp-perf-2027-01-01.md").write_text("\n".join(L) + "\n")
    print("written")


if __name__ == "__main__":
    ap = __import__("argparse").ArgumentParser()
    ap.add_argument("--only", default=None)
    ap.add_argument("args", nargs="*")
    ns = ap.parse_args()
    if ns.only == "solo":
        print("RESULT", json.dumps(solo(**json.loads(ns.args[0]))))
    elif ns.only == "scaling":
        print("RESULT", json.dumps(batch_scaling()))
    elif ns.only == "fr":
        print("RESULT", json.dumps(fr_layers()))
    elif ns.only == "noprefetch":
        print("RESULT", json.dumps(no_prefetch()))
    elif ns.only == "resize":
        print("RESULT", json.dumps(resize_cost()))
    else:
        main()
