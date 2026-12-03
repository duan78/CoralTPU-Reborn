# compute the three quantization range files needed for remote GPU QAT (qat.py --res --ranges --layer-quants)
# on a machine that has tinygrad/clang (no Coral stick needed). Supports custom vocabularies via <stem>.tokenizer.bin.
#   .venv\Scripts\python train\export_ranges.py model.bin --corpus val_passages.txt --percentile 99.99 --threads 8
import argparse, json, pathlib, subprocess, sys
HERE = pathlib.Path(__file__).resolve().parent.parent
if str(HERE) not in sys.path: sys.path.insert(0, str(HERE))


def main():
  ap = argparse.ArgumentParser(description="export .res.json, .ranges.json and .layer-quants.json next to a checkpoint")
  ap.add_argument("model", type=pathlib.Path)
  ap.add_argument("--corpus", type=pathlib.Path, default=None, help="passages text file (default: <model>.calib.txt)")
  ap.add_argument("--tokenizer", type=pathlib.Path, default=None, help="tokenizer.bin (default: <model>.tokenizer.bin or tinycoral's)")
  ap.add_argument("--percentile", type=float, default=99.99)
  ap.add_argument("--threads", type=int, default=8)
  a = ap.parse_args()
  for s in (sys.stdout, sys.stderr):
    if hasattr(s, "reconfigure"): s.reconfigure(encoding="utf-8", errors="replace")
  import numpy as np
  import llm_reborn as lr
  ck = lr.model_path(a.model)
  tok_path = a.tokenizer or lr.tokenizer_next_to(ck) or (lr.MODELS / "tokenizer.bin")
  res = ck.with_name(ck.stem + ".res.json")
  ranges_f = ck.with_name(ck.stem + ".ranges.json")
  couches_f = ck.with_name(ck.stem + ".layer-quants.json")
  res.unlink(missing_ok=True)
  cmd = [sys.executable, str(HERE / "train" / "residual_ranges.py"), str(ck),
         "--tokenizer", str(tok_path), "--percentile", str(a.percentile), "--threads", str(a.threads), "--out", str(res)]
  if a.corpus is not None: cmd += ["--corpus", str(a.corpus)]
  r = subprocess.run(cmd, cwd=str(HERE), stdin=subprocess.DEVNULL, capture_output=True, text=True, encoding="utf-8", errors="replace")
  print((r.stdout + r.stderr).strip()[-600:], flush=True)
  if r.returncode or not res.exists(): sys.exit(f"residual_ranges failed (code {r.returncode})")
  cfg, w = lr.load_checkpoint(ck)
  ranges = lr.calibrate(ck, cfg, w, lr.Tokenizer(tok_path, cfg["vocab_size"]), lr.calib_text_for(ck))
  ranges_f.write_text(json.dumps(ranges), encoding="utf-8")
  residual = json.loads(res.read_text(encoding="utf-8"))
  couches = lr.layer_quants(cfg, w, ranges, residual)
  jsonable = lambda o: float(o) if isinstance(o, np.floating) else int(o) if isinstance(o, np.integer) else str(o)
  couches_f.write_text(json.dumps(couches, default=jsonable), encoding="utf-8")
  print(f"exported: {res.name} ({res.stat().st_size} B), {ranges_f.name} ({ranges_f.stat().st_size} B), {couches_f.name} ({couches_f.stat().st_size} B)", flush=True)


if __name__ == "__main__":
  main()
