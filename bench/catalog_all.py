# every *_edgetpu.tflite of the GitHub corpora through the runtime on the stick, including the streamed models
# (the ones bench/catalog.py refuses because they feed more than 2 MB per inference: here they take the sequential
# path, one transfer at a time, and are timed with the same protocol). Stateful programs with nothing to read back
# (Keras' LSTM) are still skipped: they wedged the stick.
#   python bench\catalog_all.py [high|max] [folder ...]      CORAL_ITERS=100 by default
import sys, os, time, pathlib, hashlib, numpy as np
CLOCK = sys.argv[1] if len(sys.argv) > 1 and sys.argv[1] in ("high", "max") else "high"
os.environ["CORAL_CLOCK"] = CLOCK
from coral.device import EdgeTPU
from coral.executable import load_edgetpu_tflite, tflite_custom_ops
from coral.runtime import Model
from anatomy import verdict
import coral.runtime as rt

HERE = pathlib.Path(__file__).resolve().parent.parent
FOLDERS = [pathlib.Path(a) for a in sys.argv[2:]] or [HERE / "tmp" / "all_github_models"]
ITERS = int(os.environ.get("CORAL_ITERS", "100"))

def model_input(inf) -> bytes:
  need = max(h.offset + h.size for h in inf.hints if h.kind == "dma" and h.direction == "INFEED" and h.desc == "INPUT")
  return np.random.default_rng(0).integers(0, 256, need).astype(np.uint8).tobytes()

if __name__ == "__main__":
  tpu = EdgeTPU()
  print(f"clock {CLOCK}, {ITERS} timed inferences per model: first (weights uploaded), then median and min, in ms")
  print(f"{'model':74s} {'Mo':>5s} {'ops':>3s}  {'first':>7s}  {'median':>7s}  {'min':>7s}  output")
  for folder in FOLDERS:
    for p in sorted(folder.glob("*_edgetpu.tflite")):
      raw = p.read_bytes()
      ops = sum(c == "edgetpu-custom-op" for c, _ in tflite_custom_ops(raw))
      what, exes, _ = verdict(p)
      mo = f"{len(raw) / 1e6:5.1f}"
      if what.startswith("stateful"):
        print(f"{p.name:74s} {mo} {ops:3d}  not run: {what}")
        continue
      inf = [e for e in exes if e.type != "PARAMETER_CACHING"][0]
      streamed = what.startswith("feeds")
      rt.ASYNC = 0 if streamed else 1
      try:
        m, x = Model(tpu, exes), model_input(inf)
        st = time.perf_counter()
        out = m(x)
        first = (time.perf_counter() - st) * 1e3
        for _ in range(10): m(x)
        ts = []
        for _ in range(ITERS):
          st = time.perf_counter()
          m(x)
          ts.append(time.perf_counter() - st)
      except RuntimeError as e:
        print(f"{p.name:74s} {mo} {ops:3d}  FAILED: {e}\nstopped at the first failure: the stick probably needs a replug")
        sys.exit(1)
      except AssertionError as e:
        print(f"{p.name:74s} {mo} {ops:3d}  not run: {e}")
        continue
      n_out = sum(l.y * l.x * l.z for l in inf.outputs)
      shape = f"{len(inf.outputs)} output{'s' if len(inf.outputs) > 1 else ''}, {n_out} B"
      print(f"{p.name:74s} {mo} {ops:3d}  {first:7.1f}  {np.median(ts) * 1e3:7.3f}  {min(ts) * 1e3:7.3f}  {shape} out {hashlib.sha1(out[:n_out]).hexdigest()[:12]} x {hashlib.sha1(x).hexdigest()[:12]}", flush=True)
