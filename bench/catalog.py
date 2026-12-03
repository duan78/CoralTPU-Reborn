# every *_edgetpu.tflite of a folder through the tinycoral runtime on the stick: which models run as Google compiled them, how
# fast, at which clock. The rule of what is attempted is bench/anatomy.py (verdict): one inference program, one input tensor,
# at most 2 MB fed per inference; a streamed program (fence or scratch hints) takes the sequential path of coral.runtime
# (3 December 2026: EfficientDet-Lite1 384 and DeepLab Cityscapes ran there, bench\streamed.py). It stops at the first failure:
# a stalled transfer leaves the stick needing a replug, and running anything else on it only adds a second failure to the log.
#   python bench\catalog.py [high|max] [folder ...]        default: the user's folder of compiled models
import sys, os, time, pathlib, hashlib, numpy as np
CLOCK = sys.argv[1] if len(sys.argv) > 1 and sys.argv[1] in ("high", "max") else "high"
os.environ["CORAL_CLOCK"] = CLOCK
from coral.device import EdgeTPU
from coral.executable import load_edgetpu_tflite, tflite_custom_ops
from coral.runtime import Model
from anatomy import verdict

HERE = pathlib.Path(__file__).resolve().parent.parent
FOLDERS = [pathlib.Path(a) for a in sys.argv[2:]] or [HERE.parent / "pycoral" / "test_data", HERE / "tinycoral" / "ref" / "edgetpu" / "test_data"]
ITERS = 100

def model_input(inf) -> bytes:
  """random uint8 bytes for the inference program's input: as long as its furthest INPUT hint reads (a program may feed an
  image in overlapping pieces, and the layer's declared size need not be its dimensions' product), same for every run"""
  need = max(h.offset + h.size for h in inf.hints if h.kind == "dma" and h.direction == "INFEED" and h.desc == "INPUT")
  return np.random.default_rng(0).integers(0, 256, need).astype(np.uint8).tobytes()   # same stream as bench/native_py39.py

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
      if what != "run": print(f"{p.name:74s} {mo} {ops:3d}  {what}")
      else:
        inf = [e for e in exes if e.type != "PARAMETER_CACHING"][0]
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
          # coral.runtime checks a program's input against its hints before any transfer: nothing reached the stick
          print(f"{p.name:74s} {mo} {ops:3d}  not run: {e}")
          continue
        n_out = sum(l.y * l.x * l.z for l in inf.outputs)        # what crosses usb is padded: hash the outputs alone
        shape = f"{len(inf.outputs)} output{'s' if len(inf.outputs) > 1 else ''}, {n_out} B"
        print(f"{p.name:74s} {mo} {ops:3d}  {first:7.1f}  {np.median(ts) * 1e3:7.3f}  {min(ts) * 1e3:7.3f}  {shape} out {hashlib.sha1(out[:n_out]).hexdigest()[:12]} x {hashlib.sha1(x).hexdigest()[:12]}")
