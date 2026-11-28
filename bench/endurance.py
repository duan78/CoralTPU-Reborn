# does the stick slow down when it works? One model in a loop for a while, the median inference time window by window.
#   .venv\Scripts\python bench\endurance.py high|max model_edgetpu.tflite [seconds] [window seconds]
import sys, os, time, numpy as np
os.environ["CORAL_CLOCK"] = sys.argv[1]
from coral.device import EdgeTPU
from coral.executable import load_edgetpu_tflite
from coral.runtime import Model

if __name__ == "__main__":
  exes = load_edgetpu_tflite(sys.argv[2])
  inf = [e for e in exes if e.type != "PARAMETER_CACHING"][0]
  need = max(h.offset + h.size for h in inf.hints if h.kind in ("dma",) and h.direction == "INFEED" and h.desc == "INPUT")
  m, x, tpu = Model(EdgeTPU(), exes), np.random.default_rng(0).integers(0, 256, need).astype(np.uint8).tobytes(), None
  for _ in range(20): m(x)
  total, window, span = float(sys.argv[3]) if len(sys.argv) > 3 else 20.0, float(sys.argv[4]) if len(sys.argv) > 4 else 2.0, []
  st, ts, first = time.perf_counter(), [], None
  print(f"{sys.argv[1]} clock, {sys.argv[2].split(chr(92))[-1].split('/')[-1][:50]}: median ms per {window:.0f} s window", flush=True)
  while time.perf_counter() - st < total:
    t = time.perf_counter()
    out = m(x)
    ts.append((time.perf_counter() - t) * 1e3)
    if time.perf_counter() - st - (first or 0) >= window:
      first = first + window if first else window
      span.append(float(np.median(ts)))
      print(f"  {first:5.1f} s  {span[-1]:7.3f} ms  (min {min(ts):7.3f}, {len(ts)} inferences)", flush=True)
      ts = []
  print("all identical from the first inference on:", all(m(x) == out for _ in range(5)))
