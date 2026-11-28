# Google's native stack on this PC (the user's Python 3.9 + pycoral + libedgetpu 2021), same input bytes and output hash as
# tinycoral's bench/ours.py, so the two rows of a comparison are the same model, the same input, the same 200 timed invokes.
#   py39\python.exe bench\native_py39.py model_edgetpu.tflite [iters]
import sys, time, json, hashlib, numpy as np
from pycoral.adapters import common  # noqa: F401  (imported first: the August environment expects it to load edgetpu.dll)
from pycoral.utils.edgetpu import make_interpreter

if __name__ == "__main__":
  it = make_interpreter(sys.argv[1])
  it.allocate_tensors()
  inp = it.get_input_details()[0]
  x = np.random.default_rng(0).integers(0, 256, tuple(inp["shape"])).astype(np.uint8)
  for _ in range(10): it.set_tensor(inp["index"], x); it.invoke()
  ts = []
  for _ in range(int(sys.argv[2]) if len(sys.argv) > 2 else 200):
    st = time.perf_counter()
    it.set_tensor(inp["index"], x); it.invoke()
    ts.append(time.perf_counter() - st)
  out = np.ascontiguousarray(it.get_tensor(it.get_output_details()[0]["index"]))
  print(json.dumps({"min_ms": min(ts) * 1e3, "median_ms": float(np.median(ts)) * 1e3, "out_sha": hashlib.sha1(out.tobytes()).hexdigest()[:12],
                    "x_sha": hashlib.sha1(x.tobytes()).hexdigest()[:12]}))
