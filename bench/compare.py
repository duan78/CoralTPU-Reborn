# the three timing logs of a results folder as one table: Google's stack (250 MHz) against the tinycoral runtime at 250 and
# 500 MHz, median and minimum of the inferences. The second column says what the model holds besides its Edge TPU program:
# operations the interpreter runs on the host, which the runtime leaves to the caller, so its time is the Edge TPU program
# alone. Outputs are compared only for a model that is nothing but its Edge TPU program and has one output: elsewhere the two
# stacks do not produce the same tensor.
#   .venv\Scripts\python bench\compare.py [results folder] [models folder]
import json, re, sys, pathlib
from anatomy import tflite_ops

HERE = pathlib.Path(__file__).resolve().parent.parent
RES = pathlib.Path(sys.argv[1]) if len(sys.argv) > 1 else HERE / "results" / "2026-11-28"
MODELS = pathlib.Path(sys.argv[2]) if len(sys.argv) > 2 else HERE.parent / "pycoral" / "test_data"
LINE = re.compile(r"(\S+_edgetpu\.tflite)\s+[\d.]+\s+\d+\s+[\d.]+\s+([\d.]+)\s+([\d.]+)\s+(\d+) outputs?, \d+ B out ([0-9a-f]+) x ([0-9a-f]+)")

def catalog(name:str) -> dict:
  """model -> (median ms, min ms, outputs, out sha, input sha) from a bench/catalog.py log"""
  out = {}
  for l in (RES / name).read_text(encoding="utf-8").splitlines():
    if (m := LINE.match(l)): out[m[1]] = (float(m[2]), float(m[3]), int(m[4]), m[5], m[6])
  return out

def native() -> dict:
  """model -> (median ms, min ms, out sha, input sha) from bench/native_py39.py lines"""
  out = {}
  for l in (RES / "catalog_google_py39.txt").read_text(encoding="utf-8").splitlines():
    name, _, js = l.partition(" {")
    if js: d = json.loads("{" + js); out[name] = (d["median_ms"], d["min_ms"], d["out_sha"], d["x_sha"])
  return out

def host_ops(name:str) -> str:
  ops = tflite_ops(MODELS / name)
  ops.pop("edgetpu-custom-op", None)
  text = ", ".join(k for k in ops if k != "TFLite_Detection_PostProcess")
  if "TFLite_Detection_PostProcess" in ops: text += ", detection postprocess" if text else "detection postprocess"
  return text

if __name__ == "__main__":
  old, low, fast = native(), catalog("catalog_250MHz.txt"), catalog("catalog_500MHz.txt")
  print("| Model | On the host | Google 250 MHz | New runtime 250 MHz | New runtime 500 MHz | Ratio at 500 MHz | Same output |")
  print("|---|---|---:|---:|---:|---:|---|")
  for name in sorted(old, key=lambda n: -old[n][0]):
    g, a, b = old[name], low.get(name), fast.get(name)
    if a is None or b is None: print(f"| {name} | | {g[0]:.2f} ms ({g[1]:.2f}) | | | | not measured |"); continue
    host = host_ops(name)
    if host: same = "-"
    elif a[2] == 1 and a[4] == g[3]: same = "yes" if a[3] == g[2] else "**NO**"
    else: same = "several outputs" if a[4] == g[3] else "different input"
    mark = "" if host == "" else " *"
    print(f"| {name} | {host or 'nothing'} | {g[0]:.2f} ms ({g[1]:.2f}) | {a[0]:.2f} ms ({a[1]:.2f}){mark} | {b[0]:.2f} ms ({b[1]:.2f}){mark} | "
          f"{g[0] / b[0]:.2f} | {same} |")
  print("\nMedian (minimum) in ms. * the new runtime's time is the Edge TPU program alone: the host operations are left to the caller.")
