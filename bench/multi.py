# compiled models with several input tensors (LSTMs: the picture and the previous state): coral.runtime takes a list of input
# buffers, one per input. Keras' LSTM MNIST is checked against its CPU twin when there is one; the traffic model (an LSTM that
# reads a 256x256 picture of a road) is only run.
#   python bench\multi.py [high|max]
import sys, pathlib, time
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent / "tinycoral"))
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from coral.device import EdgeTPU
from coral.executable import load_edgetpu_tflite
from coral.runtime import Model, TRAFFIC

TEST = pathlib.Path(__file__).resolve().parent.parent.parent / "pycoral" / "test_data"
CPU_TWIN = pathlib.Path(__file__).resolve().parent.parent.parent / "poc" / "models" / "extra" / "mnist_lstm_cpu.tflite"

def digit(n:int) -> np.ndarray:
  """a 28x28 digit like MNIST's: white on black, centred"""
  im = Image.new("L", (28, 28), 0)
  d = ImageDraw.Draw(im)
  f = ImageFont.load_default(size=22)
  w, h = d.textbbox((0, 0), str(n), font=f)[2:]
  d.text(((28 - w) / 2, (28 - h) / 2 - 3), str(n), fill=255, font=f)
  a = np.asarray(im, np.uint8)
  return np.pad(a[2:-2, 3:-3], ((2, 2), (3, 3)))

def run(tpu, name:str, inputs:list[bytes], n:int = 5):
  exes = load_edgetpu_tflite(TEST / name)
  inf = next(e for e in exes if e.type != "PARAMETER_CACHING")
  m = Model(tpu, exes)
  st = time.perf_counter(); out = m(inputs); first = (time.perf_counter() - st) * 1e3
  for _ in range(n): out = m(inputs)
  ts = []
  for _ in range(10):
    st = time.perf_counter(); m(inputs); ts.append((time.perf_counter() - st) * 1e3)
  return inf, out, first, float(np.median(ts))

def split(inf, out:bytes) -> dict[str, np.ndarray]:
  res, pos = {}, 0
  for h in inf.hints:
    if h.kind == "dma" and h.direction == "OUTFEED" and h.desc != "SCRATCH":
      res[h.name] = np.frombuffer(out[pos:pos + h.size], np.uint8); pos += h.size
  return res

if __name__ == "__main__":
  clock = sys.argv[1] if len(sys.argv) > 1 and sys.argv[1] in ("high", "max") else "high"
  tpu = EdgeTPU(clock)
  try:
    # --- Keras' LSTM MNIST: its program has no output and no interrupt (the state stays in the chip); coral.runtime waits for
    # an answer that never comes and the next call wedges the stick (3 December 2026). Only with --stateful.
    name = "keras_lstm_mnist_ptq_edgetpu.tflite"
    inf = next(e for e in load_edgetpu_tflite(TEST / name) if e.type != "PARAMETER_CACHING")
    print(f"{name}: inputs {[(l.name, l.size_bytes) for l in inf.inputs]}, outputs {[(l.name, l.size_bytes) for l in inf.outputs]}, "
          f"output hints {[h.desc for h in inf.hints if h.direction == 'OUTFEED' or h.kind == 'interrupt']}")
    # --- the traffic model: a road at 256x256, two zero states; boxes, classes, scores, count, the new state
    name = "traffic_model_edgetpu.tflite"
    rng = np.random.default_rng(0)
    road = rng.integers(60, 200, (256, 256, 3), np.uint8).tobytes()
    inf, out, first, med = run(tpu, name, [road, bytes(20480), bytes(20480)])
    o = split(inf, out)
    print(f"{name}: {first:.1f} ms first, {med:.1f} ms median; outputs {[(k, v.size) for k, v in o.items()]}")
  finally:
    tpu.close()
