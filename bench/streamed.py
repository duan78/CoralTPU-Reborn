# a compiled model whose program overflows the chip (a "streamed" program: its instructions, its weights or its activations
# cross USB in several pieces, with fences): what coral/runtime.py's sequential path does with it on the stick.
#   python bench\streamed.py model_edgetpu.tflite [image.jpg]        one inference, its outputs' shapes and ranges, then the
#                                                                   stick is asked again (did the program leave it well)
#deeplab
import sys, pathlib, time
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent / "tinycoral"))
import numpy as np
from PIL import Image
from coral.device import EdgeTPU, mark_hung
from coral.executable import load_edgetpu_tflite
from coral.runtime import Model, run_executable, TRAFFIC

if __name__ == "__main__":
  path = pathlib.Path(sys.argv[1])
  exes = load_edgetpu_tflite(path)
  inf = next(e for e in exes if e.type != "PARAMETER_CACHING")
  inp = inf.inputs[0]
  hints = [f"{'in ' if h.direction == 'INFEED' else 'out'} {h.desc.split(':')[0]} {h.size}" for h in inf.hints if h.kind == "dma"]
  print(f"{path.name}: {len(inf.bitstreams)} instruction chunks ({sum(len(b.data) for b in inf.bitstreams)} bytes), "
        f"{len([h for h in inf.hints if h.kind == 'fence'])} fence(s), {inp.y}x{inp.x}x{inp.z} input; DMAs: {hints}", flush=True)
  if len(sys.argv) > 2:
    image = Image.open(sys.argv[2]).convert("RGB").resize((inp.x, inp.y), Image.BILINEAR)
    data = np.asarray(image, np.uint8).tobytes()
  else:
    data = bytes([inp.zero_point & 0xFF]) * inp.size_bytes
  tpu = EdgeTPU("max")
  try:
    model = Model(tpu, exes)
    for n in range(3):
      TRAFFIC.update(to_device=0, from_device=0)
      st = time.perf_counter()
      try:
        out = model(data)
      except BaseException as e:
        mark_hung(f"streamed {path.name}: {type(e).__name__} {e}")
        print(f"FAILED at inference {n}: {type(e).__name__}: {e}", flush=True)
        raise
      ms = (time.perf_counter() - st) * 1e3
      if n == 0:
        pos = 0
        for h, l in zip([h for h in inf.hints if h.kind == "dma" and h.direction == "OUTFEED"], inf.outputs):
          a = np.frombuffer(out[pos:pos + h.size], np.uint8); pos += h.size
          print(f"  {l.name[:60]:60s} {h.size:9d} bytes {a.min()}..{a.max()}", flush=True)
      print(f"inference {n}: {ms:.1f} ms, {TRAFFIC['to_device'] / 1e6:.2f} MB to the stick, {TRAFFIC['from_device'] / 1e6:.2f} MB back, "
            f"{len(out)} output bytes", flush=True)
  finally:
    tpu.close()
  # the stick after it: a fresh open (it recovers and runs its canary when the program left .coral.hung)
  st = time.perf_counter()
  tpu = EdgeTPU("max"); tpu.close()
  print(f"the stick answers after the program ({(time.perf_counter() - st) * 1e3:.0f} ms)", flush=True)
