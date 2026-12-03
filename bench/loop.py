# instructions once, on the stick (coral/loop.py, from tinycoral's draft PR #1 by bogdannedelcu): a program that fits the chip's
# instruction memory (one chunk, 16 384 words) runs N times from ONE upload; per frame only the input goes and the outputs come
# back. Each model here: the normal path (timed), the loop (timed, compared byte for byte with the normal path), the normal path
# again. Inputs are random: the comparison is exact, not semantic.
#   python bench\loop.py [high|max] model_edgetpu.tflite [...]     default: the loopable programs of ref/edgetpu/test_data
import sys, pathlib, time
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))
import numpy as np
from coral.device import EdgeTPU
from coral.executable import load_edgetpu_tflite
from coral.runtime import run_executable
from coral import loop

TD = pathlib.Path(__file__).resolve().parent.parent / "tinycoral" / "ref" / "edgetpu" / "test_data"
DEFAULT = ["deeplabv3_mnv2_dm05_pascal_quant_edgetpu.tflite", "mobilenet_v2_1.0_224_inat_bird_quant_edgetpu.tflite",
           "efficientnet-edgetpu-S_quant_edgetpu.tflite", "mobilenet_v1_1.0_224_l2norm_quant_edgetpu.tflite"]

def one(tpu, path:pathlib.Path, frames:int, rng) -> bool:
  exes = load_edgetpu_tflite(path)
  for pc in [e for e in exes if e.type == "PARAMETER_CACHING"]: run_executable(tpu, pc)
  exe = next(e for e in exes if e.type != "PARAMETER_CACHING")
  need = loop.frame_size(exe)
  xs = [rng.integers(0, 256, need, dtype=np.uint8).tobytes() for _ in range(frames)]
  st = time.perf_counter(); ref = [run_executable(tpu, exe, x) for x in xs]; normal = (time.perf_counter() - st) / frames
  prog, info = loop.looped(exe.bitstreams[0].data, frames)
  loop.check(prog, frames, info)
  st = time.perf_counter(); got = loop.run_loop(tpu, exe, xs, prog); looped = (time.perf_counter() - st) / frames
  exact = sum(a == b for a, b in zip(ref, got))
  after = run_executable(tpu, exe, xs[0]) == ref[0]
  kb = len(exe.bitstreams[0].data) / 1e3
  print(f"{path.name[:56]:56s} {info['body_words']:5d} body words ({kb:5.1f} KB, saved per frame): normal {normal * 1e3:6.2f} ms, "
        f"looped {looped * 1e3:6.2f} ms ({(normal / looped - 1) * 100:+.0f} %): {exact}/{frames} frames bit-exact, normal path "
        f"afterwards: {after}  {'OK' if exact == frames and after else 'FAIL'}", flush=True)
  return exact == frames and after

if __name__ == "__main__":
  a = [x for x in sys.argv[1:]]
  clock = a.pop(0) if a and a[0] in ("high", "max") else "high"
  tpu, rng, ok = EdgeTPU(clock), np.random.default_rng(0), True
  try:
    for n in (a or DEFAULT):
      p = pathlib.Path(n) if pathlib.Path(n).is_file() else TD / n
      try: ok &= one(tpu, p, 100, rng)
      except AssertionError as e: print(f"{p.name[:56]:56s} refused: {e}")
  finally:
    tpu.close()
  print("PASS" if ok else "FAIL")
