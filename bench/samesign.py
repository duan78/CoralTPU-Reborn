# are two runs of the same compiled model the same bytes? Saves what one stack answers on a fixed input, or compares two saves.
#   .venv\Scripts\python bench\samesign.py save_tinycoral model_edgetpu.tflite out.bin      the tinycoral runtime on the stick
#   py39\python.exe bench\samesign.py save_pycoral model_edgetpu.tflite out.bin            Google's stack on the stick
#   .venv\Scripts\python bench\samesign.py cpu model_quant.tflite out.bin                  the int8 model on the CPU (ai-edge-litert)
#   .venv\Scripts\python bench\samesign.py diff a.bin b.bin [more.bin ...]                 first differing byte, max abs diff
import sys, numpy as np

def image(shape) -> np.ndarray:
  """the input of bench/native_py39.py and bench/catalog.py: rng(0).integers(0, 256, shape) in uint8"""
  return np.random.default_rng(0).integers(0, 256, shape).astype(np.uint8)

if __name__ == "__main__":
  mode = sys.argv[1]
  if mode == "save_tinycoral":
    from coral.device import EdgeTPU
    from coral.executable import load_edgetpu_tflite
    from coral.runtime import Model
    exes = load_edgetpu_tflite(sys.argv[2])
    inf = [e for e in exes if e.type != "PARAMETER_CACHING"][0]
    l = inf.inputs[0]
    x = image((l.y, l.x, l.z) if l.y > 1 else (l.z,))
    need = max(h.offset + h.size for h in inf.hints if h.kind == "dma" and h.direction == "INFEED" and h.desc == "INPUT")
    out = Model(EdgeTPU(), exes)(x.tobytes()[:need] if len(x) >= need else x.tobytes() + bytes(need - len(x)))
  elif mode == "save_pycoral":
    from pycoral.utils.edgetpu import make_interpreter
    it = make_interpreter(sys.argv[2])
    it.allocate_tensors()
    inp = it.get_input_details()[0]
    x = image(tuple(inp["shape"]))
    it.set_tensor(inp["index"], x)
    for _ in range(3): it.invoke()
    out = b"".join(np.ascontiguousarray(it.get_tensor(o["index"])).tobytes() for o in it.get_output_details())
  elif mode == "cpu":
    from ai_edge_litert.interpreter import Interpreter
    it = Interpreter(sys.argv[2])
    it.allocate_tensors()
    inp = it.get_input_details()[0]
    x = image(tuple(inp["shape"]))
    it.set_tensor(inp["index"], x)
    it.invoke()
    out = b"".join(np.ascontiguousarray(it.get_tensor(o["index"])).tobytes() for o in it.get_output_details())
  else:
    a = np.frombuffer(open(sys.argv[2], "rb").read(), np.uint8)
    for f in sys.argv[3:]:
      b = np.frombuffer(open(f, "rb").read(), np.uint8)
      n = min(len(a), len(b))
      d = np.abs(a[:n].astype(int) - b[:n].astype(int))
      first = int(np.argmax(d > 0)) if (d > 0).any() else -1
      print(f"{f}: {len(b)} octets (reference {len(a)}), octets differents {int((d > 0).sum())} sur {n}, ecart max {int(d.max())}, "
            f"premier au rang {first}" + (f" ({int(a[first])} contre {int(b[first])})" if first >= 0 else ""))
    sys.exit(0)
  open(sys.argv[3], "wb").write(bytes(out))
  print(f"{mode}: {len(out)} octets ecrits dans {sys.argv[3]}, entree {x.shape} {x.nbytes} octets")
