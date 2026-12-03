# what every *_edgetpu.tflite of a folder asks the device to do, without the stick: how the compiled model is cut (one Edge TPU
# program, several with host ops in between, or a streamed program that spills activations to the host), what crosses usb.
# coral.runtime.Model only runs a model whose inference is one program on the overlapped path (instruction, dma, interrupt
# hints). A streamed one (fence and scratch hints) goes through its one-transfer-at-a-time path: deeplab_cityscapes_edgetpu.tflite
# stalled the stick there on 2026-11-28 (WinUSB path; the libusb path was not tried), so bench/catalog.py refuses them.
#   python bench\anatomy.py model_edgetpu.tflite [...]        details of each executable
#   python bench\anatomy.py --list folder [folder ...]        one line per model, with the verdict of bench/catalog.py
import sys, pathlib
from coral.executable import load_edgetpu_tflite, tflite_custom_ops

OVERLAPPED = ("instruction", "dma", "interrupt")

def facts(exe) -> dict:
  return {"type": exe.type, "hints": len(exe.hints), "overlapped": all(h.kind in OVERLAPPED for h in exe.hints),
          "streamed": any(h.kind == "fence" or (h.kind == "dma" and h.desc == "SCRATCH") for h in exe.hints),
          "instr": sum(len(exe.bitstreams[h.chunk].data) for h in exe.hints if h.kind == "instruction"),
          "ins": sum(h.size for h in exe.hints if h.kind == "dma" and h.direction == "INFEED"), "inputs": len(exe.inputs),
          "outs": sum(h.size for h in exe.hints if h.kind == "dma" and h.direction == "OUTFEED"), "params": len(exe.parameters)}

STREAMED_MB = 2   # an inference that feeds more than this streams weights it cannot keep on the chip (8 MB): not run here

def verdict(path:pathlib.Path) -> tuple[str, list, list]:
  """(what bench/catalog.py does with it, executables, facts)"""
  raw = path.read_bytes()
  exes = load_edgetpu_tflite(path)
  inf = [e for e in exes if e.type != "PARAMETER_CACHING"]
  fs = [facts(e) for e in exes]
  if not any(c == "edgetpu-custom-op" for c, _ in tflite_custom_ops(raw)): return "no Edge TPU op found", exes, fs
  if len(inf) != 1: return f"{len(inf)} inference programs (host ops in between): not run", exes, fs
  # a streamed program (fence or scratch hints) takes the sequential path of coral.runtime: run since 3 December 2026
  # several input tensors: a list of input buffers, one per input (3 December 2026); a program with nothing to read back
  # (Keras' stateful LSTM MNIST keeps its state in the chip) is left alone: it wedged the stick
  if any(not any(h.direction == "OUTFEED" or h.kind == "interrupt" for h in e.hints) for e in inf):
    return "stateful program (no output, no interrupt): not run, it wedged the stick", exes, fs
  fed = [f for f in fs if f["type"] != "PARAMETER_CACHING"][0]["ins"] / 1e6
  if fed > STREAMED_MB: return f"feeds {fed:.1f} MB per inference (weights streamed): not run", exes, fs
  return "run", exes, fs

def detail(exe, f:dict) -> str:
  kinds = " ".join(("I" if h.kind == "instruction" else "in:" + h.desc[:4] if h.kind == "dma" and h.direction == "INFEED" else
                    "out:" + h.desc[:4] if h.kind == "dma" else h.kind[0]) for h in exe.hints)
  return (f"  {exe.type:17s} hints {f['hints']:4d}, instructions {f['instr'] / 1e3:.0f} KB, in {f['ins'] / 1e3:.0f} KB, out {f['outs'] / 1e3:.0f} KB, "
          f"params {f['params'] / 1e6:.2f} MB, {'overlapped path' if f['overlapped'] else 'ONE TRANSFER AT A TIME'}\n    {kinds[:500]}")

def tflite_ops(path:pathlib.Path) -> dict:
  """operations of the tflite graph, by name: the Edge TPU op, and the ones around it that the interpreter runs on the host
  (coral.runtime runs the Edge TPU program alone and leaves those to the caller)"""
  import collections, tflite.Model as Model
  from tflite.BuiltinOperator import BuiltinOperator
  names = {v: k for k, v in vars(BuiltinOperator).items() if isinstance(v, int)}
  model = Model.GetRootAs(path.read_bytes(), 0)
  codes = []
  for i in range(model.OperatorCodesLength()):
    oc = model.OperatorCodes(i)
    codes.append(oc.CustomCode().decode() if oc.CustomCode() else names.get(oc.BuiltinCode(), str(oc.BuiltinCode())))
  cnt = collections.Counter()
  for s in range(model.SubgraphsLength()):
    sg = model.Subgraphs(s)
    for i in range(sg.OperatorsLength()): cnt[codes[sg.Operators(i).OpcodeIndex()]] += 1
  return dict(cnt)

if __name__ == "__main__":
  if sys.argv[1] == "--ops":
    for folder in map(pathlib.Path, sys.argv[2:]):
      print(f"== {folder}")
      for p in sorted(folder.glob("*_edgetpu.tflite")): print(f"{p.name[:58]:58s} {tflite_ops(p)}")
  elif sys.argv[1] == "--list":
    for folder in map(pathlib.Path, sys.argv[2:]):
      print(f"== {folder}")
      for p in sorted(folder.glob("*_edgetpu.tflite")):
        v, _, fs = verdict(p)
        inf = [f for f in fs if f["type"] != "PARAMETER_CACHING"][0] if any(f["type"] != "PARAMETER_CACHING" for f in fs) else {"ins": 0, "outs": 0}
        print(f"{p.name[:58]:58s} {p.stat().st_size / 1e6:5.1f} Mo  in {inf['ins'] / 1e3:5.0f} KB  out {inf['outs'] / 1e3:4.0f} KB  "
              f"params {sum(f['params'] for f in fs) / 1e6:4.1f} MB  {v}")
  else:
    for a in sys.argv[1:]:
      p = pathlib.Path(a)
      v, exes, fs = verdict(p)
      print(f"== {p.name}: {v}")
      for exe, f in zip(exes, fs): print(detail(exe, f))
