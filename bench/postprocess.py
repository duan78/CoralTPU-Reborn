# host_graph's TFLite_Detection_PostProcess against the operator itself: litert runs the official kernel on the inputs
# host_graph gives it. The model is reduced to that operator — its options bytes and each tensor's quantization are copied
# into a model written here — so its inputs can be anything: host_graph runs the whole graph on random bytes by the tens of
# thousands, and once on the stick's own outputs of bench\official_reference.py when a work folder of it is given. No stick.
#   python bench\postprocess.py traffic_model_edgetpu.tflite [work folder]
# The kernel returns the corners of the boxes that leave the picture unbounded; host_graph bounds the ones it reports, and
# suppresses the overlaps on the unbounded ones, as the kernel does (bounded first, a few of the last detections differed).
# On 4 December 2026: the traffic model, SSD MobileNet v2 and MobileDet (8-bit and float inputs alike), one picture and
# 40 random draws each, every count, class, score and bounded corner identical.
import pathlib, sys
import numpy as np
HERE = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(HERE))
from importlib import import_module
import flatbuffers
from ai_edge_litert.interpreter import Interpreter
# `tflite.OperatorCode` is the class there; these are the modules, with the schema's writer functions
M, SG, OP, OC, TE, QP, BU = (import_module("tflite." + n) for n in ("Model", "SubGraph", "Operator", "OperatorCode", "Tensor", "QuantizationParameters", "Buffer"))


def offsets(b, elements) -> int:
  """a vector of offsets to tables built already"""
  b.StartVector(4, len(elements), 4)
  for x in reversed(elements): b.PrependUOffsetTRelative(x)
  return b.EndVector()


def reduced(path:pathlib.Path) -> bytes:
  """a model with one operator, TFLite_Detection_PostProcess of `path`: its inputs as graph inputs, its outputs as graph
  outputs; the tensors are renumbered, the inputs first"""
  src = M.Model.GetRootAs(path.read_bytes(), 0)
  g = src.Subgraphs(0)
  k = next(i for i in range(g.OperatorsLength()) if g.Operators(i).OpcodeIndex() >= 0 and src.OperatorCodes(g.Operators(i).OpcodeIndex()).CustomCode() == b"TFLite_Detection_PostProcess")
  op = g.Operators(k)
  ins = [int(op.Inputs(j)) for j in range(op.InputsLength())]
  outs = [int(op.Outputs(j)) for j in range(op.OutputsLength())]
  oc = src.OperatorCodes(op.OpcodeIndex())
  b = flatbuffers.Builder(2048)
  code = b.CreateString("TFLite_Detection_PostProcess")
  OC.Start(b)
  OC.AddDeprecatedBuiltinCode(b, int(oc.DeprecatedBuiltinCode()))
  OC.AddCustomCode(b, code)
  OC.AddVersion(b, int(oc.Version()))
  OC.AddBuiltinCode(b, int(oc.BuiltinCode()))
  operator_code = OC.End(b)
  opts = [int(x) for x in op.CustomOptionsAsNumpy()]
  b.StartVector(1, len(opts), 1)
  for x in reversed(opts): b.PrependByte(x)
  options = b.EndVector()
  OP.StartInputsVector(b, len(ins))
  for x in reversed(range(len(ins))): b.PrependInt32(x)
  inputs_vec = b.EndVector()
  OP.StartOutputsVector(b, len(outs))
  for x in reversed(range(len(ins), len(ins) + len(outs))): b.PrependInt32(x)
  outputs_vec = b.EndVector()
  OP.Start(b)
  OP.AddOpcodeIndex(b, 0)
  OP.AddInputs(b, inputs_vec)
  OP.AddOutputs(b, outputs_vec)
  OP.AddCustomOptions(b, options)
  operator = OP.End(b)
  tensors = []
  for i in list(ins) + list(outs):
    t = g.Tensors(i)
    q = t.Quantization()
    name = b.CreateString(f"t{len(tensors)}")
    quant = 0
    if q is not None and q.ScaleLength():
      b.StartVector(4, q.ScaleLength(), 4)
      for x in reversed(list(q.ScaleAsNumpy())): b.PrependFloat32(float(x))
      scales = b.EndVector()
      b.StartVector(8, q.ZeroPointLength(), 8)
      for x in reversed(list(q.ZeroPointAsNumpy())): b.PrependInt64(int(x))
      zeros = b.EndVector()
      QP.Start(b)
      QP.AddScale(b, scales)
      QP.AddZeroPoint(b, zeros)
      QP.AddQuantizedDimension(b, int(q.QuantizedDimension()))
      quant = QP.End(b)
    shape = [int(t.Shape(j)) for j in range(t.ShapeLength())]
    TE.StartShapeVector(b, len(shape))
    for x in reversed(shape): b.PrependInt32(x)
    shape_vec = b.EndVector()
    TE.Start(b)
    TE.AddShape(b, shape_vec)
    TE.AddType(b, int(t.Type()))
    TE.AddBuffer(b, 0)
    TE.AddName(b, name)
    if quant: TE.AddQuantization(b, quant)
    tensors.append(TE.End(b))
  tensors_vec, operators_vec = offsets(b, tensors), offsets(b, [operator])
  SG.Start(b)
  SG.AddTensors(b, tensors_vec)
  SG.AddInputs(b, inputs_vec)
  SG.AddOutputs(b, outputs_vec)
  SG.AddOperators(b, operators_vec)
  subgraph = SG.End(b)
  BU.Start(b)
  empty = BU.End(b)
  codes_vec, subgraphs_vec, buffers_vec = offsets(b, [operator_code]), offsets(b, [subgraph]), offsets(b, [empty])
  M.Start(b)
  M.AddVersion(b, 3)
  M.AddOperatorCodes(b, codes_vec)
  M.AddSubgraphs(b, subgraphs_vec)
  M.AddBuffers(b, buffers_vec)
  model = M.End(b)
  b.Finish(model, file_identifier=b"TFL3")
  return bytes(b.Output())


def compare(host, kernel:Interpreter, image:np.ndarray, raws:list[np.ndarray]) -> tuple:
  """host_graph runs the whole graph on `image` (the chip's part replaced by `raws`, its outputs in the executable's order),
  and its TFLite_Detection_PostProcess is given the inputs the kernel is: (same count, classes, scores and bounded corners,
  number of the kernel's corners that leave the picture, number of detections)"""
  caught = {}
  def capture(rank, args, outs):
    caught["args"], caught["outs"] = args, outs
    return real(rank, args, outs)
  real = host.ops["TFLite_Detection_PostProcess"]
  host.ops["TFLite_Detection_PostProcess"] = capture
  try: values = host.run(image, lambda data: raws)
  finally: host.ops["TFLite_Detection_PostProcess"] = real
  for d, v in zip(kernel.get_input_details(), caught["args"]):
    # an 8-bit tensor is unsigned here (the chip's convention): signed again, as the graph says, for the kernel
    data = v.data.view(d["dtype"]) if v.q else v.data.astype(np.float32)
    kernel.set_tensor(d["index"], data.reshape(d["shape"]))
  kernel.invoke()
  boxes, classes, scores, number = (kernel.get_tensor(d["index"]) for d in kernel.get_output_details())
  mine = [values[i] for i in caught["outs"]]
  k = int(number[0])
  outside = int(((boxes[0, :k] < -1e-6) | (boxes[0, :k] > 1 + 1e-6)).any(axis=1).sum()) if k else 0
  same = (int(mine[3].data[0]) == k and np.array_equal(classes[0, :k].astype(np.int64), mine[1].data[0][:k].astype(np.int64))
          and np.array_equal(scores[0, :k], mine[2].data[0][:k]) and np.array_equal(np.clip(boxes[0, :k], 0, 1), mine[0].data[0][:k]))
  return same, k, outside


if __name__ == "__main__":
  import host_graph
  from coral.executable import load_edgetpu_tflite
  path = pathlib.Path(sys.argv[1])
  kernel = Interpreter(model_content=reduced(path)); kernel.allocate_tensors()
  inf = [e for e in load_edgetpu_tflite(path) if e.type != "PARAMETER_CACHING"][0]
  host = host_graph.Host(path, inf)
  rng = np.random.default_rng(1)
  image_shape = host.t[host.inputs[0]]["shape"]
  trials = same_total = outside_total = 0
  if len(sys.argv) > 2:
    f = pathlib.Path(sys.argv[2]) / "nous" / f"{path.stem}.npz"      # bench/official_reference.py ran it on the stick
    z = np.load(f) if f.is_file() else None
    if z is not None and all(l.name in z.files for l in host.chip_layers):
      image = np.zeros(int(np.prod(image_shape)), np.uint8).reshape(image_shape)     # the chip's part is replaced: any image
      same, k, outside = compare(host, kernel, image, [z[l.name] for l in host.chip_layers])
      trials, same_total, outside_total = 1, int(same), outside
      print(f"the stick's outputs on one picture: {k} detections; same count, classes, scores and bounded corners as the kernel: {same} ({outside} of its corners leave the picture)")
  for trial in range(40):
    raws = []
    for l in host.chip_layers:
      shape = (l.y, l.x, l.z)
      if trial % 4 == 0: raw = rng.integers(0, 256, size=shape, dtype=np.uint8)
      elif trial % 4 == 1: raw = np.clip(rng.normal(128, 60, size=shape), 0, 255).astype(np.uint8)
      elif trial % 4 == 2:
        raw = np.zeros(shape, np.uint8); raw[rng.random(shape) < 0.01] = 255
      else: raw = (rng.random(shape) ** 3 * 256).astype(np.uint8)
      raws.append(raw)
    image = rng.integers(0, 256, size=int(np.prod(image_shape)), dtype=np.uint8).reshape(image_shape)
    same, k, outside = compare(host, kernel, image, raws)
    trials += 1; same_total += int(same); outside_total += outside
    if not same: print(f"draw {trial}: {k} detections in the kernel's, differs from host_graph's")
  print(f"{same_total} of {trials} random draws and pictures with the same count, classes, scores and bounded corners as the kernel ({outside_total} corners leaving the picture in all)")
  sys.exit(0 if same_total == trials else 1)
