# compiled Edge TPU models (*.tflite whose Edge TPU part is one program) from plain Python on Windows: the tinycoral runtime runs
# the program on the stick (coral.runtime), this module puts its outputs back in tensor order and does, in numpy, what the tflite
# graph does around it. No tflite interpreter, no libedgetpu: Python 3.12, and the 500 MHz clock.
#   Program                  run any such model: image -> every output of its Edge TPU program
#   Detector                 an SSD compiled with the tflite detection postprocess: image -> detections
#   Classifier               a quantized image classifier: image -> (score, class) for its best classes
import pathlib
import numpy as np
import tflite.Model as TModel
from flatbuffers.flexbuffers import GetRoot
from tflite.BuiltinOperator import BuiltinOperator

BUILTIN = {v: k for k, v in vars(BuiltinOperator).items() if isinstance(v, int)}


class Graph:
  """what a tflite file holds around its Edge TPU op: operators with their input and output tensors, constants, options"""
  def __init__(self, path):
    self.path = pathlib.Path(path)
    self.model = TModel.GetRootAs(self.path.read_bytes(), 0)
    self.sg = self.model.Subgraphs(0)
    codes = []
    for i in range(self.model.OperatorCodesLength()):
      oc = self.model.OperatorCodes(i)
      codes.append(oc.CustomCode().decode() if oc.CustomCode() else BUILTIN.get(oc.BuiltinCode(), str(oc.BuiltinCode())))
    self.ops = [(codes[self.sg.Operators(i).OpcodeIndex()], self.sg.Operators(i).InputsAsNumpy().tolist(),
                 self.sg.Operators(i).OutputsAsNumpy().tolist(), i) for i in range(self.sg.OperatorsLength())]

  def tensor_name(self, index:int) -> str: return self.sg.Tensors(index).Name().decode()

  def producer(self, index:int):
    """the operator that writes tensor `index`: (name, inputs, outputs, rank), or None for a graph input"""
    return next((op for op in self.ops if index in op[2]), None)

  def source(self, index:int, through:str|tuple[str, ...]=("DEQUANTIZE",)):
    """the tensor `index` comes from, looking through the operators named in `through`"""
    names = (through,) if isinstance(through, str) else tuple(through)
    seen = 0
    while (p := self.producer(index)) is not None and p[0] in names and seen < 4:
      index, seen = p[1][0], seen + 1
    return self.tensor_name(index)

  def constant(self, index:int) -> np.ndarray:
    """a constant tensor as float32: a quantized one (the anchors of some compiled files are int8) is dequantized"""
    t = self.sg.Tensors(index)
    dtype = {0: np.float32, 1: np.float16, 2: np.int32, 3: np.uint8, 9: np.int8}[t.Type()]
    shape = [t.Shape(i) for i in range(t.ShapeLength())]
    raw = np.frombuffer(bytes(self.model.Buffers(t.Buffer()).DataAsNumpy()), dtype).astype(np.float32).reshape(shape)
    q = t.Quantization()
    if t.Type() in (3, 9) and q is not None and q.ScaleLength():
      scales, zps = q.ScaleAsNumpy(), q.ZeroPointAsNumpy()
      if scales.size > 1 and raw.ndim > 1:
        dim = q.QuantizedDimension()
        bcast = [1] * raw.ndim; bcast[dim] = scales.size
        scales, zps = scales.reshape(bcast), zps.reshape(bcast)
      raw = (raw - zps) * scales
    return raw

  def options(self, rank:int) -> dict:
    """the flexbuffer options of a custom operator, by name"""
    m = GetRoot(bytes(self.sg.Operators(rank).CustomOptionsAsNumpy())).AsMap
    out = {}
    for k, v in zip(m.Keys, m.Values):
      try: out[k.AsString] = v.AsFloat
      except TypeError:
        try: out[k.AsString] = v.AsBool
        except TypeError: out[k.AsString] = v.AsString
    return out


def _layout_index(layer) -> np.ndarray|None:
  """precomputed [y, x, z] gather index into an Edge TPU tiled output buffer, or None when the buffer is already linear"""
  L, y, x, z = layer.output_layout, layer.y, layer.x, layer.z
  if not L or not L.get("y_tile") or len(L["y_tile"]) < y or len(L["x_tile"]) < x: return None
  y_tile = np.asarray(L["y_tile"][:y], np.intp)[:, None]
  x_tile = np.asarray(L["x_tile"][:x], np.intp)[None, :]
  tile_off = np.asarray(L["tile_byte_offset"], np.intp)[y_tile + x_tile]
  y_off = np.asarray(L["y_local_y_offset"][:y], np.intp)[:, None]
  x_row = np.asarray(L["x_local_row_size"][:x], np.intp)[None, :]
  x_off = np.asarray(L["x_local_byte_offset"][:x], np.intp)[None, :]
  return (tile_off + y_off * x_row + x_off)[:, :, None] + np.arange(z, dtype=np.intp)


def tensor(layer, buf:bytes, index:np.ndarray|None=None) -> np.ndarray:
  """one output of an Edge TPU program as its tensor [y, x, z] of bytes (uint8), from what the stick sent: a wide output is
  spread over the chip's tiles, and the layer's output_layout says where every position lies (coral/codegen/conv.py).
  Always unsigned: an int8 tensor's zero_point in the executable is its tflite one plus 128 (seen on MobileDet: 200 for 72),
  so a value is (byte - layer.zero_point) * layer.scale whatever the tflite type"""
  b = np.frombuffer(buf, np.uint8)
  idx = _layout_index(layer) if index is None else index
  if idx is None: return b[:layer.y * layer.x * layer.z].reshape(layer.y, layer.x, layer.z)
  return b[idx]


class Program:
  """an *_edgetpu.tflite whose inference is one Edge TPU program (bench/anatomy.py tells): run it on the stick"""
  def __init__(self, path, clock:str="high"):
    from coral.device import EdgeTPU
    from coral.executable import load_edgetpu_tflite
    from coral.runtime import Model
    self.path, self.graph = pathlib.Path(path), Graph(path)
    self.exes = load_edgetpu_tflite(self.path)
    self.inf = [e for e in self.exes if e.type != "PARAMETER_CACHING"]
    if len(self.inf) != 1: raise ValueError(f"{self.path.name}: {len(self.inf)} inference programs, this runs models with one")
    self.inf = self.inf[0]
    if any(h.kind not in ("instruction", "dma", "interrupt") for h in self.inf.hints):
      raise ValueError(f"{self.path.name}: a streamed program (fence or scratch hints); it stalled a stick once")
    self.out_hints = [h for h in self.inf.hints if h.kind == "dma" and h.direction == "OUTFEED"]
    self.layers = {l.name: l for l in self.inf.outputs}
    self._out_idx = {h.name: _layout_index(self.layers[h.name]) for h in self.out_hints}
    self.input = self.inf.inputs[0]
    self.input_bytes = max(h.offset + h.size for h in self.inf.hints if h.kind == "dma" and h.direction == "INFEED" and h.desc == "INPUT")
    self.shape = tuple(s[0] + 1 for s in self.input.shape)[1:] if self.input.shape else (self.input.y, self.input.x, self.input.z)
    self.tpu = EdgeTPU(clock)
    try: self.model = Model(self.tpu, self.exes)
    except BaseException: self.close(); raise

  def __enter__(self): return self
  def __exit__(self, *exc): self.close()

  def close(self):
    if getattr(self, "tpu", None) is not None: self.tpu.close(); self.tpu = None

  def __call__(self, image:np.ndarray) -> dict[str, np.ndarray]:
    """an uint8 image [H, W, C] of the model's input size -> every output of the Edge TPU program, by tensor name"""
    arr = np.ascontiguousarray(image, np.uint8)
    if arr.shape != self.shape: raise ValueError(f"expected image shape {self.shape}, got {arr.shape}")
    data = arr.tobytes()
    if len(data) > self.input_bytes: raise ValueError(f"{len(data)} bytes of input, the program reads {self.input_bytes}")
    payload = data if len(data) == self.input_bytes else data + bytes([self.input.zero_point & 0xFF]) * (self.input_bytes - len(data))
    out, res, pos = self.model(payload), {}, 0
    for h in self.out_hints:
      res[h.name] = tensor(self.layers[h.name], out[pos:pos + h.size], self._out_idx[h.name])
      pos += h.size
    return res


class Detection:
  __slots__ = ("score", "cls", "box")
  def __init__(self, score:float, cls:int, box:np.ndarray):
    self.score, self.cls, self.box = float(score), int(cls), box   # box: ymin, xmin, ymax, xmax, each in [0, 1]
  def __repr__(self): return f"Detection(class {self.cls}, score {self.score:.3f}, box {np.round(self.box, 3).tolist()})"


class Detector(Program):
  """an SSD compiled with `format=edgetpu` and the tflite detection postprocess: the stick returns the encoded boxes and the
  class scores; decode() and nms() do here, in numpy, what TFLite_Detection_PostProcess did in the interpreter (its parameters
  are read from the model)"""
  def __init__(self, path, clock:str="high", score:float=0.3):
    super().__init__(path, clock)
    g, pp = self.graph, next(o for o in self.graph.ops if o[0] == "TFLite_Detection_PostProcess")
    o = g.options(pp[3])
    self.box_name, self.score_name = g.source(pp[1][0]), g.source(pp[1][1])
    self.anchors = g.constant(pp[1][2])
    self.classes = int(o["num_classes"])
    self.scales = [o[k] for k in ("y_scale", "x_scale", "h_scale", "w_scale")]
    self.iou, self.nms_score, self.max_detections = o["nms_iou_threshold"], o["nms_score_threshold"], int(o["max_detections"])
    self.box_zp, self.box_scale = self.layers[self.box_name].zero_point, self.layers[self.box_name].scale
    self.score_zp, self.score_scale = self.layers[self.score_name].zero_point, self.layers[self.score_name].scale
    self.score = score

  def decode(self, out:dict, min_score:float|None=None) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(boxes [N, 4] as ymin, xmin, ymax, xmax in [0, 1], class of each box from 1, its score), every anchor at its best class.
    When min_score is given, anchors clearly below it are filtered in uint8 before box decoding."""
    raw_s = out[self.score_name][0]
    has_bg = raw_s.shape[1] == self.classes + 1
    su = raw_s[:, 1:] if has_bg else raw_s
    if min_score is not None and self.score_scale > 0:
      best_u = su.max(1)
      min_u = int(np.ceil(min_score / self.score_scale + self.score_zp - 1e-6))
      idx = np.flatnonzero(best_u >= min_u)
      if not len(idx): return np.empty((0, 4), np.float32), np.empty(0, np.int64), np.empty(0, np.float32)
      cls = np.argmax(su[idx], 1) + 1
      sc = (best_u[idx].astype(np.float32) - self.score_zp) * self.score_scale
      b = (out[self.box_name][0][idx].astype(np.float32) - self.box_zp) * self.box_scale
      a = self.anchors[idx]
    else:
      s = (su.astype(np.float32) - self.score_zp) * self.score_scale
      cls = np.argmax(s, 1) + 1
      sc = s[np.arange(len(s)), cls - 1]
      b = (out[self.box_name][0].astype(np.float32) - self.box_zp) * self.box_scale
      a = self.anchors
    ys, xs, hs, ws = self.scales
    ycenter, xcenter = b[:, 0] / ys * a[:, 2] + a[:, 0], b[:, 1] / xs * a[:, 3] + a[:, 1]
    halfh, halfw = 0.5 * np.exp(b[:, 2] / hs) * a[:, 2], 0.5 * np.exp(b[:, 3] / ws) * a[:, 3]
    boxes = np.clip(np.stack([ycenter - halfh, xcenter - halfw, ycenter + halfh, xcenter + halfw], 1), 0.0, 1.0)
    return boxes, cls, sc

  def nms(self, boxes:np.ndarray, cls:np.ndarray, score:np.ndarray, keep_score:float|None=None) -> list[Detection]:
    """greedy non-max suppression over all classes, best first: the fast variant the model asks for"""
    thresh = max(self.nms_score, keep_score if keep_score is not None else self.score)
    order = np.argsort(-score, kind="stable")
    order = order[score[order] >= thresh]
    if not len(order): return []
    ob = boxes[order]
    oa = (ob[:, 2] - ob[:, 0]) * (ob[:, 3] - ob[:, 1])
    kept_b = np.empty((self.max_detections, 4), np.float32)
    kept_a = np.empty(self.max_detections, np.float32)
    nk, found = 0, []
    for idx_pos in range(len(order)):
      b, a = ob[idx_pos], oa[idx_pos]
      if nk:
        k = kept_b[:nk]
        inter = np.maximum(0.0, np.minimum(k[:, 2], b[2]) - np.maximum(k[:, 0], b[0])) * \
                np.maximum(0.0, np.minimum(k[:, 3], b[3]) - np.maximum(k[:, 1], b[1]))
        # a box clipped to nothing has no area: the overlap is undefined, and undefined never suppresses
        denom = kept_a[:nk] + a - inter
        if ((denom > 0.0) & (inter > self.iou * denom)).any(): continue
      kept_b[nk] = b; kept_a[nk] = a; nk += 1
      i = order[idx_pos]
      found.append(Detection(score[i], cls[i] - 1, b))
      if nk == self.max_detections: break
    return found

  def detect(self, image:np.ndarray, score:float|None=None) -> list[Detection]:
    """an uint8 image of the model's input size -> the detections with a score >= score (default: the detector's)"""
    thresh = max(self.nms_score, score if score is not None else self.score)
    return self.nms(*self.decode(self(image), min_score=thresh), score)


class Classifier(Program):
  """a quantized image classifier whose Edge TPU program ends in the scores: imagenet labels are offset by one (background)"""
  def __init__(self, path, clock:str="high"):
    super().__init__(path, clock)
    self.out = self.out_hints[0].name

  def classify(self, image:np.ndarray, top:int=5) -> list[tuple[float, int]]:
    """an uint8 image of the model's input size -> the (score, class) of its best `top` classes, best first"""
    l = self.layers[self.out]
    out = self(image)[self.out].reshape(-1).astype(np.float32)
    best = np.argsort(-out, kind="stable")[:top]
    return [(float((out[i] - l.zero_point) * l.scale), int(i)) for i in best]


def load_image(path, size:tuple[int, int]) -> np.ndarray:
  """an image file as the uint8 rgb array [H, W, 3] a compiled vision model takes; size is (H, W) as Program.shape[:2]"""
  from PIL import Image
  h, w = size
  with Image.open(path) as im: return np.asarray(im.convert("RGB").resize((w, h), Image.LANCZOS), np.uint8)


def draw(image_path, detections:list[Detection], labels:list[str], score_digits:int=2):
  """the picture with its detections drawn (PIL image): a box and 'label score' on each"""
  from PIL import Image, ImageDraw
  with Image.open(image_path) as src: im = src.convert("RGB")
  d, w, h = ImageDraw.Draw(im), im.width, im.height
  for det in detections:
    y0, x0, y1, x1 = (det.box * [h, w, h, w]).astype(int)
    d.rectangle([x0, y0, x1, y1], outline=(0, 255, 0), width=max(2, w // 300))
    text = f"{labels[det.cls] if det.cls < len(labels) else det.cls} {det.score:.{score_digits}f}"
    d.text((x0 + 4, max(0, y0 - 14)), text, fill=(0, 255, 0))
  return im


def read_labels(path) -> list[str]:
  """a labels file of the coral test models: one 'label' or 'index label' per line, as a list from class 0"""
  lines = pathlib.Path(path).read_text(encoding="utf-8").splitlines()
  return [l.split(" ", 1)[1] if l.split(" ", 1)[0].isdigit() else l for l in lines]
