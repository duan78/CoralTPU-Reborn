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

  TYPES = {0: np.float32, 1: np.float16, 2: np.int32, 3: np.uint8, 4: np.int64, 9: np.int8}   # tflite TensorType

  def tensor(self, index:int) -> dict:
    """tensor `index`: name, shape (-1: not fixed), type, and for an 8-bit one its scale and zero point: one of each, or one per
    channel of axis `dim`"""
    import tflite
    t = self.sg.Tensors(index)
    d = {"name": t.Name().decode(), "shape": [t.Shape(i) for i in range(t.ShapeLength())], "type": self.TYPES.get(t.Type())}
    q = t.Quantization()
    if q is not None and q.ScaleLength():
      d["scale"], d["zero_point"] = np.array(q.ScaleAsNumpy(), np.float64), np.array(q.ZeroPointAsNumpy(), np.int64)
      d["dim"] = q.QuantizedDimension()
    return d

  def raw(self, index:int) -> np.ndarray|None:
    """a constant tensor as the array it is stored as (int8 stays signed); None for a tensor the graph computes"""
    t = self.sg.Tensors(index)
    data = self.model.Buffers(t.Buffer()).DataAsNumpy() if t.Buffer() else None
    if data is None or not len(data): return None
    typ = self.TYPES.get(t.Type())
    return np.frombuffer(bytes(data), np.uint8).view(typ).copy() if typ else np.array(data)

  def builtin(self, rank:int) -> dict:
    """the builtin options of operator `rank`: {field: value}, a vector by its `XxxAsNumpy`, `XxxLength` and `XxxIsNone` views"""
    import tflite
    op = self.sg.Operators(rank)
    table = op.BuiltinOptions()
    kind = {v: k for k, v in vars(tflite.BuiltinOptions).items() if isinstance(v, int)}.get(op.BuiltinOptionsType())
    if table is None or kind is None or not hasattr(tflite, kind): return {}
    typed = getattr(tflite, kind)()
    typed.Init(table.Bytes, table.Pos)
    out = {}
    for name in dir(typed):
      if not name[0].isupper() or name.startswith("GetRootAs") or name.endswith("BufferHasIdentifier") or name == "Init": continue
      try: out[name] = getattr(typed, name)()
      except TypeError: pass   # an element accessor: X(j)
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
  """an *_edgetpu.tflite whose inference is one Edge TPU program (bench/anatomy.py tells): run it on the stick.
  `tpu`: an Edge TPU already open, shared with other models. The stick takes one driver and each EdgeTPU() resets the chip, so
  a service that alternates models opens it once and hands it here; the clock is then the one it was opened with"""
  def __init__(self, path, clock:str="max", tpu=None):
    from coral.device import EdgeTPU
    from coral.executable import load_edgetpu_tflite
    from coral.runtime import Model
    self.path, self.graph = pathlib.Path(path), Graph(path)
    self.exes = load_edgetpu_tflite(self.path)
    self.inf = [e for e in self.exes if e.type != "PARAMETER_CACHING"]
    if len(self.inf) != 1: raise ValueError(f"{self.path.name}: {len(self.inf)} inference programs, this runs models with one")
    self.inf = self.inf[0]
    # fences or scratch transfers: the sequential path of coral.runtime runs it (bench\streamed.py), the overlapped one cannot
    self.streamed = any(h.kind not in ("instruction", "dma", "interrupt") for h in self.inf.hints)
    self.out_hints = [h for h in self.inf.hints if h.kind == "dma" and h.direction == "OUTFEED" and h.desc != "SCRATCH"]
    self.outputs = list(self.inf.outputs)            # in the executable's order: host_graph pairs them with the graph
    self.layers = {l.name: l for l in self.outputs}
    self.input = self.inf.inputs[0]
    self.in_hints = [h for h in self.inf.hints if h.kind == "dma" and h.direction == "INFEED" and h.desc == "INPUT"]
    self.input_bytes = max(h.offset + h.size for h in self.in_hints)
    # a model with several input tensors (two LSTM states after its image): every hint says offset 0 and the runtime takes one
    # buffer per hint, so run_bytes() builds that list, the other inputs being at their zero point unless they are given
    self.others = [(h, l) for h, l in zip(self.in_hints[1:], self.inf.inputs[1:])] if len(self.in_hints) > 1 else []
    if self.others and len(self.in_hints) != len(self.inf.inputs): raise ValueError(f"{self.path.name}: {len(self.in_hints)} input hints for {len(self.inf.inputs)} inputs")
    self.shape = tuple(s[0] + 1 for s in self.input.shape)[1:] if self.input.shape else (self.input.y, self.input.x, self.input.z)
    # each output hint and its layer: by name and size, since two outputs may share a name (EfficientDet's two class maps)
    left, self._outs = list(self.outputs), []
    for h in self.out_hints:
      layer = next((l for l in left if l.name == h.name and l.size_bytes == h.size), None)
      if layer is None: layer = next((l for l in left if l.name == h.name), None)
      if layer is None: raise ValueError(f"{self.path.name}: output {h.name!r} ({h.size} bytes) matches no layer")
      left.remove(layer)
      self._outs.append((h, layer, _layout_index(layer)))
    self._owned = tpu is None
    self.tpu = EdgeTPU(clock) if tpu is None else tpu
    try: self.model = Model(self.tpu, self.exes)
    except BaseException: self.close(); raise

  def __enter__(self): return self
  def __exit__(self, *exc): self.close()

  def close(self):
    if getattr(self, "tpu", None) is not None and self._owned: self.tpu.close()
    self.tpu = None

  def run(self, image:np.ndarray, others:list[bytes]|None=None) -> list[np.ndarray]:
    """an uint8 image [H, W, C] of the model's input size -> the outputs of the Edge TPU program, in self.outputs order, each
    as the uint8 array of its tensor; `others`: see run_bytes"""
    arr = np.ascontiguousarray(image, np.uint8)
    if arr.shape != self.shape: raise ValueError(f"expected image shape {self.shape}, got {arr.shape}")
    return self.run_bytes(memoryview(arr).cast("B"), others)

  def payload(self, data:bytes|memoryview, others:list[bytes]|None=None):
    """what the program reads for `data`: its input's bytes, shorter ones padded with the input's zero point. A model with
    several input tensors: `others` holds the bytes of the others, in the program's order, and any missing (None, or no list)
    is left at its zero point — never a slice of the picture, which is what one buffer alone makes the chip read (found on
    4 December 2026, comparing the traffic model's bytes with Google's runtime's: bench/official_reference.py)"""
    if len(data) > self.input_bytes: raise ValueError(f"{len(data)} bytes of input, the program reads {self.input_bytes}")
    if len(data) != self.input_bytes:
      data = bytes(data) + bytes([self.input.zero_point & 0xFF]) * (self.input_bytes - len(data))
    if not self.others: return data
    if others is not None and len(others) != len(self.others): raise ValueError(f"{len(others)} buffers given, the model has {len(self.others)} inputs besides its image")
    others = list(others) if others is not None else [None] * len(self.others)
    return [data] + [o if o is not None else bytes([l.zero_point & 0xFF]) * h.size for (h, l), o in zip(self.others, others)]

  def run_bytes(self, data:bytes|memoryview, others:list[bytes]|None=None) -> list[np.ndarray]:
    """the same from the bytes of the program's input; `others`: see payload"""
    out, res, pos = self.model(self.payload(data, others)), {}, 0
    mv = memoryview(out)
    for h, layer, index in self._outs:
      res[id(layer)] = tensor(layer, mv[pos:pos + h.size], index)
      pos += h.size
    return [res[id(l)] for l in self.outputs]

  def __call__(self, image:np.ndarray, others:list[bytes]|None=None) -> dict[str, np.ndarray]:
    """the same by tensor name (the last of two outputs sharing a name); `others`: see run_bytes"""
    return {l.name: a for l, a in zip(self.outputs, self.run(image, others))}


class Detection:
  __slots__ = ("score", "cls", "box")
  def __init__(self, score:float, cls:int, box:np.ndarray):
    self.score, self.cls, self.box = float(score), int(cls), box   # box: ymin, xmin, ymax, xmax, each in [0, 1]
  def __repr__(self): return f"Detection(class {self.cls}, score {self.score:.3f}, box {np.round(self.box, 3).tolist()})"


def decode_corners(box:np.ndarray, anchors:np.ndarray, scales, clip:bool=True) -> np.ndarray:
  """[N, 4] encoded boxes (ycenter, xcenter, h, w) with their [N, 4] anchors -> corners ymin, xmin, ymax, xmax, float32 as the
  tflite kernel rounds them (its centres and half sizes in double, its corners in float32); `clip` bounds them to [0, 1],
  for what is reported — the kernel suppresses the overlaps of the unbounded boxes (bench/postprocess.py compares both)"""
  ys, xs, hs, ws = scales
  box, anchors = box.astype(np.float64), anchors.astype(np.float64)
  y, x = (box[:, 0] / ys * anchors[:, 2] + anchors[:, 0]).astype(np.float32), (box[:, 1] / xs * anchors[:, 3] + anchors[:, 1]).astype(np.float32)
  hh, hw = (0.5 * np.exp(box[:, 2] / hs) * anchors[:, 2]).astype(np.float32), (0.5 * np.exp(box[:, 3] / ws) * anchors[:, 3]).astype(np.float32)
  corners = np.stack([y - hh, x - hw, y + hh, x + hw], 1)
  return np.clip(corners, 0.0, 1.0) if clip else corners

def suppress(boxes:np.ndarray, cls:np.ndarray, score:np.ndarray, iou:float, thresh:float, max_detections:int, clip:bool=False) -> list[Detection]:
  """greedy non-max suppression over all classes, best first: the fast variant (use_regular_nms = 0) every detector compiled
  for the Edge TPU asks for, step for step as the tflite kernel. `boxes` are corners (fractions of the picture for an SSD,
  the input's pixels for a YOLO model), `cls` a 0-based class per box; the boxes scoring below `thresh` are dropped, the rest
  are taken in stable score order and one is dropped when its overlap with a box already kept is above `iou` — the overlap of
  float32 areas over the boxes as given (a box without area never overlaps), never over boxes bounded to the picture first:
  that would change the result for the boxes that leave it. `clip` bounds the reported corners to [0, 1]"""
  order = np.argsort(-score, kind="stable")
  order = order[score[order] >= thresh]
  if not len(order): return []
  b = np.ascontiguousarray(boxes[order], np.float32)
  area = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
  kept = np.empty(max_detections, np.int64)
  nk, found, zero = 0, [], np.float32(0)
  for i in range(len(order)):
    if nk:
      k = b[kept[:nk]]
      inter = np.maximum(np.minimum(k[:, 2], b[i, 2]) - np.maximum(k[:, 0], b[i, 0]), zero) * \
              np.maximum(np.minimum(k[:, 3], b[i, 3]) - np.maximum(k[:, 1], b[i, 1]), zero)
      with np.errstate(divide="ignore", invalid="ignore"):
        overlap = np.where((area[kept[:nk]] <= 0) | (area[i] <= 0), zero, inter / (area[kept[:nk]] + area[i] - inter))
      if (overlap > np.float32(iou)).any(): continue
    kept[nk] = i; nk += 1
    j = order[i]
    found.append(Detection(score[j], cls[j], np.clip(b[i], 0.0, 1.0) if clip else b[i]))
    if nk == max_detections: break
  return found


class Detector(Program):
  """an SSD compiled with `format=edgetpu` and the tflite detection postprocess: the stick returns the encoded boxes and the
  class scores; decode() and nms() do here, in numpy, what TFLite_Detection_PostProcess did in the interpreter (its parameters
  are read from the model)"""
  def __init__(self, path, clock:str="max", score:float=0.3, tpu=None):
    super().__init__(path, clock, tpu)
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

  def decode(self, out:dict, min_score:float|None=None, clip:bool=True) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(boxes [N, 4] as ymin, xmin, ymax, xmax in [0, 1], class of each box from 1, its score), every anchor at its best class.
    When min_score is given, anchors clearly below it are filtered in uint8 before box decoding; clip = False leaves the
    boxes that leave the picture unbounded, as nms() wants them"""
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
    else:
      s = (su.astype(np.float32) - self.score_zp) * self.score_scale
      cls = np.argmax(s, 1) + 1
      sc = s[np.arange(len(s)), cls - 1]
      b = (out[self.box_name][0].astype(np.float32) - self.box_zp) * self.box_scale
    return decode_corners(b, self.anchors[idx] if min_score is not None and self.score_scale > 0 else self.anchors, self.scales, clip), cls, sc

  def nms(self, boxes:np.ndarray, cls:np.ndarray, score:np.ndarray, keep_score:float|None=None, clip:bool=True) -> list[Detection]:
    """greedy non-max suppression over all classes, best first: the fast variant the model asks for; `boxes` are the corners
    decode() returned (bounded or not: the suppression is the same), the reported ones are bounded to [0, 1]"""
    thresh = max(self.nms_score, keep_score if keep_score is not None else self.score)
    return suppress(boxes, cls - 1, score, self.iou, thresh, self.max_detections, clip)

  def detect(self, image:np.ndarray, score:float|None=None) -> list[Detection]:
    """an uint8 image of the model's input size -> the detections with a score >= score (default: the detector's)"""
    thresh = max(self.nms_score, score if score is not None else self.score)
    return self.nms(*self.decode(self(image), min_score=thresh, clip=False), score)


class Classifier(Program):
  """a quantized image classifier whose Edge TPU program ends in the scores: imagenet labels are offset by one (background)"""
  def __init__(self, path, clock:str="max", tpu=None):
    super().__init__(path, clock, tpu)
    self.out = self.out_hints[0].name

  def classify(self, image:np.ndarray, top:int=5) -> list[tuple[float, int]]:
    """an uint8 image of the model's input size -> the (score, class) of its best `top` classes, best first"""
    l = self.layers[self.out]
    out = self(image)[self.out].reshape(-1).astype(np.float32)
    best = np.argsort(-out, kind="stable")[:top]
    return [(float((out[i] - l.zero_point) * l.scale), int(i)) for i in best]


class Yolo(Program):
  """an Ultralytics YOLO (detect) compiled for the Edge TPU: one chip program whose output is [1, 4 + classes, anchors]: cx, cy, w, h as
  fractions of the input's size, then the class probabilities (sigmoid already on the chip). The image goes in letterboxed
  (its shape kept, grey borders), the boxes come out in the pixels of the original image"""
  def __init__(self, path, clock:str="max", tpu=None):
    super().__init__(path, clock, tpu)
    l = self.outputs[0]
    self.out, self.classes = l.name, l.shape[1][1] - 3   # the chip output: cx, cy, w, h, then one channel per class

  def letterbox(self, image:np.ndarray, color:int=114) -> tuple[np.ndarray, float, float, float, float]:
    """an uint8 rgb image [H, W, 3] -> (the image of the model's input size, the scale, the pads left and top, the size of
    the resized image before padding), as Ultralytics letterboxes: the ratio kept, the short side centred.
    Reuses a pre-filled canvas array to avoid allocating a second PIL image and copying twice per frame."""
    from PIL import Image
    h, w = image.shape[:2]
    H, W = self.shape[:2]
    r = min(H / h, W / w)
    rw, rh = max(1, round(w * r)), max(1, round(h * r))
    dw, dh = (W - rw) / 2, (H - rh) / 2
    px, py = round(dw - 0.1), round(dh - 0.1)
    resized = Image.fromarray(image).resize((rw, rh), Image.BILINEAR)
    cache = getattr(self, "_lb_canvas", None)
    if cache is None or cache[0] != (H, W, color):
      canvas = np.full((H, W, 3), color, np.uint8)
      self._lb_canvas = ((H, W, color), canvas)
    else:
      canvas = cache[1]
      if px > 0: canvas[:, :px] = color
      if px + rw < W: canvas[:, px + rw:] = color
      if py > 0: canvas[:py, :] = color
      if py + rh < H: canvas[py + rh:, :] = color
    canvas[py:py + rh, px:px + rw] = np.asarray(resized, np.uint8)
    return canvas, r, dw, dh, rw, rh

  def decode(self, out:dict) -> tuple[np.ndarray, np.ndarray]:
    """the corners (x0, y0, x1, y1, in the input's pixels) of every anchor, and its [anchors, classes] probabilities"""
    l = self.layers[self.out]
    y = (out[self.out][0].astype(np.float32) - l.zero_point) * l.scale          # [84, anchors]
    H, W = self.shape[:2]
    cx, cy, bw, bh = y[0] * W, y[1] * H, y[2] * W, y[3] * H    # the chip gives fractions of the input, not its pixels
    corners = np.stack([cx - bw / 2, cy - bh / 2, cx + bw / 2, cy + bh / 2], 1)
    return corners, y[4:].T

  def detect(self, image:np.ndarray, score:float=0.25, iou:float=0.7, max_detections:int=300) -> list[Detection]:
    """an uint8 rgb image [H, W, 3] -> the detections (corners in the image's pixels, class from 0): the best class of each
    anchor above `score`, then one suppression per class, as Ultralytics' non_max_suppression"""
    padded, r, dw, dh, rw, rh = self.letterbox(image)
    corners, scores = self.decode(self(padded))
    cls = scores.argmax(1)
    best = scores[np.arange(len(scores)), cls]
    keep = np.flatnonzero(best >= score)
    corners, cls, best = corners[keep], cls[keep], best[keep]
    found = []
    for c in np.unique(cls):
      idx = np.flatnonzero(cls == c)
      for i in suppress(corners[idx], np.zeros(len(idx), np.int64), best[idx], iou, score, max_detections):
        x0, y0, x1, y1 = (i.box - (dw, dh, dw, dh)) / r                    # back to the pixels of the image
        i.cls, i.box = int(c), np.array([x0, y0, x1, y1], np.float32)
        found.append(i)
    found.sort(key=lambda d: -d.score)
    return found[:max_detections]


def load_image(path, size:tuple[int, int], resample=None) -> np.ndarray:
  """an image file as the uint8 rgb array [H, W, 3] a compiled vision model takes; size is (H, W) as Program.shape[:2].
  resample: PIL resampling filter (default LANCZOS, as always). BILINEAR resizes a 2000x2000 source 2.7x faster
  (9.5 vs 25.6 ms measured 2027-01-01) but changed the top-1 class on 1 of 6 test images: opt-in only."""
  from PIL import Image
  h, w = size
  with Image.open(path) as im: return np.asarray(im.convert("RGB").resize((w, h), Image.LANCZOS if resample is None else resample), np.uint8)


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
