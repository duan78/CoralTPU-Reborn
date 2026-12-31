# the rest of a compiled model, in numpy. An *_edgetpu.tflite is an Edge TPU program (coral_reborn.Program runs it on the
# stick) surrounded by the operators the tflite interpreter ran on the host: a pose model (MoveNet: 27 operators around its
# program), a segmentation model (DeepLab: two 1x1 convolutions, three resizes, an argmax), a detector whose boxes and class
# scores are glued back together before the usual postprocess (EfficientDet). Compiled runs the whole graph: the program on the
# stick, every other operator here, with the integer arithmetic of tflite's reference kernels (tensorflow 2.5, the runtime the
# Edge TPU one was built on), so that a result is the interpreter's up to its own rounding.
#   with Compiled(path) as m: m(image)    -> the graph's outputs by tensor name, 8-bit ones dequantized
#   Compiled(path).detect(image)         -> the detections of a graph ending in TFLite_Detection_PostProcess
#   python host_graph.py model.tflite    -> what the graph asks of the host, run once on random program outputs (no stick)
import math, pathlib, sys
import numpy as np
import coral_reborn as cr

INT32_MAX = (1 << 31) - 1


class Val:
  """a tensor: `data`, and for an 8-bit one (data uint8) its zero point in the chip's unsigned convention (a signed tensor's
  tflite zero point plus 128) and its scale"""
  __slots__ = ("data", "zp", "scale")
  def __init__(self, data, zp=None, scale=None): self.data, self.zp, self.scale = data, zp, scale

  @property
  def q(self): return self.zp is not None

  def centered(self) -> np.ndarray:
    """an 8-bit tensor as int32 values without their zero point; anything else as int32"""
    return self.data.astype(np.int32) - (self.zp if self.q else 0)

  def real(self) -> np.ndarray:
    """as float32: dequantized when 8-bit"""
    return (np.float64(self.scale) * self.centered()).astype(np.float32) if self.q else self.data.astype(np.float32)


def round_away(x:np.ndarray) -> np.ndarray:
  """std::round: to the nearest, halfway away from zero"""
  return np.sign(x) * np.floor(np.abs(x) + 0.5)

def quantize_multiplier(real:float) -> tuple[int, int]:
  """tflite's QuantizeMultiplier: real = q / 2**31 * 2**shift, q in [2**30, 2**31]"""
  if real == 0: return 0, 0
  mant, exp = math.frexp(real)
  q = int(math.floor(mant * (1 << 31) + 0.5))
  if q == (1 << 31): q, exp = q // 2, exp + 1
  if exp < -31: return 0, 0
  return q, exp

def _round_div_pot(x:np.ndarray, n:int) -> np.ndarray:
  """gemmlowp's RoundingDivideByPOT: divide by 2**n, halfway away from zero"""
  if n == 0: return x
  half = 1 << (n - 1)
  return (x + np.where(x >= 0, half, half - 1)) >> n

def _doubling_high_mul(x:np.ndarray, q:int) -> np.ndarray:
  """gemmlowp's SaturatingRoundingDoublingHighMul: q / 2**31 times x, rounded, saturated to int32"""
  prod = x * np.int64(q)
  mag = (np.abs(prod) + (1 << 30)) >> 31
  return np.minimum(np.where(prod >= 0, mag, -mag), INT32_MAX)

def mul_qm(x:np.ndarray, q:int, shift:int) -> np.ndarray:
  """tflite's MultiplyByQuantizedMultiplier"""
  if shift > 0: x = x << shift
  return _round_div_pot(_doubling_high_mul(x, q), -shift if shift < 0 else 0)

def mul_qm_small(x:np.ndarray, q:int, shift:int) -> np.ndarray:
  """tflite's MultiplyByQuantizedMultiplierSmallerThanOneExp (shift <= 0)"""
  return _round_div_pot(_doubling_high_mul(x, q), -shift)

def add8(a:Val, b:Val, scale:float, zp:int, subtract:bool=False) -> np.ndarray:
  """tflite's int8 Add: both inputs shifted 20 bits, three fixed-point multipliers (Sub: the second one negated).
  -> uint8 of the result, `zp` and `scale` being the output's"""
  left, twice = 20, 2 * max(a.scale, b.scale)
  m1, s1 = quantize_multiplier(a.scale / twice)
  m2, s2 = quantize_multiplier(b.scale / twice)
  if subtract: m2 = -m2
  mo, so = quantize_multiplier(twice / ((1 << left) * scale))
  v1, v2 = a.centered().astype(np.int64) << left, b.centered().astype(np.int64) << left
  raw = mul_qm_small(mul_qm_small(v1, m1, s1) + mul_qm_small(v2, m2, s2), mo, so) + zp
  return np.clip(raw, 0, 255).astype(np.uint8)

def mul8(a:Val, b:Val, scale:float, zp:int) -> np.ndarray:
  """tflite's int8 Mul: the product of the centered values, times a fixed-point multiplier -> uint8"""
  m, s = quantize_multiplier(a.scale * b.scale / scale)
  return np.clip(mul_qm(a.centered().astype(np.int64) * b.centered().astype(np.int64), m, s) + zp, 0, 255).astype(np.uint8)

def logistic8(a:Val, scale:float, zp:int) -> np.ndarray:
  """tflite's int8 and uint8 Logistic: a 256-entry table, one sigmoid per possible input value, rounded like the kernel"""
  x = np.float32(a.scale) * (np.arange(256, dtype=np.int32) - a.zp).astype(np.float32)
  y = np.float32(1) / (np.float32(1) + np.exp(-x, dtype=np.float32))
  table = np.clip(round_away(y * np.float32(1 / scale)) + zp, 0, 255).astype(np.uint8)
  return table[a.data]


def _fits(shape:list, layer) -> bool:
  """a tflite shape [1, H, W, C], [1, N, C] or [1, C] against an executable output layer (y, x, z)"""
  lead = [d for d in (layer.y, layer.x, layer.z)[:4 - len(shape)]]
  return len(shape) in (2, 3, 4) and tuple(shape[1:]) == (layer.y, layer.x, layer.z)[len(lead):] and all(d == 1 for d in lead)


class Host:
  """the tflite graph of a compiled model, its constants, and which of its tensors the Edge TPU program writes"""
  def __init__(self, path, inf):
    """`inf`: one inference executable or a list of inference executables (one per edgetpu-custom-op in graph order)."""
    self.path = pathlib.Path(path)
    self.g = cr.Graph(self.path)
    sg = self.g.sg
    self.inputs = [sg.Inputs(i) for i in range(sg.InputsLength())]
    self.outputs = [sg.Outputs(i) for i in range(sg.OutputsLength())]
    self.t = [self.g.tensor(i) for i in range(sg.TensorsLength())]
    self._const: dict[int, Val] = {}
    chips = [(r, o) for r, o in enumerate(self.g.ops) if o[0] == "edgetpu-custom-op"]
    if not chips: raise ValueError(f"{self.path.name}: no Edge TPU custom op found")
    infs = list(inf) if isinstance(inf, (list, tuple)) else [inf]
    if len(chips) != len(infs):
      raise ValueError(f"{self.path.name}: {len(chips)} Edge TPU ops, got {len(infs)} inference executable(s)")
    self.chips: dict[int, tuple[list[int], list[int], list]] = {}
    chip_ranks = set()
    for (rank, (_, op_ins, op_outs, _)), exe in zip(chips, infs):
      left = list(exe.outputs)
      cmap = []
      for i in op_outs:
        names = set(self.t[i]["name"].split(";")) | {self.t[i]["name"]}
        found = [l for l in left if l.name in names and _fits(self.t[i]["shape"], l)]
        if len(found) != 1: raise ValueError(f"{self.path.name}: tensor {self.t[i]['name'][:60]!r} matches {len(found)} program outputs")
        left.remove(found[0])
        cmap.append(exe.outputs.index(found[0]))
      clayers = [exe.outputs[k] for k in cmap]
      self.chips[rank] = (op_outs, cmap, clayers)
      chip_ranks.add(rank)
    # Preserve single-op attributes (first op) for backwards compatibility.
    first_rank, (_, first_ins, first_outs, _) = chips[0]
    self.chip_rank = first_rank
    self.chip_outs, self.chip_map, self.chip_layers = self.chips[first_rank]
    self.chip_in = first_ins[0]
    self.host_ops = [o[0] for r, o in enumerate(self.g.ops) if r not in chip_ranks]
    self.ops = {"CAST": self._cast, "QUANTIZE": self._quantize, "DEQUANTIZE": self._dequantize, "RESHAPE": self._reshape,
                "CONCATENATION": self._concat, "ARG_MAX": self._arg_max, "FLOOR_DIV": self._floor_div, "MUL": self._arith,
                "SUB": self._arith, "ADD": self._arith, "SQRT": self._sqrt, "DIV": self._div, "PACK": self._pack,
                "UNPACK": self._unpack, "GATHER_ND": self._gather_nd, "LOGISTIC": self._logistic, "RESIZE_BILINEAR": self._resize,
                "CONV_2D": self._conv2d, "TFLite_Detection_PostProcess": self._postprocess, "L2_NORMALIZATION": self._l2norm, "SOFTMAX": self._softmax}

  def const(self, i:int) -> Val:
    if i not in self._const:
      t, data = self.t[i], self.g.raw(i)
      if data is None: raise ValueError(f"{self.path.name}: tensor {t['name'][:60]!r} is neither computed nor a constant")
      shape = t["shape"]
      if shape and min(shape) > 0 and int(np.prod(shape)) == data.size: data = data.reshape(shape)
      self._const[i] = self._8(data, i) if t["type"] in (np.int8, np.uint8) and "scale" in t else Val(data)
    return self._const[i]

  def _q(self, i:int) -> tuple[float, int]:
    """(scale, zero point in the unsigned convention) of an 8-bit tensor"""
    t = self.t[i]
    if len(t["scale"]) != 1: raise NotImplementedError(f"{self.path.name}: tensor {t['name'][:60]!r} is quantized per channel")
    return float(t["scale"][0]), (int(t["zero_point"][0]) + 128) & 0xFF if t["type"] is np.int8 else int(t["zero_point"][0])

  def _8(self, data:np.ndarray, i:int) -> Val:
    """as unsigned bytes: a signed array (a constant read as int8) loses its zero point (-128 gives 0, 24 gives 152)"""
    scale, zp = self._q(i)
    if data.dtype == np.int8: data = data.astype(np.int16) - (zp - 128) % 256
    return Val(np.ascontiguousarray(data, np.uint8), zp, scale)

  # ---- operators: each returns the output values, in the op's order

  def _cast(self, r, ins, outs):
    a = ins[0]
    return [Val(a.real() if a.q else a.data.astype(self.t[outs[0]]["type"] or np.float32))]

  def _quantize(self, r, ins, outs):
    """float -> 8-bit: round(value / scale) + zero point, clamped; an already quantized input is read by its value (3 December
    2026: read by its bytes it saturated, and every learned class scored the same)"""
    scale, zp = self._q(outs[0])
    signed = zp   # already unsigned: the byte stored is round(v / scale) + zero point + 128 for an int8 tensor
    x = ins[0].real() if ins[0].q else ins[0].data
    return [self._8(np.clip(round_away(x.astype(np.float64) / scale) + signed, 0, 255).astype(np.uint8), outs[0])]

  def _dequantize(self, r, ins, outs):
    return [Val(ins[0].real())]

  def _l2norm(self, r, ins, outs):
    """each row scaled to length 1 (float32 as the kernel does), then 8-bit like QUANTIZE when the graph says so"""
    x = ins[0].real().astype(np.float64)
    y = (x / np.maximum(np.sqrt((x * x).sum(-1, keepdims=True)), 1e-12)).astype(np.float32)
    if self.t[outs[0]]["type"] in (np.int8, np.uint8) and "scale" in self.t[outs[0]]:
      scale, zp = self._q(outs[0])
      signed = zp   # as in _quantize
      return [self._8(np.clip(round_away(y.astype(np.float64) / scale) + signed, 0, 255).astype(np.uint8), outs[0])]
    return [Val(y)]

  def _reshape(self, r, ins, outs):
    o = self.g.builtin(r)
    shape = [int(v) for v in ins[1].data] if len(ins) > 1 else [int(v) for v in o["NewShapeAsNumpy"]]
    return [Val(ins[0].data.reshape(shape), ins[0].zp, ins[0].scale)]

  def _concat(self, r, ins, outs):
    if ins[0].q and any((v.scale, v.zp) != (ins[0].scale, ins[0].zp) for v in ins):
      raise NotImplementedError(f"{self.path.name}: a concatenation of differently quantized tensors")
    axis = int(self.g.builtin(r)["Axis"])
    return [Val(np.concatenate([v.data for v in ins], axis=axis), ins[0].zp, ins[0].scale)]

  def _arg_max(self, r, ins, outs):
    """the first index of the maximum along an axis"""
    a = ins[0]
    return [Val(np.argmax(a.data if a.q else a.data, axis=int(np.asarray(ins[1].data).reshape(-1)[0])).astype(self.t[outs[0]]["type"]))]

  def _floor_div(self, r, ins, outs):
    return [Val(np.floor_divide(ins[0].data.astype(np.int64), ins[1].data.astype(np.int64)).astype(ins[0].data.dtype))]

  def _arith(self, r, ins, outs):
    code, (a, b) = self.g.ops[r][0], (ins[0], ins[1])
    if a.q or b.q:
      scale, zp = self._q(outs[0])
      return [self._8(mul8(a, b, scale, zp) if code == "MUL" else add8(a, b, scale, zp, subtract=code == "SUB"), outs[0])]
    if a.data.dtype.kind == "f":
      return [Val((a.data * b.data if code == "MUL" else a.data + b.data if code == "ADD" else a.data - b.data).astype(np.float32))]
    x, y = a.data.astype(np.int64), b.data.astype(np.int64)
    return [Val((x * y if code == "MUL" else x + y if code == "ADD" else x - y).astype(a.data.dtype))]

  def _sqrt(self, r, ins, outs): return [Val(np.sqrt(ins[0].data.astype(np.float32)))]

  def _softmax(self, r, ins, outs):
    """over the last axis. 8-bit in and out: the kernel's table exp(-scale * k), a float32 sum in index order, then
    round(p / (sum * out_scale)) + zero point (optimized_ops.h Softmax, the x86 build of the runtime)"""
    a = ins[0]
    if not a.q or not (self.t[outs[0]]["type"] in (np.int8, np.uint8) and "scale" in self.t[outs[0]]):
      x = a.real().astype(np.float32)
      e = np.exp(x - x.max(-1, keepdims=True))
      return [Val(e / e.sum(-1, keepdims=True, dtype=np.float32))]
    in_scale, out_scale = a.scale, self._q(outs[0])[0]
    signed_in, signed_out = self.t[self.g.ops[r][1][0]]["type"] is np.int8, self.t[outs[0]]["type"] is np.int8
    table = np.exp((-in_scale * (255 - np.arange(256, dtype=np.float32))).astype(np.float32))   # table[255 - k] = exp(-scale * k)
    rows = a.data.reshape(-1, a.data.shape[-1]).astype(np.int64) - (128 if signed_in else 0)
    idx = 255 - rows.max(axis=1, keepdims=True) + rows
    e = table[idx]                                              # the entry of each row's maximum is 1.0
    totals = e.sum(axis=1, keepdims=True, dtype=np.float32)
    p = e * (np.float32(1.0) / (totals * np.float32(out_scale)))
    out_zp = self._q(outs[0])[1]
    if self.t[outs[0]]["type"] is np.uint8:
      q = (p + np.float32(0.5)).astype(np.int64)
    else:
      q = np.round(p).astype(np.int64) + out_zp
    return [Val(q.clip(0, 255).astype(np.uint8).reshape(a.data.shape), out_zp, out_scale)]
  def _div(self, r, ins, outs): return [Val(ins[0].data.astype(np.float32) / ins[1].data.astype(np.float32))]

  def _pack(self, r, ins, outs):
    return [Val(np.stack([v.data for v in ins], axis=int(self.g.builtin(r)["Axis"])), ins[0].zp, ins[0].scale)]

  def _unpack(self, r, ins, outs):
    o = self.g.builtin(r)
    parts = np.moveaxis(ins[0].data, int(o["Axis"]), 0)
    return [Val(np.ascontiguousarray(parts[k]), ins[0].zp, ins[0].scale) for k in range(int(o["Num"]))]

  def _gather_nd(self, r, ins, outs):
    """params[indices...]: the last axis of the indices addresses the first axes of the params"""
    p, idx = ins[0].data, ins[1].data.astype(np.int64)
    return [Val(p[tuple(idx[..., k] for k in range(idx.shape[-1]))], ins[0].zp, ins[0].scale)]

  def _logistic(self, r, ins, outs):
    scale, zp = self._q(outs[0])
    return [self._8(logistic8(ins[0], scale, zp), outs[0])]

  def _resize(self, r, ins, outs):
    """ResizeBilinear on integer values (tflite's reference: floats, a half added, truncated), a row pass then a column pass"""
    o = self.g.builtin(r)
    align, half = bool(o["AlignCorners"]), bool(o["HalfPixelCenters"])
    a = ins[0]
    out_h, out_w = (int(v) for v in ins[1].data)
    N, H, W, C = a.data.shape
    x = a.centered().astype(np.float32) if a.q else a.data.astype(np.float32)

    def axis(n_in, n_out):
      scale = np.float32(n_in - 1) / np.float32(n_out - 1) if align and n_out > 1 else np.float32(n_in) / np.float32(n_out)
      pos = np.arange(n_out, dtype=np.float32) * scale
      if half: pos = (pos + np.float32(0.5)) * scale - np.float32(0.5)
      lo = np.maximum(np.floor(pos).astype(np.int64), 0)
      hi = np.minimum(np.ceil(pos).astype(np.int64), n_in - 1)
      return lo, hi, (pos - lo).astype(np.float32)
    lo, hi, f = axis(H, out_h)
    t = x[:, lo] * (np.float32(1) - f[:, None, None]) + x[:, hi] * f[:, None, None]
    lo, hi, f = axis(W, out_w)
    out = t[:, :, lo] * (np.float32(1) - f[None, :, None]) + t[:, :, hi] * f[None, :, None]
    if not a.q: return [Val(np.ascontiguousarray(out, np.float32))]
    scale, zp = self._q(outs[0])
    return [self._8(np.clip(np.floor(out + np.float32(0.5)) + zp, 0, 255).astype(np.uint8), outs[0])]

  def _conv2d(self, r, ins, outs):
    """a quantized convolution with one scale per tensor: integer sums (exact in float64), then tflite's multiplier and shift"""
    o = self.g.builtin(r)
    x, w = ins[0], ins[1]
    if not (x.q and w.q): raise NotImplementedError(f"{self.path.name}: a float convolution on the host")
    N, H, W, C = x.data.shape
    O, KH, KW, CI = w.data.shape
    sh, sw, dh, dw = int(o["StrideH"]), int(o["StrideW"]), int(o["DilationHFactor"]), int(o["DilationWFactor"])
    eh, ew = (KH - 1) * dh + 1, (KW - 1) * dw + 1
    if int(o["Padding"]) == 0:   # SAME
      out_h, out_w = -(-H // sh), -(-W // sw)
      top, left = max((out_h - 1) * sh + eh - H, 0) // 2, max((out_w - 1) * sw + ew - W, 0) // 2
    else:                        # VALID
      out_h, out_w, top, left = (H - eh) // sh + 1, (W - ew) // sw + 1, 0, 0
    # float32 holds integer products/sums exactly up to 2^24 (255*255*256 < 2^24); use float64 above that.
    acc_dt = np.float32 if CI * KH * KW <= 256 else np.float64
    xc, wc = x.centered().astype(acc_dt), w.centered().astype(acc_dt)
    acc = np.zeros((N * out_h * out_w, O), acc_dt)
    for ky in range(KH):
      for kx in range(KW):
        patch = xc[:, top + ky * dh:top + ky * dh + (out_h - 1) * sh + 1:sh, left + kx * dw:left + kx * dw + (out_w - 1) * sw + 1:sw, :]
        acc += patch.reshape(-1, CI) @ wc[:, ky, kx, :].T
    acc = acc.astype(np.int64)
    if len(ins) > 2: acc = acc + ins[2].data.astype(np.int64)
    scale, zp = self._q(outs[0])
    m, s = quantize_multiplier(x.scale * w.scale / scale)
    is_int8 = self.t[outs[0]]["type"] is np.int8
    signed, lo, hi = (zp - 128, -128, 127) if is_int8 else (zp, 0, 255)
    act = int(o["FusedActivationFunction"])
    if act == 1: lo = max(lo, signed)                                                   # RELU
    elif act == 2: lo, hi = max(lo, signed + int(round(-1 / scale))), min(hi, signed + int(round(1 / scale)))   # RELU_N1_TO_1
    elif act == 3: hi = min(hi, signed + int(round(6 / scale)))                         # RELU6
    elif act: raise NotImplementedError(f"{self.path.name}: fused activation {act}")
    q = np.clip(mul_qm(acc, m, s) + signed, lo, hi)
    return [self._8((q + (128 if is_int8 else 0)).astype(np.uint8).reshape(N, out_h, out_w, O), outs[0])]

  def _postprocess(self, r, ins, outs):
    """TFLite_Detection_PostProcess with use_regular_nms = 0: the corners of every anchor at its best class, then the fast
    greedy suppression (coral_reborn.suppress); outputs (boxes, classes, scores, number), float"""
    o = self.g.options(r)
    if o.get("use_regular_nms"): raise NotImplementedError(f"{self.path.name}: the regular (per class) NMS")
    n = int(o["num_classes"])
    # the kernel dequantizes 8-bit inputs with their own tensor's scale and zero point first (uint8 box encodings of the traffic model:
    # zero point 117, scale 0.0323), then works in float
    boxes, scores, anchors = ins[0].real()[0], ins[1].real()[0], ins[2].real()
    if scores.shape[1] == n + 1: scores = scores[:, 1:]
    cls = np.argmax(scores, axis=1)
    best = scores[np.arange(len(scores)), cls]
    # the kernel suppresses the boxes that leave the picture as they are; only what it returns is bounded here
    corners = cr.decode_corners(boxes, anchors, [o[k] for k in ("y_scale", "x_scale", "h_scale", "w_scale")], clip=False)
    found = cr.suppress(corners, cls, best, o["nms_iou_threshold"], o["nms_score_threshold"], int(o["max_detections"]), clip=True)
    k = int(o["max_detections"])
    b, c, s = np.zeros((k, 4), np.float32), np.zeros(k, np.float32), np.zeros(k, np.float32)
    for i, d in enumerate(found): b[i], c[i], s[i] = d.box, d.cls, d.score
    return [Val(b[None]), Val(c[None]), Val(s[None]), Val(np.array([len(found)], np.float32))]

  # ---- the whole graph

  def run(self, image:np.ndarray, chip) -> dict[int, Val]:
    """every tensor of the graph, from an uint8 image [H, W, C] of the model's input size; `chip` runs the program: the
    bytes of its input -> its outputs as uint8 arrays, in the executable's order"""
    vals: dict[int, Val] = {}
    def shaped(data:np.ndarray, i:int) -> np.ndarray:
      """[H, W, C] or [Y, X, Z] as the tflite tensor [1, H, W, C]"""
      shape = self.t[i]["shape"]
      return data.reshape(shape) if len(shape) in (2, 3, 4) and shape[0] == 1 and all(d > 0 for d in shape) and np.prod(shape) == data.size else data
    for i in self.inputs:
      vals[i] = self._8(shaped(image, i), i) if self.t[i]["type"] in (np.int8, np.uint8) and "scale" in self.t[i] else \
                Val(shaped(image, i)) if self.t[i]["type"] in (np.int8, np.uint8) else Val(shaped(image, i).astype(self.t[i]["type"] or np.float32))
    for rank, (code, ins, outs, _) in enumerate(self.g.ops):
      args = [vals[i] if i in vals else self.const(i) for i in ins if i >= 0]
      if rank in self.chips:
        c_outs, c_map, c_layers = self.chips[rank]
        chip_fn = chip[rank] if isinstance(chip, dict) else chip
        raw = chip_fn(np.ascontiguousarray(args[0].data).tobytes())
        for k, i in enumerate(c_outs):
          vals[i] = Val(shaped(raw[c_map[k]], i), c_layers[k].zero_point, c_layers[k].scale)
      else:
        fn = self.ops.get(code)
        if fn is None: raise NotImplementedError(f"{self.path.name}: operator {code} runs on neither the stick nor here")
        for i, v in zip(outs, fn(rank, args, outs)): vals[i] = v
    return vals

  def after_chip(self, raws:list[np.ndarray]) -> dict[int, Val]:
    """only what follows the stick's program, from its outputs as uint8 arrays in the executable's order (an embedding the
    chip extracted earlier, a captured one): the operators of the graph before it are not run"""
    vals: dict[int, Val] = {}
    for k, i in enumerate(self.chip_outs):
      shape = self.t[i]["shape"]
      data = raws[k].reshape(shape) if int(np.prod(shape)) == raws[k].size else raws[k]
      vals[i] = Val(data, self.chip_layers[k].zero_point, self.chip_layers[k].scale)
    for rank, (code, ins, outs, _) in enumerate(self.g.ops):
      if rank <= self.chip_rank: continue
      args = [vals[i] if i in vals else self.const(i) for i in ins if i >= 0]
      fn = self.ops.get(code)
      if fn is None: raise NotImplementedError(f"{self.path.name}: operator {code} runs on neither the stick nor here")
      for i, v in zip(outs, fn(rank, args, outs)): vals[i] = v
    return vals

  def result(self, vals:dict[int, Val]) -> dict[str, np.ndarray]:
    """the graph's outputs by tensor name, an 8-bit one dequantized"""
    return {self.t[i]["name"]: vals[i].real() if vals[i].q else vals[i].data for i in self.outputs}

  @property
  def output_names(self) -> list[str]: return [self.t[i]["name"] for i in self.outputs]

  def detection_outputs(self) -> list[int]|None:
    """the graph's outputs (boxes, classes, scores, number) when it ends in TFLite_Detection_PostProcess"""
    for code, _, outs, _ in self.g.ops:
      if code == "TFLite_Detection_PostProcess": return outs
    return None


class Compiled(cr.Program):
  """an *_edgetpu.tflite run whole: its Edge TPU program on the stick, every other operator of its graph in numpy"""
  def __init__(self, path, clock:str="high", tpu=None):
    super().__init__(path, clock, tpu)
    self.host = Host(self.path, self.inf)

  def _run(self, image:np.ndarray) -> dict[int, Val]:
    arr = np.ascontiguousarray(image, np.uint8)
    if arr.shape != self.shape: raise ValueError(f"expected image shape {self.shape}, got {arr.shape}")
    return self.host.run(arr, self.run_bytes)

  def __call__(self, image:np.ndarray) -> dict[str, np.ndarray]:
    """an uint8 image [H, W, C] of the model's input size -> the graph's outputs by tensor name, 8-bit ones dequantized"""
    return self.host.result(self._run(image))

  def detect(self, image:np.ndarray, score:float|None=None) -> list[cr.Detection]:
    """an uint8 image of the model's input size -> the detections with a score >= score (default: the model's threshold)"""
    outs = self.host.detection_outputs()
    if outs is None: raise ValueError(f"{self.path.name}: the graph does not end in TFLite_Detection_PostProcess")
    vals = self._run(image)
    boxes, classes, scores, num = (vals[i].real() for i in outs)
    found = [cr.Detection(float(scores[0, i]), int(classes[0, i]), boxes[0, i]) for i in range(int(num[0]))]
    return [d for d in found if score is None or d.score >= score]


def host(path) -> Host:
  """the host part of a compiled model, without the stick (random bytes stand in for the program's outputs: to see what the
  graph asks of the host, and to run it once)"""
  from coral.executable import load_edgetpu_tflite
  inf = [e for e in load_edgetpu_tflite(path) if e.type != "PARAMETER_CACHING"]
  if len(inf) != 1: raise ValueError(f"{pathlib.Path(path).name}: {len(inf)} inference programs, this runs models with one")
  return Host(path, inf[0])

if __name__ == "__main__":
  rng = np.random.default_rng(0)
  for a in sys.argv[1:]:
    h = host(a)
    print(f"== {h.path.name}: {len(h.host_ops)} host operators: {dict((c, h.host_ops.count(c)) for c in dict.fromkeys(h.host_ops))}")
    image = rng.integers(0, 256, h.t[h.inputs[0]]["shape"], dtype=np.uint8)
    fake = lambda data: [rng.integers(0, 256, (l.y, l.x, l.z), dtype=np.uint8) for l in h.chip_layers]
    for name, v in h.result(h.run(image, fake)).items():
      print(f"   {name[:72]:72s} {str(v.shape):20s} {v.dtype} {np.round(v.reshape(-1)[:4], 4).tolist() if v.dtype.kind == 'f' else ''}")
