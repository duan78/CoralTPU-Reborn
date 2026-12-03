# one fused transformer layer of the batch path as ONE Edge TPU program, byte-identical to edgetpu_compiler (docs/isa/codegen_fused_layer.md):
#   a  = wo . P ;  x1 = X + a ;  n1 = L2_NORMALIZATION(x1) ;  r1 = n1 . c1 ;  h1 = w1 . r1 ;  h3 = w3 . r1 ;
#   m  = (h1 * LOGISTIC(h1)) * h3 ;  y = w2 . m ;  x2 = x1 + y ;  [n2 = L2(x2) ;  r2 = n2 . c2 ;  qkv = wqkv . r2]
# (P: the attention's result, X: the residual stream in, both [Mp, 288] uint8 as a 1x1-conv image; the last layer stops at x2)
#   caching, execution = gen_layer(Mp, quant=q, pieces=pieces)                 every matmul on its own (tile, offset) pieces
#   progs = gen_layer_set(layer_specs(6), Mp, plan_layers(layer_specs(6)), quants)   the six layers, placed by us
# `python -m coral.codegen.fused_layer` runs the acceptance test (test/test_codegen_fused_layer.py).
from __future__ import annotations
from dataclasses import dataclass
import numpy as np
from coral.isa import cdiv, round_up, ttu, f32, f32_bits
from coral.isa import op as OP, wide_narrow as WN, ring_mesh as RM, scalar as SC, eltwise as EL
from coral.codegen import Emitter, Piece, caching_program, piece_parts, run_test, WIDE_TOP, WIDE_OUT_FIFO
from coral.codegen import conv as CC, fused as F, eltops as E, fc as FC
from coral.codegen.conv import ConvGeom, GRIDS
from coral.executable import Executable, Bitstream, Hint, Layer

IDENT = F.IDENT                 # the 4x4 identity row (copy ops, LOGISTIC, MUL step 2, the constant multiplies)
NORM_Q = (1 / 128, 128)         # TFLite's L2_NORMALIZATION output quantization
CONST_UNITS = 72                # 64-byte units streamed per constant vector (one per 4 channels): 4608 bytes
# edgetpu_compiler's tiles for the matmuls of a layer compiled alone (offset 0): wo, w1, w3, w2, [wqkv]
LAYER_ALONE_TILES = {5: (15, 3, 7, 1, 0), 4: (7, 1, 3, 0)}
MATS = ("wo", "w1", "w3", "w2", "wqkv")
PADDED_LIMIT = 4096             # 64-byte units = 262 144 B: every piece of a matmul whose last 64-output group is padded stays below it in its tile

# *** geometry and the compiler's allocation ***
@dataclass(frozen=True)
class LayerGeom:
  """the layer for Mp rows (D = 288 channels, Hd = 768, the qkv conv's Nq outputs) on the 4x4 tiles: every tile holds a block of
  ppt positions (rows hp x columns wp of the GRIDS[Mp] image) of every tensor"""
  Mp: int
  D: int = 288
  Hd: int = 768
  Nq: int = 864
  last: bool = False            # the last layer: no n2 / r2 / qkv
  @property
  def g0(self) -> ConvGeom: return ConvGeom(self.Mp, self.D, self.D)             # the input path and the wo conv
  @property
  def g1(self) -> ConvGeom: return ConvGeom(self.Mp, self.Hd, self.D)            # w1, w3
  @property
  def g2(self) -> ConvGeom: return ConvGeom(self.Mp, self.D, self.Hd)            # w2
  @property
  def gq(self) -> ConvGeom: return ConvGeom(self.Mp, self.Nq, self.D)            # wqkv
  @property
  def mats(self) -> tuple[ConvGeom, ...]: return (self.g0, self.g1, self.g1, self.g2) + (() if self.last else (self.gq,))
  @property
  def blocks(self) -> tuple[int, ...]: return tuple(F.blocks_of(g.N, g.K) for g in self.mats)   # 256-byte rows per matmul
  @property
  def padded(self) -> tuple[bool, ...]:
    """per matmul: its last 64-output group is padded (N % 64 != 0: wo and w2 with 288 = 4 x 64 + 32, wqkv with 864 = 13 x 64 + 32;
    the padded outputs are 0 in the blob, every row is 256 B)"""
    return tuple(g.N % 64 != 0 for g in self.mats)
  @property
  def ppt(self) -> int: return self.g0.ppt
  @property
  def cols(self) -> int: return self.g0.wp
  @property
  def rows(self) -> int: return self.g0.hp
  @property
  def S(self) -> int: return self.ppt * self.D            # bytes per tile of a D-channel tensor
  @property
  def H(self) -> int: return self.ppt * self.Hd           # bytes per tile of an Hd-channel tensor
  @property
  def param_bytes(self) -> int: return 256 * sum(self.blocks)
  @property
  def const_bytes(self) -> int: return 64 * CONST_UNITS * (1 if self.last else 2)
  @property
  def parts(self) -> list[tuple[int, dict, int]]: return [(0xffff, EL.tile_geometry([1, *GRIDS[self.Mp], self.Hd], 0), 0)]

def layer_narrow(g:LayerGeom) -> dict:
  """edgetpu_compiler's narrow allocation (byte addresses, the same on every tile). S, H = bytes per tile of a D / Hd-channel
  tensor; R2 = the two input staging slots of one image row. Mp = 16 (no first copy op) puts X of the first input above the
  staging slots, every other Mp at 0. Fitted on Mp in {16, 32, 64, 128, 256}: closed form, no table."""
  S, H, R2 = g.S, g.H, 2 * g.g0.slot
  StgP, XP, C = (0, R2, R2 + S) if g.rows == 1 else (S, 0, S + R2)
  return dict(StgP=StgP, XP=XP, C=C, StgX=2 * S, XX=0, addw=2 * S, a=S, x1=0, Z1=S, r1=S + H, h1=2 * S + H, g=S, int1=2 * S + 2 * H,
              h3=S + 5 * H + 4, int2=S + H, y=S, x2=S, Z2=0, r2=3 * S, qkv=0, top=2 * S + 6 * H + 4)   # top = narrow_bytes_per_tile

def layer_wide(g:LayerGeom) -> dict:
  """wide buffers (64-byte units), the same on every tile: the identity row at IDENT, the input ring FIFO and the MUL operand
  FIFO below it; the conv regions (codegen_conv's rule) stacked down from IDENT while the identity row is still read after the
  conv, else from WIDE_TOP; the ADD weight matrix right below the identity row (16 units), the constant FIFO and the x2 output
  FIFO in the last 4 units below it; the qkv output at WIDE_OUT_FIFO. bottom = the lowest address"""
  top = lambda live: IDENT if live else WIDE_TOP
  w = dict(ident=IDENT, in_fifo=IDENT - 8 * g.g0.c_in, mul_fifo=IDENT - 8 * EL.mul_fifo_depth(cdiv(g.Hd, 4)), const_fifo=IDENT - 8,
           addw1=IDENT - 16, addw2=top(not g.last) - 16, conv=CC.regions(g.g1, IDENT), out_x2=top(not g.last) - 8, out_qkv=WIDE_OUT_FIFO,
           w2_last=CC.regions(g.g2, WIDE_TOP) if g.last else None)
  w["l2_fifo"], w["l2_fifo2"] = w["mul_fifo"], w["mul_fifo"] - 8
  w["conv_top"] = None if g.last else CC.regions(g.gq, WIDE_TOP)
  return w | dict(bottom=min(w["in_fifo"], w["conv"]["bottom"], w["addw1"], w["l2_fifo2"], w["conv_top"]["bottom"] if w["conv_top"] else WIDE_TOP,
                            w["w2_last"]["bottom"] if w["w2_last"] else WIDE_TOP))

def layer_param_limit(Mp:int, D:int=288, Hd:int=768) -> int:
  """lowest wide address (64-byte units) the layer's execution program uses: resident parameters must end at or below it"""
  return layer_wide(LayerGeom(Mp, D, Hd))["bottom"]

# *** quantization and parameters ***
def layer_ref_quant() -> dict:
  """a quantization of every tensor ((scale, zero point)); g = LOGISTIC(h1) is fixed to (1/256, 0), n1 / n2 to (1/128, 128)"""
  q = {k: (1/32, 128) for k in ("P", "X", "a", "x1", "r1", "h1", "h3", "act", "m", "y", "x2", "r2", "qkv")}
  q.update(n1=NORM_Q, n2=NORM_Q, g=(1/256, 0))
  q.update({k: (1/64, 128) for k in ("wo", "w1", "w3", "w2", "wqkv", "c1", "c2")})
  return q

def layer_params(Woq:np.ndarray, W1q:np.ndarray, W3q:np.ndarray, W2q:np.ndarray, Wqkvq:np.ndarray|None=None,
                 zps:tuple[int, ...]=(128,) * 5, biases:tuple|None=None) -> bytes:
  """the cached parameter blob: conv_blob(wo) + conv_blob(w1) + conv_blob(w3) + conv_blob(w2) [+ conv_blob(wqkv)] (uint8 weights
  [N, K], int32 biases, None = 0). The streamed constants are layer_constants"""
  ws = [Woq, W1q, W3q, W2q] + ([] if Wqkvq is None else [Wqkvq])
  biases = biases or (None,) * len(ws)
  return b"".join(F.conv_blob(w, z, b) for w, z, b in zip(ws, zps, biases))

def const_blob(cq:np.ndarray, c_q:tuple, r_q:tuple, n_q:tuple=NORM_Q) -> bytes:
  """the streamed parameters of r = n * c (c: the quantized constant vector, n: the L2 norm's output): one 64-byte unit per 4
  channels, the 4 float32 multipliers f32(c_deq * f32(s_n / s_r)) of channels 4p .. 4p+3 at its start, 48 zero bytes behind"""
  k = EL.mul32(n_q[0], EL.recip32(r_q[0]))
  v = np.array([EL.mul32((int(c) - c_q[1]) * f32(c_q[0]), k) for c in cq], "<f4")
  assert len(v) % 4 == 0, "the constant must have a multiple of 4 channels"
  units = np.zeros((len(v) // 4, 64), np.uint8)
  units[:, :16] = np.frombuffer(v.tobytes(), np.uint8).reshape(-1, 16)
  return units.tobytes()

def layer_constants(c1q:np.ndarray, c1_q:tuple, r1_q:tuple, c2q:np.ndarray|None=None, c2_q:tuple|None=None,
                    r2_q:tuple|None=None) -> bytes:
  """the execution program's streamed parameters: the constants of r1 = n1 . c1 [+ r2 = n2 . c2], 4608 bytes each"""
  assert len(c1q) == 4 * CONST_UNITS and (c2q is None) == (c2_q is None) == (r2_q is None) and (c2q is None or len(c2q) == 4 * CONST_UNITS), "constants of 288 channels"
  return const_blob(c1q, c1_q, r1_q) + (b"" if c2q is None else const_blob(c2q, c2_q, r2_q))

def add_quant(q1:tuple, q2:tuple, y_q:tuple) -> dict:
  """fields of the ADD op (dp_mode 5) as edgetpu_compiler emits it in this block: eltwise.add_quant (16-bit integer weights of the
  scale ratio, offset = -(w1 z1 + w2 z2), the output range clamps), but the multiplier f32(f32(s / w) * f32(1 / s_y)) from the
  operand whose integer weight is the larger (= the larger scale). eltwise.add_quant always takes operand 1: the two differ by 1-2
  ulp in 11 of 168 compiled instances, and edgetpu_compiler follows the larger weight every time"""
  q = EL.add_quant(q1, q2, y_q)
  s, w = (q1[0], q["w1"]) if q["w1"] >= q["w2"] else (q2[0], q["w2"])
  return q | dict(mult=EL.mul32(f32(f32(s) / w), EL.recip32(y_q[0])))

# *** op builders of the stages that are new here (every op on all 16 tiles: a cols x rows block of positions per tile) ***
def _add_op(g:LayerGeom, seq:int, op1:int, op2:int, out:int, wmat:int, q:dict) -> list[int]:
  """x = op1 + op2 over the tile block: eltwise's ADD (dp_mode 5, 16-bit integer weights), operand 2 = S bytes above operand 1"""
  w, (cols, rows) = g.D // 4, (g.cols, g.rows)
  R = (w, cols * w, rows * cols * w)
  return OP.encode_op(**EL.add_op_fields(w, cols, rows, R, (op2 - op1) // 4, R, 0xffff, seq, op1, out, wmat, q["offset"], q["mult"],
                                         q["out_zp"], q["clamp_min"], q["clamp_max"]))

def _l2_sum_fields(w:int, cols:int, rows:int, seq:int, X:int, Z:int, zp:int, fifo:int, sq:float) -> dict:
  """L2_NORMALIZATION op 1 on every tile: the sum of squares of the tile's positions through the 4-row FIFO (eltops'
  _reduce_op_fields with the block's position loops), the NLU's reciprocal sqrt -> the 16-bit r, 2 words per position at Z"""
  D, rounds = EL.mul_fifo_depth(w), cdiv(w, EL.mul_fifo_depth(w))
  return dict(tile_mask=0xffff, seq=seq, loop0=D - 1, loop1=rounds - 1, loop2=cols - 1, loop3=rows - 1,
              **OP.ttu_fine("out", [4, 8, 8 * cols, 8 * cols * rows], [2, cols, rows, 1]), out_base=Z, out_mode7=3, out_tflags=3,
              **OP.ttu_fine("in", [4, 4 * w, 4 * cols * w], [w, cols, rows]), in_base=X, in_mode7=3, in_tflags=1, in_zp=zp,
              **OP.ttu_fine("par", [4], [D, rounds, cols, rows]), **OP.wide("par", fifo), par_mode7=1, par_tflags=0x40, par_fifo=D,
              **ttu("psum_", [], [w, cols, rows, 1], 8), psum_tflags=0x840, cfg0=0x60, cfg1=0x12d, sync0=0x4000, sync1=0x4000, cfg2=7,
              w_zp=zp, dp_mode=1, reduce_mask=1, out_ch=3, out_ch_last=3, out_zp=0, mult_bits=f32_bits(sq), clamp_min_bits=f32_bits(sq),
              clamp_max_bits=f32_bits(float("inf")), rsv1946=7)

def _l2_scale_fields(w:int, cols:int, rows:int, seq:int, Z:int, Y:int, zp:int, fifo2:int, mult:float) -> dict:
  """L2_NORMALIZATION op 2 on every tile: y = clamp((x - zp) * r * mult) + 128, x again from the one-word-per-row FIFO"""
  P, rounds = cols * rows, cdiv(w, 4)
  return dict(tile_mask=0xffff, seq=seq, loop0=0, loop1=w - 1, loop2=cols - 1, loop3=rows - 1,
              **OP.ttu_fine("in", [2, 0, 8, 8 * cols], [1, w, cols, rows]), in_base=Z, in_mode7=1, in_tflags=3,
              **OP.ttu_fine("out", [4, 4 * w, 4 * cols * w], [w, cols, rows]), out_base=Y, out_mode7=3, out_tflags=1,
              **OP.ttu_fine("par", [4, 0], [1, w * P]), **OP.wide("par", fifo2), par_mode7=1, par_tflags=0x40, par_fifo=1,
              **OP.ttu_fine("psum", [4, 0], [1, w * P]), psum_mode7=1, psum_tflags=0x840, cfg0=0x67, cfg1=0x2d | ((rounds * P + 1) % 4) << 8,
              sync0=0x4000 | (rounds * P + 1) // 4, sync1=0x4000, cfg2=0xe, cfg3=6, w_zp=zp, dp_mode=1, out_ch=3, out_ch_last=3, out_zp=128,
              mult_bits=f32_bits(mult), clamp_min_bits=f32_bits(-128.0), clamp_max_bits=f32_bits(127.0))

def _const_op_fields(P:int, w:int, seq:int, X:int, ident:int, in_zp:int, out_zp:int, clamp_min:float, clamp_max:float) -> dict:
  """r = n * c (n at X, r over n): the MXU multiplies every input word by the constant of its 4 channels, streamed into the
  'scaling' store by the mode-2 load (mult 1.0, the clamps of r). One position per tile: dp_mode 2, 2 steps per word;
  otherwise the requantize op (dp_mode 1) with the positions outermost"""
  out = dict(out_zp=out_zp, mult_bits=f32_bits(1.0), clamp_min_bits=f32_bits(clamp_min), clamp_max_bits=f32_bits(clamp_max))
  if P == 1:
    return dict(tile_mask=0xffff, seq=seq, loop1=1, loop2=w - 1, **OP.ttu_fine("in", [4, 0, 4 * w, 4], [1, 2, 1, w]), in_base=X,
                in_mode7=1, in_tflags=3, **OP.ttu_fine("out", [4, 4 * w, 0, 4], [1, 1, 2, w]), out_base=X, out_mode7=3, out_tflags=2,
                **OP.wide("par", ident), **OP.ttu_fine("par", [0, 0], [2, w]), par_tflags=0x40, **OP.ttu_fine("psum", [0, 0], [2, w]),
                psum_tflags=0x800, cfg0=0x7, cfg1=0x14C, sync0=0x4000, sync1=0xC000, sync2=54, sync3=0x80, sync4=0x80, cfg2=6, dp_mode=2, rsv2094=1,
                out_ch=3, out_ch_last=3, w_zp=0, in_zp=in_zp) | out
  return EL.requant_op_fields(P, w, w, w, 0xffff, seq, X, X, ident, in_zp, out_zp, 1.0, clamp_min, clamp_max, flat=0) | dict(cfg1=0x12C, sync2=38, sync1=0xC000, sync3=0x80, sync4=0x80, rsv2094=1) | out

# *** program stages ***
def _input2(e:Emitter, g:ConvGeom, Stg:int, X:int, in_fifo:int, const:int):
  """the second input: codegen_conv's input_stage (head, [first copy op], the input DMA, [Mp >= 128: the wideToNarrow fence],
  the input wideToNarrows and (ringConsumer, infeed) pairs, the drain, the last copy op) without the identity row; its
  wideToNarrows carry the decrement record -65532 where the first input's carry -1"""
  e.sync(SC.input_head)
  e.sync(SC.sync_wn_fence)
  if g.hp > 1: e.tile(*CC._copy_ops(g, e.seq, Stg, X, const, False))
  e.scalar(SC.input_dma(g.S))
  if g.Mp >= 128: e.sync(SC.sync_w2n)
  grp, gstride = (g.p_last - 1, 4 * (g.c_in - g.p_last) + 1) if g.p_last < g.c_in else (0, 0)
  shifts: dict[int, int] = {}
  for r in range(4):
    sh = r * g.S_row % 8 // 4
    shifts[sh] = shifts.get(sh, 0) | 1 << r
  for sh, rows in shifts.items():
    for col in range(4):
      e.tile(WN.encode_wide_to_narrow(**(WN.decode_wide_to_narrow(CC._w2n_input(g, col, e.seq, Stg, in_fifo, grp, gstride, rows, sh)) |
                                          dict(sync_dec=-65532))))
  for row in range(4):
    e.tile(CC._rc_input(g, row, e.seq, in_fifo, grp, gstride))
    lo, hi = (row * g.S_row) // 8, cdiv((row + 1) * g.S_row, 8)
    e.scalar(SC.av_infeed(8 * lo, 8 * (hi - lo), 0xf << (4 * row)))
  e.sync(SC.sync_drain)
  e.tile(*CC._copy_ops(g, e.seq, Stg, X, const, True))

def _add_stage(e:Emitter, g:LayerGeom, nl:dict, op1:int, op2:int, out:int, wmat:int, resets:int, q:dict):
  """out = op1 + op2: [resets x reset17], the 10 mesh fills of the 16-bit weight matrix into the dead staging of X, its
  narrowToWide to 4 wide rows (waiting on the mesh counters), the op on all tiles, a reset"""
  for _ in range(resets): e.sync(SC.sync_reset17)
  e.tile(*EL.add_weight_fills(e.seq, 0xffff, nl["addw"], q["w1"], q["w2"]))
  e.tile(WN.encode_narrow_to_wide(**EL.add_weight_n2w_fields(e.seq, 0xffff, nl["addw"], wmat)))
  e.tile(_add_op(g, e.seq, op1, op2, out, wmat, q))
  e.sync(SC.sync_reset17)

def _l2_stage(e:Emitter, g:LayerGeom, X:int, Z:int, Y:int, wl:dict, in_q:tuple):
  """n = x / ||x|| on every tile (gen_l2norm's ops over the tile block, without its two PARAMETERS fences): the op fence, the NLU's
  reciprocal-sqrt table, x into the 4-row FIFO, op 1 (sum of squares -> the 16-bit r at Z), x again into the one-word FIFO,
  op 2 (n at Y)"""
  w, (cols, rows), s = g.D // 4, (g.cols, g.rows), f32(in_q[0])
  rounds, q = cdiv(w, EL.mul_fifo_depth(w)), E.l2norm_quant(s)
  e.sync(SC.sync_op_fence)
  e.tile(EL.encode_nlu(**EL.nlu_fields(0xffff, e.seq, E.rsqrt_slots(s))))
  e.tile(WN.encode_narrow_to_wide(**(EL.mul_feed_n2w_fields(e.seq, 0xffff, X, wl["l2_fifo"], w, cols, rows) | dict(sync_en1=0, sync_val=0x8000))))
  e.tile(OP.encode_op(**_l2_sum_fields(w, cols, rows, e.seq, X, Z, in_q[1], wl["l2_fifo"], q["sq"])))
  dims = [(1, w)] + [(w, cols)] * (cols > 1) + [(cols * w, rows)] * (rows > 1)      # as the MUL feed's narrow walk
  v = 0x10000 + rounds * cols * rows
  e.tile(WN.encode_narrow_to_wide(tile_mask=0xffff, seq=e.seq, narrow_addr=X // 4, narrow_lvl_mask=(1 << len(dims)) - 1,
                                  wide_addr=wl["l2_fifo2"], wide_rows=1, wide_circ=0, sync_f1=0, sync_wait_lvl=0, sync_id=1,
                                  sync_en1=v & 1, sync_val=v >> 1, sync_f45=1, tail_f799=1, tail_lvl=0,
                                  **WN.ttu("n", [s for s, _ in dims], [c for _, c in dims], 6), **WN.ttu("w", [0, 0, 0], [w, cols * rows, 1], 4)))
  e.tile(OP.encode_op(**_l2_scale_fields(w, cols, rows, e.seq, Z, Y, in_q[1], wl["l2_fifo2"], q["mult"])))

def _const_stage(e:Emitter, X:int, wl:dict, P:int, w:int, qn:tuple, qr:tuple, host_off:int, k:int):
  """r = n * c on every tile (k = 0: the first constant, 1: the second): two resets, the ring consumer of the streamed constant
  (a one-slot FIFO), the mode-2 load into the scaling store, the op (issued before its parameters move), then the parameter DMA,
  its pop (the second one: the unit offset in the pop's field at bit 13 and its 128-byte rows in rows_neg) and the infeed to
  all tiles"""
  e.sync(SC.sync_reset17)
  e.sync(SC.sync_reset17)
  fifo, n = wl["const_fifo"], 64 * CONST_UNITS
  e.tile(RM.encode_ringConsumer(tile_mask=0xffff, seq=e.seq, addr=fifo, sdims=0, cbuf=0, slots=1, mode=1, s_id=12, s_val=-1, s_en_a=1,
                                s_en_b=1, s_y=1, **ttu("", [0], [CONST_UNITS], 4)))
  e.tile(WN.encode_wide_to_narrow(seq=e.seq, tile_mask=0xffff, wide_addr=fifo, wide_lvl_mask=1, wide_circ=1, wide_rows=1, narrow_addr=0,
                                  narrow_lvl_mask=3, mode=2, size64=2, sync_en0=1, sync_f1=0, sync_f2=1, sync_id=14, sync_wait_lvl=1,
                                  sync_en1=1, sync_val=0x8000, sync_en2=1, sync_f45=0, sync_dec_lvl=2, sync_dec=-1, sync_dec_mode=3,
                                  tail_f867=1, tail_en870=1, tail_f871=0, **WN.ttu("w", [1, 0], [1, CONST_UNITS], 4),
                                  **WN.ttu("n", [1, 64, 0], [2, 1, CONST_UNITS], 6)))
  lo, hi = EL.out_clamps(qr[0], qr[1])
  e.tile(OP.encode_op(**_const_op_fields(P, w, e.seq, X, wl["ident"], qn[1], qr[1], lo, hi)))
  pop = SC.POP.decode(SC.param_pop(n)) | dict(b183=0, rows_neg=0, rsv13=0)        # the streaming pop: no even / row fields
  if k: pop |= dict(rsv13=host_off // 64, rows_neg=n // 128)                     # the second constant: its place in the stream
  e.scalar(SC.POP.encode(**pop) + SC.add64(0, 1, host_off, 4, 5, 6) + SC.add64(4, 5, 0, 7, 6, 10) +
           SC.push_issue(6, 7, 8, 9, n, SC.TAG_PARAMETERS))
  e.scalar(SC.INFEED.encode(**(SC.INFEED.decode(SC.param_infeed(host_off, n, 0xffff, lanes=1)) | dict(rsv353=0x4000000025))))

def _output(e:Emitter, g:LayerGeom, N:int, Y:int, fifo:int):
  """one output tensor [Mp, N] to the host: fence, the tile blocks -> the output FIFO, the host DMA, (outfeed, ringProducer)
  per tile in tile order (codegen_conv's host path), the PRODUCER_A wait"""
  o, w = ConvGeom(g.Mp, N, 256), round_up(N, 4) // 4
  e.sync(SC.signal_fence)
  e.scalar(SC.output_dma_head())
  e.tile(WN.n2w_output(o.out_tile, 0xffff, Y // 4, fifo, e.seq, [(1, w)] + [(w, o.wp)] * (o.wp > 1) + [(o.wp * w, o.hp)] * (o.hp > 1)))
  e.scalar(SC.output_dma_tail(16 * round_up(o.out_tile, 8)))
  for t in range(16):
    e.scalar(SC.outfeed(round_up(o.out_tile, 8)))
    e.tile(FC.rprod_output(o.out_tile, 1 << t, t, e.seq, fifo))
  e.scalar(SC.output_wait(e.seq, 16), seqs=2)

def _layer_exec(g:LayerGeom, pieces:list[list[Piece]], q:dict) -> bytes:
  nl, wl, parts = layer_narrow(g), layer_wide(g), g.parts
  cq = lambda x, w, y: F.conv_quant(q[x], q[w], q[y])
  e = Emitter()
  e.scalar(SC.exe_prologue(), seqs=1)
  CC.input_stage(e, g.g0, nl["StgP"], nl["XP"], nl["C"], wl["in_fifo"], wl["ident"])               # P: head, identity row, input path
  sent = CC.conv_stage(e, g.g0, nl["XP"], nl["a"], wl["conv"], cq("P", "wo", "a"), pieces[0])      # a = wo . P
  _input2(e, g.g0, nl["StgX"], nl["XX"], wl["in_fifo"], wl["ident"])                              # X
  _add_stage(e, g, nl, nl["XX"], nl["a"], nl["x1"], wl["addw1"], 2, add_quant(q["X"], q["a"], q["x1"]))   # x1 = X + a
  _l2_stage(e, g, nl["x1"], nl["Z1"], nl["r1"], wl, q["x1"])                                       # n1 = L2(x1) -> the r1 buffer
  _const_stage(e, nl["r1"], wl, g.ppt, g.D // 4, q["n1"], q["r1"], 0, 0)                              # r1 = n1 . c1
  sent = CC.conv_stage(e, g.g1, nl["r1"], nl["h1"], wl["conv"], cq("r1", "w1", "h1"), pieces[1], sent)
  F._logistic_stage(e, parts, nl["h1"], nl["g"], q["h1"], q["g"], wl["ident"])                     # g = LOGISTIC(h1) over a
  F._mul_stage(e, parts, nl["g"], nl["h1"], nl["int1"], nl["g"], wl["mul_fifo"], wl["ident"], EL.mul_quant(q["g"], q["h1"], q["act"]))
  sent = CC.conv_stage(e, g.g1, nl["r1"], nl["h3"], wl["conv"], cq("r1", "w3", "h3"), pieces[2], sent)
  F._mul_stage(e, parts, nl["g"], nl["h3"], nl["int2"], nl["h3"], wl["mul_fifo"], wl["ident"], EL.mul_quant(q["act"], q["h3"], q["m"]))
  sent = CC.conv_stage(e, g.g2, nl["h3"], nl["y"], wl["w2_last"] or wl["conv"], cq("m", "w2", "y"), pieces[3], sent)
  _add_stage(e, g, nl, nl["x1"], nl["y"], nl["x2"], wl["addw2"], 1, add_quant(q["x1"], q["y"], q["x2"]))  # x2 = x1 + y
  _output(e, g, g.D, nl["x2"], wl["out_x2"])                                                        # x2 -> host
  e.sync(SC.broadcast_wait, sent)
  if not g.last:
    _l2_stage(e, g, nl["x2"], nl["Z2"], nl["r2"], wl, q["x2"])
    _const_stage(e, nl["r2"], wl, g.ppt, g.D // 4, q["n2"], q["r2"], 64 * CONST_UNITS, 1)
    sent = CC.conv_stage(e, g.gq, nl["r2"], nl["qkv"], wl["conv_top"], cq("r2", "wqkv", "qkv"), pieces[4])
    _output(e, g, g.Nq, nl["qkv"], wl["out_qkv"])
    e.sync(SC.broadcast_wait, sent)
  e.sync(SC.epilogue)
  return e.program()

# *** the programs ***
def layer_pieces(Mp:int, last:bool=False, param_tile=None, param_offset=0, param_limit_units:int|None=None, D:int=288, Hd:int=768,
                 Nq:int=864) -> list[list[Piece]]:
  """the parameter pieces [(tile, offset in 64-byte units, rows)] of every matmul, in blob order: one tile per matmul at
  param_offset (bytes; one value or one per matmul). param_tile: the tiles (one int, or a tuple; default: edgetpu_compiler's
  alone tiles); every tile is filled up to param_limit_units (default and maximum: the execution program's lowest wide buffer)"""
  g = LayerGeom(Mp, D, Hd, Nq, last)
  tiles = LAYER_ALONE_TILES[len(g.blocks)] if param_tile is None else ((param_tile,) * len(g.blocks) if isinstance(param_tile, int) else tuple(param_tile))
  assert len(tiles) == len(g.blocks), f"param_tile: {len(g.blocks)} tiles (wo, w1, w3, w2[, wqkv])"
  limit = layer_param_limit(Mp, D, Hd) if param_limit_units is None else param_limit_units
  offs = (param_offset // 64,) * len(g.blocks) if isinstance(param_offset, int) else tuple(o // 64 for o in param_offset)
  try:
    return [CC.split_pieces(b, t, o, limit) for b, t, o in zip(g.blocks, tiles, offs)]
  except ValueError as ex:
    raise NotImplementedError(f"Mp={Mp}: a matmul does not fit its tile below {limit} units (edgetpu_compiler splits it)") from ex

def gen_layer(Mp:int, D:int=288, Hd:int=768, quant:dict|None=None, pieces:list[list[Piece]]|None=None, param_tile=None, param_offset=0,
              param_limit_units:int|None=None, last:bool|None=None, Nq:int=864) -> tuple[bytes, bytes]:
  """(PARAMETER_CACHING, EXECUTION_ONLY) of the fused layer for Mp rows (the GRIDS[Mp] image, all 16 tiles), byte-identical to
  edgetpu_compiler for D=288, Hd=768, Nq=864 and every Mp of GRIDS. quant: (scale, zero point) of P, X, a, x1, n1, r1, h1, h3, g,
  act, m, y, x2, [n2, r2, qkv] and of wo, w1, w3, w2, [wqkv], c1, [c2] (layer_ref_quant() has the keys). The cached blob is
  layer_params(...), the streamed constants layer_constants(...). Placement: pieces = [(tile, offset in 64-byte units, rows)] per
  matmul (wo, w1, w3, w2[, wqkv]), each matmul's pieces in blob order; or param_tile / param_offset (bytes) / param_limit_units
  as in layer_pieces(). last: the layer stops at x2 (default: four matmuls given). Raises NotImplementedError for Mp = 1 (the
  FULLY_CONNECTED form is not modelled) and for other shapes."""
  if (D, Hd, Nq) != (288, 768, 864): raise NotImplementedError("fitted for D=288, Hd=768, Nq=864 only")
  if Mp == 1: raise NotImplementedError("Mp = 1: edgetpu_compiler's FULLY_CONNECTED form of the block is not modelled")
  assert Mp in GRIDS, f"Mp must be one of {list(GRIDS)}"
  if last is None: last = pieces is not None and len(pieces) == 4
  g = LayerGeom(Mp, D, Hd, Nq, last)
  if pieces is None: pieces = layer_pieces(Mp, last, param_tile, param_offset, param_limit_units, D, Hd, Nq)
  assert [sum(r for _, _, r in ps) for ps in pieces] == list(g.blocks), "pieces must cover the matmuls' blobs in order"
  return caching_program(g.param_bytes, piece_parts(pieces)), _layer_exec(g, pieces, {**layer_ref_quant(), **(quant or {})})

# *** runtime contract: hints, sizes, output layout, Executables ***
def layer_hints(bitstreams:list[bytes], in_names:tuple=("P", "X"), out_names:tuple=("x2", "qkv"), runtime:bool=False) -> list[Hint]:
  """the DMA hints of an execution program as edgetpu_compiler writes them: instruction chunk k when execution enters bitstream
  k, every host DMA in issue order, the completion interrupt last. Inputs and outputs are separate host tensors (offset 0 each;
  runtime=True: the inputs at running offsets of one buffer, as coral.runtime.run_executable reads them); the streamed
  constants at running offsets of the parameters"""
  hints, pi, po, pp, in_off = [], 0, 0, 0, 0
  for k, bs in enumerate(bitstreams):
    hints.append(Hint("instruction", "INFEED", chunk=k))
    for tag, n in SC.dma_seqs(bs):
      if tag == SC.TAG_INPUT:
        hints.append(Hint("dma", "INFEED", "INPUT", in_names[pi], in_off if runtime else 0, n)); pi += 1; in_off += n
      elif tag == SC.TAG_PARAMETERS:
        hints.append(Hint("dma", "INFEED", "PARAMETER", "", pp, n)); pp += n
      elif tag == SC.TAG_OUTPUT:
        hints.append(Hint("dma", "OUTFEED", "OUTPUT", out_names[po], 0, n)); po += 1
  return hints + [Hint("interrupt", "OUTFEED", interrupt=0)]

def layer_io(Mp:int, D:int=288, Hd:int=768, Nq:int=864, last:bool=False) -> dict:
  """host-side sizes: the inputs P and X as x[H][W][D] uint8 (8*ceil(Mp*D/8) bytes each, position m = y*W + x), the streamed
  constants (the execution program's parameters, every call), the outputs as 16 tile blocks of ppt*N4 bytes each with
  codegen_conv's output_layout (x2, then qkv), the cached blob, narrow bytes per tile"""
  g = LayerGeom(Mp, D, Hd, Nq, last)
  outs = [ConvGeom(Mp, n, 256) for n in ((D,) if last else (D, Nq))]
  return dict(input_bytes=8 * cdiv(Mp * D, 8), output_bytes=[16 * o.out_tile for o in outs], output_layout=[CC.output_layout(Mp, o.N) for o in outs],
              param_bytes=g.const_bytes, cached_bytes=g.param_bytes, narrow_bytes_per_tile=layer_narrow(g)["top"], shape=GRIDS[Mp])

def layer_executables(caching:bytes, execution:bytes, cached_blob:bytes, constants:bytes, quant:dict, Mp:int, last:bool=False,
                      D:int=288, Hd:int=768, Nq:int=864) -> dict[str, Executable]:
  """coral.executable.Executables for coral.runtime.run_executable: PARAMETER_CACHING carries the weights (layer_params) and runs
  once; EXECUTION_ONLY carries the streamed constants (layer_constants, sent at every call) and takes one input buffer P | X
  (each 8*ceil(Mp*D/8) bytes: the Mp rows, padded with the input's zero point). Its outputs are the x2 block, then the qkv block
  (coral.fused.relayout with layer_io's output layouts)"""
  io = layer_io(Mp, D, Hd, Nq, last)
  H, W = io["shape"]
  assert len(cached_blob) == io["cached_bytes"] and len(constants) == io["param_bytes"], "layer_params / layer_constants of this layer"
  def mk(kind:str, bs:list[bytes], params:bytes, hints:list[Hint], ins:list[Layer], outs:list[Layer]) -> Executable:
    return Executable(None, kind, 1, 0, [Bitstream(b, []) for b in bs], params, hints, True, ins, outs, "beagle", 0,
                      io["narrow_bytes_per_tile"] if kind == "EXECUTION_ONLY" else 0, 0, 0)
  ins = [Layer(nm, io["input_bytes"], H, W, D, quant[k][1], quant[k][0], "u8", False, [], 1) for nm, k in (("P", "P"), ("X", "X"))]
  outs = [Layer(k, sz, H, W, n, quant[k][1], quant[k][0], "u8", True, [], 1, lay)
          for k, sz, n, lay in zip(("x2", "qkv"), io["output_bytes"], (D, Nq), io["output_layout"])]
  return {"PARAMETER_CACHING": mk("PARAMETER_CACHING", [caching], cached_blob, F.caching_hints(len(cached_blob)), [], []),
          "EXECUTION_ONLY": mk("EXECUTION_ONLY", [execution], constants, layer_hints([execution], runtime=True), ins, outs[:1] if last else outs)}

# *** a whole set of layers: placement plan and generation (our own; edgetpu_compiler would overwrite the parameters of
# separately compiled programs: tinycoral's runtime applies no relocations) ***
@dataclass(frozen=True)
class LayerSpec:
  """one layer program of the set"""
  name: str
  last: bool = False          # the last layer (stops at x2: no wqkv)

def layer_specs(n_layers:int=6) -> list[LayerSpec]: return [LayerSpec(f"L{l}", l == n_layers - 1) for l in range(n_layers)]

def layer_blocks(spec:LayerSpec, D:int=288, Hd:int=768, Nq:int=864) -> tuple[int, ...]:
  """256-byte parameter rows of each matmul of a layer (wo, w1, w3, w2[, wqkv]): the same for every Mp"""
  return LayerGeom(16, D, Hd, Nq, spec.last).blocks

def layer_padded(spec:LayerSpec, D:int=288, Hd:int=768, Nq:int=864) -> tuple[bool, ...]:
  """per matmul of a layer (wo, w1, w3, w2[, wqkv]): its last 64-output group is padded (N % 64 != 0)"""
  return LayerGeom(16, D, Hd, Nq, spec.last).padded

def layer_set_limit(specs:list[LayerSpec], Mps=tuple(GRIDS), D:int=288, Hd:int=768) -> int:
  """every resident region ends at or below the lowest wide buffer of every program of the set (codegen_conv.md 9): the minimum
  over the batch sizes the set serves (8208 units = 525 312 B per tile for Mp = 16 alone, 8148 = 521 472 B for every Mp)"""
  return min(layer_param_limit(Mp, D, Hd) for Mp in Mps)

def plan_layers(specs:list[LayerSpec], limit:int|None=None, Mps=tuple(GRIDS), D:int=288, Hd:int=768, Nq:int=864) -> dict[str, dict]:
  """our placement of the set -> {name: {"pieces": [[(tile, byte offset, rows)] per matmul]}}, the strategy of fused.plan for
  Mp >= 16 (blobs laid out consecutively, cut where a tile is full) in two passes, so that the padded-group matmuls stay low:
  1. the pieces of every matmul whose last 64-output group is padded (wo, w2[, wqkv]) first, from the bottom: consecutively over
     the tiles' [0, PADDED_LIMIT) = [0, 256 KiB) zones, cut where the zone is full, so each lies strictly below 262 144 B in its
     tile (NOTES.md: the device reads wrong weights of 16/32/48-output groups at >= 256 KiB; these rows are 256 B with the last
     group padded, where the rule has not been probed, so the plan is conservative);
  2. the w1 / w3 pieces (768 = 12 x 64, no padding) above them: consecutively from the end of the padded pieces of each tile up
     to the limit, cut where the tile is full.
  Every region is 256-byte aligned and ends at or below limit (default: layer_set_limit over Mps, so one caching serves every
  Mp of Mps; the batch size only changes the execution programs). The plan is the same for every Mp in Mps"""
  L = (layer_set_limit(specs, Mps, D, Hd) if limit is None else limit) // 4 * 4
  P = min(PADDED_LIMIT, L) // 4 * 4
  geo = {b.name: (layer_blocks(b, D, Hd, Nq), layer_padded(b, D, Hd, Nq)) for b in specs}
  out = {b.name: dict(pieces=[None] * len(geo[b.name][0]), last=b.last) for b in specs}
  low, t, o = [], 0, 0                                             # pass 1; low = end (units) of the padded pieces of each tile
  for b in specs:
    blocks, padded = geo[b.name]
    for i in (i for i, p in enumerate(padded) if p):
      n, ps = blocks[i], []
      while n:
        if t > 15: raise ValueError(f"the padded-group matmuls do not fit 16 tiles below {P} units")
        k = min(n, (P - o) // 4)
        if k:
          ps.append((t, 64 * o, k))
          o += 4 * k
          n -= k
        if (P - o) // 4 == 0:
          low.append(o)
          t, o = t + 1, 0
      out[b.name]["pieces"][i] = ps
  low.append(o)                                                    # the last tile's padded end; the tiles after it have none
  t, o = 0, low[0]
  for b in specs:                                                  # pass 2: w1 / w3 above the padded pieces
    blocks, padded = geo[b.name]
    for i in (i for i, p in enumerate(padded) if not p):
      n, ps = blocks[i], []
      while n:
        if t > 15: raise ValueError(f"the set does not fit 16 tiles below {L} units")
        k = min(n, (L - o) // 4)
        if k:
          ps.append((t, 64 * o, k))
          o += 4 * k
          n -= k
        if (L - o) // 4 == 0:
          t += 1
          o = low[t] if t < len(low) else 0
      out[b.name]["pieces"][i] = ps
  return out

def layer_regions(spec:LayerSpec, place:dict) -> list[tuple[int, int, int]]:
  """the wide-memory parameter regions [(tile, start unit, end unit)] a placed layer keeps resident"""
  return [(t, o // 64, o // 64 + 4 * n) for ps in place["pieces"] for t, o, n in ps]

def check_layer_plan(specs:list[LayerSpec], pl:dict, limit:int|None=None, Mps=tuple(GRIDS), D:int=288, Hd:int=768, Nq:int=864) -> list[str]:
  """problems of a placement (empty = fine): a matmul not fully placed, regions above the limit, unaligned offsets, overlapping
  regions, and a piece of a padded-group matmul (wo, w2[, wqkv]) that reaches 256 KiB in its tile"""
  L = layer_set_limit(specs, Mps, D, Hd) if limit is None else limit
  regs, bad = [], []
  for b in specs:
    blocks, padded, ps_all = layer_blocks(b, D, Hd, Nq), layer_padded(b, D, Hd, Nq), pl[b.name]["pieces"]
    if len(ps_all) != len(blocks): bad.append(f"{b.name}: not all of its matmuls placed")
    for name, n, pad, ps in zip(MATS, blocks, padded, ps_all):
      if sum(k for _, _, k in ps) != n: bad.append(f"{b.name}.{name}: {sum(k for _, _, k in ps)} of {n} rows placed")
      for t, o, k in ps:
        if not (0 <= t < 16): bad.append(f"{b.name}.{name}: invalid tile {t}")
        if k <= 0: bad.append(f"{b.name}.{name}: non-positive row count {k}")
        if o % 256 != 0: bad.append(f"{b.name}.{name}: byte offset {o} not 256-byte aligned")
        regs.append((f"{b.name}.{name}", t, o // 64, o // 64 + 4 * k))
        if pad and o + 256 * k > 64 * PADDED_LIMIT:
          bad.append(f"{b.name}.{name}: piece on tile {t} [{o}, {o + 256 * k}) reaches {64 * PADDED_LIMIT} B: padded output groups stay below 256 KiB")
  bad += [f"{n}: tile {t} [{a}, {z}) ends above {L}" for n, t, a, z in regs if z > L]
  for i, (n1, t1, a1, z1) in enumerate(regs):
    for n2, t2, a2, z2 in regs[i + 1:]:
      if t1 == t2 and a1 < z2 and a2 < z1: bad.append(f"{n1} and {n2} overlap on tile {t1}: [{a1}, {z1}) [{a2}, {z2})")
  return bad

def gen_layer_set(specs:list[LayerSpec], Mp:int, pl:dict, quants:dict[str, dict], D:int=288, Hd:int=768, Nq:int=864) -> dict[str, dict[str, Executable]]:
  """every layer program of the set, generated from the plan (no compiler): {name: {"PARAMETER_CACHING": Executable,
  "EXECUTION_ONLY": Executable}} with the hints and the output layout; the parameter bytes are placeholders of the right size:
  fill PARAMETER_CACHING.parameters with layer_params(...) (cached once) and EXECUTION_ONLY.parameters with layer_constants(...)
  (streamed at every call), e.g. with dataclasses.replace"""
  out = {}
  for b in specs:
    q, io = quants[b.name], layer_io(Mp, D, Hd, Nq, b.last)
    pc, eo = gen_layer(Mp, D, Hd, q, [[(t, o // 64, n) for t, o, n in ps] for ps in pl[b.name]["pieces"]], last=b.last, Nq=Nq)
    out[b.name] = layer_executables(pc, eo, bytes(io["cached_bytes"]), bytes(io["param_bytes"]), q, Mp, b.last, D, Hd, Nq)
  return out

if __name__ == "__main__": run_test("test_codegen_fused_layer")
