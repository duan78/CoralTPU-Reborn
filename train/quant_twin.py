# The stick's uint8 arithmetic as a float PyTorch model: a "twin" of what the Coral computes, for two uses. Measured: the loss
# that quantization costs, point by point (the weights, what passes between the matmuls, the residual stream). Trained: the weights
# fine-tuned under it (train\qat.py), so that the checkpoint on the stick loses less against the float model.
# Two paths, as llm_reborn.TinyLM's: "chip" (one prompt at a time, the whole model on the chip: every tensor uint8, tinycoral's
# coral/codegen/layer.py, whose numpy bit model this follows: the norm weights folded into the matmuls, x / |x| for the norm) and
# "fused" (batches: the matmuls and the FFN on the chip as coral.fused blocks; the norms, RoPE, attention and classifier in float
# on the PC). Given the stick's own quantizations, the twin's loss comes close to the stick's (docs\llm.md, "quantization").
#   python train\quant_twin.py --model model.bin --val val.bin            the measurement, on 64 passages of the validation tokens
import argparse, functools, json, math, pathlib, sys
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))
import train.train_model as tm
import llm_reborn as lr

def quantize_params(lo:float, hi:float) -> tuple[float, int]:
  """as coral.fused.quantize_params: asymmetric uint8 covering [lo, hi], zero included -> (scale, zero point).
  Not cached: on a training weight the extrema change at every step, so a cache would only grow"""
  lo, hi = min(lo, 0.0), max(hi, 0.0)
  scale = (hi - lo) / 255.0 if hi > lo else 1.0
  return scale, min(255, max(0, round(-lo / scale)))

def faux(x:torch.Tensor, q:tuple[float, int]) -> torch.Tensor:
  """x on the uint8 grid of (scale, zero point); the gradient goes straight through"""
  s, z = q
  with torch.no_grad(): y = (torch.clamp(torch.round(x / s) + z, 0, 255) - z) * s
  return x + (y - x).detach()

def sur_grille(W:torch.Tensor) -> torch.Tensor:
  """a weight matrix on its own grid: the full range of the matrix, as on the stick (pure on-device ops, zero CUDA sync)"""
  with torch.no_grad():
    lo, hi = torch.aminmax(W)
    lo = torch.clamp_max(lo, 0.0)
    hi = torch.clamp_min(hi, 0.0)
    span = hi - lo
    scale = torch.where(span > 0, span / 255.0, torch.ones_like(span))
    z = torch.clamp(torch.round(-lo / scale), 0.0, 255.0)
    y = (torch.clamp(torch.round(W / scale) + z, 0.0, 255.0) - z) * scale
  return W + (y - W).detach()

def pad(lo:float, hi:float) -> tuple[float, float]: return (lo - 0.05 * (hi - lo), hi + 0.05 * (hi - lo))   # llm_reborn.quantize

def silu_range(lo:float, hi:float) -> tuple[float, float]:
  """coral.fused.silu_range: silu over [lo, hi], its minimum at -1.2785 included"""
  f = lambda v: 0.0 if v < -700.0 else v / (1.0 + math.exp(-v))
  vals = [f(lo), f(hi)] + ([f(-1.278464542761074)] if lo < -1.278464542761074 < hi else [])
  return min(vals), max(vals)

FIXES = dict(x=(1 / 128, 128), hn=(1 / 128, 128), p=(1 / 256, 0), g=(1 / 256, 0))   # the ops' own output quantizations
COS, SIN = (1 / 127, 128), (1 / 127, 128)
GROUPES = {"the residual stream": ("res", "mid", "out"), "q, k, v": ("qf", "kf", "v"), "RoPE": ("qc", "kc", "q", "k"), "the q.k products": ("qk",),
           "the scores": ("s",), "the probabilities": ("p",), "p.v": ("pv", "att"), "the outputs of wo, w2": ("o", "y"), "the norms": ("x", "hn"),
           "the FFN": ("h1", "h3", "g", "a", "m")}   # the chip path's quantization points, by op

class Twin(nn.Module):
  """model: a train_model.Model. chip: per layer {tensor: (scale, zero point)} (coral.codegen.layer.quants_from, "main");
  chip_bos: optional separate quantization for position 0 (BOS, "bos" in calibrate_split);
  fused: llm_reborn.calibrate's {matmul: (lowest input, highest input, lowest output, highest output)}. path: which one.
  weights / acts / resid: what is put on uint8 grids (resid: the residual stream, the chip / layers paths); seuls: the chip path's
  tensors to quantize, none but these (a measurement one op at a time)"""
  def __init__(self, model:tm.Model, path:str="chip", chip:list[dict]|None=None, fused:dict|None=None, weights=True, acts=True, resid=True, bloc:int=64,
               seuls:tuple=(), eps:float=0.0, couches:list[dict]|None=None, chip_bos:list[dict]|None=None):
    super().__init__()
    self.m, self.path, self.chip, self.chip_bos, self.fused, self.bloc, self.eps = model, path, chip, chip_bos, fused, bloc, eps
    self.on = dict(weights=weights, acts=acts, resid=resid); self.seuls = frozenset(seuls)
    self.couches = couches                               # "layers": llm_reborn.layer_quants, the quantization of every tensor of the layer programs
    assert path in ("chip", "fused", "layers") and (path != "chip" or chip is not None) and (path not in ("fused", "layers") or fused is not None) \
           and (path != "layers" or couches is not None)
    self._fused_in: dict[tuple[int, tuple[str, ...]], tuple[float, int]] = {}
    self._fused_out: dict[tuple[int, str], tuple[float, int]] = {}
    self._fused_silu: dict[int, tuple[float, int]] = {}
    self._fused_w2in: dict[int, tuple[float, int]] = {}
    if fused is not None:
      for l in range(model.cfg["n_layers"]):
        for cles in (("wqkv",), ("wo",), ("w1", "w3")):
          if all(f"{l}.{c}" in fused for c in cles):
            rs = [fused[f"{l}.{c}"] for c in cles]
            self._fused_in[(l, cles)] = quantize_params(*pad(min(a[0] for a in rs), max(a[1] for a in rs)))
        for cle in ("wqkv", "wo", "w1", "w3", "w2"):
          if f"{l}.{cle}" in fused:
            self._fused_out[(l, cle)] = quantize_params(*pad(*fused[f"{l}.{cle}"][2:]))
        if f"{l}.w1" in fused: self._fused_silu[l] = quantize_params(*silu_range(*pad(*fused[f"{l}.w1"][2:])))
        if f"{l}.w2" in fused:
          rm = fused[f"{l}.w2"]
          self._fused_w2in[l] = quantize_params(*pad(rm[0], rm[1]))
    self._dev_tables: dict[tuple, tuple[torch.Tensor, torch.Tensor]] = {}
    self._dev_masques: dict[tuple, torch.Tensor] = {}

  def norm(self, x:torch.Tensor) -> torch.Tensor:
    """the chip path's norm before its grid: x / |x|, which is the float model's RMS norm with eps = 0 once the weight sqrt(D)
    is folded into the next matmul's weights (clamped at 1e-12 when eps == 0 to avoid 0 * inf = NaN)"""
    s2 = (x * x).sum(-1, keepdim=True)
    return x * torch.rsqrt(s2 + self.eps * x.shape[-1] if self.eps > 0.0 else s2.clamp_min(1e-12))

  def _qspec(self, table:list[dict], l:int, key:str) -> tuple[float, int]:
    return tuple(table[l][key]) if key in table[l] else FIXES[key]

  def q(self, x:torch.Tensor, l:int, key:str, cat:str="acts", bos_dim:int|None=None) -> torch.Tensor:
    """the chip path's tensor `key` of layer l on its grid (using chip_bos at index 0 along bos_dim when active)"""
    if not self.on[cat] or (self.seuls and key not in self.seuls): return x
    qm = self._qspec(self.chip, l, key)
    if bos_dim is not None and self.chip_bos is not None and x.shape[bos_dim] > 0:
      qb = self._qspec(self.chip_bos, l, key)
      if qb != qm:
        y0 = faux(x.narrow(bos_dim, 0, 1), qb)
        if x.shape[bos_dim] == 1: return y0
        return torch.cat([y0, faux(x.narrow(bos_dim, 1, x.shape[bos_dim] - 1), qm)], dim=bos_dim)
    return faux(x, qm)

  def entree(self, x:torch.Tensor, l:int, *cles:str, cat:str="acts") -> torch.Tensor:
    """the fused path: a block's input, on the grid its calibration gives (several matmuls: their common range)"""
    if not self.on[cat]: return x
    qp = self._fused_in.get((l, cles))
    if qp is None:
      r = [self.fused[f"{l}.{c}"] for c in cles]
      qp = quantize_params(*pad(min(a[0] for a in r), max(a[1] for a in r)))
    return faux(x, qp)

  def sortie(self, x:torch.Tensor, l:int, cle:str, cat:str="acts") -> torch.Tensor:
    """the fused path: a block's output, on the grid its calibration gives"""
    if not self.on[cat]: return x
    qp = self._fused_out.get((l, cle)) or quantize_params(*pad(*self.fused[f"{l}.{cle}"][2:]))
    return faux(x, qp)

  def w(self, W:torch.Tensor) -> torch.Tensor: return sur_grille(W) if self.on["weights"] else W

  def g(self, x:torch.Tensor, quant:dict, key:str, cat:str="acts") -> torch.Tensor:
    """the one-program-a-layer path: a tensor of a layer program on its grid (the residual stream itself only with resid)"""
    if not self.on[cat]: return x
    return faux(x, quant[key])

  @staticmethod
  @functools.lru_cache(maxsize=8)
  def tables(T:int, hd:int) -> tuple[torch.Tensor, torch.Tensor]:
    """cos and sin of every position [T, 1, hd / 2] (llama2.c's angles, over the heads), exact"""
    ang = torch.arange(T, dtype=torch.float64)[:, None, None] * (1.0 / 10000.0 ** (torch.arange(0, hd, 2, dtype=torch.float64) / hd))[None, None, :]
    return torch.cos(ang).float(), torch.sin(ang).float()

  @staticmethod
  @functools.lru_cache(maxsize=8)
  def masque(T:int, a:int, b:int, largeur:int|None=None) -> torch.Tensor:
    """what a query of positions a..b may not see, over `largeur` keys (T by default)"""
    return torch.arange(largeur or T)[None, :] > (a + torch.arange(b - a))[:, None]

  def _tables_dev(self, T:int, hd:int, device:torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    k = (T, hd, device)
    if k not in self._dev_tables:
      c, s = self.tables(T, hd)
      self._dev_tables[k] = (c.to(device), s.to(device))
    return self._dev_tables[k]

  def _masque_dev(self, T:int, a:int, b:int, largeur:int, device:torch.device) -> torch.Tensor:
    k = (T, a, b, largeur, device)
    if k not in self._dev_masques:
      self._dev_masques[k] = self.masque(T, a, b, largeur).to(device)
    return self._dev_masques[k]

  def forward(self, tokens:torch.Tensor) -> torch.Tensor:
    m, B, T = self.m, *tokens.shape
    D, H, Hkv = m.cfg["dim"], m.cfg["n_heads"], m.cfg["n_kv_heads"]
    hd, kv = D // H, Hkv * (D // H)
    gqa = Hkv != H
    if self.path in ("chip", "layers"):
      assert not gqa, f"path {self.path!r} requires n_kv_heads == n_heads (got {Hkv} vs {H})"
    use_bos = self.path == "chip" and self.chip_bos is not None and T > 0 and bool((tokens[:, 0] == tm.BOS).all())
    bd1 = 1 if use_bos else None
    x = m.tok_embeddings(tokens).float()
    if self.path == "chip": x = self.q(x, 0, "res", "resid", bos_dim=bd1)
    for l, blk in enumerate(m.layers):
      A, FF, ga, gf = blk.attention, blk.feed_forward, blk.attention_norm.weight.float(), blk.ffn_norm.weight.float()
      if self.path == "chip":
        xin = x
        xn = self.q(self.norm(x), l, "x", bos_dim=bd1)                           # L2_NORMALIZATION: x / |x|, the weight folded below
        h = xn @ self.w(torch.cat([A.wq.weight, A.wk.weight, A.wv.weight], 0).float() * (ga * math.sqrt(D))[None]).T
        qf, kf, v = (self.q(t, l, k, bos_dim=bd1) for t, k in zip(h.split(D, -1), ("qf", "kf", "v")))
        qf, kf, v = (t.view(B, T, H, hd) for t in (qf, kf, v))
        cos, sin = self._tables_dev(T, hd, x.device)
        if self.on["acts"] and not (self.seuls and not self.seuls & {"qc", "kc"}): cos, sin = faux(cos, COS), faux(sin, SIN)   # the chip's cos / sin are uint8 too
        def rope(u:torch.Tensor, produits:str, sortie:str) -> torch.Tensor:   # RoPE: MUL by cos, MUL by sin' (the pair swapped), ADD
          a, b = u[..., 0::2], u[..., 1::2]
          return torch.stack([self.q(self.q(a * cos, l, produits, bos_dim=bd1) + self.q(-b * sin, l, produits, bos_dim=bd1), l, sortie, bos_dim=bd1),
                              self.q(self.q(b * cos, l, produits, bos_dim=bd1) + self.q(a * sin, l, produits, bos_dim=bd1), l, sortie, bos_dim=bd1)], -1).flatten(-2)
        q, k = rope(qf, "qc", "q"), rope(kf, "kc", "k")
        qh, kh, vh = (t.transpose(1, 2) for t in (q, k, v))                       # [B, H, T, hd]
        att_blks = []
        for i in range(0, T, self.bloc):
          j = min(T, i + self.bloc)
          bd2 = 2 if (use_bos and i == 0) else None
          prod = qh[:, :, i:j, None, :] * kh[:, :, None, :j, :]                # [B, H, b, j, hd]: MUL, each product on its grid; keys >= j are masked anyway
          s_blk = self.q(self.q(prod, l, "qk", bos_dim=bd2).sum(-1), l, "s", bos_dim=bd2)   # SUM over the channels, requantized
          p = (s_blk * hd ** -0.5).masked_fill(self._masque_dev(T, i, j, j, x.device), float("-inf")).softmax(-1)
          prod = self.q(p, l, "p", bos_dim=bd2)[:, :, :, :, None] * vh[:, :, None, :j, :]   # the softmax on the chip: uint8 in [0, 255 / 256]
          att_blks.append(self.q(self.q(prod, l, "pv", bos_dim=bd2).sum(-2), l, "att", bos_dim=bd2))   # SUM over the positions, requantized
        att = torch.cat(att_blks, 2)
        o = self.q(att.transpose(1, 2).reshape(B, T, D) @ self.w(A.wo.weight.float()).T, l, "o", bos_dim=bd1)
        mid = self.q(o + xin, l, "mid", "resid", bos_dim=bd1)
        hn = self.q(self.norm(mid), l, "hn", bos_dim=bd1)
        h1 = self.q(hn @ self.w(FF.w1.weight.float() * (gf * math.sqrt(D))[None]).T, l, "h1", bos_dim=bd1)
        h3 = self.q(hn @ self.w(FF.w3.weight.float() * (gf * math.sqrt(D))[None]).T, l, "h3", bos_dim=bd1)
        g = self.q(torch.sigmoid(h1), l, "g", bos_dim=bd1)                       # LOGISTIC
        m_ = self.q(self.q(h1 * g, l, "a", bos_dim=bd1) * h3, l, "m", bos_dim=bd1)   # MUL, MUL
        x = self.q(self.q(m_ @ self.w(FF.w2.weight.float()).T, l, "y", bos_dim=bd1) + mid, l, "out", "resid", bos_dim=bd1)
      elif self.path == "layers":
        quant = self.couches[l]; D_ = math.sqrt(D); N = {"n": FIXES["x"]}         # the L2 norm's output grid: (1/128, 128)
        xin = self.g(x, quant, "X", "resid")                                    # the residual stream enters the program in 8 bits
        if l == 0:                                                              # q, k, v of the first layer: a matmul of the host, the block's quantizations
          h = self.sortie(self.entree(tm.Block.norm(x, ga), l, "wqkv") @ self.w(torch.cat([A.wq.weight, A.wk.weight, A.wv.weight], 0).float()).T, l, "wqkv")
          q, k, v = (t.view(B, T, H, hd).transpose(1, 2) for t in h.split(D, -1))
        else: q, k, v = (t.view(B, T, H, hd).transpose(1, 2) for t in h_suiv.split(D, -1))   # the previous program's output
        a = F.scaled_dot_product_attention(blk.rope(q), blk.rope(k), v, is_causal=True).transpose(1, 2).reshape(B, T, D)
        o = self.g(self.g(a, quant, "P") @ self.w(A.wo.weight.float()).T, quant, "a")
        x1 = self.g(xin + o, quant, "x1", "resid")
        c1 = self.w(D_ * gf)                                                    # dynamic weight quantization, matching FusedLayers.layer_quants
        r1 = self.g(self.g(self.norm(x1), N, "n") * c1, quant, "r1")           # L2_NORMALIZATION, then the MUL by the constant
        h1 = self.g(r1 @ self.w(FF.w1.weight.float()).T, quant, "h1"); h3 = self.g(r1 @ self.w(FF.w3.weight.float()).T, quant, "h3")
        g_ = self.g(torch.sigmoid(h1), quant, "g"); act = self.g(h1 * g_, quant, "act"); m_ = self.g(act * h3, quant, "m")
        x = self.g(x1 + self.g(m_ @ self.w(FF.w2.weight.float()).T, quant, "y"), quant, "x2", "resid")   # the residual stream leaves in 8 bits
        if l + 1 < len(m.layers):
          A2 = m.layers[l + 1].attention
          c2 = self.w(D_ * m.layers[l + 1].attention_norm.weight.float())
          r2 = self.g(self.g(self.norm(x), N, "n") * c2, quant, "r2")
          h_suiv = self.g(r2 @ self.w(torch.cat([A2.wq.weight, A2.wk.weight, A2.wv.weight], 0).float()).T, quant, "qkv")
      else:
        h = self.sortie(self.entree(tm.Block.norm(x, ga), l, "wqkv") @ self.w(torch.cat([A.wq.weight, A.wk.weight, A.wv.weight], 0).float()).T, l, "wqkv")
        hq, hk, hv = h.split((D, kv, kv), -1)
        q = hq.view(B, T, H, hd).transpose(1, 2)
        k = hk.view(B, T, Hkv, hd).transpose(1, 2)
        v = hv.view(B, T, Hkv, hd).transpose(1, 2)
        a = tm.Block._sdpa(blk.rope(q), blk.rope(k), v, gqa).transpose(1, 2).reshape(B, T, D)
        o = self.sortie(self.entree(a, l, "wo") @ self.w(A.wo.weight.float()).T, l, "wo")
        x = x + o
        hn = self.entree(tm.Block.norm(x, gf), l, "w1", "w3")
        h1 = self.sortie(hn @ self.w(FF.w1.weight.float()).T, l, "w1")
        h3 = self.sortie(hn @ self.w(FF.w3.weight.float()).T, l, "w3")
        g = faux(torch.sigmoid(h1), FIXES["g"]) if self.on["acts"] else torch.sigmoid(h1)   # LOGISTIC: uint8 in [0, 255 / 256]
        if self.on["acts"]: m_ = faux(faux(h1 * g, self._fused_silu[l]) * h3, self._fused_w2in[l])   # MUL (silu's range), MUL (w2's input range)
        else: m_ = h1 * g * h3
        x = x + self.sortie(m_ @ self.w(FF.w2.weight.float()).T, l, "w2")
    return m.head(tm.Block.norm(x, m.norm.weight))

def unites(jetons:np.ndarray, n:int, minimum:int, grain:int, avec_bos:bool=False) -> list[np.ndarray]:
  """n units drawn with `grain` among those of `minimum` tokens or more (with or without their leading BOS)"""
  debuts = np.flatnonzero(jetons == tm.BOS)
  if not len(debuts): raise ValueError("no BOS token found in token file")
  fins = np.append(debuts[1:], len(jetons))
  off = 0 if avec_bos else 1
  longs = np.flatnonzero(fins - debuts - off >= minimum)
  if not len(longs): raise ValueError(f"no document of at least {minimum} tokens")
  return [jetons[debuts[i] + off:debuts[i] + off + minimum] for i in sorted(np.random.default_rng(grain).choice(longs, min(n, len(longs)), replace=False))]

def en_tuples(x):
  """a quantization read from json: every (scale, zero point) list back as a tuple"""
  if isinstance(x, dict): return {k: en_tuples(v) for k, v in x.items()}
  if isinstance(x, list) and len(x) == 2 and all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in x): return tuple(x)
  if isinstance(x, list): return [en_tuples(v) for v in x]
  return x

def quantifications_split(modele:pathlib.Path, fichier:pathlib.Path|None=None, recits:int=8) -> tuple[list[dict], list[dict]|None]:
  """the chip path's (main, bos) quantizations of a checkpoint: from json or tinycoral's calibrate_split"""
  if fichier is not None:
    d = json.loads(fichier.read_text(encoding="utf-8"))
    if "main" not in d: d = next((v for k, v in d.items() if "actuel" in k), next(iter(d.values())))
    return en_tuples(d["main"]), (en_tuples(d["bos"]) if "bos" in d else None)
  for p in (lr.TINYCORAL / "tinygrad-src", lr.TINYCORAL):
    if str(p) not in sys.path: sys.path.insert(0, str(p))
  from coral.codegen import layer as LY
  _, w = LY.load_checkpoint(modele); qm, qb = LY.calibrate_split(w, LY.float_stories(w, recits, 200, seed=0))
  return qm, qb

def quantifications(modele:pathlib.Path, fichier:pathlib.Path|None=None, recits:int=8) -> list[dict]:
  """backward-compatible helper returning only `main` quantizations"""
  return quantifications_split(modele, fichier, recits)[0]

def charger(chemin:pathlib.Path) -> tm.Model:
  """a checkpoint in a train_model.Model"""
  cfg, _ = lr.load_checkpoint(chemin)
  model = tm.Model(cfg["dim"], cfg["hidden_dim"], cfg["n_layers"], cfg["n_heads"], cfg["n_kv_heads"], cfg["vocab_size"], cfg["max_context"])
  tm.lire_bin(chemin, model); model.eval()
  return model

if __name__ == "__main__":
  ap = argparse.ArgumentParser(description="what the stick's quantization costs, in float, on passages never trained on")
  ap.add_argument("--model", required=True, type=pathlib.Path)
  ap.add_argument("--val", required=True, type=pathlib.Path, help="val.bin: the validation tokens")
  ap.add_argument("--tokenizer", type=pathlib.Path, default=None, help="tokenizer.bin, to calibrate the fused path (default: tinycoral's)")
  ap.add_argument("--chip-quants", type=pathlib.Path, default=None, help="the chip path's quantization as json; default: tinycoral's own calibration")
  ap.add_argument("--stories", type=int, default=8, help="float stories tinycoral's calibration runs on")
  ap.add_argument("--passages", type=int, default=64); ap.add_argument("--seq", type=int, default=128)
  ap.add_argument("--par-op", action="store_true", help="also the chip path's cost one op at a time")
  ap.add_argument("--avec-bos", action="store_true", help="include leading BOS token (pos 0, using qb) as on the stick")
  a = ap.parse_args()
  torch.set_num_threads(8)
  val, _ = tm.lire_jetons(a.val)
  us = unites(val, a.passages, a.seq, 1, avec_bos=a.avec_bos)
  model = charger(a.model)
  chip, chip_bos = quantifications_split(a.model, a.chip_quants, a.stories)
  cfg, w = lr.load_checkpoint(a.model)
  ranges = lr.calibrate(a.model, cfg, w, lr.Tokenizer(a.tokenizer or lr.tokenizer_next_to(a.model) or lr.MODELS / "tokenizer.bin", cfg["vocab_size"]), lr.calib_text_for(a.model))
  u_batch = torch.from_numpy(np.stack(us).astype(np.int64))
  ref_top = []
  with torch.no_grad():
    for i in range(0, len(us), 16):
      ref_top.append(model(u_batch[i:i + 16])[:, :-1].argmax(-1))
  ref_top = torch.cat(ref_top, 0)
  def score(t:Twin) -> tuple[float, float]:
    """(loss, share of positions whose most likely token is the float model's)"""
    loss_sum, match_sum, n_pos = 0.0, 0, 0
    with torch.no_grad():
      for i in range(0, len(us), 16):
        xb = u_batch[i:i + 16]
        lg = t(xb)[:, :-1].float()
        tgt = xb[:, 1:]
        loss_sum += float(F.cross_entropy(lg.reshape(-1, lg.shape[-1]), tgt.reshape(-1), reduction="sum"))
        match_sum += int((lg.argmax(-1) == ref_top[i:i + 16]).sum())
        n_pos += tgt.numel()
    return loss_sum / n_pos, match_sum / n_pos
  def ligne(nom:str, path:str, **kw) -> str:
    p, m_ = score(Twin(model, path, chip, ranges, chip_bos=chip_bos, **kw))
    return f"{nom:34s} loss {p:.4f} ({p - pf:+.4f}), most likely token as the float model's {100 * m_:4.1f} %"
  pf, _ = score(Twin(model, "chip", chip, None, False, False, False))
  print(f"{a.model.name} on {len(us)} passages ({sum(len(u) - 1 for u in us)} positions): float loss {pf:.4f}")
  print("== chip path (one prompt: everything on the chip)")
  for nom, kw in (("the weights", dict(weights=True, acts=False, resid=False)), ("what passes between matmuls", dict(weights=False, acts=True, resid=False)),
                  ("the residual stream", dict(weights=False, acts=False, resid=True)), ("weights + between", dict(weights=True, acts=True, resid=False)),
                  ("weights + residual", dict(weights=True, acts=False, resid=True)), ("everything", dict(weights=True, acts=True, resid=True))):
    print("  " + ligne(nom, "chip", **kw))
  if a.par_op:
    print("  -- one op at a time (weights and everything else in float)")
    for nom, cles in GROUPES.items(): print("  " + ligne("only " + nom, "chip", weights=False, acts=True, resid=True, seuls=cles))
  print("== fused path (batches: matmuls and FFN on the chip, the rest in float)")
  for nom, kw in (("the weights", dict(weights=True, acts=False)), ("everything", dict(weights=True, acts=True))):
    print("  " + ligne(nom, "fused", resid=False, **kw))
  if lr.residual_next_to(a.model) is not None:                    # one program a layer: needs the residual ranges next to the checkpoint
    print("== one program a layer (batches: the whole layer on the chip, the residual stream in 8 bits)")
    quants = lr.layer_quants(cfg, w, ranges, lr.residual_next_to(a.model))
    for nom, kw in (("the weights", dict(weights=True, acts=False, resid=False)), ("weights + between", dict(weights=True, acts=True, resid=False)),
                    ("everything", dict(weights=True, acts=True, resid=True))):
      print("  " + ligne(nom, "layers", couches=quants, **kw))
