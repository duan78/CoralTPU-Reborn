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
  """a weight matrix on its own grid: the full range of the matrix, as on the stick"""
  return faux(W, quantize_params(float(W.detach().min()), float(W.detach().max())))

def pad(lo:float, hi:float) -> tuple[float, float]: return (lo - 0.05 * (hi - lo), hi + 0.05 * (hi - lo))   # llm_reborn.quantize

def silu_range(lo:float, hi:float) -> tuple[float, float]:
  """coral.fused.silu_range: silu over [lo, hi], its minimum at -1.2785 included"""
  f = lambda v: v / (1 + math.exp(-v))
  vals = [f(lo), f(hi)] + ([f(-1.278464542761074)] if lo < -1.278464542761074 < hi else [])
  return min(vals), max(vals)

FIXES = dict(x=(1 / 128, 128), hn=(1 / 128, 128), p=(1 / 256, 0), g=(1 / 256, 0))   # the ops' own output quantizations
COS, SIN = (1 / 127, 128), (1 / 127, 128)
GROUPES = {"the residual stream": ("res", "mid", "out"), "q, k, v": ("qf", "kf", "v"), "RoPE": ("qc", "kc", "q", "k"), "the q.k products": ("qk",),
           "the scores": ("s",), "the probabilities": ("p",), "p.v": ("pv", "att"), "the outputs of wo, w2": ("o", "y"), "the norms": ("x", "hn"),
           "the FFN": ("h1", "h3", "g", "a", "m")}   # the chip path's quantization points, by op

class Twin(nn.Module):
  """model: a train_model.Model. chip: per layer {tensor: (scale, zero point)} (coral.codegen.layer.quants_from, "main");
  fused: llm_reborn.calibrate's {matmul: (lowest input, highest input, lowest output, highest output)}. path: which one.
  weights / acts / resid: what is put on uint8 grids (resid: the residual stream, the chip path only); seuls: the chip path's
  tensors to quantize, none but these (a measurement one op at a time)"""
  def __init__(self, model:tm.Model, path:str="chip", chip:list[dict]|None=None, fused:dict|None=None, weights=True, acts=True, resid=True, bloc:int=64,
               seuls:tuple=(), eps:float=0.0, couches:list[dict]|None=None):
    super().__init__()
    self.m, self.path, self.chip, self.fused, self.bloc, self.eps = model, path, chip, fused, bloc, eps
    self.on = dict(weights=weights, acts=acts, resid=resid); self.seuls = frozenset(seuls)
    self.couches = couches                               # "layers": llm_reborn.layer_quants, the quantization of every tensor of the layer programs
    assert path in ("chip", "fused", "layers") and (path != "chip" or chip is not None) and (path not in ("fused", "layers") or fused is not None) \
           and (path != "layers" or couches is not None)

  def norm(self, x:torch.Tensor) -> torch.Tensor:
    """the chip path's norm before its grid: x / |x|, which is the float model's RMS norm with eps = 0 once the weight sqrt(D)
    is folded into the next matmul's weights (the chip's L2_NORMALIZATION has no epsilon; eps: the float model's, for a check)"""
    return x * torch.rsqrt((x * x).sum(-1, keepdim=True) + self.eps * x.shape[-1])

  def q(self, x:torch.Tensor, l:int, key:str, cat:str="acts") -> torch.Tensor:
    """the chip path's tensor `key` of layer l on its grid"""
    if not self.on[cat] or (self.seuls and key not in self.seuls): return x
    return faux(x, FIXES.get(key) or tuple(self.chip[l][key]))

  def entree(self, x:torch.Tensor, l:int, *cles:str, cat:str="acts") -> torch.Tensor:
    """the fused path: a block's input, on the grid its calibration gives (several matmuls: their common range)"""
    if not self.on[cat]: return x
    r = [self.fused[f"{l}.{c}"] for c in cles]
    return faux(x, quantize_params(*pad(min(a[0] for a in r), max(a[1] for a in r))))

  def sortie(self, x:torch.Tensor, l:int, cle:str, cat:str="acts") -> torch.Tensor:
    """the fused path: a block's output, on the grid its calibration gives"""
    return faux(x, quantize_params(*pad(*self.fused[f"{l}.{cle}"][2:]))) if self.on[cat] else x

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

  def forward(self, tokens:torch.Tensor) -> torch.Tensor:
    m, B, T = self.m, *tokens.shape
    D, H = m.cfg["dim"], m.cfg["n_heads"]; hd = D // H
    x = m.tok_embeddings(tokens).float()
    if self.path == "chip": x = self.q(x, 0, "res", "resid")
    for l, blk in enumerate(m.layers):
      A, FF, ga, gf = blk.attention, blk.feed_forward, blk.attention_norm.weight.float(), blk.ffn_norm.weight.float()
      if self.path == "chip":
        xin = x
        xn = self.q(self.norm(x), l, "x")                                        # L2_NORMALIZATION: x / |x|, the weight folded below
        h = xn @ self.w(torch.cat([A.wq.weight, A.wk.weight, A.wv.weight], 0).float() * (ga * math.sqrt(D))[None]).T
        qf, kf, v = (self.q(t, l, k) for t, k in zip(h.split(D, -1), ("qf", "kf", "v")))
        qf, kf, v = (t.view(B, T, H, hd) for t in (qf, kf, v))
        cos, sin = (t.to(x.device) for t in self.tables(T, hd))
        if self.on["acts"] and not (self.seuls and not self.seuls & {"qc", "kc"}): cos, sin = faux(cos, COS), faux(sin, SIN)   # the chip's cos / sin are uint8 too
        def rope(u:torch.Tensor, produits:str, sortie:str) -> torch.Tensor:   # RoPE: MUL by cos, MUL by sin' (the pair swapped), ADD
          a, b = u[..., 0::2], u[..., 1::2]
          return torch.stack([self.q(self.q(a * cos, l, produits) + self.q(-b * sin, l, produits), l, sortie),
                              self.q(self.q(b * cos, l, produits) + self.q(a * sin, l, produits), l, sortie)], -1).flatten(-2)
        q, k = rope(qf, "qc", "q"), rope(kf, "kc", "k")
        qh, kh, vh = (t.transpose(1, 2) for t in (q, k, v))                       # [B, H, T, hd]
        att_blks = []
        for i in range(0, T, self.bloc):
          j = min(T, i + self.bloc)
          prod = qh[:, :, i:j, None, :] * kh[:, :, None, :j, :]                # [B, H, b, j, hd]: MUL, each product on its grid; keys >= j are masked anyway
          s_blk = self.q(self.q(prod, l, "qk").sum(-1), l, "s")                # SUM over the channels, requantized
          p = (s_blk * hd ** -0.5).masked_fill(self.masque(T, i, j, j).to(x.device), float("-inf")).softmax(-1)
          prod = self.q(p, l, "p")[:, :, :, :, None] * vh[:, :, None, :j, :]   # the softmax on the chip: uint8 in [0, 255 / 256]
          att_blks.append(self.q(self.q(prod, l, "pv").sum(-2), l, "att"))     # SUM over the positions, requantized
        att = torch.cat(att_blks, 2)
        o = self.q(att.transpose(1, 2).reshape(B, T, D) @ self.w(A.wo.weight.float()).T, l, "o")
        mid = self.q(o + xin, l, "mid", "resid")
        hn = self.q(self.norm(mid), l, "hn")
        h1 = self.q(hn @ self.w(FF.w1.weight.float() * (gf * math.sqrt(D))[None]).T, l, "h1")
        h3 = self.q(hn @ self.w(FF.w3.weight.float() * (gf * math.sqrt(D))[None]).T, l, "h3")
        g = self.q(torch.sigmoid(h1), l, "g")                                    # LOGISTIC
        m_ = self.q(self.q(h1 * g, l, "a") * h3, l, "m")                         # MUL, MUL
        x = self.q(self.q(m_ @ self.w(FF.w2.weight.float()).T, l, "y") + mid, l, "out", "resid")
      elif self.path == "layers":
        quant = self.couches[l]; D_ = math.sqrt(D); N = {"n": FIXES["x"]}         # the L2 norm's output grid: (1/128, 128)
        xin = self.g(x, quant, "X", "resid")                                    # the residual stream enters the program in 8 bits
        if l == 0:                                                              # q, k, v of the first layer: a matmul of the host, the block's quantizations
          h = self.sortie(self.entree(tm.Block.norm(x, ga), l, "wqkv") @ self.w(torch.cat([A.wq.weight, A.wk.weight, A.wv.weight], 0).float()).T, l, "wqkv")
          q, k, v = (t.view(B, T, H, hd).transpose(1, 2) for t in h.split(D, -1))
        else: q, k, v = (t.view(B, T, H, hd).transpose(1, 2) for t in h_suiv.split(D, -1))   # the previous program's output
        a = F.scaled_dot_product_attention(blk.rope(q), blk.rope(k), v, is_causal=True).transpose(1, 2).reshape(B, T, D)
        o = self.g(self.g(a, quant, "P") @ self.w(A.wo.weight.float()).T, quant, "a")
        x1 = self.g(xin + o, quant, "x1")
        c1 = self.g(D_ * gf, quant, "c1")                                      # the norm's weight as the program streams it: 8 bits
        r1 = self.g(self.g(self.norm(x1), N, "n") * c1, quant, "r1")           # L2_NORMALIZATION, then the MUL by the constant
        h1 = self.g(r1 @ self.w(FF.w1.weight.float()).T, quant, "h1"); h3 = self.g(r1 @ self.w(FF.w3.weight.float()).T, quant, "h3")
        g_ = self.g(torch.sigmoid(h1), quant, "g"); act = self.g(h1 * g_, quant, "act"); m_ = self.g(act * h3, quant, "m")
        x = self.g(x1 + self.g(m_ @ self.w(FF.w2.weight.float()).T, quant, "y"), quant, "x2", "resid")   # the residual stream leaves in 8 bits
        if l + 1 < len(m.layers):
          A2 = m.layers[l + 1].attention
          c2 = self.g(D_ * m.layers[l + 1].attention_norm.weight.float(), quant, "c2")
          r2 = self.g(self.g(self.norm(x), N, "n") * c2, quant, "r2")
          h_suiv = self.g(r2 @ self.w(torch.cat([A2.wq.weight, A2.wk.weight, A2.wv.weight], 0).float()).T, quant, "qkv")
      else:
        h = self.sortie(self.entree(tm.Block.norm(x, ga), l, "wqkv") @ self.w(torch.cat([A.wq.weight, A.wk.weight, A.wv.weight], 0).float()).T, l, "wqkv")
        q, k, v = (t.view(B, T, H, hd).transpose(1, 2) for t in h.split(D, -1))
        a = F.scaled_dot_product_attention(blk.rope(q), blk.rope(k), v, is_causal=True).transpose(1, 2).reshape(B, T, D)
        o = self.sortie(self.entree(a, l, "wo") @ self.w(A.wo.weight.float()).T, l, "wo")
        x = x + o
        hn = self.entree(tm.Block.norm(x, gf), l, "w1", "w3")
        h1 = self.sortie(hn @ self.w(FF.w1.weight.float()).T, l, "w1")
        h3 = self.sortie(hn @ self.w(FF.w3.weight.float()).T, l, "w3")
        g = faux(torch.sigmoid(h1), FIXES["g"]) if self.on["acts"] else torch.sigmoid(h1)   # LOGISTIC: uint8 in [0, 255 / 256]
        lo, hi = silu_range(*pad(*self.fused[f"{l}.w1"][2:]))                     # silu's range: the FFN block's own rule
        rm = self.fused[f"{l}.w2"]                                                # what w2 receives: the range of its products
        if self.on["acts"]: m_ = faux(faux(h1 * g, quantize_params(lo, hi)) * h3, quantize_params(*pad(rm[0], rm[1])))   # MUL (silu's range), MUL (w2's input range)
        else: m_ = h1 * g * h3
        x = x + self.sortie(m_ @ self.w(FF.w2.weight.float()).T, l, "w2")
    return m.head(tm.Block.norm(x, m.norm.weight))

def unites(jetons:np.ndarray, n:int, minimum:int, grain:int) -> list[np.ndarray]:
  """n units drawn with `grain` among those of `minimum` tokens or more, without their BOS"""
  debuts = np.flatnonzero(jetons == tm.BOS); fins = np.append(debuts[1:], len(jetons))
  longs = [i for i in range(len(debuts)) if fins[i] - debuts[i] - 1 >= minimum]
  return [jetons[debuts[i] + 1:debuts[i] + 1 + minimum] for i in sorted(np.random.default_rng(grain).choice(longs, min(n, len(longs)), replace=False))]

def en_tuples(x):
  """a quantization read from json: every (scale, zero point) list back as a tuple"""
  if isinstance(x, dict): return {k: en_tuples(v) for k, v in x.items()}
  if isinstance(x, list) and len(x) == 2 and all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in x): return tuple(x)
  if isinstance(x, list): return [en_tuples(v) for v in x]
  return x

def quantifications(modele:pathlib.Path, fichier:pathlib.Path|None=None, recits:int=8) -> list[dict]:
  """the chip path's quantization of a checkpoint: the json file ({"main": [...]} as a calibration run keeps it, or several of
  those by name: the one called "actuel", else the first), else tinycoral's own (coral.codegen.layer.calibrate_split on `recits`
  stories the float model writes)"""
  if fichier is not None:
    d = json.loads(fichier.read_text(encoding="utf-8"))
    if "main" not in d: d = next((v for k, v in d.items() if "actuel" in k), next(iter(d.values())))
    return en_tuples(d["main"])
  sys.path.insert(0, str(lr.TINYCORAL / "tinygrad-src")); sys.path.insert(0, str(lr.TINYCORAL))
  from coral.codegen import layer as LY
  _, w = LY.load_checkpoint(modele); qm, _ = LY.calibrate_split(w, LY.float_stories(w, recits, 200, seed=0))
  return qm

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
  a = ap.parse_args()
  torch.set_num_threads(8)
  val, _ = tm.lire_jetons(a.val)
  us = unites(val, a.passages, a.seq, 1)
  model = charger(a.model)
  chip = quantifications(a.model, a.chip_quants, a.stories)
  cfg, w = lr.load_checkpoint(a.model)
  ranges = lr.calibrate(a.model, cfg, w, lr.Tokenizer(a.tokenizer or lr.MODELS / "tokenizer.bin", cfg["vocab_size"]), lr.calib_text_for(a.model))
  refs = []
  with torch.no_grad():
    for u in us: refs.append(model(torch.from_numpy(u.astype(np.int64))[None, :])[0].float().numpy())
  def score(t:Twin) -> tuple[float, float]:
    """(loss, share of positions whose most likely token is the float model's)"""
    pertes, memes = [], []
    with torch.no_grad():
      for u, ref in zip(us, refs):
        lg = t(torch.from_numpy(u.astype(np.int64))[None, :])[0].float().numpy()
        l = lg[:-1].astype(np.float64); l -= l.max(axis=1, keepdims=True)
        c = u[1:]
        pertes.append(float(-(l[np.arange(len(c)), c] - np.log(np.exp(l).sum(axis=1))).mean()))
        memes.append(float((l.argmax(axis=1) == ref[:-1].argmax(axis=1)).mean()))
    return float(np.mean(pertes)), float(np.mean(memes))
  def ligne(nom:str, path:str, **kw) -> str:
    p, m_ = score(Twin(model, path, chip, ranges, **kw))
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
