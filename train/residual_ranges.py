# the ranges of a checkpoint's residual stream, layer by layer, for the batch path with ONE program a layer
# (llm_reborn.FusedLayers): on text in the checkpoint's language and domain, the float model records, in every layer, the lowest
# and the highest value of X (the layer's input), a (wo's output), x1 = X + a, y (the FFN's output) and x2 = x1 + y. With
# --percentile P the range is [-p, p], p the P-th percentile of |value|: the rare values beyond are clipped, and the 256 levels
# of the 8-bit stream get finer (on a private French model: the maximum cost 0.066 nats, the 99.995th percentile 0.018; at
# 99.99 and below the model degrades). The result is written next to the checkpoint as <stem>.res.json, where
# llm_reborn.residual_next_to reads it. The text: --corpus (passages separated by blank lines), else the checkpoint's own
# calibration passages (its model.calib.txt, separated by |): few, so the percentiles are rough.
#   .venv\Scripts\python train\residual_ranges.py model.bin [--corpus passages.txt] [--percentile 99.995] [--passages 300] [--threads 8]
import argparse, collections, json, math, pathlib, re, struct, sys, time
import numpy as np, torch
HERE = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(HERE))
import llm_reborn as lr
import train.train_model as tm

NOMS = ("X", "a", "x1", "y", "x2")
BORNES = np.linspace(-5, math.log10(10000), 1601)      # log10(|value|) histograms, clamped so large outliers are never dropped

def percentile(h:np.ndarray, pc:float) -> float:
  """the value passed by (100 - pc) % of the elements, read in the histogram h"""
  total = float(h.sum())
  if total <= 0: return 0.0
  cum, cible = 0.0, (1 - pc / 100) * total
  for i in range(len(h) - 1, -1, -1):
    cum += h[i]
    if cum > cible: return float(10 ** BORNES[i + 1])
  return float(10 ** BORNES[0])

if __name__ == "__main__":
  ap = argparse.ArgumentParser(description="the ranges of a checkpoint's residual stream (for llm_reborn.FusedLayers)")
  ap.add_argument("model", type=pathlib.Path)
  ap.add_argument("--corpus", type=pathlib.Path, default=None, help="text passages separated by blank lines, in the checkpoint's language (default: the checkpoint's calibration passages)")
  ap.add_argument("--tokenizer", type=pathlib.Path, default=None, help="tokenizer.bin (default: tinycoral's)")
  ap.add_argument("--percentile", type=float, default=99.995, help="100: the maximum of every tensor")
  ap.add_argument("--passages", type=int, default=300); ap.add_argument("--longueur", type=int, default=128)
  ap.add_argument("--threads", type=int, default=8); ap.add_argument("--force", action="store_true", help="overwrite an existing <stem>.res.json")
  ap.add_argument("--sides", action="store_true", help="the percentile read on each side apart: [lowest negative, highest positive] (the big outliers of a residual stream are usually positive)")
  ap.add_argument("--out", type=pathlib.Path, default=None, help="where to write (default: <stem>.res.json next to the checkpoint)")
  a = ap.parse_args()
  ck = lr.model_path(a.model); out = a.out or ck.with_name(ck.stem + ".res.json")
  if out.exists() and not a.force: sys.exit(f"{out} exists: --force to overwrite it")
  torch.set_num_threads(a.threads)
  cfg, _ = lr.load_checkpoint(ck)
  longueur = min(a.longueur, cfg["max_context"])
  texte = a.corpus.read_text(encoding="utf-8-sig") if a.corpus else lr.calib_text_for(ck, None)
  tok = lr.Tokenizer(a.tokenizer or lr.tokenizer_next_to(ck) or lr.MODELS / "tokenizer.bin", cfg["vocab_size"])
  jetons: list[np.ndarray] = []
  for p in re.split(r"\n\s*\n|\|", texte):
    p = p.strip()
    if not p: continue
    # Pre-truncate long passages before BPE and stop once a.passages valid passages are collected.
    j = np.array(tok.encode(p[:longueur * 8])[:longueur], np.int64)
    if len(j) >= 16:
      jetons.append(j)
      if len(jetons) >= a.passages: break
  if not jetons: sys.exit("no passage of at least 16 tokens to collect residual ranges from")
  m = tm.Model(cfg["dim"], cfg["hidden_dim"], cfg["n_layers"], cfg["n_heads"], cfg["n_kv_heads"], cfg["vocab_size"], cfg["max_context"]); tm.lire_bin(ck, m); m.eval()
  L = cfg["n_layers"]
  gros = {nom: np.zeros(L) for nom in NOMS}
  lo_min = {nom: np.zeros(L) for nom in NOMS}
  hi_max = {nom: np.zeros(L) for nom in NOMS}
  need_hist = a.percentile < 100
  hist = {nom: np.zeros((L, len(BORNES) - 1)) for nom in NOMS} if (need_hist and not a.sides) else None
  cotes = {nom: np.zeros((2, L, len(BORNES) - 1)) for nom in NOMS} if (need_hist and a.sides) else None
  derniere = {}
  b_lo, b_hi = BORNES[0], BORNES[-1]
  def note(nom:str, l:int, t:torch.Tensor):
    u = t.detach().reshape(-1).cpu().numpy(); v = np.abs(u)
    gros[nom][l] = max(gros[nom][l], float(v.max()))
    lo_min[nom][l] = min(lo_min[nom][l], float(u.min()))
    hi_max[nom][l] = max(hi_max[nom][l], float(u.max()))
    if hist is not None:
      hist[nom][l] += np.histogram(np.clip(np.log10(np.maximum(v, 1e-5)), b_lo, b_hi), bins=BORNES)[0]
    elif cotes is not None:
      neg, pos = u[u < 0], u[u > 0]
      if len(neg): cotes[nom][0, l] += np.histogram(np.clip(np.log10(np.maximum(-neg, 1e-5)), b_lo, b_hi), bins=BORNES)[0]
      if len(pos): cotes[nom][1, l] += np.histogram(np.clip(np.log10(np.maximum(pos, 1e-5)), b_lo, b_hi), bins=BORNES)[0]
  for l, layer in enumerate(m.layers):
    def crochet(nom:str, l:int):
      def f(mod, ent, sor): note(nom, l, sor); derniere[nom] = sor.detach()
      return f
    layer.attention.wo.register_forward_hook(crochet("a", l)); layer.feed_forward.w2.register_forward_hook(crochet("y", l))
  st = time.perf_counter()
  by_len: dict[int, list[np.ndarray]] = collections.defaultdict(list)
  for j in jetons: by_len[len(j)].append(j)
  with torch.no_grad():
    for grp in by_len.values():
      for i in range(0, len(grp), 32):
        xb = torch.from_numpy(np.stack(grp[i:i + 32]))
        x = m.tok_embeddings(xb); note("X", 0, x)
        for l, layer in enumerate(m.layers):
          x = layer(x); note("x2", l, x); note("x1", l, x - derniere["y"])
          if l + 1 < L: note("X", l + 1, x)
  if a.percentile >= 100:
    used = lr.tokens_next_to(ck)
    emb_w = m.tok_embeddings.weight if used is None else m.tok_embeddings.weight[torch.from_numpy(used)]
    note("X", 0, emb_w)
  def bornes(nom:str, l:int) -> list[float]:
    if a.percentile >= 100:
      return [float(lo_min[nom][l]), float(hi_max[nom][l])] if a.sides else [-float(gros[nom][l]), float(gros[nom][l])]
    if a.sides: return [-percentile(cotes[nom][0, l], a.percentile), percentile(cotes[nom][1, l], a.percentile)]
    p = percentile(hist[nom][l], a.percentile); return [-p, p]
  res = [{nom: bornes(nom, l) for nom in NOMS} for l in range(L)]
  tmp = out.with_suffix(out.suffix + ".tmp")
  tmp.write_text(json.dumps(res), encoding="utf-8"); tmp.replace(out)
  print(f"{ck.name}: {len(jetons)} passages of at most {longueur} tokens in {time.perf_counter() - st:.0f} s; percentile {a.percentile:g}"
        f"{' on each side' if a.sides else ''}; written {out}")
  for nom in NOMS: print(f"   {nom:3s} : " + " ".join(f"[{r[nom][0]:.3f}, {r[nom][1]:.3f}] (max {gros[nom][l]:.2f})" for l, r in enumerate(res)))
  if not a.corpus and len(jetons) < 50: print("few passages: the percentiles are rough; give a corpus of a few hundred passages with --corpus")
