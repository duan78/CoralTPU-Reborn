# the ranges of a checkpoint's residual stream, layer by layer, for the batch path with ONE program a layer
# (llm_reborn.FusedLayers): on text in the checkpoint's language and domain, the float model records, in every layer, the lowest
# and the highest value of X (the layer's input), a (wo's output), x1 = X + a, y (the FFN's output) and x2 = x1 + y. With
# --percentile P the range is [-p, p], p the P-th percentile of |value|: the rare values beyond are clipped, and the 256 levels
# of the 8-bit stream get finer (on a private French model: the maximum cost 0.066 nats, the 99.995th percentile 0.018; at
# 99.99 and below the model degrades). The result is written next to the checkpoint as <stem>.res.json, where
# llm_reborn.residual_next_to reads it. The text: --corpus (passages separated by blank lines), else the checkpoint's own
# calibration passages (its model.calib.txt, separated by |): few, so the percentiles are rough.
#   .venv\Scripts\python train\residual_ranges.py model.bin [--corpus passages.txt] [--percentile 99.995] [--passages 300] [--threads 8]
import argparse, json, math, pathlib, struct, sys, time
import numpy as np, torch
HERE = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(HERE))
import llm_reborn as lr
import train_model as tm

NOMS = ("X", "a", "x1", "y", "x2")
BORNES = np.linspace(-5, math.log10(300), 1201)      # the histograms of log10(|value|)

def percentile(h:np.ndarray, pc:float) -> float:
  """the value passed by (100 - pc) % of the elements, read in the histogram h"""
  cum, cible = 0.0, (1 - pc / 100) * h.sum()
  for i in range(len(h) - 1, -1, -1):
    cum += h[i]
    if cum > cible: return float(10 ** BORNES[i + 1])
  return float(10 ** BORNES[0])

if __name__ == "__main__":
  ap = argparse.ArgumentParser(description="the ranges of a checkpoint's residual stream (for llm_reborn.FusedLayers)")
  ap.add_argument("model", type=pathlib.Path)
  ap.add_argument("--corpus", type=pathlib.Path, default=None, help="text passages separated by blank lines, in the checkpoint's language (default: the checkpoint's calibration passages)")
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
  texte = a.corpus.read_text(encoding="utf-8-sig") if a.corpus else lr.calib_text_for(ck, None)
  tok = lr.Tokenizer(lr.MODELS / "tokenizer.bin", cfg["vocab_size"])
  passages = [p for p in (q.strip() for q in texte.replace("|", "\n\n").split("\n\n")) if p]
  jetons = [np.array(tok.encode(p)[:a.longueur], np.int64) for p in passages]
  jetons = [j for j in jetons if len(j) >= 16][:a.passages]
  m = tm.Model(cfg["dim"], cfg["hidden_dim"], cfg["n_layers"], cfg["n_heads"], cfg["n_kv_heads"], cfg["vocab_size"], cfg["max_context"]); tm.lire_bin(ck, m); m.eval()
  L = cfg["n_layers"]; gros = {nom: np.zeros(L) for nom in NOMS}; hist = {nom: np.zeros((L, len(BORNES) - 1)) for nom in NOMS}; derniere = {}
  cotes = {nom: np.zeros((2, L, len(BORNES) - 1)) for nom in NOMS}      # with --sides: the negative and the positive values apart
  def note(nom:str, l:int, t:torch.Tensor):
    u = t.detach().reshape(-1).cpu().numpy(); v = np.abs(u)
    gros[nom][l] = max(gros[nom][l], float(v.max())); hist[nom][l] += np.histogram(np.log10(np.maximum(v, 1e-5)), bins=BORNES)[0]
    cotes[nom][:, l] += [np.histogram(np.log10(np.maximum(np.abs(u[u < 0]), 1e-5)), bins=BORNES)[0], np.histogram(np.log10(np.maximum(u[u > 0], 1e-5)), bins=BORNES)[0]]
  for l, layer in enumerate(m.layers):
    def crochet(nom:str, l:int):
      def f(mod, ent, sor): note(nom, l, sor); derniere[nom] = sor.detach()
      return f
    layer.attention.wo.register_forward_hook(crochet("a", l)); layer.feed_forward.w2.register_forward_hook(crochet("y", l))
  st = time.perf_counter()
  with torch.no_grad():
    for j in jetons:
      x = m.tok_embeddings(torch.from_numpy(j)[None]); note("X", 0, x)
      for l, layer in enumerate(m.layers):
        x = layer(x); note("x2", l, x); note("x1", l, x - derniere["y"])
        if l + 1 < L: note("X", l + 1, x)
  note("X", 0, m.tok_embeddings.weight)               # the first layer's input is the embedding: the whole table
  def bornes(nom:str, l:int) -> list[float]:
    if a.percentile >= 100: return [-float(gros[nom][l]), float(gros[nom][l])]
    if a.sides: return [-percentile(cotes[nom][0, l], a.percentile), percentile(cotes[nom][1, l], a.percentile)]
    p = percentile(hist[nom][l], a.percentile); return [-p, p]
  res = [{nom: bornes(nom, l) for nom in NOMS} for l in range(L)]
  out.write_text(json.dumps(res), encoding="utf-8")
  print(f"{ck.name}: {len(jetons)} passages of at most {a.longueur} tokens in {time.perf_counter() - st:.0f} s; percentile {a.percentile:g}"
        f"{' on each side' if a.sides else ''}; written {out}")
  for nom in NOMS: print(f"   {nom:3s} : " + " ".join(f"[{r[nom][0]:.3f}, {r[nom][1]:.3f}] (max {gros[nom][l]:.2f})" for l, r in enumerate(res)))
  if not a.corpus and len(jetons) < 50: print("few passages: the percentiles are rough; give a corpus of a few hundred passages with --corpus")
