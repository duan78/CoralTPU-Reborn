# the tokens a token file uses (train\build_tokens.py's format): the list a checkpoint keeps next to it (<stem>.tokens.txt), so
# that on the stick its classifier computes the logits of those only (llm_reborn.tokens_next_to). A corpus of one domain uses a
# third of the Llama-2 vocabulary: three times fewer weights to read at every step, and a token of another language can no longer
# come out. The cost: a token never seen in training can no longer be predicted either (on a private French corpus: 0.006 % of
# the held-out pages' tokens, 0.0007 nats).
#   python train\used_tokens.py donnees\train.bin > mon-modele\model.tokens.txt
#   python train\used_tokens.py donnees\train.bin --min 3     # only the tokens seen three times or more (the singletons go)
import argparse, pathlib, sys
import numpy as np
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import train_model as tm

if __name__ == "__main__":
  ap = argparse.ArgumentParser(description="the token ids a token file uses, one a line")
  ap.add_argument("tokens", type=pathlib.Path, help="train.bin (build_tokens.py's format)")
  ap.add_argument("--min", type=int, default=1, help="keep the tokens seen at least this many times")
  ap.add_argument("--out", type=pathlib.Path, default=None, help="write UTF-8 file atomically instead of stdout (avoids PowerShell UTF-16 redirection)")
  a = ap.parse_args()
  if a.min < 1: sys.exit("--min must be >= 1")
  jetons, vocab = tm.lire_jetons(a.tokens)
  if len(jetons) == 0: sys.exit(f"{a.tokens.name}: empty token file")
  comptes = np.bincount(jetons, minlength=vocab)[:vocab]
  gardes = np.flatnonzero(comptes >= a.min)
  # Always keep END/BOS (1) so TinyLM can terminate generation even when --min exceeds document count.
  if tm.BOS not in gardes and tm.BOS < vocab: gardes = np.sort(np.append(gardes, tm.BOS))
  text = "\n".join(map(str, gardes.tolist())) + "\n"
  if a.out is not None:
    tmp = a.out.with_suffix(a.out.suffix + ".tmp")
    tmp.write_text(text, encoding="utf-8"); tmp.replace(a.out)
  else:
    sys.stdout.write(text)
  print(f"{a.tokens.name}: {len(jetons) / 1e6:.1f} M tokens, {int((comptes > 0).sum())} distinct, {len(gardes)} kept (seen {a.min} times or more), "
        f"{100 * comptes[gardes].sum() / max(1, comptes.sum()):.4f} % of the corpus's tokens covered", file=sys.stderr)
