# token files for train\train_model.py, from text: every document becomes a unit that starts with BOS (1), so the model
# learns to end what it writes.
#   python train\build_tokens.py --tokenizer tokenizer.json --train train.txt --val val.txt --out a_folder
# A text file holds a document a paragraph (blank lines between them); a .jsonl file, a document a line in its "text" field
# (or the field given with --field). The tokenizer is the Llama-2 one, tokenizer.json (get_models.py brings it): it gives
# the same tokens as the stick's tokenizer.bin, so what is trained here runs there.
import argparse, json, pathlib, struct, sys, time
import numpy as np
from tokenizers import Tokenizer

MAGIC, BOS, VOCAB = 0xC0A1, 1, 32000

def documents(chemin:pathlib.Path, champ:str="text") -> list[str]:
  if chemin.suffix == ".jsonl":
    with chemin.open(encoding="utf-8") as f: return [d[champ].replace("\\n", "\n").strip() for d in map(json.loads, f) if d.get(champ) and str(d[champ]).strip()]
  return [p.strip().replace("\\n", "\n") for p in chemin.read_text(encoding="utf-8").split("\n\n") if p.strip()]

def convertir(tok:Tokenizer, docs:list[str], maximum:int) -> tuple[list[int], int]:
  jetons, trop = [], 0
  for enc in tok.encode_batch(docs, add_special_tokens=False):
    if len(enc.ids) > maximum: trop += 1; continue             # longer than the context: never produced whole
    jetons.append(BOS); jetons.extend(enc.ids)
  return jetons, trop

if __name__ == "__main__":
  ap = argparse.ArgumentParser(description="token files for train_model.py, from text")
  ap.add_argument("--tokenizer", required=True, type=pathlib.Path)
  ap.add_argument("--train", required=True, type=pathlib.Path)
  ap.add_argument("--val", type=pathlib.Path, default=None, help="a few per cent of the documents, kept out of training")
  ap.add_argument("--field", default="text", help="the field of a .jsonl line that holds the document")
  ap.add_argument("--out", required=True, type=pathlib.Path)
  ap.add_argument("--max-tokens", type=int, default=250, help="the most tokens a document may have (the context, minus a few)")
  a = ap.parse_args()
  st, tok = time.perf_counter(), Tokenizer.from_file(str(a.tokenizer))
  if len(tok.get_vocab()) != VOCAB: sys.exit(f"{a.tokenizer} has {len(tok.get_vocab())} tokens, the stick's tokenizer.bin {VOCAB}")
  a.out.mkdir(parents=True, exist_ok=True)
  for nom, chemin in (("train", a.train), ("val", a.val)):
    if chemin is None: continue
    docs = documents(chemin, a.field)
    jetons, trop = convertir(tok, docs, a.max_tokens)
    with (a.out / f"{nom}.bin").open("wb") as f:
      f.write(struct.pack("<3I", MAGIC, VOCAB, len(jetons))); f.write(np.array(jetons, np.uint16).tobytes())
    print(f"{nom}.bin: {len(docs)} documents, {len(jetons) / 1e6:.2f} M tokens ({trop} documents dropped as longer than {a.max_tokens} tokens)", flush=True)
    if nom == "train":                                           # what a checkpoint of these tokens may write on the stick (llm_reborn.tokens_next_to)
      (a.out / "used_tokens.txt").write_text("\n".join(map(str, np.unique(jetons).tolist())) + "\n")
      print(f"used_tokens.txt: {len(np.unique(jetons))} token ids used; copy it next to the checkpoint as <its name>.tokens.txt", flush=True)
  print(f"done in {time.perf_counter() - st:.1f} s", flush=True)
