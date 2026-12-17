# token files for train\train_model.py, from text: every document becomes a unit that starts with BOS (1), so the model
# learns to end what it writes.
#   python train\build_tokens.py --tokenizer tokenizer.json --train train.txt --val val.txt --out a_folder
# A text file holds a document a paragraph (blank lines between them); a .jsonl file, a document a line in its "text" field
# (or the field given with --field). The tokenizer is the Llama-2 one, tokenizer.json (get_models.py brings it): it gives
# the same tokens as the stick's tokenizer.bin, so what is trained here runs there.
import argparse, json, pathlib, re, struct, sys, time
import numpy as np
from tokenizers import Tokenizer

MAGIC, BOS, MAX_VOCAB = 0xC0A1, 1, 65535

def documents(chemin:pathlib.Path, champ:str="text") -> list[str]:
  if chemin.suffix == ".jsonl":
    out = []
    with chemin.open(encoding="utf-8-sig") as f:
      for line in f:
        if not line.strip(): continue
        d = json.loads(line)
        v = d.get(champ) if isinstance(d, dict) else None
        if isinstance(v, str) and v.strip(): out.append(v.strip())
    return out
  return [p.strip().replace("\\n", "\n") for p in re.split(r"\n\s*\n", chemin.read_text(encoding="utf-8-sig")) if p.strip()]

def convertir(tok:Tokenizer, docs:list[str], maximum:int) -> tuple[list[int], int]:
  enc_fn = getattr(tok, "encode_batch_fast", tok.encode_batch)
  jetons, trop = [], 0
  for i in range(0, len(docs), 8192):
    for enc in enc_fn(docs[i:i + 8192], add_special_tokens=False):
      ids = enc.ids
      if not ids or len(ids) > maximum: trop += 1; continue
      jetons.append(BOS); jetons.extend(ids)
  return jetons, trop

def _ecrire_flux(tok:Tokenizer, docs:list[str], maximum:int, dest:pathlib.Path, vocab:int) -> tuple[int, int, np.ndarray]:
  enc_fn = getattr(tok, "encode_batch_fast", tok.encode_batch)
  counts = np.zeros(vocab, np.int64)
  total, trop = 0, 0
  tmp = dest.with_suffix(dest.suffix + ".tmp")
  try:
    with tmp.open("wb") as f:
      f.write(struct.pack("<3I", MAGIC, vocab, 0))
      for i in range(0, len(docs), 8192):
        buf = []
        for enc in enc_fn(docs[i:i + 8192], add_special_tokens=False):
          ids = enc.ids
          if not ids or len(ids) > maximum: trop += 1; continue
          buf.append(BOS); buf.extend(ids)
        if not buf: continue
        arr = np.asarray(buf, np.uint16)
        total += arr.size
        if total >= (1 << 32): raise OverflowError(f"token count {total} exceeds uint32 header limit")
        counts += np.bincount(arr, minlength=vocab)
        f.write(arr.tobytes())
      if total == 0: raise ValueError(f"no valid documents produced for {dest.name}")
      f.seek(0)
      f.write(struct.pack("<3I", MAGIC, vocab, total))
    tmp.replace(dest)
  except BaseException:
    tmp.unlink(missing_ok=True)
    raise
  return total, trop, counts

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
  if not hasattr(tok, "encode_batch"): tok = tok.compile()   # tokenizers 1.0: Tokenizer builds, CompiledTokenizer encodes
  vocab = tok.get_vocab_size()
  if not (1 <= vocab <= MAX_VOCAB): sys.exit(f"{a.tokenizer} has {vocab} tokens, must be in 1..{MAX_VOCAB} (uint16)")
  a.out.mkdir(parents=True, exist_ok=True)
  for nom, chemin in (("train", a.train), ("val", a.val)):
    if chemin is None: continue
    docs = documents(chemin, a.field)
    total, trop, counts = _ecrire_flux(tok, docs, a.max_tokens, a.out / f"{nom}.bin", vocab)
    print(f"{nom}.bin: {len(docs)} documents, {total / 1e6:.2f} M tokens ({trop} documents dropped as empty or longer than {a.max_tokens} tokens)", flush=True)
    if nom == "train":                                           # what a checkpoint of these tokens may write on the stick (llm_reborn.tokens_next_to)
      used = np.flatnonzero(counts > 0).tolist()
      utmp = a.out / "used_tokens.txt.tmp"
      utmp.write_text("\n".join(map(str, used)) + "\n", encoding="utf-8"); utmp.replace(a.out / "used_tokens.txt")
      print(f"used_tokens.txt: {len(used)} token ids used; copy it next to the checkpoint as <its name>.tokens.txt", flush=True)
  print(f"done in {time.perf_counter() - st:.1f} s", flush=True)
