# train a SentencePiece-compatible BPE tokenizer (llama2.c's tokenizer.bin AND Hugging Face's tokenizer.json) from text,
# .jsonl, or .json.gz files. The resulting tokenizer.bin and tokenizer.json agree token for token on every string, so what
# train\build_tokens.py encodes matches what llm_reborn.Tokenizer runs on the Coral stick.
#   .venv\Scripts\python train\train_tokenizer.py --input corpus.txt --out out_dir --vocab 8192
import argparse, gzip, json, pathlib, re, struct, sys, time
from tokenizers import Tokenizer, decoders, models, normalizers, pre_tokenizers, processors, trainers

SPECIALS = ["<unk>", "<s>", "</s>"] + [f"<0x{b:02X}>" for b in range(256)]
BOS = 1


def iter_texts(paths: list[pathlib.Path], field: str = "text", max_docs: int = 0, max_mb: float = 0.0):
  """yield clean documents from .txt, .jsonl, or .json.gz files (up to max_docs / max_mb when positive)"""
  n_docs, n_bytes, limit_bytes = 0, 0, int(max_mb * 1e6) if max_mb > 0 else 0
  for p in paths:
    suf = "".join(p.suffixes[-2:]).lower()
    if suf.endswith(".json.gz") or suf.endswith(".jsonl.gz"):
      with gzip.open(p, "rt", encoding="utf-8", errors="replace") as f:
        for line in f:
          if not line.strip(): continue
          try: d = json.loads(line)
          except json.JSONDecodeError: continue
          v = d.get(field) if isinstance(d, dict) else None
          if not isinstance(v, str) or not v.strip(): continue
          s = v.strip()
          yield s
          n_docs += 1; n_bytes += len(s.encode("utf-8"))
          if (max_docs and n_docs >= max_docs) or (limit_bytes and n_bytes >= limit_bytes): return
    elif p.suffix.lower() == ".jsonl":
      with p.open(encoding="utf-8-sig", errors="replace") as f:
        for line in f:
          if not line.strip(): continue
          try: d = json.loads(line)
          except json.JSONDecodeError: continue
          v = d.get(field) if isinstance(d, dict) else None
          if not isinstance(v, str) or not v.strip(): continue
          s = v.strip()
          yield s
          n_docs += 1; n_bytes += len(s.encode("utf-8"))
          if (max_docs and n_docs >= max_docs) or (limit_bytes and n_bytes >= limit_bytes): return
    else:
      for para in re.split(r"\n\s*\n", p.read_text(encoding="utf-8-sig", errors="replace")):
        s = para.strip().replace("\\n", "\n")
        if not s: continue
        yield s
        n_docs += 1; n_bytes += len(s.encode("utf-8"))
        if (max_docs and n_docs >= max_docs) or (limit_bytes and n_bytes >= limit_bytes): return


def build_tokenizer(texts, vocab_size: int = 8192, min_frequency: int = 2, limit_alphabet: int = 160) -> tuple[Tokenizer, list[bytes], list[float]]:
  """train a Llama-2-style byte-fallback BPE tokenizer and align its merges with score-based merging (llama2.c's run.c).
  Spaces stay at the start of tokens (Metaspace pre-tokenizer during training, matching Llama-2 & French decoding guides),
  rare Unicode chars fall back to <0x00>..<0xFF> via limit_alphabet, and digits stay single-char like Llama-2.
  Returns (hf_tokenizer, bin_pieces, bin_scores) with 100% identical tokenization between hf_tokenizer and tokenizer.bin."""
  if vocab_size < len(SPECIALS) + 64 or vocab_size > 65535:
    raise ValueError(f"vocab_size must be in [{len(SPECIALS) + 64}, 65535], got {vocab_size}")
  base = Tokenizer(models.BPE(unk_token="<unk>", byte_fallback=True, fuse_unk=True))
  # During training: split on spaces (keeping ▁ at token START), split newlines and digits so vocab slots go to real words.
  base.pre_tokenizer = pre_tokenizers.Sequence([
    pre_tokenizers.Split("\n", behavior="isolated"),
    pre_tokenizers.Split("\t", behavior="isolated"),
    pre_tokenizers.Metaspace(replacement="▁", prepend_scheme="always"),
    pre_tokenizers.Digits(individual_digits=True),
  ])
  init_alpha = ["▁"] + [chr(c) for c in range(33, 127)] + list("àâäæçéèêëîïôœùûüÿÀÂÄÆÇÉÈÊËÎÏÔŒÙÛÜŸ«»’‘–—…€\n\t")
  trainer = trainers.BpeTrainer(
    vocab_size=vocab_size,
    min_frequency=min_frequency,
    special_tokens=SPECIALS,
    initial_alphabet=init_alpha,
    limit_alphabet=max(limit_alphabet, len(set(init_alpha))),
    show_progress=False,
  )
  base.train_from_iterator(texts, trainer=trainer)
  raw_cfg = json.loads(base.to_str())
  vocab_dict: dict[str, int] = raw_cfg["model"]["vocab"]
  raw_merges = raw_cfg["model"]["merges"]
  # Normalize merges to (a, b) tuples (tokenizers >= 0.20 may store lists or space-joined strings).
  merges_ab: list[tuple[str, str]] = []
  for m in raw_merges:
    if isinstance(m, (list, tuple)): merges_ab.append((m[0], m[1]))
    else:
      a, b = m.split(" ", 1)
      merges_ab.append((a, b))

  # Ensure exact vocab size and dense 0..V-1 indexing.
  V = len(vocab_dict)
  id_to_tok = [""] * V
  for tok_str, idx in vocab_dict.items():
    id_to_tok[idx] = tok_str
  if id_to_tok[:3] != ["<unk>", "<s>", "</s>"]:
    raise RuntimeError(f"unexpected special token layout: {id_to_tok[:3]}")
  if "▁" not in vocab_dict:
    raise RuntimeError("missing metaspace token ▁ in trained vocabulary")

  # Assign a unique score per token: merged tokens get -rank (higher = merged earlier),
  # single-char tokens get a lower sentinel score so they are never preferred over real merges.
  merge_rank: dict[str, int] = {}
  for rank, (a, b) in enumerate(merges_ab):
    ab = a + b
    if ab in vocab_dict and ab not in merge_rank:
      merge_rank[ab] = rank
  scores = [0.0] * V
  for idx, tok_str in enumerate(id_to_tok):
    if idx < len(SPECIALS):
      scores[idx] = -1e9
    elif tok_str in merge_rank:
      scores[idx] = -float(merge_rank[tok_str] + 1)
    else:
      scores[idx] = -float(V + 10000 + idx)

  # Expand HF merges to EVERY pair (a, b) whose concatenation is a real (non-special) vocab token,
  # ordered strictly by descending score[a+b] (matching llama2.c / llm_reborn.Tokenizer greedy score merge).
  # Note: only tokens with len >= 2 can be formed by merging two non-empty vocab pieces.
  special_set = set(SPECIALS)
  real_tokens = [t for t in id_to_tok if t not in special_set]
  real_set = set(real_tokens)
  expanded_by_score: list[tuple[float, int, str, str]] = []
  for idx, tok_str in enumerate(id_to_tok):
    if idx < len(SPECIALS) or len(tok_str) < 2:
      continue
    sc = scores[idx]
    for cut in range(1, len(tok_str)):
      a, b = tok_str[:cut], tok_str[cut:]
      if a in real_set and b in real_set:
        expanded_by_score.append((-sc, idx, a, b))
  expanded_by_score.sort()
  aligned_merges = [(a, b) for _, _, a, b in expanded_by_score]

  # Rebuild the HF tokenizer with the exact aligned merges, normalizer, post-processor and decoder.
  aligned = Tokenizer(models.BPE(vocab=vocab_dict, merges=aligned_merges, unk_token="<unk>", byte_fallback=True, fuse_unk=True))
  aligned.normalizer = normalizers.Sequence([
    normalizers.Prepend("▁"),
    normalizers.Replace(" ", "▁"),
  ])
  aligned.post_processor = processors.TemplateProcessing(
    single="<s> $A",
    pair="<s> $A <s> $B",
    special_tokens=[("<s>", BOS)],
  )
  aligned.decoder = decoders.Sequence([
    decoders.Replace("▁", " "),
    decoders.ByteFallback(),
    decoders.Fuse(),
    decoders.Strip(" ", 1, 0),
  ])

  # Convert pieces to llama2.c tokenizer.bin format: replace ▁ with raw space byte b" ".
  bin_pieces: list[bytes] = []
  for idx, tok_str in enumerate(id_to_tok):
    if idx < len(SPECIALS):
      bin_pieces.append(tok_str.encode("utf-8"))
    else:
      bin_pieces.append(tok_str.replace("▁", " ").encode("utf-8"))
  return aligned, bin_pieces, scores


def write_tokenizer_bin(path: pathlib.Path, pieces: list[bytes], scores: list[float]):
  """write llama2.c tokenizer.bin: int32 max_token_length, then (float32 score, int32 len, bytes) per token"""
  max_len = max((len(p) for p in pieces), default=0)
  tmp = path.with_suffix(path.suffix + ".tmp")
  try:
    with tmp.open("wb") as f:
      f.write(struct.pack("i", max_len))
      for p, s in zip(pieces, scores):
        f.write(struct.pack("fi", float(s), len(p)))
        f.write(p)
    tmp.replace(path)
  except BaseException:
    tmp.unlink(missing_ok=True)
    raise


def save_tokenizer(out_dir: pathlib.Path, stem: str, hf_tok: Tokenizer, pieces: list[bytes], scores: list[float]) -> tuple[pathlib.Path, pathlib.Path]:
  out_dir.mkdir(parents=True, exist_ok=True)
  js_path = out_dir / f"{stem}.json"
  bin_path = out_dir / f"{stem}.bin"
  js_tmp = js_path.with_suffix(".json.tmp")
  hf_tok.save(str(js_tmp))
  js_tmp.replace(js_path)
  write_tokenizer_bin(bin_path, pieces, scores)
  return js_path, bin_path


def verify_agreement(hf_tok: Tokenizer, bin_path: pathlib.Path, samples: list[str]) -> tuple[int, int, int]:
  """verify llm_reborn.Tokenizer(bin_path) matches hf_tok bit-for-bit on every sample.
  Returns (encode_matches, decode_matches, total_tokens)."""
  here = pathlib.Path(__file__).resolve().parent.parent
  if str(here) not in sys.path: sys.path.insert(0, str(here))
  import llm_reborn as lr
  stick_tok = lr.Tokenizer(bin_path, hf_tok.get_vocab_size())
  enc_ok, dec_ok, total_toks = 0, 0, 0
  for s in samples:
    a = stick_tok.encode(s)
    b = [BOS] + hf_tok.encode(s, add_special_tokens=False).ids
    total_toks += len(a)
    if a == b: enc_ok += 1
    stick_tok.reset()
    rec = "".join(stick_tok.decode(p, t) for p, t in zip(a[:-1], a[1:])) + stick_tok.flush()
    if rec == s: dec_ok += 1
  return enc_ok, dec_ok, total_toks


if __name__ == "__main__":
  ap = argparse.ArgumentParser(description="train a llama2.c-compatible BPE tokenizer (tokenizer.json + tokenizer.bin)")
  ap.add_argument("--input", required=True, nargs="+", type=pathlib.Path, help=".txt, .jsonl, or .json.gz training files")
  ap.add_argument("--out", required=True, type=pathlib.Path, help="output directory")
  ap.add_argument("--stem", default="tokenizer", help="output file stem (<stem>.json and <stem>.bin)")
  ap.add_argument("--vocab", type=int, default=8192, help="vocabulary size (<= 65535; default 8192)")
  ap.add_argument("--min-freq", type=int, default=2, help="minimum pair frequency")
  ap.add_argument("--field", default="text", help="JSON field for .jsonl / .json.gz inputs")
  ap.add_argument("--max-docs", type=int, default=0, help="cap documents read (0: all)")
  ap.add_argument("--max-mb", type=float, default=100.0, help="cap UTF-8 megabytes read for training (0: all; default 100)")
  a = ap.parse_args()
  for s in (sys.stdout, sys.stderr):
    if hasattr(s, "reconfigure"): s.reconfigure(encoding="utf-8", errors="replace")
  st = time.perf_counter()
  texts = list(iter_texts(a.input, field=a.field, max_docs=a.max_docs, max_mb=a.max_mb))
  if not texts: sys.exit("no training text found")
  mb = sum(len(t.encode("utf-8")) for t in texts) / 1e6
  print(f"training BPE vocab={a.vocab} on {len(texts)} documents ({mb:.1f} MB)...", flush=True)
  hf_tok, pieces, scores = build_tokenizer(texts, vocab_size=a.vocab, min_frequency=a.min_freq)
  js_path, bin_path = save_tokenizer(a.out, a.stem, hf_tok, pieces, scores)
  checks = [
    "Il était une fois, dans un village tranquille, une petite fille qui aimait lire.",
    "Découvrez la sélection de bottines en cuir à 79,99 € — livraison gratuite dès 60 € !",
    "Où sont les échelles ? « Ici », répondit-il — sèchement.",
    "Tabs\tand\nnewlines   and  double spaces.",
    "œuf, cœur, âge, île, Être, naïve, 123,456, 🎉🥿",
    "Once upon a time, there was a little dragon.",
  ] + texts[:100]
  enc_ok, dec_ok, ntoks = verify_agreement(hf_tok, bin_path, checks)
  print(f"wrote {js_path} and {bin_path} ({len(pieces)} tokens) in {time.perf_counter() - st:.1f} s", flush=True)
  print(f"verification: encode {enc_ok}/{len(checks)}, round-trip decode {dec_ok}/{len(checks)} ({ntoks} tokens)", flush=True)
  if enc_ok != len(checks) or dec_ok != len(checks):
    sys.exit(f"MISMATCH between {js_path.name} and {bin_path.name}!")
