# build train.bin / val.bin (and val_passages.txt / used_tokens.txt) from an open Hugging Face parquet dataset
# (e.g. HuggingFaceFW/fineweb-2 fra_Latn, or btecsec/tinystories-fr) or from a local .txt/.jsonl/.json.gz file.
# Streams parquet row-groups so a multi-GB shard uses minimal RAM and stops as soon as --target-tokens is reached.
#   python train\prepare_hf_corpus.py --tokenizer tok.json --hf-dataset btecsec/tinystories-fr \
#       --hf-file data/train-00000-of-00001.parquet --val-fraction 0.05 --out data_ts_fr
import argparse, gzip, json, pathlib, re, struct, sys, time
import numpy as np
from tokenizers import Tokenizer

MAGIC, BOS, MAX_VOCAB = 0xC0A1, 1, 65535


def _iter_parquet(path: pathlib.Path, field: str, min_lang_score: float):
  import pyarrow.parquet as pq
  pf = pq.ParquetFile(str(path))
  cols = [field]
  has_score = min_lang_score > 0 and "language_score" in pf.schema.names
  if has_score: cols.append("language_score")
  for rg in range(pf.num_row_groups):
    tbl = pf.read_row_group(rg, columns=cols)
    texts = tbl[field].to_pylist()
    scores = tbl["language_score"].to_pylist() if has_score else None
    for idx, t in enumerate(texts):
      if not isinstance(t, str): continue
      if scores is not None and (scores[idx] is None or float(scores[idx]) < min_lang_score): continue
      s = t.strip()
      if s: yield s


def _iter_local(path: pathlib.Path, field: str):
  suf = "".join(path.suffixes[-2:]).lower()
  if suf.endswith(".json.gz") or suf.endswith(".jsonl.gz"):
    with gzip.open(path, "rt", encoding="utf-8", errors="replace") as f:
      for line in f:
        if not line.strip(): continue
        try: d = json.loads(line)
        except json.JSONDecodeError: continue
        v = d.get(field) if isinstance(d, dict) else None
        if isinstance(v, str) and v.strip(): yield v.strip()
  elif path.suffix.lower() == ".jsonl":
    with path.open(encoding="utf-8-sig", errors="replace") as f:
      for line in f:
        if not line.strip(): continue
        try: d = json.loads(line)
        except json.JSONDecodeError: continue
        v = d.get(field) if isinstance(d, dict) else None
        if isinstance(v, str) and v.strip(): yield v.strip()
  else:
    for p in re.split(r"\n\s*\n", path.read_text(encoding="utf-8-sig", errors="replace")):
      s = p.strip().replace("\\n", "\n")
      if s: yield s


def _chunk_text(text: str, max_chars: int) -> list[str]:
  """split a long article into clean paragraph/sentence chunks <= max_chars so we don't drop long web documents"""
  if len(text) <= max_chars: return [text]
  out, cur = [], []
  cur_len = 0
  for para in re.split(r"\n+", text):
    para = para.strip()
    if not para: continue
    if len(para) > max_chars:
      if cur:
        out.append("\n".join(cur)); cur, cur_len = [], 0
      # Split long paragraph by sentence boundary when possible.
      sents = re.split(r"(?<=[.!?…])\s+", para)
      sbuf, slen = [], 0
      for s in sents:
        if slen + len(s) + 1 > max_chars and sbuf:
          out.append(" ".join(sbuf)); sbuf, slen = [], 0
        if len(s) <= max_chars:
          sbuf.append(s); slen += len(s) + 1
        else:
          out.append(s[:max_chars])
      if sbuf: out.append(" ".join(sbuf))
      continue
    if cur_len + len(para) + 1 > max_chars and cur:
      out.append("\n".join(cur)); cur, cur_len = [], 0
    cur.append(para); cur_len += len(para) + 1
  if cur: out.append("\n".join(cur))
  return out


def _write_tokens_stream(tok: Tokenizer, doc_iter, dst: pathlib.Path, vocab: int, max_tokens: int,
                         target_tokens: int = 0, min_chars: int = 40, chunk_chars: int = 0,
                         passages_out: pathlib.Path | None = None, max_passages: int = 300) -> tuple[int, int, np.ndarray]:
  enc_fn = getattr(tok, "encode_batch_fast", tok.encode_batch)
  counts = np.zeros(vocab, np.int64)
  total, n_docs = 0, 0
  kept_passages: list[str] = []
  short_passages: list[str] = []
  tmp = dst.with_suffix(dst.suffix + ".tmp")
  batch: list[str] = []

  def flush_batch(f):
    nonlocal total, n_docs
    if not batch: return False
    buf = []
    for text, enc in zip(batch, enc_fn(batch, add_special_tokens=False)):
      ids = enc.ids
      if not ids: continue
      if len(ids) > max_tokens:
        if chunk_chars > 0: ids = ids[:max_tokens]
        else: continue
      buf.append(BOS); buf.extend(ids); n_docs += 1
      if passages_out is not None:
        if len(kept_passages) < max_passages and len(ids) >= 32:
          kept_passages.append(text.replace("\n\n", "\n").strip())
        elif not kept_passages and len(short_passages) < max_passages and len(ids) >= 8:
          short_passages.append(text.replace("\n\n", "\n").strip())
      if target_tokens > 0 and total + len(buf) >= target_tokens:
        break
    batch.clear()
    if not buf: return False
    arr = np.asarray(buf, np.uint16)
    total += arr.size
    if total >= (1 << 32): raise OverflowError(f"token count {total} exceeds uint32 header limit")
    counts[:] += np.bincount(arr, minlength=vocab)
    f.write(arr.tobytes())
    return target_tokens > 0 and total >= target_tokens

  dst.parent.mkdir(parents=True, exist_ok=True)
  try:
    with tmp.open("wb") as f:
      f.write(struct.pack("<3I", MAGIC, vocab, 0))
      for raw in doc_iter:
        if len(raw) < min_chars: continue
        pieces = _chunk_text(raw, chunk_chars) if chunk_chars > 0 else [raw]
        for p in pieces:
          if len(p) < min_chars: continue
          batch.append(p)
          if len(batch) >= 4096:
            if flush_batch(f): break
        if target_tokens > 0 and total >= target_tokens: break
      if batch and not (target_tokens > 0 and total >= target_tokens):
        flush_batch(f)
      if total == 0: raise ValueError(f"no valid documents produced for {dst.name}")
      f.seek(0)
      f.write(struct.pack("<3I", MAGIC, vocab, total))
    tmp.replace(dst)
  except BaseException:
    tmp.unlink(missing_ok=True)
    raise
  chosen_passages = kept_passages or short_passages
  if passages_out is not None and chosen_passages:
    ptmp = passages_out.with_suffix(passages_out.suffix + ".tmp")
    ptmp.write_text("\n\n".join(chosen_passages) + "\n", encoding="utf-8")
    ptmp.replace(passages_out)
  return total, n_docs, counts


def _resolve_source(hf_dataset: str | None, hf_file: str | None, local_file: pathlib.Path | None) -> tuple[pathlib.Path, bool]:
  if local_file is not None:
    return local_file, local_file.suffix.lower() == ".parquet"
  if not (hf_dataset and hf_file):
    raise ValueError("pass either --local-file or both --hf-dataset and --hf-file")
  from huggingface_hub import hf_hub_download
  p = pathlib.Path(hf_hub_download(hf_dataset, hf_file, repo_type="dataset"))
  return p, p.suffix.lower() == ".parquet"


def main():
  ap = argparse.ArgumentParser(description="prepare train.bin / val.bin from HF parquet or local text/jsonl")
  ap.add_argument("--tokenizer", required=True, type=pathlib.Path)
  ap.add_argument("--out", required=True, type=pathlib.Path)
  ap.add_argument("--hf-dataset", default=None)
  ap.add_argument("--hf-file", default=None)
  ap.add_argument("--hf-val-file", default=None, help="optional separate HF parquet file for val.bin")
  ap.add_argument("--local-file", type=pathlib.Path, default=None)
  ap.add_argument("--local-val-file", type=pathlib.Path, default=None)
  ap.add_argument("--field", default="text")
  ap.add_argument("--min-lang-score", type=float, default=0.0, help="filter language_score >= value when column exists")
  ap.add_argument("--min-chars", type=int, default=40)
  ap.add_argument("--max-tokens", type=int, default=250)
  ap.add_argument("--chunk-chars", type=int, default=0, help="when > 0, split long articles into chunks of ~this many chars")
  ap.add_argument("--target-tokens", type=float, default=0, help="stop train.bin after this many tokens (0: all)")
  ap.add_argument("--val-tokens", type=float, default=2e6, help="stop val.bin after this many tokens (when separate val file)")
  ap.add_argument("--val-fraction", type=float, default=0.05, help="held-out doc fraction when no separate val file is given")
  a = ap.parse_args()
  for s in (sys.stdout, sys.stderr):
    if hasattr(s, "reconfigure"): s.reconfigure(encoding="utf-8", errors="replace")
  st = time.perf_counter()
  tok = Tokenizer.from_file(str(a.tokenizer))
  if not hasattr(tok, "encode_batch"): tok = tok.compile()   # tokenizers 1.0: Tokenizer builds, CompiledTokenizer encodes
  vocab = tok.get_vocab_size()
  if not (1 <= vocab <= MAX_VOCAB): sys.exit(f"vocab {vocab} out of uint16 range")
  a.out.mkdir(parents=True, exist_ok=True)

  src_path, is_pq = _resolve_source(a.hf_dataset, a.hf_file, a.local_file)
  has_sep_val = bool(a.hf_val_file or a.local_val_file)
  if has_sep_val:
    val_path, val_pq = _resolve_source(a.hf_dataset, a.hf_val_file, a.local_val_file)
    tr_iter = _iter_parquet(src_path, a.field, a.min_lang_score) if is_pq else _iter_local(src_path, a.field)
    va_iter = _iter_parquet(val_path, a.field, a.min_lang_score) if val_pq else _iter_local(val_path, a.field)
    n_tr, d_tr, counts = _write_tokens_stream(tok, tr_iter, a.out / "train.bin", vocab, a.max_tokens,
                                              int(a.target_tokens), a.min_chars, a.chunk_chars)
    n_va, d_va, _ = _write_tokens_stream(tok, va_iter, a.out / "val.bin", vocab, a.max_tokens,
                                         int(a.val_tokens), a.min_chars, a.chunk_chars,
                                         passages_out=a.out / "val_passages.txt")
  else:
    # Single-file split: deterministic modulo split (e.g. 1 in 20 docs to val) so we still stream cleanly.
    stride = max(2, int(round(1.0 / max(1e-4, a.val_fraction))))
    docs_all = list(_iter_parquet(src_path, a.field, a.min_lang_score) if is_pq else _iter_local(src_path, a.field))
    val_docs = [d for i, d in enumerate(docs_all) if i % stride == 0]
    tr_docs = [d for i, d in enumerate(docs_all) if i % stride != 0]
    n_tr, d_tr, counts = _write_tokens_stream(tok, iter(tr_docs), a.out / "train.bin", vocab, a.max_tokens,
                                              int(a.target_tokens), a.min_chars, a.chunk_chars)
    n_va, d_va, _ = _write_tokens_stream(tok, iter(val_docs), a.out / "val.bin", vocab, a.max_tokens,
                                         0, a.min_chars, a.chunk_chars, passages_out=a.out / "val_passages.txt")

  used = np.flatnonzero(counts > 0).tolist()
  utmp = a.out / "used_tokens.txt.tmp"
  utmp.write_text("\n".join(map(str, used)) + "\n", encoding="utf-8"); utmp.replace(a.out / "used_tokens.txt")
  print(f"train.bin: {d_tr} docs, {n_tr / 1e6:.2f} M tok ; val.bin: {d_va} docs, {n_va / 1e6:.2f} M tok ; used: {len(used)}/{vocab} ; {time.perf_counter() - st:.1f} s", flush=True)


if __name__ == "__main__":
  main()
