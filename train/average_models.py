# the average of several llama2.c checkpoints of the same shape: what the last steps of a training wandered around,
# averaged. Often a little better than the last step alone: measure it on your validation set before keeping it.
#   .venv\Scripts\python train\average_models.py average.bin dernier_09000.bin dernier_09250.bin ...
# The last checkpoints come from train_model.py --garde-derniers N.
import pathlib, struct, sys
import numpy as np
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import train_model as tm

if __name__ == "__main__":
  if len(sys.argv) < 4:
    sys.exit("usage: average_models.py OUT.bin IN.bin IN.bin ...  (checkpoints of the same shape)")
  out, sources = pathlib.Path(sys.argv[1]), [pathlib.Path(p) for p in sys.argv[2:]]
  first = sources[0].read_bytes()
  if len(first) < 28: sys.exit(f"{sources[0]}: truncated header ({len(first)} bytes)")
  entete = first[:28]
  dim, hidden, layers, heads, kv, vocab, seq_len = struct.unpack("7i", entete)
  plan = tm.plan_llama2c(dim, hidden, layers, kv, heads, vocab, seq_len)
  attendu = 28 + 4 * sum(int(np.prod(f)) for _, f in plan)
  if len(first) != attendu: sys.exit(f"{sources[0]}: {len(first)} bytes, expected {attendu} for header")
  w0 = np.frombuffer(first, np.float32, offset=28)
  if not np.isfinite(w0).all(): sys.exit(f"{sources[0]}: contains NaN or Inf")
  somme = w0.astype(np.float64)
  for src in sources[1:]:
    raw = src.read_bytes()
    if len(raw) != attendu or raw[:28] != entete:
      sys.exit(f"{src}: header or size does not match {sources[0]}")
    w = np.frombuffer(raw, np.float32, offset=28)
    if not np.isfinite(w).all(): sys.exit(f"{src}: contains NaN or Inf")
    somme += w
  moyenne = (somme / len(sources)).astype(np.float32)
  tmp = out.with_suffix(out.suffix + ".tmp")
  try:
    with tmp.open("wb") as f:
      f.write(entete); f.write(moyenne.tobytes())
    tmp.replace(out)
  except BaseException:
    tmp.unlink(missing_ok=True)
    raise
  print(f"{out} : the average of {len(sources)} checkpoints ({dim} dimensions, {layers} layers, vocabulary of {abs(vocab)}), "
        f"{out.stat().st_size} bytes, from {sources[0].name} to {sources[-1].name}")
  sidecars = [s for s in ("ranges.json", "res.json", "layers", "tokens.txt", "calib.txt") if sources[0].with_name(f"{sources[0].stem}.{s}").is_file()]
  if sidecars: print(f"  note: sidecar files next to {sources[0].name} ({', '.join(sidecars)}) were not copied automatically")
