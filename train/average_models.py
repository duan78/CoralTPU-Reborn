# the average of several llama2.c checkpoints of the same shape: what the last steps of a training wandered around,
# averaged. Often a little better than the last step alone: measure it on your validation set before keeping it.
#   .venv\Scripts\python train\average_models.py average.bin dernier_09000.bin dernier_09250.bin ...
# The last checkpoints come from train_model.py --garde-derniers N.
import pathlib, struct, sys
import numpy as np

if __name__ == "__main__":
  if len(sys.argv) < 4:
    sys.exit("usage: average_models.py OUT.bin IN.bin IN.bin ...  (checkpoints of the same shape)")
  out, sources = pathlib.Path(sys.argv[1]), [pathlib.Path(p) for p in sys.argv[2:]]
  raws = [p.read_bytes() for p in sources]
  entete = raws[0][:28]
  if any(raw[:28] != entete for raw in raws[1:]) or len({len(r) for r in raws}) != 1:
    sys.exit("these checkpoints do not have the same header or the same size")
  moyenne = np.mean([np.frombuffer(raw, np.float32, offset=28) for raw in raws], axis=0, dtype=np.float64).astype(np.float32)
  with out.open("wb") as f:
    f.write(entete); f.write(moyenne.tobytes())
  dim, hidden, layers, heads, kv, vocab, seq_len = struct.unpack("7i", entete)
  print(f"{out} : the average of {len(sources)} checkpoints ({dim} dimensions, {layers} layers, vocabulary of {abs(vocab)}), "
        f"{out.stat().st_size} bytes, from {sources[0].name} to {sources[-1].name}")
