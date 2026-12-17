# The two batch paths give the same logits without a stick (MOCKCORAL=1: the chip's programs run as their numpy references):
# the lean path (llm_reborn.FusedNumpy, the glue in numpy) and tinygrad's steps (the glue in its kernels): the same programs,
# the same quantization. Token by token from the first position, so that both conversation memories fill alike.
# The last line says the largest gap of the logits; the exit code is 1 above 0.05.
#   MOCKCORAL=1 .venv\Scripts\python bench\paths_agree.py [batch size, 4] [positions, 24]
import os, pathlib, sys
if not os.getenv("MOCKCORAL"): os.environ["MOCKCORAL"] = "1"
HERE = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(HERE)); sys.path.append(str(HERE / "tinycoral" / "tinygrad-src"))   # last: an installed tinygrad carries ops_coral (coral.install)
import numpy as np

if __name__ == "__main__":
  for s in (sys.stdout, sys.stderr):
    if hasattr(s, "reconfigure"): s.reconfigure(encoding="utf-8", errors="replace")
  import llm_reborn as lr
  B, N = (int(sys.argv[1]) if len(sys.argv) > 1 else 4), (int(sys.argv[2]) if len(sys.argv) > 2 else 24)
  if B < 1 or N < 1: sys.exit("batch size and positions must be >= 1")
  ck = HERE / "tinycoral" / "models" / "stories15M.bin"
  lm = lr.TinyLM(ck, tokenizer=HERE / "tinycoral" / "models" / "tokenizer.bin", name="check", tokens=False, layers=False)   # lean: FusedNumpy
  lean, _ = lm._batch(B)
  from tinygrad import Tensor, Variable, nn, TinyJit
  ranges = lm.ranges or lr.calibrate(lm.path_file, lm.cfg, lm.w, lm.tok, lm.calib_text)
  m = lr.build(lm.cfg, lm.w, nn.Linear, jit=False); lr.quantize(m, lm.cfg, lm.w, ranges, "fused", False)
  tg = TinyJit(lambda t, pos: m.forward(t, pos, float("nan"), 0, 0.8, 0.0, 0.0).realize())
  # Distinct sequences across all B rows (starting with BOS) so inter-row KV / batch indexing bugs are caught.
  parts = [p.strip() for p in lr.CALIB.split("|") if p.strip()]
  base_texts = parts + [
    "Once upon a time there was a little girl named Lily. She loved to play outside in the sunny park every morning with her friends.",
    "One sunny day a happy bird sang a sweet song on the window. The baby smiled and clapped her tiny hands with joy.",
  ]
  seqs = [lm.tok.encode(base_texts[i % len(base_texts)])[:N] for i in range(B)]
  P = min(N, min(len(s) for s in seqs))
  ecarts, memes = [], []
  for p in range(P):
    x = np.array([[seqs[i][p]] for i in range(B)], np.int32)
    a = lean(x, p).astype(np.float64)                                  # [B, 1, V]
    b = tg(Tensor(x), Variable("start_pos", 0, lm.max_context - 1).bind(p)).numpy().astype(np.float64)
    ecarts.append(float(np.abs(a - b).max()))
    memes.extend(int(a[i, 0].argmax() == b[i, 0].argmax()) for i in range(B))
  ecart = max(ecarts)
  print(f"batch of {B}, {P} positions (all {B} distinct rows): largest gap of the logits {ecart:.4f} (median {np.median(ecarts):.4f}), same most likely token {100 * np.mean(memes):.0f} %")
  sys.exit(0 if ecart < 0.05 else 1)
