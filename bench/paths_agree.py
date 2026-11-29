# The two batch paths give the same logits without a stick (MOCKCORAL=1: the chip's programs run as their numpy references):
# the lean path (llm_reborn.FusedNumpy, the glue in numpy) and tinygrad's steps (the glue in its kernels): the same programs,
# the same quantization. Token by token from the first position, so that both conversation memories fill alike.
# The last line says the largest gap of the logits; the exit code is 1 above 0.05.
#   MOCKCORAL=1 .venv\Scripts\python bench\paths_agree.py [batch size, 4] [positions, 24]
import os, pathlib, sys, time
if not os.getenv("MOCKCORAL"): os.environ["MOCKCORAL"] = "1"
HERE = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE / "tinycoral" / "tinygrad-src"))
import numpy as np

if __name__ == "__main__":
  for s in (sys.stdout, sys.stderr): s.reconfigure(encoding="utf-8", errors="replace")
  import llm_reborn as lr
  B, N = (int(sys.argv[1]) if len(sys.argv) > 1 else 4), (int(sys.argv[2]) if len(sys.argv) > 2 else 24)
  ck = HERE / "tinycoral" / "models" / "stories15M.bin"
  lm = lr.TinyLM(ck, tokenizer=HERE / "tinycoral" / "models" / "tokenizer.bin", name="check")   # lean: FusedNumpy is its batch path
  lean, _ = lm._batch(B)
  from tinygrad import Tensor, Variable, nn, TinyJit
  ranges = lm.ranges or lr.calibrate(lm.path_file, lm.cfg, lm.w, lm.tok, lm.calib_text)
  m = lr.build(lm.cfg, lm.w, nn.Linear, jit=False); lr.quantize(m, lm.cfg, lm.w, ranges, "fused", False)
  tg = TinyJit(lambda t, pos: m.forward(t, pos, float("nan"), 0, 0.8, 0.0, 0.0).realize())
  u = np.array(lm.tok.encode(lr.CALIB.split("|")[0][:120])[1:N + 1], np.int32)               # a public TinyStories text
  ecarts, memes = [], []
  for p in range(len(u)):
    x = np.repeat(u[p:p + 1][None, :], B, 0).astype(np.int32)
    a = lean(x, p)[0].astype(np.float64)
    b = tg(Tensor(x), Variable("start_pos", 0, lm.max_context - 1).bind(p)).numpy()[0].astype(np.float64)
    ecarts.append(float(np.abs(a - b).max())); memes.append(int(a[0].argmax() == b[0].argmax()))
  ecart = max(ecarts)
  print(f"batch of {B}, {len(u)} positions: largest gap of the logits {ecart:.4f} (median {np.median(ecarts):.4f}), same most likely token {100 * np.mean(memes):.0f} %")
  sys.exit(0 if ecart < 0.05 else 1)
