# the conversation's memory kept on the chip (attention.keep_kv, layer.gen_model, stories_chip.Chip(keep=True)), on the stick.
# A tile's narrow memory keeps its contents between two programs (bench\narrow_keep.py), so the K and V rows a call writes can be
# the next call's: one block per layer at addresses that do not move with the number of positions, and x, cos and sin as the only
# inputs. Measured on 3 December 2026: identical outputs on 256 positions; 5.20 -> 4.26 ms a call on average, 8.34 -> 5.71 at the last.
#   python bench\kv_keep.py raw N [model]     the whole model's program at every position 1..N, both ways, on the same inputs (x drawn
#                                            at random with one seed, cos and sin of the position): x_out and every k'|v must be equal
#   python bench\kv_keep.py story N [model]   TinyLM (the chip path) writing up to N tokens, both ways: same text, tokens/s, words/s
# The two ways run in two processes: the programs differ from their generation on.
import json, os, pathlib, subprocess, sys, time
HERE = pathlib.Path(__file__).resolve().parent.parent
TMP = pathlib.Path(os.environ.get("TEMP", "/tmp")) / "coral_kv_keep"

def raw(mode:str, N:int):
  sys.path.insert(0, str(HERE / "tinycoral" / "test"))
  import numpy as np
  from coral.runtime import run_executable
  from coral.codegen import layer as LY, attention as A
  from coral.tpu import runner
  A.keep_kv(mode == "keep")
  cfg, w = LY.load_checkpoint()
  rec = LY.Ranges(); fm = LY.FloatModel(w, rec)                  # a quick calibration (test_codegen_layer.calib_small)
  for p, t in enumerate([1, 403, 2501, 727, 931, 278, 263, 931, 2041, 4086, 278, 1034, 29889]): fm.hidden(t, p)
  q = LY.quants_from(w, rec)[:6]
  L, pl = 6, LY.plan(6)
  t0 = time.perf_counter()
  progs = {P: LY.gen_model(P, q, pl, local=True) for P in range(1, N + 1)}
  exes = {P: LY.model_executables(pc, bss, io)[1] for P, (pc, bss, io) in progs.items()}
  print(f"[{mode}] {N} programs in {time.perf_counter() - t0:.1f} s; bytes sent to the stick at P=2: {sum(n for _, n in progs[2][2]['inputs'])}, "
        f"at P={N}: {sum(n for _, n in progs[N][2]['inputs'])}", flush=True)
  tpu = runner().tpu
  run_executable(tpu, LY.model_executables(*progs[1])[0], parameters=LY.model_params(LY.quant_weights(w, q), q))
  rng = np.random.default_rng(7)
  xs = [rng.integers(0, 256, 288, dtype=np.uint8) for _ in range(N)]
  Kh, Vh = np.zeros((L, 6, 256, 48), np.uint8), np.zeros((L, 6, 256, 48), np.uint8)
  X, KV, T = np.zeros((N, 288), np.uint8), np.zeros((N, L, 576), np.uint8), np.zeros(N)
  for pos in range(N):
    P = pos + 1
    cos, sin = LY.rope_inputs(pos, q[0])
    Ks = [Kh[l, :, :pos].transpose(1, 0, 2).reshape(pos, 288) if pos else None for l in range(L)]     # the way it was before: the
    Vs = [Vh[l, :, :pos].transpose(1, 0, 2).reshape(pos, 288) if pos else None for l in range(L)]     # whole memory at every call
    buf = LY.model_inputs(xs[pos], cos, sin, None if mode == "keep" else Ks, None if mode == "keep" else Vs)
    t0 = time.perf_counter()
    X[pos], KV[pos] = LY.model_outputs(run_executable(tpu, exes[P], buf), L)
    T[pos] = (time.perf_counter() - t0) * 1e3
    Kh[:, :, pos], Vh[:, :, pos] = KV[pos, :, :288].reshape(L, 6, 48), KV[pos, :, 288:].reshape(L, 6, 48)
  np.savez(TMP / f"raw_{mode}_{N}.npz", X=X, KV=KV, T=T)
  print(f"[{mode}] {T.mean():.2f} ms a call on average, {T[:8].mean():.2f} over the first 8 positions, {T[-1]:.2f} at P={N}", flush=True)

def story(mode:str, N:int, model:str):
  sys.path.insert(0, str(HERE))
  import llm_reborn as lr
  prompt = "Once upon a time, there was a little girl named Lily. She loved to play outside in the sunshine."
  lm = lr.TinyLM(model, path="chip", keep=(mode == "keep"))
  pieces, t0 = [], None
  for piece in lm.stream(prompt, N, temperature=0.0):
    if t0 is None: t0 = time.perf_counter()                        # after the prompt: what the reader waits for
    pieces.append(piece)
  text, dt = "".join(pieces), time.perf_counter() - t0
  r = dict(text=text, tokens=lm.last["tokens"], tok_s=lm.last["tok_s"], words=len(text.split()), words_s=len(text.split()) / dt)
  (TMP / f"story_{mode}.json").write_text(json.dumps(r, indent=1), encoding="utf-8")
  print(f"[{mode}] {r['tokens']} tokens: {r['tok_s']:.0f} tokens/s, {r['words_s']:.0f} words/s", flush=True)

if __name__ == "__main__":
  TMP.mkdir(exist_ok=True)
  if sys.argv[1:2] == ["--child"]:
    what, mode, N = sys.argv[2], sys.argv[3], int(sys.argv[4])
    (raw if what == "raw" else story)(mode, N, *(sys.argv[5:6] or ["tinystories15m"] if what == "story" else []))
    sys.exit(0)
  what, N = sys.argv[1], int(sys.argv[2])
  extra = sys.argv[3:4] if what == "story" else []
  for mode in ("normal", "keep"):
    r = subprocess.run([sys.executable, "-X", "utf8", __file__, "--child", what, mode, str(N), *extra], cwd=HERE)
    if r.returncode != 0: sys.exit(f"the {mode} way failed")
  if what == "raw":
    import numpy as np
    a, b = np.load(TMP / f"raw_normal_{N}.npz"), np.load(TMP / f"raw_keep_{N}.npz")
    dx, dk = int((a["X"] != b["X"]).sum()), int((a["KV"] != b["KV"]).sum())
    print(f"x_out differing bytes: {dx}, k'|v differing bytes: {dk} on {N} positions")
    print(f"{'IDENTICAL' if not dx and not dk else 'DIFFERENT'}: {a['T'].mean():.2f} -> {b['T'].mean():.2f} ms a call on average, "
          f"{a['T'][-1]:.2f} -> {b['T'][-1]:.2f} ms at the last position")
  else:
    a, b = (json.loads((TMP / f"story_{m}.json").read_text(encoding="utf-8")) for m in ("normal", "keep"))
    print(f"same text: {a['text'] == b['text']}; {a['tok_s']:.0f} -> {b['tok_s']:.0f} tokens/s, {a['words_s']:.0f} -> {b['words_s']:.0f} words/s "
          f"on {a['tokens']} tokens ({a['words']} words)")
