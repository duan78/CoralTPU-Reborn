# The attention's scalar-core softmax on the stick: softmax_words (two scores in flight, the slots of a bundle full) against
# softmax_words_seq (edgetpu_compiler's sequence), on random q, K, V. What bench/scalar_cost.py measured makes it possible.
# Measured on the stick, 4 December 2026: the same p at every P from 1 to 256 (Gaussian and uniform q, K, V); one softmax at
# P = 256: 323.5 -> 98.5 us (51 -> 15 bundles a score, about 4.2 ns a bundle), at P = 64: 86.2 -> 29.7, at P = 16: 26.5 -> 11.2; the
# whole attention program with o to the host: 1286 -> 1065 us at P = 256 (its 147 KB of inputs are most of it), 472 -> 440 at 64,
# 344 -> 299 at 16, o the same. The p.V MUL reads p from the low byte of its word as well as from 4 copies.
# On the whole model (section model, each in a process of its own): the same outputs on 256 positions and the same 172-token
# text; a call 4.29 -> 3.67 ms on average, 5.58 -> 4.36 over the last 32 positions; the story 273 -> 284 tokens/s and 198 -> 206
# words/s (medians of 5 alternating runs); a token of it: the call 2.64 -> 2.35 ms, the host 0.85 ms, the rest 0.06.
#   python bench\scalar_cost3.py words          the p words of both (the program up to its softmax), at many P: the same ?
#   python bench\scalar_cost3.py time           one softmax at P = 16, 64, 256: the slope of 40 in a row in the program
#   python bench\scalar_cost3.py whole          the whole attention program at P = 16, 64, 256: o the same, and the time
#   python bench\scalar_cost3.py unit           unk_3 of the special unit: 4096 values, does it change the answer
#   python bench\scalar_cost3.py count          no stick: a score's bundles in each sequence, counted on the words
#   python bench\scalar_cost3.py model N [S] [only]   the whole model: both softmaxes, each in a process of its own (bench/kv_keep's raw
#                                               at every position 1..N, then its story of up to S tokens): the same outputs and
#                                               text, and the time; only = "in flight" or "seq": just that one
#   python bench\scalar_cost3.py compare N       no stick: the comparison of the files already in %TEMP%\coral_scalar3
import json, os, pathlib, shutil, subprocess, sys
import numpy as np
HERE = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE / "bench"))
from coral.runtime import run_executable
from coral.isa import scalar_core as S
from coral.codegen import attention as A
import scalar_cost as C
F = np.float32
BUNDLES = {"seq": 51, "in flight": 15}           # a score's bundles inside the loops (section count: 51.07 and 15.11 a score at P = 256)
IN_FLIGHT = A.softmax_words                                     # bound now: the scripts replace the module's attribute while they run
VARIANTS = (("seq", lambda *a: A.softmax_words_seq(*a)), ("in flight", IN_FLIGHT))
TMP = pathlib.Path(os.environ.get("TEMP", "/tmp")) / "coral_scalar3"


def gauss(rng, zp:int, sd:float, shape) -> np.ndarray: return np.clip(np.rint(rng.normal(zp, sd, shape)), 0, 255).astype(np.uint8)


def inputs(rng, P:int, kind:str="real") -> bytes:
  """q [288], K and V [P][288] as attention_inputs takes them: TinyStories-like Gaussian bytes, or uniform ones"""
  if kind == "real": return A.attention_inputs(gauss(rng, 125, 17, 288), gauss(rng, 121, 20, (P, 288)), gauss(rng, 144, 17.5, (P, 288)))
  return A.attention_inputs(rng.integers(0, 256, 288, dtype=np.uint8), rng.integers(0, 256, (P, 288), dtype=np.uint8), rng.integers(0, 256, (P, 288), dtype=np.uint8))


def with_softmax(fn, make, *a):
  real, box = A.softmax_words, None
  try:
    A.softmax_words = fn
    box = make(*a)
  finally: A.softmax_words = real
  return box


def words(tpu) -> None:
  rng = np.random.default_rng(11)
  def p_of(fn, P, data):
    prog, io = with_softmax(fn, lambda: A.gen_attention(P, None, True))
    return np.frombuffer(run_executable(tpu, A.attention_executable(prog, P, io), data)[24 * P:], "<u4")
  print("the p words of the attention's softmax (the program up to it, 6 rows), on the same q, K, V: softmax_words (p in the low byte of")
  print("its word) against softmax_words_seq (edgetpu_compiler's sequence, 4 copies)")
  bad = 0
  for P in (1, 2, 3, 4, 5, 6, 7, 8, 9, 15, 16, 17, 31, 32, 33, 63, 64, 65, 100, 127, 128, 129, 255, 256):
    line = []
    for kind in ("real", "uniform"):
      data = inputs(rng, P, kind)
      ref = p_of(VARIANTS[0][1], P, data)
      got = p_of(VARIANTS[1][1], P, data)
      same = bool((got >> 8 == 0).all()) and bytes((got & 0xff) * np.uint32(0x01010101)) == bytes(ref)
      bad += not same
      line.append(f"{kind}: {'the same' if same else 'DIFFERENT (' + str(int(((got & 0xff) * np.uint32(0x01010101) != ref).sum())) + ' of ' + str(got.size) + ' words)'}")
    print(f"   P={P}: " + "   ".join(line) + f"   (p from {int(ref.min() & 0xff)} to {int(ref.max() & 0xff)}, {len(set((ref & 0xff).tolist()))} values)")
    sys.stdout.flush()
  print(f"   {'every P alike' if not bad else f'{bad} DIFFERENCES'}")


def time(tpu) -> None:
  rng = np.random.default_rng(12)
  print("the attention program up to its softmax (the score and p words to the host): one softmax = the slope of 40 in a row in the program")
  for P in (16, 64, 256):
    data = inputs(rng, P)
    out = []
    for name, fn in VARIANTS:
      t = {}
      for K in (1, 40):
        prog, io = with_softmax((lambda *a, fn=fn, K=K: fn(*a) * K), lambda: A.gen_attention(P, None, True))
        t[K] = C.timed(tpu, A.attention_executable(prog, P, io), data, 40) * 1e3
      one = (t[40] - t[1]) / 39
      out.append(f"{name}: {one:6.1f} us ({one * 1e3 / (6 * P * BUNDLES[name]):4.2f} ns a bundle), the program once {t[1]:6.0f} us")
    print(f"   P={P}: " + "   ".join(out))
    sys.stdout.flush()


def whole(tpu) -> None:
  rng = np.random.default_rng(13)
  print("the whole attention program (o [288] to the host) at P = 1, 2, 3, 16, 64, 256: o and the time")
  for P in (1, 2, 3, 16, 64, 256):
    data = inputs(rng, P)
    o, t = {}, {}
    for name, fn in VARIANTS:
      prog, io = with_softmax(fn, lambda: A.gen_attention(P))
      exe = A.attention_executable(prog, P, io)
      o[name] = run_executable(tpu, exe, data)
      t[name] = C.timed(tpu, exe, data, 60) * 1e3
    print(f"   P={P}: " + "   ".join(f"{n}: {t[n]:6.0f} us, o {'the same' if o[n] == o['seq'] else 'DIFFERENT (' + str(int((np.frombuffer(o[n], np.uint8) != np.frombuffer(o['seq'], np.uint8)).sum())) + ' bytes)'}" for n, _ in VARIANTS))
    sys.stdout.flush()


def unit(tpu) -> None:
  rng = np.random.default_rng(14)
  x = rng.uniform(-30, 30, 4096).astype(F)
  print("the special unit's unk_3: s10 = exp2(s?) with unk_3 = 10, 9, 0, 11, 31 (s9 holds x, s10 = x): which register is the source ?")
  base = None
  for b in (10, 9, 0, 11, 31):
    body = [S.ld(9, 6, inc=True)] + C.NOPS(4) + [S.mov(10, 9), S._w(v_op_2=S.EXP2, vs_reg_w=10, unk_3=b)] + C.NOPS(4) + [S.st(7, 10), S.alu(S.ADD, 7, 7, imm=1)]
    exe = C.looped(body, C.WORDS, (S.movi(6, C.BASE_W), S.movi(7, 0)), out_bytes=256)
    got = np.concatenate([np.frombuffer(run_executable(tpu, exe, x[s:s + C.WORDS].view(np.uint32).tobytes()), "<u4") for s in range(0, 4096, C.WORDS)])
    if base is None: base = got
    print(f"   unk_3 = {b:2d}: {'the same 4096 answers as with 10' if np.array_equal(got, base) else f'{int((got != base).sum())} differ from those with 10'}")
  sys.stdout.flush()


def count() -> None:
  ARGS = (6, 256, 100, 256, 4000, 128, 0.25, 48 ** -0.5, 1 / 256, 0)
  print("a score's bundles in each softmax (the words a row of n executes, a loop's word once and its body count times, over n)")
  for n in (1, 2, 3, 16, 64, 256):
    print(f"   n={n:3d}: " + "   ".join(f"{name}: {C.per_score(fn(*(ARGS[:1] + (n,) + ARGS[2:])), n):6.2f}" for name, fn in VARIANTS))


def model(N:int, S:int, only:str|None=None) -> None:
  """both softmaxes, a process each: bench/kv_keep's raw (every position 1..N, the chip path with the memory kept) and its story.
  Ours first and alone: a session that ran the compiler's sequence's raw and story, then ours, in ONE process left the stick
  without an answer (4 December 2026). only: one of the two, the other's files being already in TMP"""
  TMP.mkdir(exist_ok=True)
  for name in ("in flight", "seq"):
    if only and name != only: continue
    for what in ("raw", "story"):
      r = subprocess.run([sys.executable, "-X", "utf8", __file__, "--child", name, what, str(N), str(S)], cwd=HERE)
      if r.returncode != 0: sys.exit(f"{name} {what} failed (code {r.returncode})")
  compare(N)


def compare(N:int) -> None:
  """the files of TMP: the compiler's sequence -> ours"""
  import numpy as np
  for n, _ in VARIANTS:
    for f in (TMP / f"raw_{n}_{N}.npz", TMP / f"story_{n}.json"):
      if not f.exists(): sys.exit(f"{f} is missing: run  python bench/scalar_cost3.py model {N} 256 \"{n}\"")
  a, b = (np.load(TMP / f"raw_{n}_{N}.npz") for n, _ in VARIANTS)
  dx, dk = int((a['X'] != b['X']).sum()), int((a['KV'] != b['KV']).sum())
  print(f"x_out differing bytes: {dx}, k'|v differing bytes: {dk} on {N} positions")
  print(f"ms a call: average {a['T'].mean():.2f} -> {b['T'].mean():.2f}, over the first 8 positions {a['T'][:8].mean():.2f} -> {b['T'][:8].mean():.2f}, "
        f"at the last {a['T'][-1]:.2f} -> {b['T'][-1]:.2f}, over the last 32 {a['T'][-32:].mean():.2f} -> {b['T'][-32:].mean():.2f}")
  sa, sb = (json.loads((TMP / f"story_{n}.json").read_text(encoding="utf-8")) for n, _ in VARIANTS)
  print(f"same text: {sa['text'] == sb['text']}; {sa['tok_s']:.0f} -> {sb['tok_s']:.0f} tokens/s, {sa['words_s']:.0f} -> {sb['words_s']:.0f} words/s "
        f"on {sb['tokens']} tokens ({sb['words']} words)")
  print(sb["text"])


def child(name:str, what:str, N:int, S:int) -> None:
  import kv_keep as K
  A.softmax_words = dict(VARIANTS)[name]
  if what == "raw":
    K.raw("keep", N)
    shutil.copy(K.TMP / f"raw_keep_{N}.npz", TMP / f"raw_{name}_{N}.npz")
  else:
    K.story("keep", S, "tinystories15m")
    shutil.copy(K.TMP / "story_keep.json", TMP / f"story_{name}.json")
    from coral.runtime import flush
    from coral.tpu import runner
    print(f"[{name}] the story left a program begun on the stick: {flush(runner().tpu)}", flush=True)     # what stopped the stick on 4 December, if so


if __name__ == "__main__":
  if sys.argv[1:2] == ["--child"]:
    child(*sys.argv[2:4], *map(int, sys.argv[4:6]))
    sys.exit(0)
  if sys.argv[1:2] == ["count"]:                # words only
    count()
    sys.exit(0)
  if sys.argv[1:2] == ["compare"]:              # the files of TMP, no stick
    compare(int(sys.argv[2]))
    sys.exit(0)
  if sys.argv[1:2] == ["model"]:              # the children open the stick in turn: this process must not hold it
    model(int(sys.argv[2]), int(sys.argv[3]) if len(sys.argv) > 3 else 256, sys.argv[4] if len(sys.argv) > 4 else None)
    sys.exit(0)
  from coral.tpu import runner
  r = runner()
  r._own("scalar_cost3")
  for what in sys.argv[1:] or ["words", "time", "whole", "unit"]:
    {"words": words, "time": time, "whole": whole, "unit": unit}[what](r.tpu)
    print(f"-- {what} done", flush=True)
