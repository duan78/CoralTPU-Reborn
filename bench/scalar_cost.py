# What the stick's scalar core and fences cost, with what answers: small programs of ours on eltops' verified softmax input
# path (the host's 256 bytes to scalar memory as 64 words at the top of scalar memory), then a scalar loop. Measured on the
# stick, 4 December 2026 (poc/data/captures/scalar_cost*.log of that day):
#   a bundle in a loop is 4.0 ns whatever it carries (ALU, special unit, load, store: 3.3 to 5.4 ns, within the noise), and the
#     0x23 loop adds nothing per iteration; a word outside a loop, NOP or working, fed while the program runs is about 50 ns
#     (section straight: 8192 NOPs in a row 52.6 ns each, as many additions 53.8, as many products and sums 41.8; the spread is
#     the drift of one call, 0.1 ms over 8192 words): 16 bytes at the bus's 300 MB/s, the stream's rate, not the core's. Once
#     on the stick it costs nothing measurable: 8192 NOPs sent 0.2 ms or more ahead of the input make the same call as none
#     (4 December, afternoon). The attention's compiler sequence is in 0x23 loops too: 4.1 ns a bundle at
#     P = 256, 5.3 at P = 16 (scalar_cost3.py time);
#   an ALU result may be read in the next bundle, a load's 2 bundles after its own (1 NOP), the special unit's 3 after (2 NOPs);
#   a bundle carries one operation of each slot (ALU, load, store, special unit) and they all run: any two verified, a merged
#     bundle costs one bundle, not two;
#   the special unit: s[vs_reg_w] = f(s[unk_3]) (bench/scalar_cost3.py unit; the layouts here have the same value in both
#     registers and cannot tell), exp2 4.8e-6 off at most in relative terms over 4096 values (51 bit-identical to numpy,
#     18 bits kept), recip 1.6e-5 (20 bit-identical, 16 bits); i2f, fmul, fmax exact; f2i rounds half to even;
#   a fence with nothing to drain: reset17 13 ns beyond a NOP, drain 6 ns, scsync 50 ns, a signal fence 484 ns.
#   python bench\scalar_cost.py sfu       the special unit's answers, 4096 values, against numpy's float32
#   python bench\scalar_cost.py fences    thousands of fences in a row with nothing to drain, against as many NOPs
#   python bench\scalar_cost.py straight  words in a row outside any loop (NOPs, working words) and the same working words in a
#                                         0x23 loop
#   python bench\scalar_cost.py loops     an iteration of each instruction, loads and stores in a row; a load, a unit, an ALU
#                                         result used G bundles later
#   python bench\scalar_cost.py together  a load, a store or the unit AND a scalar ALU op in one bundle: do both run
#   python bench\scalar_cost.py softmax   the attention's softmax on 6 rows of P score words: edgetpu_compiler's sequence and a
#                                         shorter one (softmax_short), on the same q, K, V: same p words or not, and the time (once,
#                                         and 40 times in a row in the program: the slope is the softmax alone)
import sys, pathlib, time
import numpy as np
HERE = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(HERE))
from coral.runtime import run_executable
from coral.isa import f32, scalar as SC, scalar_core as S
from coral.codegen import Emitter
from coral.codegen import eltops as ET, attention as A

WORDS = 64                                    # the verified input path brings 256 bytes (64 words) to the top of scalar memory
BASE_W = ET.SMEM_TOP // 4 - WORDS
F = np.float32
NOPS = lambda n: [S.NOP] * n
cdiv = lambda a, b: -(-a // b)
INC = lambda a: S.alu(S.ADD, a, a, imm=1)
ADD1 = lambda: S.alu(S.ADD, 1, 1, imm=1)                         # s1 += 1
ADD10 = lambda: S.alu(S.ADD, 1, 1, reg=10)                       # s1 += s10
UNITS = {"add": lambda: S.alu(S.ADD, 10, 9, imm=12345), "i2f": lambda: S.i2f(10, 9), "f2i": lambda: S.f2i(10, 9),
         "fmul": lambda: S.fimm(S.FMUL, 10, 9, 0.375), "fmax": lambda: S.fimm(S.FMAX, 10, 9, 0.375),
         "recip": lambda: S.sfu(S.RECIP, 10, 9), "exp2": lambda: S.sfu(S.EXP2, 10, 9)}


def finite_bytes(rng) -> bytes:
  """WORDS float32 values in [0.01, 100] of either sign: finite through exp2 and recip"""
  return (rng.uniform(0.01, 100, WORDS).astype(F) * rng.choice(np.array([-1, 1], F), WORDS)).tobytes()


def timed(tpu, exe, data:bytes, n:int=30) -> float:
  """the median of n runs, in ms"""
  run_executable(tpu, exe, data)
  ts = []
  for _ in range(n):
    t0 = time.perf_counter(); run_executable(tpu, exe, data); ts.append((time.perf_counter() - t0) * 1e3)
  return float(np.median(ts))


def head(e:Emitter) -> None:
  """the host's bytes into scalar memory as 64 packed words at the top (eltops._sm_single_row), its outfeed wait done"""
  T = ET._sm_single_row(e, 256, ET.SMEM_TOP - 256)
  e.scalar(ET.S_RING_OUTFEED_RESET)
  e.scalar(SC.output_wait(e.seq, T), seqs=2)


def looped(body:list[int], count:int, setup:tuple=(), tail:tuple=(), out_bytes:int=8):
  """a STAND_ALONE program: the setup words, the loop (count times body), the tail words, then out_bytes (a multiple of 8) from
  scalar-memory word 0 to the host"""
  e = Emitter()
  e.scalar(SC.exe_prologue(), seqs=1)
  head(e)
  e.scalar(list(setup) + [S.loop(count, len(body))] + body + list(tail))
  e.scalar(ET.smem_to_host(0, out_bytes // 4, out_bytes))
  e.sync(SC.epilogue)
  return ET.executable(e.program(), 256, out_bytes)


def build(fill, out_bytes:int=8):
  """the same around fill(e)'s words (fences are tile instructions: they go through e.sync)"""
  e = Emitter()
  e.scalar(SC.exe_prologue(), seqs=1)
  head(e)
  fill(e)
  e.scalar(ET.smem_to_host(0, out_bytes // 4, out_bytes))
  e.sync(SC.epilogue)
  return ET.executable(e.program(), 256, out_bytes)


def out_words(tpu, exe, data:bytes) -> np.ndarray:
  return np.frombuffer(run_executable(tpu, exe, data), "<u4")


def per_score(words:list[int], n:int) -> float:
  """a row of n scores: the words a score executes (a 0x23 loop's word once, its body `count` times), 1 for a word outside a loop"""
  i, run = 0, 0
  while i < len(words):
    if S.opcode(words[i]) == 0x23:
      length = (words[i] >> 28) & 0x3ff
      run += 1 + ((words[i] >> 12) & 0xffff) * length
      i += 1 + length
    else:
      run += 1
      i += 1
  return run / n


def sfu(tpu) -> None:
  rng = np.random.default_rng(6)
  print("the special unit: vs_reg_w = a, unk_3 = b. 4096 values x through each layout, s10 goes to the host")
  xs = {"exp2": np.concatenate([rng.uniform(-30, 30, 3000), rng.uniform(-2, 2, 1096)]).astype(F),
        "recip": np.concatenate([rng.uniform(0.01, 1000, 3000), rng.uniform(0.5, 2, 1096)]).astype(F)}
  for name, op in (("exp2", S.EXP2), ("recip", S.RECIP)):
    x = xs[name]
    want = {"exp2": lambda: (2.0 ** x.astype(np.float64)).astype(F), "recip": lambda: (F(1) / x).astype(F)}[name]().view("<u4")
    xu = x.view("<u4")
    for layout, u in (("mov, a = b = 10", [S.mov(10, 9), S._w(v_op_2=op, vs_reg_w=10, unk_3=10)]),
                      ("a = 9, b = 10", [S._w(v_op_2=op, vs_reg_w=9, unk_3=10)]),
                      ("a = 10, b = 9", [S._w(v_op_2=op, vs_reg_w=10, unk_3=9)]),
                      ("mov, a = 10, b = 9", [S.mov(10, 9), S._w(v_op_2=op, vs_reg_w=10, unk_3=9)]),
                      ("mov, a = 9, b = 10", [S.mov(10, 9), S._w(v_op_2=op, vs_reg_w=9, unk_3=10)])):
      body = [S.ld(9, 6, inc=True)] + NOPS(4) + u + NOPS(4) + [S.st(7, 10), INC(7)]
      exe = looped(body, WORDS, (S.movi(6, BASE_W), S.movi(7, 0)), out_bytes=256)
      got = np.concatenate([out_words(tpu, exe, x[s:s + WORDS].view(np.uint32).tobytes()) for s in range(0, 4096, WORDS)])
      print(f"   {name}, {layout:18s}: {int((got == want).sum()):4d} as numpy's {name}, {int((got == xu).sum()):4d} equal to x, "
            f"{int((got == 0).sum()):4d} zero, {int((got[1:] == want[:-1]).sum()):4d} numpy's on the previous x")
      if layout.startswith("mov, a = b"):
        ulp = np.abs(got.astype(np.int64) - want.astype(np.int64)); ulp = np.minimum(ulp, 2 ** 32 - ulp)
        wf = want.view(F).astype(np.float64)
        rel = np.abs((got.view(F).astype(np.float64) - wf) / wf)
        print(f"      against numpy: {int((ulp == 0).sum())} bit-identical, {int((ulp == 1).sum())} at 1 ulp, {int((ulp > 1).sum())} beyond "
              f"(at most {int(ulp.max())}); relative error at most {rel.max():.2e}, mean {rel.mean():.2e}")
        for i in np.argsort(-ulp)[:6]:
          print(f"         x {x[i]!r:<15} key {got.view(F)[i]!r:<15} numpy {wf[i]!r:<15} {int(ulp[i])} ulp  ({int(got[i]):08x} against {int(want[i]):08x})")
        hi = np.floor(np.log2(np.abs(wf))).astype(np.int64)
        print("      beyond 1 ulp, by binade of the answer: " + ", ".join(f"{b}:{int(((ulp > 1) & (hi == b)).sum())}" for b in np.unique(hi) if ((ulp > 1) & (hi == b)).any()))
    sys.stdout.flush()


def fences(tpu) -> None:
  print("fences in a row with nothing to drain, against as many scalar NOPs (the median of 10 medians)")
  nop = None
  for kind, one, ks in (("nop", None, (0, 2048, 8192)), ("reset17", SC.sync_reset17, (0, 2048, 8192)), ("drain", SC.sync_drain, (0, 2048, 8192)),
                        ("signal", SC.signal_fence, (0, 1024, 4096)), ("scsync", SC.scsync_nop, (0, 1024, 4096))):     # two words each: the last two
    med = {}
    for k in ks:
      def fill(e, k=k):
        if one is None: e.scalar(NOPS(k))
        elif kind == "scsync": e.scalar(one() * k)
        else: [e.sync(one) for _ in range(k)]
      exe = build(fill)
      med[k] = float(np.median([timed(tpu, exe, bytes(256), 10) for _ in range(10)])) * 1e3
    per = (med[ks[2]] - med[ks[1]]) / (ks[2] - ks[1]) * 1e3
    if nop is None: nop = per
    print(f"   {kind:8s}: {ks[0]} {med[ks[0]]:9.1f} us, {ks[1]} {med[ks[1]]:9.1f} us, {ks[2]} {med[ks[2]]:9.1f} us  ->  {per:7.1f} ns each"
          + ("" if kind == "nop" else f"  ({per - nop:6.1f} ns beyond a NOP)"))
    sys.stdout.flush()


def straight(tpu) -> None:
  """words in a row outside any loop, NOPs and working ones, fed while the program runs (what a word costs on the bus), against
  the same working words in a 0x23 loop (the median of 10 medians): s10 goes to the host, so that every word ran"""
  print("words in a row outside any loop (k of them), and the same k working words in a 0x23 loop (the median of 10 medians)")
  ks = (0, 2048, 8192)
  add = S.alu(S.ADD, 10, 10, imm=1)                                   # s10 += 1
  mix = [S.fimm(S.FMUL, 10, 10, 0.75), S.fimm(S.FADD, 10, 10, 0.25)]   # 1.0 stays 1.0
  cases = (("nop", lambda k: NOPS(k), lambda k: 0, 0),
           ("add", lambda k: [add] * k, lambda k: k, 0),
           ("fmul, fadd", lambda k: (mix * (k // 2))[:k], lambda k: 0x3f800000, 0x3f800000),
           ("add, in a loop", lambda k: [] if k == 0 else [S.loop(k, 1), add], lambda k: k, 0))
  for name, words_of, want, start in cases:
    med = {}
    for k in ks:
      def fill(e, k=k):
        e.scalar([S.movi(10, start), S.movi(20, 0)] + words_of(k) + [S.st(20, 10)])
      exe = build(fill)
      got = int(out_words(tpu, exe, bytes(256))[0])
      med[k] = float(np.median([timed(tpu, exe, bytes(256), 10) for _ in range(10)])) * 1e3
      if got != want(k): print(f"   {name}: s10 = {got}, expected {want(k)}: WRONG")
    per = (med[ks[2]] - med[ks[1]]) / (ks[2] - ks[1]) * 1e3
    print(f"   {name:14s}: {ks[0]} {med[ks[0]]:9.1f} us, {ks[1]} {med[ks[1]]:9.1f} us, {ks[2]} {med[ks[2]]:9.1f} us  ->  {per:7.1f} ns each")
    sys.stdout.flush()


def loops(tpu) -> None:
  rng = np.random.default_rng(7)
  data = finite_bytes(rng)
  words = np.frombuffer(data, "<u4")
  total = int(words.astype(np.int64).sum() % (1 << 32))
  def per_iteration(body:list[int], setup:tuple=()) -> np.ndarray:
    out = []
    for _ in range(10):
      t = [timed(tpu, looped(body, c, setup), data, 15) for c in (4096, 32768)]
      out.append((t[1] - t[0]) / (32768 - 4096) * 1e6)
    return np.array(out)
  def row(name:str, body:list[int], setup:tuple=()) -> float:
    v = per_iteration(body, setup)
    print(f"   {name}: {np.median(v):6.2f} ns  [{v.min():5.2f} .. {v.max():5.2f}]")
    sys.stdout.flush()
    return float(np.median(v))
  print("a scalar loop on registers: one iteration of (ns; the median of 10, their range)")
  ks = (1, 2, 4, 8, 16)
  t = [row(f"{k} NOP bundles", NOPS(k)) for k in ks]
  b = np.polyfit(ks, t, 1)
  print(f"   -> {b[0]:5.2f} ns a bundle, {b[1]:5.2f} ns for the loop itself")
  for kind in UNITS: row(f"{kind}, s10 = f(s9)", [UNITS[kind]()])
  for kind, op in (("exp2", S.EXP2), ("recip", S.RECIP)):
    row(f"{kind} on its own result", [S.sfu(op, 10, 10)], (S.movi(10, 0x3f000000),))
  row("fmul on its own result (x 0.75)", [S.fimm(S.FMUL, 10, 10, 0.75)], (S.movi(10, 0x3f000000),))
  row("f2i then i2f on its own result", [S.f2i(10, 10), S.i2f(10, 10)], (S.movi(10, 0x3f000000),))
  row("an add on a register", [ADD10()], (S.movi(1, 0), S.movi(10, 5)))
  for k in (1, 2, 4, 8):
    row(f"{k} load{'s' if k > 1 else ''} (one address), 4 NOPs, {k} adds", [S.ld(10 + i, 6) for i in range(k)] + NOPS(4) + [S.alu(S.ADD, 1, 1, reg=10 + i) for i in range(k)],
        (S.movi(6, BASE_W), S.movi(1, 0)))
  for k in (1, 2, 4, 8):
    row(f"{k} store{'s' if k > 1 else ''} (one address each)", [S.st(20 + i, 9) for i in range(k)], tuple(S.movi(20 + i, BASE_W + i) for i in range(k)))
  print("a load used L bundles later (the 64 words summed into s1, s1 stored):")
  for L in range(0, 4):
    o = out_words(tpu, looped([S.ld(9, 6, inc=True)] + NOPS(L) + [S.alu(S.ADD, 1, 1, reg=9)], WORDS,
                             (S.movi(6, BASE_W), S.movi(1, 0), S.movi(20, 0)), (S.st(20, 1),)), data)
    print(f"   L={L}: {'right' if int(o[0]) == total else 'WRONG'}")
  print("a register stored L bundles after the load that fills it (s10 = 0 before each load): the 64 words copied ?")
  for L in range(0, 4):
    body = [S.movi(10, 0), S.ld(10, 6, inc=True)] + NOPS(L) + [S.st(7, 10), INC(7)]
    o = out_words(tpu, looped(body, WORDS, (S.movi(6, BASE_W), S.movi(7, 0)), out_bytes=256), data)
    tag = "copied" if np.array_equal(o, words) else f"not copied: {int((o == 0).sum())} zeros, {int((o[1:] == words[:-1]).sum())} the previous word"
    print(f"   L={L}: {tag}")
  print("a result used G bundles after its instruction (stored, or read by an add and stored): the same as with the largest G ?")
  for name, unit, gmax in (("exp2 on its own register", S.sfu(S.EXP2, 10, 10), 4), ("recip on its own register", S.sfu(S.RECIP, 10, 10), 4),
                           ("f2i on its own register", S.f2i(10, 10), 3), ("fmul on its own register", S.fimm(S.FMUL, 10, 10, 0.75), 3),
                           ("an add on its own register", S.alu(S.ADD, 10, 10, imm=12345), 3)):
    for use in ("a store", "an add"):
      outs = []
      for G in range(0, gmax + 1):
        if use == "a store": body, tail = [S.ld(10, 6, inc=True)] + NOPS(2) + [unit] + NOPS(G) + [S.st(7, 10), INC(7)], ()
        else: body, tail = [S.ld(10, 6, inc=True)] + NOPS(2) + [unit] + NOPS(G) + [ADD10()], (S.st(20, 1),)
        o = out_words(tpu, looped(body, WORDS, (S.movi(6, BASE_W), S.movi(7, 0), S.movi(1, 0), S.movi(20, 0)), tail, 256), data)
        outs.append(o[:64].tobytes() if use == "a store" else o[0:1].tobytes())
      print(f"   {name}, read by {use}: " + "   ".join(f"G={G} {'right' if r == outs[-1] else 'WRONG'}" for G, r in enumerate(outs)))
  sys.stdout.flush()


def together(tpu) -> None:
  rng = np.random.default_rng(8)
  data = finite_bytes(rng)
  words = np.frombuffer(data, "<u4")
  total = int(words.astype(np.int64).sum() % (1 << 32))
  exp2 = (2.0 ** words.view(F).astype(np.float64)).astype(F).view("<u4")
  base = (S.movi(6, BASE_W), S.movi(7, 0), S.movi(8, 64), S.movi(1, 0), S.movi(9, 0), S.movi(10, 0), S.movi(11, 0x3f800000))
  tail = (S.movi(20, 128), S.st(20, 1), S.movi(20, 129), S.st(20, 9))     # s1 and s9 into words 128 and 129
  ld = lambda i: S.ld(10, 6, inc=i)
  inc = lambda a, i: [INC(a)] if i else []
  ST7 = lambda i: S.alu(S.ADD, 7, 7, imm=1, v_op=4, v_offset=7, vs_reg=10) if i else S.st(7, 10)    # smem[s7] = s10 (s7 += 1 if i)
  ST8 = lambda i: S.alu(S.ADD, 8, 8, imm=1, v_op=4, v_offset=8, vs_reg=10) if i else S.st(8, 10)
  ALU1, ALU9 = dict(s_op=S.ADD | 0x20, s_x=1, s_y=1, imm_scalar=1), dict(s_op=S.ADD | 0x20, s_x=9, s_y=9, imm_scalar=1)   # s1 += 1, s9 += 1
  EXP = dict(v_op_2=S.EXP2, vs_reg_w=10, unk_3=10)                                                      # s10 = exp2(s10)
  S11 = dict(v_op=4, v_offset=7, vs_reg=11)                                                             # smem[s7] = s11
  cases = [   # name, both(inc), apart(inc), what words 0..63 hold, a second block (64..127) of exp2, s1: 'sum' | 'sum+64' | 64, s9: 64
    ("load into s10 | s9 += 1", lambda i: [S.ld(10, 6, inc=i, **ALU9)] + NOPS(4) + [ADD10()],
     lambda i: [ld(i), INC(9)] + NOPS(4) + [ADD10()], None, False, "sum", 64),
    ("store of s10 | its address += 1", lambda i: [ld(i)] + NOPS(4) + [ST7(i)],
     lambda i: [ld(i)] + NOPS(4) + [S.st(7, 10)] + inc(7, i), "copy", False, None, None),
    ("store of s10 | s1 += s10", lambda i: [ld(i)] + NOPS(4) + [S._w(v_op=4, v_offset=7, vs_reg=10, s_op=S.ADD, s_x=1, s_y=1, imm_scalar=10)] + inc(7, i),
     lambda i: [ld(i)] + NOPS(4) + [S.st(7, 10), ADD10()] + inc(7, i), "copy", False, "sum", None),
    ("exp2 on s10 | s1 += 1", lambda i: [ld(i)] + NOPS(2) + [S._w(**EXP, **ALU1)] + NOPS(2) + [ST7(i)],
     lambda i: [ld(i)] + NOPS(2) + [S._w(**EXP), ADD1()] + NOPS(2) + [ST7(i)], "exp2", False, 64, None),
    ("exp2 on s10 | store of s11", lambda i: [ld(i)] + NOPS(2) + [S._w(**EXP, **S11)] + inc(7, i) + NOPS(2) + [ST8(i)],
     lambda i: [ld(i)] + NOPS(2) + [S._w(**EXP), S.st(7, 11)] + inc(7, i) + NOPS(2) + [ST8(i)], "ones", True, None, None),
    ("load into s10 | store of s11", lambda i: [S.ld(10, 6, inc=i, **S11)] + inc(7, i) + NOPS(4) + [ADD10()],
     lambda i: [ld(i), S.st(7, 11)] + inc(7, i) + NOPS(4) + [ADD10()], "ones", False, "sum", None),
    ("load into s10 | s1 += 1", lambda i: [S.ld(10, 6, inc=i, **ALU1)] + NOPS(4) + [ADD10()],
     lambda i: [ld(i), ADD1()] + NOPS(4) + [ADD10()], None, False, "sum+64", None),
    ("store of s10 | s9 += 1", lambda i: [ld(i)] + NOPS(4) + [S._w(v_op=4, v_offset=7, vs_reg=10, **ALU9)] + inc(7, i),
     lambda i: [ld(i)] + NOPS(4) + [S.st(7, 10), INC(9)] + inc(7, i), "copy", False, None, 64)]
  print("two operations in one bundle: a = the combined bundle, b = the same operations apart; the same 64 words through each")
  print("what the loop stored by s7 is in words 0..63 (and by s8 in 64..127); s1 and s9 end in words 128 and 129")
  def tell(o, first, second, s1, s9):
    txt = []
    if first == "copy": txt.append("words 0..63: " + ("the 64 input words" if np.array_equal(o[:64], words) else f"NOT the input ({int((o[:64] == 0).sum())} zeros)"))
    if first == "ones": txt.append("words 0..63: " + ("1.0" if bool((o[:64] == 0x3f800000).all()) else f"NOT 1.0: {int(o[0]):08x}"))
    if first == "exp2": txt.append(f"words 0..63: {int((o[:64] == exp2).sum())} of 64 as numpy's exp2")
    if second: txt.append(f"words 64..127: {int((o[64:128] == exp2).sum())} of 64 as numpy's exp2")
    if s1:
      want = {"sum": total, "sum+64": total + 64, 64: 64}[s1] if isinstance(s1, str) else s1
      txt.append(f"s1 = {int(o[128])} ({'right' if int(o[128]) == want else 'WRONG, expected ' + str(want)})")
    if s9: txt.append(f"s9 = {int(o[129])} ({'right' if int(o[129]) == s9 else 'WRONG'})")
    return "; ".join(txt)
  exe = lambda body: looped(body, WORDS, base, tail, 8 * cdiv(4 * 130, 8))
  for name, both, apart, first, second, s1, s9 in cases:
    a, b = out_words(tpu, exe(both(True)), data), out_words(tpu, exe(apart(True)), data)
    print(f"   {name}:")
    print(f"      a: {tell(a, first, second, s1, s9)}")
    print(f"      b: {tell(b, first, second, s1, s9)}")
    print(f"      {'a and b alike' if np.array_equal(a, b) else 'a and b DIFFER'}")
    sys.stdout.flush()
  print("an iteration of each (addresses fixed; the median of 6): one bundle against two")
  for name, both, apart, *_ in cases:
    if name == "store of s10 | its address += 1": continue          # its address must walk
    def per(body:list[int]) -> float:
      t = [np.median([timed(tpu, looped(body, c, base), data, 15) for _ in range(6)]) for c in (4096, 32768)]
      return (t[1] - t[0]) / (32768 - 4096) * 1e6
    print(f"   {name:34s}: one bundle {per(both(False)):6.2f} ns, two {per(apart(False)):6.2f} ns")
    sys.stdout.flush()


def softmax_short(rows:int, n:int, src_w:int, M:int, dst_w:int, zp:int, s_in:float, beta:float, s_out:float, zp_out:int, L:int=2, G:int=1) -> list[int]:
  """attention.softmax_words_seq with the same arithmetic and fewer bundles, one score at a time: the largest byte first (the
  scores keep their order once dequantized), the exponential stored over its score and loaded back for the normalisation instead
  of being computed again, the loads post-incrementing their address. L: the bundles between a load and its use; G: between exp2
  and the store of its result (the step before attention.softmax_words, which keeps two scores in flight)"""
  from coral.codegen.eltops import exp2_scale
  k = exp2_scale(beta)
  def deq(x): return [S.alu(S.SUB, x, x, imm=zp)] * (zp != 0) + [S.i2f(x, x), S.fimm(S.FMUL, x, x, s_in)]
  w = [S.movi(4, src_w), S.movi(5, dst_w)]
  top = len(w)
  w += [S.mov(6, 4), S.mov(7, 5), S.movi(8, 0xff800000), S.mov(10, 6)]
  body = [S.ld(11, 10, inc=True)] + NOPS(L) + [S.alu(S.AND, 11, 11, imm=0xff), S.i2f(11, 11), S.alu(S.FMAX, 8, 8, reg=11)]
  w += [S.loop(n, len(body))] + body                                      # s8: the largest byte, as a float
  w += [S.fimm(S.FSUB, 8, 8, float(zp))] * (zp != 0) + [S.fimm(S.FMUL, 8, 8, s_in)]   # (s8 - zp) * s_in: exact until the product
  w += [S.movi(9, 0), S.mov(11, 6)]
  body = [S.ld(10, 11)] + NOPS(L) + [S.alu(S.AND, 10, 10, imm=0xff)] + deq(10) + \
         [S.alu(S.FSUB, 10, 10, reg=8), S.fimm(S.FMUL, 10, 10, k), S.sfu(S.EXP2, 10, 10)] + NOPS(G) + \
         [S.st(11, 10), S.alu(S.FADD, 9, 9, reg=10), S.alu(S.ADD, 11, 11, imm=1)]
  w += [S.loop(n, len(body))] + body
  w += [S.mov(17, 6), S.mov(13, 7), S.sfu(S.RECIP, 9, 9)]
  body = [S.ld(10, 17, inc=True)] + NOPS(L) + [S.alu(S.FMUL, 10, 10, reg=9), S.fimm(S.FMUL, 10, 10, f32(1 / f32(s_out)))]
  if zp_out: body += [S.f2i(10, 10), S.alu(S.ADD, 10, 10, imm=zp_out), S.i2f(10, 10)]
  body += [S.fimm(S.FMIN, 10, 10, 255.0), S.fimm(S.FMAX, 10, 10, 0.0), S.f2i(10, 10), S.alu(S.SHL, 11, 10, imm=8), S.alu(S.OR, 11, 11, reg=10),
           S.alu(S.SHL, 12, 11, imm=16), S.alu(S.OR, 11, 11, reg=12), S.st(13, 11), S.alu(S.ADD, 13, 13, imm=1)]
  w += [S.loop(n, len(body))] + body
  w += [S.alu(S.ADD, 4, 4, imm=M), S.alu(S.ADD, 5, 5, imm=M), S.alu(S.LT, 0, 4, imm=src_w + rows * M)]
  w += [S.branch(top - len(w))]
  return w


VARIANTS = [("compiler", None)] + [(f"L={L} G={G}", (L, G)) for L, G in ((2, 2), (2, 1), (1, 2), (1, 1), (0, 2), (0, 1))]
ARGS = (6, 256, 100, 256, 4000, 128, 0.25, 48 ** -0.5, 1 / 256, 0)     # 6 rows of 256: the counts below are a score's at P = 256


def softmax(tpu) -> None:
  rng = np.random.default_rng(3)
  compiler = A.softmax_words_seq
  def words_of(LG):
    return compiler if LG is None else (lambda *a, LG=LG: softmax_short(*a, L=LG[0], G=LG[1]))
  bundles = {name: per_score(words_of(LG)(*ARGS), 256) for name, LG in VARIANTS}
  print("a score's bundles at P = 256 (counted on the words): " + ", ".join(f"{name} {b:.2f}" for name, b in bundles.items()))
  def inputs(P):
    """q [288], K and V [P][288] (the KV cache rows), as attention_inputs takes them"""
    return A.attention_inputs(rng.integers(0, 256, 288, dtype=np.uint8), rng.integers(0, 256, (P, 288), dtype=np.uint8), rng.integers(0, 256, (P, 288), dtype=np.uint8))
  print("the attention program up to its softmax (debug_smem: 12P words, the last 6P are p), the same q, K, V each time:")
  print("edgetpu_compiler's three passes against softmax_short(L, G); once, then 40 times in a row in the program (the slope is one softmax)")
  print(f"   (4 December 2026: L = 1, G = 2 gives the same p and 323 -> 204 us at P = 256)")
  for P in (16, 64, 256):
    data = inputs(P)
    p, t1, t40 = {}, {}, {}
    try:
      for name, LG in VARIANTS:
        one = words_of(LG)
        for K, box in ((1, t1), (40, t40)):
          A.softmax_words = lambda *a, one=one, K=K: one(*a) * K
          prog, io = A.gen_attention(P, None, True)
          exe = A.attention_executable(prog, P, io)
          if K == 1: p[name] = run_executable(tpu, exe, data)[24 * P:]
          box[name] = timed(tpu, exe, data, 40) * 1e3
    finally: A.softmax_words = compiler
    print(f"   P={P}:")
    for name, _ in VARIANTS:
      one = (t40[name] - t1[name]) / 39
      print(f"      {name:10s}: one {one:7.1f} us ({one * 1e3 / (6 * P * bundles[name]):4.2f} ns a bundle), the whole program once {t1[name]:7.0f} us, "
            f"p {'the same' if p[name] == p['compiler'] else 'DIFFERENT'}")
    sys.stdout.flush()
  print("the whole attention program (o to the host) at P = 256:")
  P = 256
  data = inputs(P)
  o, t = {}, {}
  try:
    for name, LG in VARIANTS:
      A.softmax_words = words_of(LG)
      prog, io = A.gen_attention(P)
      exe = A.attention_executable(prog, P, io)
      o[name] = run_executable(tpu, exe, data)
      t[name] = timed(tpu, exe, data, 60) * 1e3
  finally: A.softmax_words = compiler
  for name, _ in VARIANTS:
    print(f"      {name:10s}: {t[name]:7.0f} us, o {'the same' if o[name] == o['compiler'] else 'DIFFERENT'}")
  sys.stdout.flush()


if __name__ == "__main__":
  from coral.tpu import runner
  r = runner()
  r._own("scalar_cost")
  for what in sys.argv[1:] or ["sfu", "fences", "straight", "loops", "together", "softmax"]:
    {"sfu": sfu, "fences": fences, "straight": straight, "loops": loops, "together": together, "softmax": softmax}[what](r.tpu)
    print(f"-- {what} done", flush=True)
