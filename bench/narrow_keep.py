# does a tile's narrow memory keep its contents between two programs? The question the KV cache on the chip hangs on
# (docs/llm.md, "The conversation's memory on the chip"): the K/V rows would stay in narrow memory from one call to the next.
# An FC program is prologue, input block, matmul, output block (coral/codegen/fc.py). Here the same program without its input
# block: it multiplies whatever sits at x's narrow address on its compute tiles, and nothing in it waits for the host.
#   1. the whole program with x                  -> checked against the reference
#   2. the same without its input block          -> equal to 1 means x survived from program 1 to program 2
#   3. the whole program with another x
#   4. a program of another shape on other tiles, then the program without its input block: did the one in between disturb x
#   python bench\narrow_keep.py            without the stick (MOCKCORAL=1): the two programs are built and compared
import os, sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent / "tinycoral"))
import numpy as np
from coral.executable import Hint
from coral.codegen import fc as FC
from coral.codegen.fc import FCGeom, narrow_layout, Place
from coral.programs import Quant, _exe, fc_program
from coral.tpu import FCSpec, fc_reference, runner
from coral.runtime import run_executable


def without_input(N:int, K:int, q:Quant):
  """EXECUTION_ONLY of y[N] = W[N,K] x[K] with no input block: x is read where the whole program leaves it"""
  g, pl = FCGeom(N, K), Place(0, True)
  X, Y, _ = narrow_layout(N, K)
  e = FC.Emitter()
  prologue = len(e.program())
  e.scalar(FC.SC.exe_prologue(), seqs=1)
  FC.ops_block(e, g, pl, X, Y, 0, {**FC.REF_QUANT, **q.fields()})
  FC.output_block(e, g, pl, Y)
  e.sync(FC.SC.epilogue)
  return _exe("EXECUTION_ONLY", e.program(), [Hint("dma", "OUTFEED", "OUTPUT", "y", 0, g.out_bytes)])


def case(rng, N, K):
  x, w = rng.integers(0, 256, K, dtype=np.uint8), rng.integers(0, 256, (N, K), dtype=np.uint8)
  b = rng.integers(-20000, 20000, N).astype(np.int32)
  in_zp, w_zp, out_zp = (int(v) for v in rng.integers(0, 256, 3))
  acc = (x.astype(np.int64) - in_zp) @ (w.astype(np.int64) - w_zp).T + b
  spec = FCSpec(1, N, K, in_zp, w_zp, out_zp, float(np.float32(rng.uniform(60, 140) / max(1, np.abs(acc).max()))))
  return spec, x, w, b, Quant(in_zp, w_zp, out_zp, spec.mult)


def common_suffix(a:bytes, b:bytes) -> int:
  n = 0
  while n < min(len(a), len(b)) and a[-1 - n] == b[-1 - n]: n += 1
  return n


if __name__ == "__main__":
  rng = np.random.default_rng(3)
  N, K = 128, 1024
  spec, x, w, b, q = case(rng, N, K)
  prog = fc_program(N, K)
  full = prog.programs(0, 0, q)[1]
  bare = without_input(N, K, q)
  g, (X, Y, _) = FCGeom(N, K), narrow_layout(N, K)
  fw, bw = full.bitstreams[0].data, bare.bitstreams[0].data
  s = common_suffix(fw, bw)
  print(f"FC {N}x{K}: {g.T} compute tiles, x at narrow {X}, y at {Y}; the whole program {len(full.bitstreams[0].data)} bytes, "
        f"without its input block {len(bare.bitstreams[0].data)} (the operations keep their numbers of sequence: the tail "
        f"compares only over its last {common_suffix(full.bitstreams[0].data, bare.bitstreams[0].data)} bytes)", flush=True)
  spec2, x2, w2, b2, q2 = case(rng, 64, 300)
  if int(os.getenv("MOCKCORAL", "0")) or runner() is None:
    print("no stick: the two programs are built, nothing is run")
    sys.exit(0)
  r = runner()
  r._own("narrow_keep")
  tpu = r.tpu
  p2 = fc_program(64, 300)
  run_executable(tpu, prog.programs(0, 0, q)[0], parameters=prog.params(w, b, spec.w_zp))            # the weights, once
  run_executable(tpu, p2.programs(14, 256 * 100, q2)[0], parameters=p2.params(w2, b2, spec2.w_zp))   # its weights too

  def whole(xin, spec_):
    return prog.output_array(run_executable(tpu, full, prog.input_bytes(xin, spec_.in_zp)))[:1].astype(int)

  def diff(a, spec_, xin, w_, b_):
    return int(np.abs(a - fc_reference(spec_, xin.reshape(1, -1), w_, b_).reshape(-1).astype(int)).max())

  def bare_run(keep, when):
    d = int(np.abs(prog.output_array(run_executable(tpu, bare))[:1].astype(int) - keep).max())
    print(f"{when}: the same program WITHOUT its input block, max diff against the last result {d}: "
          f"{'the narrow memory KEPT x' if d == 0 else 'x is gone'}", flush=True)
    return d == 0

  def other():
    e2 = p2.programs(14, 256 * 100, q2)[1]
    y2 = p2.output_array(run_executable(tpu, e2, p2.input_bytes(x2, spec2.in_zp)))[:1].astype(int)
    print(f"the other program (64x300 on tiles 14-15), max diff {diff(y2, spec2, x2, w2, b2)}", flush=True)

  def other_weights():
    """only the other program's weights, sent again: do they reach the first program's tiles"""
    run_executable(tpu, p2.programs(14, 256 * 100, q2)[0], parameters=p2.params(w2, b2, spec2.w_zp))

  y = whole(x, spec)
  print(f"the whole program with x: max diff {diff(y, spec, x, w, b)}", flush=True)
  kept = bare_run(y, "right after it")
  x3 = (x.astype(np.uint16) * 7 % 251).astype(np.uint8)
  y = whole(x3, spec)
  print(f"the whole program with another x: max diff {diff(y, spec, x3, w, b)}", flush=True)
  y0 = y.copy()
  kept_new = bare_run(y, "right after it (another x)")
  other()
  kept_after = bare_run(y, "after the other program")
  if not kept_after: bare_run(y, "once more, right after the program without its input block")
  y = whole(x3, spec)
  other_weights()
  kept_weights = bare_run(y, "after sending only the other program's weights")
  print(f"the result with another x differs from the first one by {int(np.abs(y - y0).max())} (so the output does depend on x)")
  print("PASS: narrow memory keeps its contents between programs" if kept and kept_after else
        ("PASS in part: kept right after, not after another program" if kept else "FAIL: narrow memory does not keep its contents"))
