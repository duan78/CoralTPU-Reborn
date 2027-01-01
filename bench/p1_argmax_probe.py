#!/usr/bin/env python3
"""P1 probe: can the fused argmax block run on the chip alongside the solo
whole-model programs, and how fast is it vs the host projection?

Fresh process only (one process per stick). Loads TinyStories-15M, registers
the fused argmax block with the checkpoint's calibration ranges, takes a real
step's x_out, then times host projection vs run_block and checks greedy
agreement, including a second Chip step after the block (weight eviction?).
"""
import pathlib, sys, time
import numpy as np

HERE = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(HERE))

import llm_reborn as lr
from coral import fused
from coral.tpu import runner

pad = lambda lo, hi: (lo - 0.05 * (hi - lo), hi + 0.05 * (hi - lo))
ispan = lambda *ks: pad(min(ranges[k][0] for k in ks), max(ranges[k][1] for k in ks))
span = lambda *ks: pad(min(ranges[k][2] for k in ks), max(ranges[k][3] for k in ks))

lm = lr.TinyLM("tinystories15m", clock="max", tokens=False, layers=False)
print("path:", lm.path)
ranges = lm.ranges or lr.calibrate(lm.path_file, lm.cfg, lm.w, lm.tok, lm.calib_text)
lr.fused_blocks(lm.cfg, lm.w, ranges)  # layer blocks first: plan() needs non-argmax blocks to set the limit
fused.argmax_block("cls", lm.w["output.weight"], ispan("output"), span("output"))
print("argmax block registered; vocab bytes:", len(fused.REGISTRY["cls"].extra["vocab_bytes"]) / 1e6, "MB")

# one real Chip step to get a genuine x_out / quants
chip = lm.chip
assert chip is not None
tok0 = lm.tok.encode("Once upon a time")[0]
x, cos, sin = chip.inputs(tok0, 0)
buf = chip._pack_step(x, cos, sin, 1)
raw = chip._run(1, buf)
x_out = np.frombuffer(raw, np.uint8)[:288].copy()
q = chip.quants(1)
qo = q[-1]["out"]
h = (x_out.astype(np.float32) - qo[1]) * np.float32(qo[0])
hn = h / np.sqrt((h * h).mean() + np.float32(1e-5)) * chip.norm_w
host_logits = chip.out_w @ hn
host_id = int(np.argmax(host_logits))
print(f"host projection: argmax token {host_id}")

# host timing (warm)
for _ in range(5):
    chip.out_w @ hn
t0 = time.perf_counter()
for _ in range(50):
    chip.out_w @ hn
print(f"host projection: {(time.perf_counter() - t0) / 50 * 1000:.2f} ms/token")

# chip argmax is only planned for Mp > 1 (coral/fused.py programs()): probe it
# in batch form, 16 rows of the same activation
xb = np.repeat(hn[None, :].astype(np.float32), 16, axis=0)
r = runner()
assert r is not None, "no coral.tpu runner (tinygrad device not set?)"
t0 = time.perf_counter()
ids = r.run_block("cls", xb, xb)
print(f"chip argmax first call (M=16): {(time.perf_counter() - t0) * 1000:.1f} ms -> unique {sorted(set(ids.tolist()))} (host: {host_id})")
for _ in range(3):
    ids = r.run_block("cls", xb, xb)
t0 = time.perf_counter()
for _ in range(5):
    ids = r.run_block("cls", xb, xb)
print(f"chip argmax steady (M=16): {(time.perf_counter() - t0) / 5 * 1000:.1f} ms/call -> unique {sorted(set(ids.tolist()))} (host: {host_id})")

# coexistence: a Chip step after the block - weights evicted?
t0 = time.perf_counter()
x2, cos2, sin2 = chip.inputs(tok0, 0)
raw2 = chip._run(1, chip._pack_step(x2, cos2, sin2, 1))
print(f"Chip step after argmax block: {(time.perf_counter() - t0) * 1000:.1f} ms, x_out identical: {np.array_equal(np.frombuffer(raw2, np.uint8)[:288], x_out)}")
