"""Unit and regression tests for performance, large-model capacity, multi-TPU, and W4A8 optimizations."""

import pickle
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
import numpy as np

from coral import device as dev, runtime as rt, w4a8
from coral.codegen import attention as A, fused_layer as FL, layer as LY
from coral.executable import Bitstream, Executable, Hint
from coral.tpu import TPURunner


class _FakeUSB:
  def __init__(self):
    self.outs = []
    self.fail_on_out = None
  def bulk_out(self, ep, data, timeout=6000):
    if self.fail_on_out is not None and len(self.outs) == self.fail_on_out:
      raise RuntimeError("simulated bulk_out failure")
    self.outs.append((ep, bytes(data)))


class _FakeBatch:
  instances = 0
  closed = 0
  def __init__(self, usb, n=8):
    type(self).instances += 1
    self.dev = usb
    self.xfers = [None] * n
    self.begun = []
    self.ended = 0
    self.abandoned = 0
    self.is_closed = False
  def begin(self, ops, timeout=6000):
    self.begun.append(ops)
    return list(ops)
  def end(self, pending):
    self.ended += 1
    out = []
    for ep, d in pending:
      if ep & 0x80:
        if ep == dev.EP_EVENT_IN:
          # Tag 4 (TAG_INT0 + 0) at byte 12
          ev = bytearray(16)
          ev[12] = dev.TAG_INT0
          out.append(bytes(ev))
        else:
          out.append(bytes(d))
      else:
        out.append(None)
    return out
  def run(self, ops, timeout=6000):
    return self.end(self.begin(ops, timeout))
  def abandon(self, pending):
    self.abandoned += 1
  def close(self):
    if not self.is_closed:
      self.is_closed = True
      type(self).closed += 1


class _FakeTPU:
  def __init__(self, usb):
    self.usb = usb
    self.batch = _FakeBatch(usb, 16)
    self._ahead_batch = None


def _make_exe(bs_bytes: bytes, in_size: int = 16, out_size: int = 16):
  hints = [
      Hint("instruction", "INFEED", chunk=0),
      Hint("dma", "INFEED", "INPUT", "x", 0, in_size),
      Hint("dma", "OUTFEED", "OUTPUT", "y", 0, out_size),
      Hint("interrupt", "OUTFEED", interrupt=0),
  ]
  return Executable(None, "EXECUTION_ONLY", 1, 0, [Bitstream(bs_bytes, [])], b"", hints, True, [], [], "beagle", 0, 0, 0, 0)


class TestRuntimeOptimizations(unittest.TestCase):
  def test_prewrapped_bss_chunks_large_bitstreams(self):
    big = bytes(rt.OUT_CHUNK + 1234)
    exe = _make_exe(big)
    chunks = rt._prewrapped_bss(exe)[0]
    self.assertIsInstance(chunks, tuple)
    self.assertEqual(len(chunks), 2)
    self.assertEqual(len(chunks[0]), rt.OUT_CHUNK)
    self.assertEqual(len(chunks[1]), 8 + 1234)

  def test_prefetch_reuses_persistent_ahead_batch(self):
    _FakeBatch.instances = 0
    _FakeBatch.closed = 0
    tpu = _FakeTPU(_FakeUSB())
    exe = _make_exe(b"\x01" * 64, in_size=8, out_size=8)
    for _ in range(5):
      rt.prefetch(tpu, exe)
      out = rt.run_executable(tpu, exe, b"\x00" * 8, prefetched=True)
      self.assertEqual(len(out), 8)
    # 1 main batch + exactly 1 reused ahead batch (not 5!)
    self.assertEqual(_FakeBatch.instances, 2)
    self.assertEqual(_FakeBatch.closed, 0)
    self.assertIsNotNone(tpu._ahead_batch)

  def test_large_segment_posts_ins_before_sequential_outs(self):
    usb = _FakeUSB()
    tpu = _FakeTPU(usb)
    big = b"\x02" * (rt.OUT_CHUNK + 2048)
    exe = _make_exe(big, in_size=16, out_size=32)
    with patch.object(rt, "ASYNC_OUT_MAX", rt.OUT_CHUNK):
      out = rt.run_executable(tpu, exe, b"\x05" * 16)
    self.assertEqual(len(out), 32)
    # First 2 chunks are the bitstream, last chunk is the input header + payload
    self.assertEqual(len(usb.outs), 3)
    self.assertEqual(len(usb.outs[0][1]), rt.OUT_CHUNK)
    self.assertEqual(len(usb.outs[2][1]), 8 + 16)

  def test_large_segment_abandons_in_batch_on_failure(self):
    usb = _FakeUSB()
    usb.fail_on_out = 1
    tpu = _FakeTPU(usb)
    big = b"\x02" * (rt.OUT_CHUNK + 2048)
    exe = _make_exe(big, in_size=16, out_size=32)
    with patch.object(rt, "ASYNC_OUT_MAX", rt.OUT_CHUNK), patch.object(dev, "mark_hung") as mock_hung:
      with self.assertRaises(RuntimeError):
        rt.run_executable(tpu, exe, b"\x05" * 16)
    mock_hung.assert_called_once()
    # Cleanly caught and abandoned without crashing
    self.assertEqual(len(usb.outs), 1)


class TestPinnedPrefixPlacement(unittest.TestCase):
  def test_place_keeps_pinned_prefix_instead_of_clearing_all(self):
    r = TPURunner.__new__(TPURunner)
    r.stats = {"calls": 0, "param_uploads": 0, "param_bytes": 0, "repacks": 0}
    r.items, r.where, r.cached, r.floor = {}, {}, set(), 1000
    # 3 items of 300 B on 16 tiles fill 900/1000 B
    for k in ("pin0", "pin1", "scratch"):
      r._place(k, 16, 300, 1000)
      r.cached.add(k)
    self.assertEqual(r.cached, {"pin0", "pin1", "scratch"})
    # 4th item doesn't fit: only the top-offset "scratch" item should be evicted, NOT pin0/pin1!
    r._place("new_scratch", 16, 300, 1000)
    self.assertIn("pin0", r.cached)
    self.assertIn("pin1", r.cached)
    self.assertNotIn("scratch", r.cached)
    self.assertIn("new_scratch", r.where)


class TestMultiTPUAndCapacity(unittest.TestCase):
  def test_lock_paths_per_device_index(self):
    l0, h0 = dev._lock_paths(0)
    l1, h1 = dev._lock_paths(1)
    self.assertEqual(l0.name, ".coral.lock")
    self.assertEqual(h0.name, ".coral.hung")
    self.assertEqual(l1.name, ".coral.1.lock")
    self.assertEqual(h1.name, ".coral.1.hung")

  def test_seven_layers_fit_on_chip_with_keep_kv(self):
    prev = A.FIXED
    try:
      A.keep_kv(True)
      pl7 = LY.plan(7)
      self.assertEqual(LY.check_plan(pl7), [])
      self.assertLessEqual(LY.model_alloc(256, 7)["narrow_end"], 192 * 1024)
      sp7 = FL.layer_specs(7)
      self.assertEqual(FL.check_layer_plan(sp7, FL.plan_layers(sp7)), [])
    finally:
      A.FIXED = prev

  def test_programs_key_includes_layer_count(self):
    import llm_reborn as lr
    q6 = [{"x": (1.0, 0)}] * 6
    q7 = [{"x": (1.0, 0)}] * 7
    self.assertNotEqual(lr._programs_key([1, 2], q6, q6, True), lr._programs_key([1, 2], q7, q7, True))

  def test_model_executables_accepts_precomputed_hints(self):
    hints = [
        Hint("instruction", "INFEED", chunk=0),
        Hint("dma", "INFEED", "INPUT", "x", 0, 864),
        Hint("dma", "OUTFEED", "OUTPUT", "out", 0, 5536),
        Hint("interrupt", "OUTFEED", interrupt=0),
    ]
    io = {"inputs": [("x", 864)], "outputs": [("out", 5536)], "param_bytes": 100}
    with patch.object(LY.SC, "dma_seqs", side_effect=AssertionError("should not scan bitstreams")):
      pc, ex = LY.model_executables(b"\x00" * 16, [b"\x00" * 16], io, hints=hints)
    self.assertEqual(pc.type, "PARAMETER_CACHING")
    self.assertEqual(ex.hints, hints)


class TestYoloAndW4A8(unittest.TestCase):
  def test_yolo_letterbox_matches_pil_reference(self):
    from PIL import Image
    import coral_reborn as cr
    y = cr.Yolo.__new__(cr.Yolo)
    y.shape = (160, 160, 3)
    rng = np.random.default_rng(42)
    for h, w in ((480, 640), (640, 480), (160, 160), (200, 300)):
      img = rng.integers(0, 256, (h, w, 3), dtype=np.uint8)
      got, r, dw, dh, rw, rh = y.letterbox(img)
      # Reference PIL implementation
      scale = min(160 / h, 160 / w)
      erw, erh = max(1, round(w * scale)), max(1, round(h * scale))
      canvas = Image.new("RGB", (160, 160), (114, 114, 114))
      canvas.paste(Image.fromarray(img).resize((erw, erh), Image.BILINEAR), (round((160 - erw) / 2 - 0.1), round((160 - erh) / 2 - 0.1)))
      np.testing.assert_array_equal(got, np.asarray(canvas, np.uint8))

  def test_w4a8_unpack_is_bit_exact_on_all_256_bytes(self):
    all_b = np.arange(256, dtype=np.uint8)
    hi_ref = (all_b >> 4).astype(np.uint8)
    lo_ref = (all_b & 0xF).astype(np.uint8)
    np.testing.assert_array_equal(w4a8.pack_u4(hi_ref, lo_ref), all_b)
    hi_got, lo_got = w4a8.unpack_u4_tpu(all_b)
    np.testing.assert_array_equal(hi_got, hi_ref)
    np.testing.assert_array_equal(lo_got, lo_ref)

  def test_w4a8_quantize_dequantize_roundtrip(self):
    rng = np.random.default_rng(7)
    w = rng.normal(0.0, 0.25, (64, 128)).astype(np.float32)
    packed, sc, zp = w4a8.quantize_w4(w, group_size=32)
    self.assertEqual(packed.nbytes * 2, w.size)
    w_hat = w4a8.dequantize_w4(packed, w.shape, sc, zp, group_size=32)
    rmse = float(np.sqrt(np.mean((w - w_hat) ** 2)))
    self.assertLess(rmse, 0.03)
    cap = w4a8.estimate_on_chip_capacity()
    self.assertGreater(cap["capacity_gain_x"], 1.8)


class TestStabilityPass2(unittest.TestCase):
  def test_mark_hung_passes_device_index_and_handles_prefetch_error(self):
    class _FailingBatch(_FakeBatch):
      def end(self, pending):
        raise RuntimeError("prefetch write failed")
    tpu = _FakeTPU(_FakeUSB())
    tpu.index = 2
    tpu.batch = _FailingBatch(tpu.usb, 16)
    exe = _make_exe(b"\x01" * 64, in_size=8, out_size=8)
    with patch.object(dev, "mark_hung") as mock_hung:
      rt.prefetch(tpu, exe)
      with self.assertRaises(RuntimeError):
        rt.run_executable(tpu, exe, b"\x00" * 8, prefetched=True)
    mock_hung.assert_called_once()
    self.assertEqual(mock_hung.call_args[0][1], 2)

  def test_discard_cancels_pending_prefetch(self):
    tpu = _FakeTPU(_FakeUSB())
    exe = _make_exe(b"\x01" * 64, in_size=8, out_size=8)
    rt.prefetch(tpu, exe)
    self.assertTrue(rt.pending(tpu, exe))
    self.assertTrue(rt.discard(tpu))
    self.assertFalse(rt.pending(tpu))
    self.assertFalse(rt.discard(tpu))

  def test_prewrapped_bss_ops_matches_chunks(self):
    big = bytes(rt.OUT_CHUNK + 512)
    exe = _make_exe(big)
    ops_list, total = rt._prewrapped_bss_ops(exe)[0]
    self.assertEqual(total, 8 + len(big))
    self.assertEqual(len(ops_list), 2)
    self.assertEqual(ops_list[0][0], dev.EP_OUT)

  def test_llm_server_find_stop_handles_split_token(self):
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "examples"))
    import llm_server
    self.assertEqual(llm_server._find_stop("hello world END", "ND", ["END"]), 12)
    self.assertEqual(llm_server._find_stop("hello world", "ld", ["END"]), -1)
    self.assertEqual(llm_server._find_stop("a" * 500 + "STOP!", "OP!", ["STOP"]), 500)


class TestPass3RobustnessAndPerf(unittest.TestCase):
  def test_large_segment_accepts_memoryview_input(self):
    usb = _FakeUSB()
    tpu = _FakeTPU(usb)
    big_bs = b"\x02" * (rt.OUT_CHUNK + 2048)
    exe = _make_exe(big_bs, in_size=16, out_size=32)
    arr = np.full(16, 7, dtype=np.uint8)
    with patch.object(rt, "ASYNC_OUT_MAX", rt.OUT_CHUNK):
      out = rt.run_executable(tpu, exe, memoryview(arr).cast("B"))
    self.assertEqual(len(out), 32)
    self.assertEqual(len(usb.outs[-1][1]), 8 + 16)
    self.assertEqual(usb.outs[-1][1][8:], bytes(arr))

  def test_large_input_tensor_is_chunked_under_out_chunk(self):
    usb = _FakeUSB()
    tpu = _FakeTPU(usb)
    in_size = rt.OUT_CHUNK + 4096
    exe = _make_exe(b"\x01" * 64, in_size=in_size, out_size=16)
    arr = np.arange(in_size, dtype=np.uint8)
    out = rt.run_executable(tpu, exe, memoryview(arr).cast("B"))
    self.assertEqual(len(out), 16)
    # Submitted ops on tpu.batch: 2 INs + 1 inst OUT + 2 chunked input OUTs = 5 ops
    ops = tpu.batch.begun[-1]
    in_out_ops = [op for op in ops if op[0] == dev.EP_OUT][1:]
    self.assertEqual(len(in_out_ops), 2)
    self.assertEqual(len(in_out_ops[0][1][0]) + len(in_out_ops[0][1][1]), rt.OUT_CHUNK)
    self.assertEqual(len(in_out_ops[1][1]), 4096 + 8)

  def test_model_files_detects_truncated_file_and_marks_layers(self):
    from coral import model_files as mf
    with tempfile.TemporaryDirectory() as tmp:
      td = Path(tmp)
      # Create a truncated 0-byte file for tinystories-fr-11m-layers.bin
      for fname in mf.WANT["tinystories-fr-11m-layers"]:
        p = td / fname
        size = mf.FILES[fname][1]
        p.write_bytes(b"\x00" * (0 if fname.endswith(".bin") else size))
      fetched = []
      def fake_fetch(name, folder):
        fetched.append(name)
        (folder / name).write_bytes(b"\x01" * 16)
        return True
      with patch.object(mf.paths, "models_dir", return_value=td), patch.object(mf, "fetch", side_effect=fake_fetch):
        ok = mf.ensure_model("tinystories-fr-11m-layers")
      self.assertTrue(ok)
      self.assertIn("tinystories-fr-11m-layers.bin", fetched)
      self.assertIn("tinystories-fr-11m-layers.tokenizer.bin", fetched)
      self.assertTrue((td / mf.MARQUE_LAYERS).is_file())

  def test_fast_wkey_detects_changes_and_stays_fast(self):
    import zlib
    # Test the _fast_wkey algorithm directly without requiring tinygrad import if unavailable
    try:
      from coral.ops_coral import _fast_wkey
    except ImportError:
      self.skipTest("tinygrad not installed in this venv")
    w_small = np.arange(1024, dtype=np.uint8)
    b = np.zeros(16, dtype=np.int32)
    k1 = _fast_wkey(1234, w_small, b)
    w_small[500] ^= 1
    k2 = _fast_wkey(1234, w_small, b)
    self.assertNotEqual(k1, k2)
    w_big = np.zeros(2_000_000, dtype=np.uint8)
    kb1 = _fast_wkey(5678, w_big, b)
    w_big[1_000_000] = 42
    kb2 = _fast_wkey(5678, w_big, b)
    self.assertNotEqual(kb1, kb2)
    w_big[-1] = 99
    kb3 = _fast_wkey(5678, w_big, b)
    self.assertNotEqual(kb2, kb3)

  def test_fused_numpy_dynamic_kt_growth_and_exact_scores(self):
    import llm_reborn as lr
    fn = lr.FusedNumpy.__new__(lr.FusedNumpy)
    fn.L, fn.hd = 2, 48
    fn.cfg = {"n_kv_heads": 6, "max_context": 256}
    fn._inv_sqrt_hd = np.float32(48 ** -0.5)
    fn.K = fn.V = None
    fn.ensure_kv(4, pos=0)
    self.assertEqual(fn.K.shape, (2, 4, 6, 48, 32))
    self.assertEqual(fn.V.shape, (2, 4, 6, 32, 48))
    rng = np.random.default_rng(0)
    k0 = rng.normal(size=(2, 1, 6, 48)).astype(np.float32)
    v0 = rng.normal(size=(2, 1, 6, 48)).astype(np.float32)
    fn.K[:, :1, :, :, 0] = k0
    fn.V[:, :1, :, 0, :] = v0
    fn.broadcast_kv(4, 0)
    np.testing.assert_array_equal(fn.K[:, 3, :, :, 0], fn.K[:, 0, :, :, 0])
    # Grow past 32 -> 64 and verify preserved data
    fn.ensure_kv(4, pos=40)
    self.assertEqual(fn.K.shape, (2, 4, 6, 48, 64))
    np.testing.assert_array_equal(fn.K[:, 3, :, :, 0], k0[:, 0])
    # Verify pre-scaled q @ Kt matches reference (q @ K.T) * inv_sqrt_hd
    q = rng.normal(size=(4, 6, 1, 48)).astype(np.float32)
    s_new = (q * fn._inv_sqrt_hd) @ fn.K[0, :4, :, :, :10]
    s_ref = (q @ np.swapaxes(fn.K[0, :4, :, :, :10], -1, -2).swapaxes(-1, -2)) * fn._inv_sqrt_hd
    np.testing.assert_allclose(s_new, s_ref, rtol=1e-5, atol=1e-6)


if __name__ == "__main__":
  unittest.main(verbosity=2)
