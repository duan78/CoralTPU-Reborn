import unittest

import numpy as np

from coral.nlp.memory_optimizer import CoralMemoryOptimizer, MemoryConfig
from coral.nlp.monitoring import CoralTPUMonitor, MonitoringConfig
from coral.nlp.nlp_extension import CoralNLPExtension


class TestRealMonitoring(unittest.TestCase):
    def test_collects_recorded_operations_not_random(self):
        monitor = CoralTPUMonitor(MonitoringConfig(enabled=False))
        monitor.record_operation(10.0, success=True, name="a")
        monitor.record_operation(30.0, success=False, name="b")
        metrics = monitor._collect_metrics()
        self.assertEqual(metrics.request_count, 2)
        self.assertEqual(metrics.error_count, 1)
        self.assertAlmostEqual(metrics.response_time_ms, 20.0)
        self.assertAlmostEqual(metrics.success_rate, 0.5)
        # drained: a second collect sees no operations, reports 0, not a fresh random draw
        metrics2 = monitor._collect_metrics()
        self.assertEqual(metrics2.request_count, 0)
        self.assertEqual(metrics2.response_time_ms, 0.0)
        self.assertEqual(metrics2.success_rate, 1.0)

    def test_measure_context_manager_records(self):
        monitor = CoralTPUMonitor(MonitoringConfig(enabled=False))
        with monitor.measure("embed"):
            pass
        metrics = monitor._collect_metrics()
        self.assertEqual(metrics.request_count, 1)
        self.assertEqual(metrics.error_count, 0)

    def test_extension_records_real_operations(self):
        monitor = CoralTPUMonitor(MonitoringConfig(enabled=False))
        ext = CoralNLPExtension(monitor=monitor)
        ext.generate_embedding("le chat noir")
        ext.classify_text("le chat noir")
        ext.add_document("d1", "le chat noir dort")
        ext.search("chat noir")
        metrics = monitor._collect_metrics()
        self.assertEqual(metrics.request_count, 3)  # embedding + classify + search; add_document is host-side
        self.assertEqual(metrics.error_count, 0)


class TestMemoryOptimizerReal(unittest.TestCase):
    def test_optimize_batch_returns_contiguous_copy(self):
        opt = CoralMemoryOptimizer()
        base = np.arange(24, dtype=np.float32).reshape(4, 6)
        strided = base[::2, ::2]
        self.assertFalse(strided.flags["C_CONTIGUOUS"])
        out = opt.optimize_batch(strided)
        self.assertTrue(out.flags["C_CONTIGUOUS"])
        self.assertEqual(out.dtype, np.float32)
        np.testing.assert_array_equal(out, strided)

    def test_optimize_streaming_quantizes_large_float32_only(self):
        opt = CoralMemoryOptimizer(MemoryConfig(enable_streaming=True))
        large = np.random.RandomState(0).randn(256, 256).astype(np.float32)  # 256 KiB
        small = np.ones((4, 4), dtype=np.float32)
        out = opt.optimize_streaming([large, small])
        self.assertEqual(out[0].dtype, np.int8)
        self.assertEqual(out[0].nbytes, large.nbytes // 4)
        self.assertEqual(out[1].dtype, np.float32)
        opt_off = CoralMemoryOptimizer(MemoryConfig(enable_streaming=False))
        self.assertEqual(opt_off.optimize_streaming([large]), [large])


if __name__ == "__main__":
    unittest.main()
