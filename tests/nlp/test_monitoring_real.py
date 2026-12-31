import numpy as np
import pytest

from coral.nlp.memory_optimizer import CoralMemoryOptimizer, MemoryConfig
from coral.nlp.monitoring import CoralTPUMonitor, MonitoringConfig
from coral.nlp.nlp_extension import CoralNLPExtension


def test_monitor_collects_recorded_operations_not_random():
    monitor = CoralTPUMonitor(MonitoringConfig(enabled=False))
    monitor.record_operation(10.0, success=True, name="a")
    monitor.record_operation(30.0, success=False, name="b")
    metrics = monitor._collect_metrics()
    assert metrics.request_count == 2
    assert metrics.error_count == 1
    assert metrics.response_time_ms == pytest.approx(20.0)
    assert metrics.success_rate == pytest.approx(0.5)
    # drained: a second collect sees no operations, reports 0, not a fresh random draw
    metrics2 = monitor._collect_metrics()
    assert metrics2.request_count == 0
    assert metrics2.response_time_ms == 0.0
    assert metrics2.success_rate == 1.0


def test_monitor_measure_context_manager_records():
    monitor = CoralTPUMonitor(MonitoringConfig(enabled=False))
    with monitor.measure("embed"):
        pass
    metrics = monitor._collect_metrics()
    assert metrics.request_count == 1
    assert metrics.error_count == 0


def test_extension_records_real_operations():
    monitor = CoralTPUMonitor(MonitoringConfig(enabled=False))
    ext = CoralNLPExtension(monitor=monitor)
    ext.generate_embedding("le chat noir")
    ext.classify_text("le chat noir")
    ext.add_document("d1", "le chat noir dort")
    ext.search("chat noir")
    metrics = monitor._collect_metrics()
    assert metrics.request_count == 3  # search + classify + embedding, add_document is host-side
    assert metrics.error_count == 0


def test_optimize_batch_returns_contiguous_copy():
    opt = CoralMemoryOptimizer()
    base = np.arange(24, dtype=np.float32).reshape(4, 6)
    strided = base[::2, ::2]
    assert not strided.flags["C_CONTIGUOUS"]
    out = opt.optimize_batch(strided)
    assert out.flags["C_CONTIGUOUS"]
    assert out.dtype == np.float32
    assert np.array_equal(out, strided)


def test_optimize_streaming_quantizes_large_float32_only():
    opt = CoralMemoryOptimizer(MemoryConfig(enable_streaming=True))
    large = np.random.randn(256, 256).astype(np.float32)  # 256 KiB
    small = np.ones((4, 4), dtype=np.float32)
    out = opt.optimize_streaming([large, small])
    assert out[0].dtype == np.int8
    assert out[0].nbytes == large.nbytes // 4
    assert out[1].dtype == np.float32
    # disabled: identity
    opt_off = CoralMemoryOptimizer(MemoryConfig(enable_streaming=False))
    assert opt_off.optimize_streaming([large]) == [large]
