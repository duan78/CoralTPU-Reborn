"""Bit-exact W4A8 weight packing/unpacking codec for the Coral Edge TPU.

Stores two unsigned 4-bit weights (hi, lo in 0..15) per byte: b = 16 * hi + lo.
On the Edge TPU tiles, unpacking back to (hi, lo) is bit-exact on all 256 byte values using
the hardware's round-half-to-even arithmetic without any tie cases:
  1. hi = RNE((2 * b - 15) * (1 / 32))   # exact power-of-2 scale, |(2*lo - 15)/32| <= 15/32 < 0.5
  2. lo = b - 16 * hi                    # integer ADD with weights (w1=1, w2=-16)

This doubles effective on-chip weight capacity (~13.6 MB of weights in ~6.8 MB of SRAM,
enough for ~25-28M-parameter transformers resident on a single USB-C stick) and halves USB
weight transfer traffic for streamed models.
"""
from __future__ import annotations
import numpy as np


def pack_u4(hi: np.ndarray, lo: np.ndarray) -> np.ndarray:
  """Pack two uint8 arrays holding values in [0, 15] into one uint8 array (b = 16 * hi + lo)."""
  hi = np.asarray(hi, dtype=np.uint8)
  lo = np.asarray(lo, dtype=np.uint8)
  if hi.shape != lo.shape:
    raise ValueError(f"shape mismatch: {hi.shape} vs {lo.shape}")
  if hi.size and (int(hi.max()) > 15 or int(lo.max()) > 15):
    raise ValueError("values must be in [0, 15]")
  return ((hi << 4) | lo).astype(np.uint8)


def unpack_u4_tpu(packed: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
  """Unpack uint8 bytes into (hi, lo) using the exact Edge TPU arithmetic (RNE float32)."""
  b = np.asarray(packed, dtype=np.int32)
  acc = 2 * b - 15
  hi = np.rint(acc.astype(np.float32) * np.float32(1.0 / 32.0)).astype(np.int32)
  lo = b - 16 * hi
  return hi.astype(np.uint8), lo.astype(np.uint8)


def quantize_w4(weights: np.ndarray, group_size: int = 0) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
  """Asymmetric uint4 quantization of float weights.

  Returns (packed_u8, scales_f32, zero_points_u8).
  When group_size == 0, uses one scale/zp per tensor; otherwise packs along the last axis.
  The last dimension must be even (or padded by 1 zero column).
  """
  w = np.asarray(weights, dtype=np.float32)
  if group_size > 0:
    orig_shape = w.shape
    flat = w.reshape(-1, group_size)
    lo = flat.min(axis=1, keepdims=True)
    hi = flat.max(axis=1, keepdims=True)
    scales = np.maximum((hi - lo) / 15.0, 1e-12).astype(np.float32)
    zps = np.clip(np.rint(-lo / scales), 0, 15).astype(np.uint8)
    q = np.clip(np.rint(flat / scales) + zps, 0, 15).astype(np.uint8).reshape(orig_shape)
    scales_out, zps_out = scales.reshape(orig_shape[:-1] + (-1,)), zps.reshape(orig_shape[:-1] + (-1,))
  else:
    lo, hi = float(w.min()), float(w.max())
    scale = np.float32(max((hi - lo) / 15.0, 1e-12))
    zp = np.uint8(np.clip(np.rint(-lo / float(scale)), 0, 15))
    q = np.clip(np.rint(w / scale) + zp, 0, 15).astype(np.uint8)
    scales_out, zps_out = np.array(scale, np.float32), np.array(zp, np.uint8)
  flat_q = q.reshape(-1)
  if flat_q.size % 2:
    flat_q = np.append(flat_q, np.uint8(0))
  packed = pack_u4(flat_q[0::2], flat_q[1::2])
  return packed, scales_out, zps_out


def dequantize_w4(packed: np.ndarray, shape: tuple[int, ...], scales: np.ndarray, zps: np.ndarray,
                  group_size: int = 0) -> np.ndarray:
  """Dequantize packed W4A8 bytes back to float32 using the TPU-exact unpacker."""
  hi, lo = unpack_u4_tpu(packed)
  n = int(np.prod(shape))
  q = np.empty(hi.size * 2, dtype=np.uint8)
  q[0::2] = hi
  q[1::2] = lo
  q = q[:n].reshape(shape).astype(np.float32)
  if group_size > 0:
    q_g = q.reshape(-1, group_size)
    s_g = np.asarray(scales, np.float32).reshape(-1, 1)
    z_g = np.asarray(zps, np.float32).reshape(-1, 1)
    return ((q_g - z_g) * s_g).reshape(shape)
  return (q - np.float32(zps)) * np.float32(scales)


def estimate_on_chip_capacity(sram_budget_bytes: int = 7_876_608, scratch_bytes: int = 720_896) -> dict[str, float]:
  """Estimate resident weight capacity for INT8 vs W4A8 (reserving one reusable unpack scratch window)."""
  usable_w4_bytes = max(0, sram_budget_bytes - scratch_bytes)
  return {
      "int8_resident_mb": sram_budget_bytes / 1e6,
      "w4a8_stored_mb": usable_w4_bytes / 1e6,
      "w4a8_effective_weights_mb": (usable_w4_bytes * 2) / 1e6,
      "capacity_gain_x": (usable_w4_bytes * 2) / sram_budget_bytes if sram_budget_bytes else 0.0,
  }
