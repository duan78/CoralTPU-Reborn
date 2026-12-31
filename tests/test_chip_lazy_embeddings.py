"""Regression: Chip.inputs quantizes embedding rows lazily, bit-identical to the
whole-table formula, and returns copies the caller may not corrupt the cache with."""
import unittest

import numpy as np

import stories_chip
from coral import fused
from coral.codegen import layer as LY


def _qdict(res, cos_q, sin_q):
    return {"res": res, "cos": cos_q, "sin": sin_q}


class TestLazyEmbeddingRows(unittest.TestCase):
    def setUp(self):
        rng = np.random.RandomState(0)
        self.emb = rng.randn(32000, 288).astype(np.float32)
        self.res = fused.quantize_params(float(self.emb.min()), float(self.emb.max()))
        self.qb = [_qdict(self.res, fused.quantize_params(-1.0, 1.0), fused.quantize_params(-1.0, 1.0))]
        self.qm = [_qdict(self.res, fused.quantize_params(-1.0, 1.0), fused.quantize_params(-1.0, 1.0))]
        chip = stories_chip.Chip.__new__(stories_chip.Chip)
        chip.w = {"emb": self.emb}
        chip.qb, chip.qm = self.qb, self.qm
        chip.L = 6
        chip._rope = {}
        chip._xq = {}
        self.chip = chip

    def _expected_row(self, tok, res):
        return np.clip(np.rint(self.emb[tok] / res[0]) + res[1], 0, 255).astype(np.uint8)

    def test_rows_bit_identical_to_full_table_formula(self):
        for tok in (0, 1, 42, 31999):
            x, _, _ = self.chip.inputs(tok, 0)   # P == 1 -> qb
            np.testing.assert_array_equal(x, self._expected_row(tok, self.res))
            x2, _, _ = self.chip.inputs(tok, 3)  # P > 1 -> qm
            np.testing.assert_array_equal(x2, self._expected_row(tok, self.res))

    def test_only_visited_rows_are_cached(self):
        self.chip.inputs(7, 0)
        self.chip.inputs(7, 0)
        self.chip.inputs(8, 1)
        self.assertEqual(len(self.chip._xq), 2)  # (id(qb[0]), 7) and (id(qm[0]), 8)

    def test_returned_row_is_a_copy(self):
        x, _, _ = self.chip.inputs(7, 0)
        x[:] = 0
        x_again, _, _ = self.chip.inputs(7, 0)
        np.testing.assert_array_equal(x_again, self._expected_row(7, self.res))


if __name__ == "__main__":
    unittest.main()
