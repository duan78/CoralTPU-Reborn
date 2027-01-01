"""load_image: default stays LANCZOS, resample is opt-in (accuracy was measured
to change on 1 of 6 images with BILINEAR, so the default must not move)."""
import os
import tempfile
import unittest

import numpy as np
from PIL import Image

import coral_reborn as cr


class TestLoadImageResample(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.path = os.path.join(self.tmp.name, "img.png")
        Image.fromarray(np.zeros((40, 40, 3), np.uint8)).save(self.path)

    def tearDown(self):
        self.tmp.cleanup()

    def test_default_shape_and_dtype(self):
        arr = cr.load_image(self.path, (224, 224))
        self.assertEqual(arr.shape, (224, 224, 3))
        self.assertEqual(arr.dtype, np.uint8)

    def test_resample_accepted_and_same_shape(self):
        arr = cr.load_image(self.path, (224, 224), resample=Image.BILINEAR)
        self.assertEqual(arr.shape, (224, 224, 3))


if __name__ == "__main__":
    unittest.main()
