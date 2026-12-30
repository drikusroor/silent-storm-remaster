"""Regression checks for small UV islands using synthetic inputs."""
import unittest

import numpy as np
from PIL import Image

from repair_parts import repair_parts


class RepairPartsTest(unittest.TestCase):
    def test_sign_outline_and_inset(self):
        old = Image.new('RGBA', (64, 64), (127, 127, 127, 255))
        old.paste((0, 0, 0, 255), (1, 1, 63, 63))
        hd = Image.new('RGBA', (256, 256), (0, 0, 0, 255))
        hd.paste((253, 222, 125, 255), (38, 52, 217, 205))
        result = np.asarray(repair_parts(5602, old, hd))
        y, x = np.where(result[..., 0] > 170)
        self.assertEqual((x.min(), y.min(), x.max(), y.max()), (52, 64, 207, 203))
        self.assertTrue((result[:, 0, 0] >= 125).all())
        self.assertTrue((result[..., 3] == 255).all())

    def test_return_central_seam_and_keep_grain(self):
        old = Image.new('RGBA', (64, 128), (85, 76, 48, 255))
        old.paste((0, 0, 0, 255), (31, 0, 34, 128))
        rgb = np.full((512, 256, 4), (84, 74, 46, 255), dtype=np.uint8)
        rgb[::2, :, :3] -= 14
        rgb[:, 105:116, :3] = 4
        hd = Image.fromarray(rgb)
        out = np.asarray(repair_parts(2191, old, hd))
        self.assertLess(out[:, 129, 1].mean(), 15)
        self.assertGreater(out[:, 110, 1].mean(), 60)
        self.assertGreater(out[:200, 30, 0].std(), 2)
        with self.assertRaises(ValueError):
            repair_parts(1489, old, hd)
        hd.putalpha(127)
        with self.assertRaises(ValueError):
            repair_parts(2191, old, hd)


if __name__ == '__main__':
    unittest.main()
