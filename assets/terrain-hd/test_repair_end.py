"""Independent StairsEnd03 atlas regression, no game assets required."""
import unittest

import numpy as np
from PIL import Image

from repair_end import repair_end


def fixture(drift):
    # Synthetic plate, shaft and right panel. Specify the native shapes
    # directly, independently of the inverse UV transform being tested.
    if drift:
        y, x = np.indices((1024, 512))
        cap, shaft, panel = (203, 736, 343, 776), (43, 954, 283, 997), (380, 647, 512, 959)
        seam_x, seam_y = 265, 291
    else:
        y, x = np.indices((256, 128)) * 4 + 1.5
        cap, shaft, panel = (200, 724, 340, 764), (44, 940, 280, 976), (376, 636, 512, 944)
        seam_x, seam_y = 262, 286
    base = np.zeros_like(y, dtype=float)
    base[y < (508 if drift else 500)] = 62
    base[(abs(x - seam_x) <= 3) & (y < 500)] = 12
    base[abs(y - seam_y) <= 3] = 18
    for x0, y0, x1, y1 in (cap, shaft, panel):
        base[(x0 <= x) & (x < x1) & (y0 <= y) & (y < y1)] = 75
    if drift:
        base += (base > 0) * 9 * np.sin(x * 1.5 + y * 1.8)
    return Image.fromarray(np.uint8(np.dstack((base, base * 0.9, base * 1.1, np.full_like(base, 255)))))


class RepairEndTest(unittest.TestCase):
    def test_islands_and_gutters(self):
        original, hd = fixture(False), fixture(True)
        before = hd.tobytes()
        fixed = repair_end(original, hd)
        self.assertEqual(hd.tobytes(), before)
        self.assertEqual(fixed.mode, 'RGBA')
        self.assertEqual(fixed.size, hd.size)
        np.testing.assert_array_equal(fixed.getchannel('A'), hd.getchannel('A'))
        np.testing.assert_allclose(np.mean(fixed, (0, 1)), np.mean(hd, (0, 1)), atol=0.1)
        level = np.asarray(fixed, dtype=float)[:, :, 0]
        self.assertLessEqual(abs(level[:260].mean(0).argmin() - 262), 3)
        self.assertLessEqual(abs(level[:350].mean(1).argmin() - 286), 3)
        for left, top, right, bottom in [(200, 724, 340, 764), (44, 940, 280, 976),
                                        (376, 636, 512, 944)]:
            region = level[top - 10:bottom + 10, left - 12:min(512, right + 12)]
            y, x = np.nonzero(region > 30)
            self.assertLessEqual(abs(x.min() - 12), 3)
            self.assertLessEqual(abs(x.max() - 11 - (right - left)), 3)
            self.assertLessEqual(abs(y.min() - 10), 3)
            self.assertLessEqual(abs(y.max() - 9 - (bottom - top)), 4)
        self.assertGreater(np.diff(level[740:750, 220:320], axis=1).std(), 4)
        self.assertFalse(level[778:914, :360].any())
        self.assertFalse(level[-25:].any())
        with self.assertRaises(ValueError):
            repair_end(original, fixed)

    def test_reject_other_layouts(self):
        original, hd = fixture(False), fixture(True)
        for invalid in [hd.convert('RGB'), hd.resize((512, 512)), hd.transpose(Image.Transpose.FLIP_TOP_BOTTOM),
                        Image.new('RGBA', hd.size, (1, 1, 1, 255))]:
            with self.assertRaises(ValueError):
                repair_end(original, invalid)
        with self.assertRaises(ValueError):
            repair_end(original.resize((128, 128)), hd)


if __name__ == '__main__':
    unittest.main()
