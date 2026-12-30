"""StairsSmall UV checks using synthetic mortar, stone and grain."""
import unittest

import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter1d

from repair_steps import repair_steps


def fixture(drift):
    # Synthetic 4x version has progressive drift, six off-centre vertical
    # joints and a truncated ninth course, as in HD v0.2.
    if drift:
        width, rows = 128, [54, 116, 177, 238, 297, 357, 416, 479]
        joints = [None, 55, 68, None, 75, None, 86, 51, 58]
        radius = 2.4
    else:
        width, rows = 32, [12, 26, 40, 54, 68, 83, 97, 112]
        joints = [None, 14, 17, None, 19, None, 22, 13, 15]
        radius = 0.65
    y, x = np.indices((4 * width, width))
    lum = np.full(y.shape, 88.0)
    cuts = [0, *rows, len(y)]
    for i, joint in enumerate(joints):
        if joint is not None:
            inside = (y >= cuts[i]) & (y < cuts[i + 1])
            lum -= inside * 44 * np.exp(-0.5 * ((x - joint) / radius) ** 2)
    for row in rows:
        lum -= 48 * np.exp(-0.5 * ((y - row) / radius) ** 2)
    if drift:
        lum += 8 * np.cos(1.7 * x + 1.9 * y) + 10 * x / width
    rgba = np.dstack((lum + 3, lum, lum - 6, np.full_like(lum, 255)))
    return Image.fromarray(np.uint8(np.clip(rgba, 0, 255)))


class RepairStepsTest(unittest.TestCase):
    def test_joints_and_grain(self):
        original, hd = fixture(False), fixture(True)
        before = hd.tobytes()
        fixed = repair_steps(original, hd)
        self.assertEqual(hd.tobytes(), before)
        self.assertEqual(fixed.mode, 'RGBA')
        self.assertEqual(fixed.size, hd.size)
        np.testing.assert_array_equal(fixed.getchannel('A'), hd.getchannel('A'))
        np.testing.assert_allclose(np.mean(fixed, (0, 1)), np.mean(hd, (0, 1)), atol=0.1)
        level = np.asarray(fixed, dtype=float)[:, :, 1]
        rows = [49, 105, 161, 217, 275, 332, 388, 448]
        profile = level.mean(axis=1)
        for row in rows:
            self.assertLessEqual(abs(profile[row - 18:row + 19].argmin() - 18), 1)
        cuts = [0, *rows, 512]
        for course, joint in [(1, 58), (2, 70), (4, 78), (6, 90), (7, 53), (8, 61)]:
            band = level[cuts[course] + 8:cuts[course + 1] - 8].mean(axis=0)
            self.assertLessEqual(abs(gaussian_filter1d(band, 1).argmin() - joint), 1)
        self.assertLess(abs(level[:, 0] - level[:, -1]).mean(), 6)
        # A stretched final texel or a plain upscale of native RGB fails here.
        self.assertGreater(np.diff(level[-25:, 10:45], axis=0).std(), 3)
        self.assertGreater(np.diff(level[-25:, 84:110], axis=1).std(), 3)

    def test_reject_reapplication_other_layouts_and_transparency(self):
        original, hd = fixture(False), fixture(True)
        alpha = hd.copy()
        alpha.putalpha(127)
        for invalid in [repair_steps(original, hd), hd.resize((256, 512)), alpha,
                        Image.new('RGBA', hd.size, (85, 82, 77, 255))]:
            with self.assertRaises(ValueError):
                repair_steps(original, invalid)
        with self.assertRaises(ValueError):
            repair_steps(original.transpose(Image.Transpose.FLIP_TOP_BOTTOM), hd)


if __name__ == '__main__':
    unittest.main()
