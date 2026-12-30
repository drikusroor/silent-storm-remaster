"""Synthetic board UV checks. No external assets or neural model required."""
import unittest

import numpy as np
from PIL import Image
from scipy.signal import find_peaks

from repair_boards import IDS, repair_boards


def boards(height, scale, joints, ends=(), paint=False):
    y, x = np.indices((height * scale, 64 * scale))
    value = np.full(y.shape, 128.0)
    if paint:
        cycles = 8 if scale == 1 else 9
        value += 34 * np.cos(cycles * 2 * np.pi * (x + y) / len(value) - 0.75)
    for joint in joints:
        value -= 55 * np.exp(-0.5 * ((x - joint) / (0.46 * scale)) ** 2)
    cuts = [0, *joints, value.shape[1]]
    for i, cut in enumerate(ends):
        value[:, cuts[i]:cuts[i + 1]] -= 42 * np.exp(
            -0.5 * ((y[:, cuts[i]:cuts[i + 1]] - cut) / (0.55 * scale)) ** 2)
    if scale == 4:
        value += 9 * np.cos(1.7 * x + 0.3 * y)
    rgba = np.dstack((value + 12, value, value - 9, np.full_like(value, 255)))
    return Image.fromarray(np.uint8(np.clip(rgba, 0, 255)))


class RepairBoardsTest(unittest.TestCase):
    def assert_layout(self, key, height, native_joints, hd_joints, ends=(), hd_ends=(), paint=False):
        native = boards(height, 1, native_joints, ends, paint)
        hd = boards(height, 4, hd_joints, hd_ends, paint)
        before = hd.tobytes()
        fixed = repair_boards(key, native, hd)
        self.assertEqual(hd.tobytes(), before)
        self.assertEqual((fixed.mode, fixed.size), ('RGBA', hd.size))
        np.testing.assert_array_equal(fixed.getchannel('A'), hd.getchannel('A'))
        np.testing.assert_allclose(np.mean(fixed, (0, 1)), np.mean(hd, (0, 1)), atol=0.1)
        level = np.asarray(fixed, dtype=float)[:, :, 1]
        profile = level.mean(axis=0)
        peaks = find_peaks(-profile, distance=18, prominence=21)[0]
        np.testing.assert_allclose(peaks, 4 * np.array(native_joints) + 1.5, atol=2)
        self.assertGreater(np.diff(level[16:-16, 8:28], axis=1).std(), 4)
        # Diagonal paint crosses the border at a nonzero gradient. Match
        # the original jump, including the direction of that gradient.
        ref = np.asarray(native, dtype=float)[:, :, 1]
        jump = ref[:, 0] - ref[:, -1]
        delta = (level[:, 0] - level[:, -1]).reshape(height, 4).mean(axis=1)
        self.assertLess(abs(delta - jump).mean(), 2)
        with self.assertRaises(ValueError):
            repair_boards(key, native, fixed)
        return level

    def test_extra_and_missing_boards_and_border(self):
        self.assert_layout(1398, 128, [11, 21, 32, 42, 53], [37, 72, 108, 146, 183, 219])
        self.assert_layout(7424, 64, [9, 18, 26, 36, 45, 54], [51, 102, 153, 204])
        self.assert_layout(1740, 16, [12, 25, 38, 50], [43, 87, 129, 171, 213])

    def test_align_transverse_ends(self):
        ends = [49, 20, 32, 48, 19]
        level = self.assert_layout(1444, 64, [12, 25, 38, 50], [40, 82, 126, 169, 211],
                                   ends, [166, 67, 111, 165, 66, 209])
        for x, y in zip([24, 76, 128, 178, 229], ends):
            profile = level[:, x - 10:x + 10].mean(axis=1)
            self.assertLessEqual(abs(profile.argmin() - (y * 4 + 1.5)), 2)

    def test_diagonal_paint_frequency(self):
        level = self.assert_layout(1402, 128, [11, 21, 32, 42, 53],
                                   [38, 73, 109, 146, 182, 218], paint=True)
        spectrum = np.abs(np.fft.rfft2(level - level.mean()))
        self.assertEqual(np.unravel_index(spectrum.argmax(), spectrum.shape), (8, 4))
        self.assertLess(spectrum[9].max(), spectrum[8, 4] * 0.08)

    def test_guardrails(self):
        self.assertEqual(len(IDS), len(set(IDS)))
        original = boards(128, 1, [11, 21, 32, 42, 53])
        hd = boards(128, 4, [37, 72, 108, 146, 183, 219])
        for key in [1403, 5969, 7427, 4436, 6458, -1]:
            with self.assertRaises(ValueError):
                repair_boards(key, original, hd)
        for wrong in [hd.convert('RGB'), hd.resize((32, 64)),
                      Image.new('RGBA', hd.size, (25, 23, 21, 255))]:
            with self.assertRaises(ValueError):
                repair_boards(1398, original, wrong)


if __name__ == '__main__':
    unittest.main()
