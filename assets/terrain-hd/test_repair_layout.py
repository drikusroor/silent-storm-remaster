"""Synthetic tests for UV counts, damage masks, dimensions and tile boundaries."""
import unittest

import numpy as np
from PIL import Image
from scipy.signal import find_peaks

from repair_layout import repair_layout


def image(w, h, joints):
    data = np.full((h, w, 4), 102, dtype=np.uint8)
    data[:, :, 3] = 255
    for x in joints:
        data[:, x:x+max(1, w//96), :3] = 32
    return Image.fromarray(data)


class LayoutTest(unittest.TestCase):
    def test_move_fasteners_independently_of_rail(self):
        old, hd = image(32, 128, []), image(128, 512, [])
        hd.paste((50, 63, 74, 255), (64, 280, 128, 478))
        old.paste((12, 12, 12, 255), (2, 102, 12, 104))
        hd.paste((12, 12, 12, 255), (8, 362, 48, 371))
        for key in (2060, 4730):
            fixed = np.asarray(repair_layout(key, old, hd))
            np.testing.assert_array_equal(fixed[:, 64:], np.asarray(hd)[:, 64:])
            self.assertLess(fixed[413, 20, 0], 38)
            self.assertGreater(fixed[368, 20, 0], 82)

    def test_tile_count_and_wrapping(self):
        old = image(64, 64, range(5, 59, 6))
        hd = image(256, 256, [17, 35, 52, 68, 85, 103, 121, 138, 155, 173, 190, 208, 226, 243])
        fixed = np.asarray(repair_layout(920, old, hd))
        np.testing.assert_array_equal(fixed[:, 0], fixed[:, -1])
        peaks = find_peaks(-fixed[:, :, 0].mean(0), prominence=15, distance=13)[0]
        self.assertEqual(len(peaks), 10)

    def test_missing_window_rail(self):
        old = image(32, 64, [])
        hd = image(128, 256, [])
        for im, pos, width in [(old, [21, 42], 2), (hd, [110], 8)]:
            for y in pos:
                im.paste((225, 225, 225, 255), (0, y, im.width, y + width))
        actual = np.asarray(repair_layout(753, old, hd))
        for row in (86, 169):
            self.assertGreater(actual[row:row+6, 55, 0].mean(), 185)
        self.assertLess(actual[110, 55, 0], 125)

    def test_border_unused_half_and_original_mask(self):
        old, hd = image(32, 256, []), image(128, 1024, [17, 48, 101])
        hd.paste((21, 20, 19, 0), (64, 0, 128, 1024))
        out = repair_layout(4650, old, hd)
        np.testing.assert_array_equal(out.getchannel('A'), hd.getchannel('A'))
        np.testing.assert_array_equal(np.asarray(out)[:, 64:], np.asarray(hd)[:, 64:])
        for key in (0, 2241, 1423, 3482):
            with self.assertRaises(ValueError):
                repair_layout(key, old, hd)


if __name__ == '__main__':
    unittest.main()
