"""Asset-free checks for restoration of opaque RGB lost to padding."""
import unittest

import numpy as np
from PIL import Image

from repair_edges import IDS, repair_edges


def fixture(size):
    w, h = size
    y, x = np.indices((h, w), dtype=np.uint16)
    rgb = np.uint8(24 + (3 * y + x) % 87)
    alpha = np.where(x < 2, 0, np.where(x == 2, 80, 255))
    hd = Image.fromarray(np.uint8(np.dstack((rgb, rgb, rgb, alpha))))
    return hd.resize((w // 4, h // 4)), np.array(hd)


class RepairEdgesTest(unittest.TestCase):
    def checked(self, key, native, data):
        hd = Image.fromarray(data)
        before = hd.tobytes()
        fixed = repair_edges(key, native, hd)
        self.assertEqual(hd.tobytes(), before)
        self.assertEqual(fixed.mode, 'RGBA')
        self.assertEqual(fixed.size, hd.size)
        np.testing.assert_array_equal(fixed.getchannel('A'), data[:, :, 3])
        with self.assertRaises(ValueError):
            repair_edges(key, native, fixed)
        return np.asarray(fixed)

    def test_lower_edges(self):
        for key in (1850, 4108, 5024, 5025, 5027):
            with self.subTest(key=key):
                n, data = fixture((512 if key in (1850, 4108) else 1024, 512))
                data[462:, :250, :3] = data[461, :250, :3]
                fixed = self.checked(key, n, data)
                np.testing.assert_array_equal(fixed[:370], data[:370])
                np.testing.assert_array_equal(fixed[:, 330:], data[:, 330:])
                self.assertGreater(np.std(fixed[465:, 110, 0]), 10)

    def test_pipe(self):
        for key, inset in ((7063, 24), (7064, 31)):
            with self.subTest(key=key):
                n, data = fixture((256, 1024))
                data[:, :inset, :3] = data[:, inset:inset + 1, :3]
                data[:, -inset:, :3] = data[:, -inset - 1:-inset, :3]
                fixed = self.checked(key, n, data)
                for side in (slice(0, inset), slice(-inset, None)):
                    self.assertGreater(np.std(fixed[0, side, 0]), 3)

    def test_invalid_inputs(self):
        native, data = fixture((512, 512))
        hd = Image.fromarray(data)
        for key in IDS:
            with self.assertRaises(ValueError):
                repair_edges(key, native, hd)
        for key in (5026, 6879, 6880):
            with self.assertRaises(ValueError):
                repair_edges(key, native, hd)


if __name__ == '__main__':
    unittest.main()
