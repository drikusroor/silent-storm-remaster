"""Flowers00 UV and alpha checks with synthetic assets."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
from PIL import Image

from build_pack import mmp
from repair_flowers import flower_uv, load_art, sample_flowers


class FlowerTest(unittest.TestCase):
    def test_pollen_centres_inside_the_correct_islands(self):
        points = ((6, 11.6, 158, 331), (6, 24.2, 171, 666), (20, 18.5, 575, 543),
                  (34.6, 24.8, 957, 671), (45, 13.8, 1256, 403), (51.3, 24, 1437, 641))
        for x, y, u, v in points:
            uv = flower_uv(np.array([[float(x)]]), np.array([[float(y)]]))
            np.testing.assert_allclose(np.asarray(uv).reshape(2), [v, u], atol=2)
        x = np.array([[5.5, 8.5, 13.6, 16.5, 42, 45, 47.5]])
        v, u = flower_uv(x, np.zeros_like(x))
        np.testing.assert_allclose(u, [[157, 243, 392, 486, 1140, 1263, 1335]], atol=6)
        np.testing.assert_equal(v, np.zeros_like(x))

    def test_unchanged_mip_masks_and_colours(self):
        native = Image.new('RGBA', (64, 32), (140, 123, 96, 255))
        hd = Image.new('RGBA', (256, 128), (12, 57, 8, 0))
        hd.paste((72, 81, 40, 255), (3, 4, 246, 115))
        art = np.full((887, 1774, 4), (202, 185, 137, 255), dtype='uint8')
        out = sample_flowers(native, hd, art)
        self.assertEqual(out.getpixel((52, 50)), (140, 123, 96, 255))
        self.assertEqual(mmp(out)[27::4], mmp(hd)[27::4])
        with self.assertRaises(ValueError):
            sample_flowers(native, hd.convert('RGB'), art)
        with self.assertRaises(ValueError):
            sample_flowers(native, hd, art[:200])

    def test_unreviewed_sheet(self):
        with TemporaryDirectory() as work:
            path = Path(work) / 'other.png'
            Image.new('RGBA', (1774, 887), (1, 2, 3, 255)).save(path)
            with self.assertRaises(ValueError):
                load_art(path)


if __name__ == '__main__':
    unittest.main()
