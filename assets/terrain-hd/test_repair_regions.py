"""Synthetic repair checks. No game data or HD archive is required."""
import unittest

import numpy as np
from PIL import Image

from repair_regions import IDS, repair_regions


class RegionRepairTest(unittest.TestCase):
    def test_opaque_dials_keep_rgb_under_zero_alpha(self):
        for key in (3194, 3198, 3201, 3593):
            with self.subTest(key=key):
                native = Image.new("RGBA", (128, 128), (185, 164, 120, 0))
                hd = Image.new("RGBA", (512, 512), (0, 0, 0, 0))
                hd.paste((72, 65, 53, 255), (0, 360, 512, 512))
                hd.paste((98, 93, 79, 255), (100, 370, 101, 510))
                repaired = repair_regions(key, native, hd)
                self.assertEqual(repaired.getpixel((90, 90)), (185, 164, 120, 0))
                self.assertGreater(repaired.getpixel((100, 420))[0], repaired.getpixel((115, 420))[0])
                self.assertEqual(hd.getpixel((90, 90)), (0, 0, 0, 0))
                self.assertEqual(repaired.getchannel("A").tobytes(), hd.getchannel("A").tobytes())

    def test_table_patch_preserves_other_islands(self):
        native = Image.new("RGBA", (128, 128), (51, 35, 21, 255))
        hd = Image.new("RGBA", (512, 512), (0, 0, 0, 255))
        repaired = repair_regions(943, native, hd)
        self.assertEqual(repaired.getpixel((80, 510)), (51, 35, 21, 255))
        for xy in ((80, 463), (168, 511), (256, 256)):
            self.assertEqual(repaired.getpixel(xy), hd.getpixel(xy))

    def test_gate_moves_row_detail_inside_native_bars(self):
        native = Image.new("RGBA", (128, 64), (82, 82, 82, 0))
        hd = Image.new("RGBA", (512, 256), (82, 82, 82, 0))
        for i, top in enumerate((29, 79, 128, 177, 225)):
            dst = 28 + 44*i
            hd.paste((82, 82, 82, 255), (0, dst, 372, dst + 20))
            stripe = (100, top + 11, 104, top + 13)
            hd.paste((169, 169, 169, 0), stripe)
        repaired = repair_regions(813, native, hd)
        for i in range(5):
            row = 28 + 44*i
            self.assertGreater(repaired.getpixel((93, row + 10))[0], 95)
        self.assertEqual(repaired.getpixel((102, 236)), (82, 82, 82, 0))

    def test_stretched_wedge_does_not_replace_intact_centre(self):
        native = Image.new("RGBA", (128, 128), (71, 72, 73, 255))
        hd = Image.new("RGBA", (512, 512), (33, 33, 33, 255))
        repaired = repair_regions(5019, native, hd)
        for xy in ((500, 500), (480, 40)):
            self.assertEqual(repaired.getpixel(xy), (71, 72, 73, 255))
        self.assertEqual(repaired.getpixel((256, 256)), (33, 33, 33, 255))
        edge = repaired.getpixel((511, 370))[0]
        self.assertTrue(33 < edge < 71)

    def test_masks_and_dimensions(self):
        rng = np.random.default_rng(42)
        for key, w, h in ((813, 512, 256), (1668, 256, 128), (2502, 1024, 512),
                          (4776, 256, 256), (5183, 1024, 1024), (5201, 1024, 1024),
                          (5219, 256, 128), (7332, 128, 256)):
            with self.subTest(key=key):
                self.assertIn(key, IDS)
                native = Image.new("RGBA", (w//4, h//4), (57, 48, 36, 255))
                hd = Image.fromarray(rng.integers(0, 256, (h, w, 4), dtype=np.uint8))
                before = hd.tobytes()
                repaired = repair_regions(key, native, hd)
                self.assertEqual((repaired.mode, repaired.size), ("RGBA", (w, h)))
                self.assertEqual(repaired.getchannel("A").tobytes(), hd.getchannel("A").tobytes())
                self.assertEqual(before, hd.tobytes())
                self.assertNotEqual(before, repaired.tobytes())

    def test_scope_and_wrong_layouts(self):
        native = Image.new("RGBA", (64, 32))
        hd = Image.new("RGBA", (256, 128))
        self.assertEqual(repair_regions(-1, native, hd).tobytes(), hd.tobytes())
        for key, src, dst in ((813, native, hd), (5219, native.convert("RGB"), hd),
                              (5219, native, hd.convert("RGB")), (5219, hd, hd)):
            with self.assertRaises(ValueError):
                repair_regions(key, src, dst)


if __name__ == "__main__":
    unittest.main()
