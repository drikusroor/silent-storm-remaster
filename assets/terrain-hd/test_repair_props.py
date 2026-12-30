"""Synthetic fixture tests for the HD v0.2 prop correction recipes."""
import unittest

import numpy as np
from PIL import Image

from repair_props import IDS, repair_props


class PropRepairTest(unittest.TestCase):
    def test_padding_is_removed_without_moving_alpha(self):
        for key, w, h, left, right in ((5777, 128, 512, 12, 116), (7068, 256, 1024, 32, 224)):
            with self.subTest(key=key):
                native = Image.new("RGBA", (w // 4, h // 4), (86, 62, 45, 0))
                hd = Image.new("RGBA", (w, h))
                hd.paste((86, 62, 45, 255), (left, 0, right, h))
                repaired = repair_props(key, native, hd)
                self.assertEqual(repaired.convert("RGB").getextrema(), ((86, 86), (62, 62), (45, 45)))
                self.assertEqual(repaired.getchannel("A").tobytes(), hd.getchannel("A").tobytes())
                self.assertEqual(hd.getpixel((0, h // 2)), (0, 0, 0, 0))

    def test_peg_has_four_holes_in_native_positions(self):
        native = Image.new("RGBA", (32, 128), (60, 60, 60, 255))
        hd = Image.new("RGBA", (128, 512), (60, 60, 60, 255))
        for row in (72, 144, 214, 296, 362):
            hd.paste((200, 200, 200, 255), (68, row - 4, 75, row + 4))
        repaired = repair_props(1862, native, hd)
        profile = np.asarray(repaired)[:, 100, 0] > 100
        self.assertEqual(np.count_nonzero(np.diff(profile.astype(int)) == 1), 4)
        for row in (81, 169, 257, 345):
            self.assertTrue(profile[row])
        self.assertFalse(profile[362])

    def test_lift_grille_and_control_panel_are_unchanged(self):
        for key in (3824, 3825):
            with self.subTest(key=key):
                native = Image.new("RGBA", (256, 256), (85, 76, 64, 255))
                hd = Image.new("RGBA", (1024, 1024), (10, 8, 6, 32))
                repaired = repair_props(key, native, hd)
                for xy in ((0, 0), (163, 748), (180, 1023), (303, 1016)):
                    self.assertEqual(repaired.getpixel(xy), (85, 76, 64, 32))
                for box in ((164, 0, 304, 1016), (304, 0, 1024, 1024)):
                    self.assertEqual(repaired.crop(box).tobytes(), hd.crop(box).tobytes())

    def test_missing_islands_retain_packed_alpha(self):
        for key, w, h, xy in ((1663, 256, 128, (52, 33)), (1010, 256, 256, (218, 210)),
                              (4200, 1024, 512, (120, 371))):
            with self.subTest(key=key):
                native = Image.new("RGBA", (w // 4, h // 4), (91, 62, 37, 0))
                hd = Image.new("RGBA", (w, h), (1, 2, 3, 205))
                repaired = repair_props(key, native, hd)
                self.assertEqual(repaired.getpixel(xy), (91, 62, 37, 205))

    def test_dimensional_and_alpha_invariants(self):
        rng = np.random.default_rng(42)
        for key, w, h in ((935, 256, 256), (1472, 512, 256), (3548, 128, 512),
                          (3876, 512, 512), (4232, 256, 512), (5162, 128, 128)):
            with self.subTest(key=key):
                self.assertIn(key, IDS)
                native = Image.new("RGBA", (w // 4, h // 4), (91, 62, 37, 255))
                hd = Image.fromarray(rng.integers(0, 256, (h, w, 4), dtype=np.uint8))
                before = hd.tobytes()
                repaired = repair_props(key, native, hd)
                self.assertEqual((repaired.mode, repaired.size), ("RGBA", (w, h)))
                self.assertEqual(repaired.getchannel("A").tobytes(), hd.getchannel("A").tobytes())
                self.assertEqual(before, hd.tobytes())
                self.assertNotEqual(before, repaired.tobytes())

    def test_unknown_ids_and_invalid_layouts(self):
        native = Image.new("RGBA", (64, 32))
        hd = Image.new("RGBA", (256, 128))
        for key in (6054, 7331, 7713, -1):
            self.assertNotIn(key, IDS)
            self.assertEqual(repair_props(key, native, hd).tobytes(), hd.tobytes())
        for key, src, dst in ((1862, native, hd), (1663, native.convert("RGB"), hd),
                              (1663, native, hd.convert("RGB")), (1663, hd, hd)):
            with self.assertRaises(ValueError):
                repair_props(key, src, dst)


if __name__ == "__main__":
    unittest.main()
