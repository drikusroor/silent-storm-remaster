"""Synthetic premultiplied leaf bands, including invisible strips."""
import unittest
import numpy as np
from PIL import Image

from build_pack import mmp
from repair_leaf_streaks import IDS, repair_leaf_streaks, visible_streaks


def fixture():
    native = Image.new("RGBA", (128, 128), (12, 21, 6, 248))
    native.paste((3, 5, 1, 50), (0, 0, 64, 128))
    alpha = native.getchannel("A").resize((512, 512), Image.Resampling.LANCZOS)
    a = np.asarray(alpha).astype(np.int32)
    rgb = np.zeros((512, 512, 3), dtype=np.int32)
    rgb[:] = (14, 21, 6)
    for y in range(160, 224):
        rgb[y, 80:152, 1] = 32 if y % 2 else 4
        rgb[y, 320:392, 1] = 32 if y % 2 else 4
    rgb = rgb * a[:, :, None] // 255
    return native, Image.fromarray(np.dstack((rgb, a)).astype(np.uint8))


class LeafStreakTest(unittest.TestCase):
    def test_only_visible_bands_in_both_orientations(self):
        src, hd = fixture()
        for rotated in (False, True):
            with self.subTest(rotated=rotated):
                if rotated:
                    src = src.transpose(Image.Transpose.TRANSPOSE)
                    hd = hd.transpose(Image.Transpose.TRANSPOSE)
                core = visible_streaks(hd)
                view = core.T if rotated else core
                self.assertTrue(view[180, 352])
                self.assertFalse(view[180, 100])
                self.assertFalse(view[70, 352])
                original = hd.tobytes()
                fixed = repair_leaf_streaks(687, src, hd)
                self.assertFalse(visible_streaks(fixed).any())
                self.assertEqual(hd.tobytes(), original)
                self.assertEqual(mmp(hd)[27::4], mmp(fixed)[27::4])
                old, new = np.asarray(hd), np.asarray(fixed)
                weak = old[:, :, 3] < 96
                self.assertTrue(np.array_equal(new[weak], old[weak]))
                self.assertTrue((new[:, :, :3] <= new[:, :, 3:4]).all())

    def test_flat_areas_and_out_of_scope_sprites_are_not_changed(self):
        native, hd = fixture()
        for i in (1906, 3370, 5747, 6130, -1):
            self.assertNotIn(i, IDS)
            self.assertEqual(repair_leaf_streaks(i, native, hd).tobytes(), hd.tobytes())
        flat = Image.new("RGBA", hd.size, (35, 40, 35, 255))
        self.assertFalse(visible_streaks(flat).any())

    def test_mismatched_mask_and_storage_rejected(self):
        native, hd = fixture()
        for key, src, target in ((1978, native, hd), (689, native.convert("RGB"), hd),
                                 (690, native, hd.convert("RGB"))):
            with self.assertRaises(ValueError):
                repair_leaf_streaks(key, src, target)
        hd.putpixel((0, 0), (0, 0, 0, 0))
        with self.assertRaisesRegex(ValueError, "different sprite mask"):
            repair_leaf_streaks(688, native, hd)
        hd.putpixel((0, 0), (200, 200, 200, 50))
        with self.assertRaisesRegex(ValueError, "non-premultiplied"):
            repair_leaf_streaks(688, native, hd)


if __name__ == "__main__":
    unittest.main()
