"""Small synthetic fixtures for the four shrub restoration recipes."""
import unittest
import numpy as np
from PIL import Image

from bush_sprites import build_bush, registration
from build_pack import mmp


def fixture():
    y, x = np.indices((128, 128))
    alpha = np.clip(128 + (58 - np.hypot(y - 64, x - 64)) * 12, 0, 255)
    vein = 0.1 + .2 * np.cos((x + y / 3) * .2) ** 4
    rgb = np.stack((alpha * vein, alpha * vein * 1.2, alpha * vein * .5, alpha), 2)
    native = Image.fromarray(rgb.astype(np.uint8))
    alpha_hd = native.getchannel("A").resize((512, 512), Image.Resampling.LANCZOS)
    hd = Image.new("RGBA", (512, 512), (0, 0, 0, 0))
    hd.putalpha(alpha_hd)
    return native, hd


class ShrubSprites(unittest.TestCase):
    def test_mask_mips_and_stored_rgb(self):
        native, donor_hd = fixture()
        hd = build_bush(6130, native, native, donor_hd)
        self.assertEqual(hd.size, (512, 512))
        self.assertEqual(mmp(hd)[27::4], mmp(donor_hd)[27::4])
        rgba = np.asarray(hd)
        self.assertTrue((rgba[:, :, :3].max(axis=2) <= rgba[:, :, 3]).all())
        self.assertGreater(registration(native, hd)["contrast"], .98)

    def test_donor_rgb_cannot_leak_into_result(self):
        native, donor_hd = fixture()
        white = Image.merge("RGBA", (donor_hd.getchannel("A"),) * 4)
        self.assertEqual(build_bush(6130, native, native, white).tobytes(),
                         build_bush(6130, native, native, donor_hd).tobytes())

    def test_mask_and_layout_mismatch_rejected(self):
        native, hd = fixture()
        altered = native.copy()
        altered.putpixel((0, 0), (0, 0, 0, 1))
        bad_hd = hd.copy()
        bad_hd.putpixel((0, 0), (0, 0, 0, 1))
        for key, donor, image in ((6130, altered, hd), (6130, native, bad_hd),
                                  (6130, native.convert("RGB"), hd), (5130, native, hd)):
            with self.assertRaises(ValueError):
                build_bush(key, native, donor, image)

    def test_matching_masks_alone_do_not_prove_registration(self):
        native, hd = fixture()
        shifted = native.transpose(Image.Transpose.FLIP_TOP_BOTTOM)
        shifted.putalpha(native.getchannel("A"))
        arr = np.asarray(shifted).copy()
        arr[:, :, :3] = np.minimum(arr[:, :, :3], arr[:, :, 3:4])
        with self.assertRaisesRegex(ValueError, "leaf contrast mismatch"):
            build_bush(6130, native, Image.fromarray(arr), hd)


if __name__ == "__main__":
    unittest.main()
