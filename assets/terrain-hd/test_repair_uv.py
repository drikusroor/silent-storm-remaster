"""Asset-free regressions for the reviewed UV registrations."""
import unittest

import numpy as np
from PIL import Image

from build_pack import mmp
from repair_uv import IDS, repair_uv


def mask(size):
    # Not binary: mip rounding must be preserved too.
    return Image.fromarray(np.uint8(np.arange(size[0] * size[1]).reshape(size[::-1]) * 19))


class RepairUVTest(unittest.TestCase):
    def checked(self, key, src, hd):
        hd.putalpha(mask(hd.size))
        prior = hd.tobytes()
        fixed = repair_uv(key, src, hd)
        self.assertEqual(hd.tobytes(), prior)
        self.assertEqual((fixed.mode, fixed.size), ('RGBA', hd.size))
        self.assertNotEqual(prior, fixed.tobytes())
        before, after = mmp(hd), mmp(fixed)
        self.assertEqual(before[:8], after[:8])
        self.assertEqual(before[12:24], after[12:24])
        self.assertEqual(before[27::4], after[27::4])
        return np.asarray(fixed)

    def test_slab_joints(self):
        # Four contrast transitions in Concrete02_02.
        source = Image.new('RGBA', (64, 128))
        y = np.arange(512)
        levels = np.uint8(20 + 40 * np.searchsorted([92, 211, 337, 412], y, side='right'))
        hd = Image.fromarray(np.tile(levels[:, None], (1, 256))).convert('RGBA')
        fixed = self.checked(2914, source, hd)
        joints = np.flatnonzero(np.diff(fixed[:, 128, 0].astype(int)) > 19) + 1
        np.testing.assert_allclose(joints, [108, 250, 382, 456], atol=1)

    def test_paper_repeat_and_trim(self):
        source = Image.new('RGBA', (64, 128))
        hd = Image.new('RGBA', (256, 512), (20, 20, 20, 255))
        hd.paste((200, 200, 200, 255), (107, 210, 111, 229))
        result = self.checked(1608, source, hd)
        y, x = np.where(result[:, :, 0] > 120)
        self.assertAlmostEqual(float(np.mean(x)), 126, delta=2)
        self.assertAlmostEqual(float(np.mean(y)), 255, delta=2)
        hd.paste((220, 30, 30, 255), (0, 504, 256, 512))
        result = self.checked(1065, source, hd)
        np.testing.assert_array_equal(result[504:], np.asarray(hd)[504:])

    def test_chair_variants(self):
        source = Image.new('RGBA', (128, 128), (75, 53, 26, 255))
        hd = Image.new('RGBA', (512, 512), (19, 17, 15, 255))
        fixed = self.checked(4102, source, hd)
        broken = self.checked(4103, source, hd)
        np.testing.assert_array_equal(fixed, broken)
        np.testing.assert_array_equal(fixed[:394, :460], np.asarray(hd)[:394, :460])
        np.testing.assert_array_equal(fixed[495, 60, :3], [75, 53, 26])

    def test_only_extruded_regions(self):
        source = Image.new('RGBA', (128, 128), (75, 53, 26, 255))
        hd = Image.new('RGBA', (512, 512), (19, 17, 15, 255))
        hd.paste(mask((60, 56)).convert('RGBA'), (375, 248))
        fixed = self.checked(3167, source, hd)
        np.testing.assert_array_equal(fixed[:240], np.asarray(hd)[:240])
        np.testing.assert_array_equal(fixed[:, :366], np.asarray(hd)[:, :366])
        np.testing.assert_array_equal(fixed[273, 400], np.asarray(hd)[273, 400])
        np.testing.assert_array_equal(fixed[243, 368, :3], [75, 53, 26])

    def test_unrelated_inputs(self):
        source = Image.new('RGBA', (64, 256))
        hd = mask((256, 1024)).convert('RGBA')
        with self.assertRaises(ValueError):
            repair_uv(7065, source, hd)  # No repeated side columns
        with self.assertRaises(ValueError):
            repair_uv(4102, source, hd)
        with self.assertRaises(ValueError):
            repair_uv(7066, source, hd.convert('RGB'))
        self.assertEqual(IDS, tuple(sorted(set(IDS))))
        for key in (6258, 6535, 6537, 7063, 7064, 7094):
            self.assertNotIn(key, IDS)
            self.assertEqual(repair_uv(key, source, hd).tobytes(), hd.tobytes())


if __name__ == '__main__':
    unittest.main()
