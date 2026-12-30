"""Synthetic Road_02 coverage, tread and texture-transfer checks."""
import unittest

import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter

from repair_road import repair_road


def road_pair(seed):
    y, x = np.indices((256, 256), dtype=np.float32) + 0.5
    radius = np.hypot(256 - x, y)
    angle = np.arctan2(y, 256 - x)
    lane = np.abs(np.abs(radius - 128) - 58)
    alpha = np.clip((44 - lane) / 8, 0, 1)
    grooves = 12 * np.cos(angle * 50)
    color = 70 + grooves + 5 * np.sin(radius / 6)
    rgb = np.stack((color + 14, color, color - 12), axis=-1)
    rgba = np.dstack((rgb * alpha[..., None], alpha * 255))
    native = Image.fromarray(np.rint(rgba).astype(np.uint8))
    coverage = np.asarray(native.getchannel('A').resize((1024, 1024), Image.Resampling.LANCZOS))
    y, x = np.indices(coverage.shape, dtype=np.float32) + 0.5
    radius = np.hypot(1024 - x, y)
    random = np.random.default_rng(seed)
    hd = np.zeros((1024, 1024, 4), dtype=np.uint8)
    # Outer tyre has fine texture. Inside the turn only stretched rows remain.
    noise = random.uniform(-27, 27, coverage.shape)
    gray = np.where(radius > 512, 70 + noise, 55 + 7 * np.sin(y / 3))
    hd[..., :3] = np.rint(gray * (coverage / 255))[..., None]
    hd[..., 3] = coverage
    return native, Image.fromarray(hd), radius


class RoadRepairTest(unittest.TestCase):
    def test_mask_registration_and_source_immutability(self):
        native, hd, radius = road_pair(14)
        inputs = native.tobytes(), hd.tobytes()
        fixed = repair_road(native, hd)
        self.assertEqual(inputs, (native.tobytes(), hd.tobytes()))
        self.assertEqual(fixed.tobytes(), repair_road(native, hd).tobytes())
        result = np.asarray(fixed)
        np.testing.assert_array_equal(result[..., 3], np.asarray(hd)[..., 3])
        self.assertTrue(np.all(result[..., :3] <= result[..., 3:]))
        outside = (radius >= 680) & (radius < 810)
        np.testing.assert_array_equal(result[outside], np.asarray(hd)[outside])

        inner = (radius > 225) & (radius < 345)
        # Native-scale ridges must stay in place after the transfer.
        green = result[..., 1].astype(np.float32)
        target = np.asarray(native)[..., 1].astype(np.float32)
        low = gaussian_filter(green.reshape(256, 4, 256, 4).mean(axis=(1, 3)), 1.2)
        ref = gaussian_filter(target, 1.2)
        valid = inner.reshape(256, 4, 256, 4).all(axis=(1, 3))
        self.assertGreater(np.corrcoef(low[valid], ref[valid])[0, 1], 0.95)
        # The donor blend should not leave a grid at patch boundaries.
        for axis in (0, 1):
            delta = abs(green - np.roll(green, 1, axis))
            xy = np.indices(green.shape)[axis]
            regular = inner & (xy > 1)
            seam = xy % 16 == 0
            ratio = delta[regular & seam].mean() / delta[regular & ~seam].mean()
            self.assertTrue(0.8 < ratio < 1.2)

    def test_high_frequencies_depend_on_the_healthy_tyre(self):
        native, hd, radius = road_pair(14)
        _, other, _ = road_pair(27)
        inner = (radius > 225) & (radius < 345)
        np.testing.assert_array_equal(np.asarray(hd)[inner], np.asarray(other)[inner])
        left = np.asarray(repair_road(native, hd))[..., 1].astype(np.float32)
        right = np.asarray(repair_road(native, other))[..., 1].astype(np.float32)
        self.assertGreater((left - gaussian_filter(left, 1.75))[inner].std(), 8)
        self.assertGreater((left - right)[inner].std(), 10)

    def test_reject_bad_inputs(self):
        native, hd, _ = road_pair(14)
        with self.assertRaisesRegex(ValueError, 'RGBA'):
            repair_road(native, hd.convert('RGB'))
        bad = hd.copy()
        bad.putpixel((0, 0), (0, 0, 0, 255))
        with self.assertRaisesRegex(ValueError, 'coverage'):
            repair_road(native, bad)
        bad.putpixel((0, 0), (64, 0, 0, 0))
        with self.assertRaisesRegex(ValueError, 'premultiplied'):
            repair_road(native, bad)


if __name__ == '__main__':
    unittest.main()
