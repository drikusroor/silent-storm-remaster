"""Wheel-track height checks. No external model or game data is required."""
import struct
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from build_relief import MATERIALS, native_road, sidecar
from prepare_sources import ReleaseResources
from build_ruts import ROADS, bake, lateral, road_profile, section


class RoadRutsTest(unittest.TestCase):
    def test_floor_bank_and_background(self):
        for snow in (False, True):
            with self.subTest(snow=snow):
                p = section(np.arange(230, dtype=np.float32), snow)
                self.assertAlmostEqual(float(p[0]), -11.5 if snow else -13, places=3)
                self.assertTrue(np.all(p[:85] < 0))
                self.assertTrue(1.5 < p[120] < 3)
                self.assertLess(float(np.max(np.abs(np.diff(p)))), 0.3)
                np.testing.assert_array_equal(p[180:], 0)

    def test_straight_and_arc_centres(self):
        for key, road in ROADS.items():
            with self.subTest(key=key):
                heights = road_profile(road)
                for center, shift in zip((280, 744), road.offsets):
                    center += shift
                    if road.path == 'right':
                        # Both bends are concentric at the upper-right, the
                        # longer road adds 1024 to each radius, not the gauge.
                        radius = road.size - 1024 + center
                        for angle in np.linspace(0.25, np.pi / 2 - 0.25, 5):
                            y = int(radius * np.sin(angle))
                            x = int(road.size - radius * np.cos(angle))
                            self.assertLess(heights[y, x], -10.5)
                            y = int((radius + 120) * np.sin(angle))
                            x = int(road.size - (radius + 120) * np.cos(angle))
                            self.assertGreater(heights[y, x], 1)
                    elif road.path == 'left':
                        # From the 70% coverage contour of the large bend.
                        for angle, shift in [(np.pi / 8, -123), (np.pi / 4, -90)]:
                            radius = 3072 + center + shift
                            y = int(radius * np.sin(angle))
                            x = int(radius * np.cos(angle))
                            self.assertLess(heights[y, x], -11)
                    elif road.path == 's':
                        # Offset along the normal at the common tangent.
                        y = int((1024 - (center - 512) * 0.8) / road.step)
                        x = int((1024 + (center - 512) * 0.6) / road.step)
                        self.assertLess(heights[y, x], -11)
                    else:
                        row = road.size // 2
                        self.assertLess(heights[row, center // road.step], -11)
                        self.assertGreater(heights[row, (center + 120) // road.step], 1)
                        self.assertEqual(heights[row, row], 0)

    def test_s_curve_is_continuous_across_the_diagonal(self):
        for key in (6166, 7409):
            road = ROADS[key]
            for offset in (-232, 0, 232):
                x = 1024 + offset * 0.6
                y = 1024 - offset * 0.8
                before = lateral(road, x - 0.8, y - 0.6)
                after = lateral(road, x + 0.8, y + 0.6)
                self.assertAlmostEqual(float(before), 512 + offset, places=3)
                self.assertAlmostEqual(float(after), 512 + offset, places=3)

    def test_original_size_matches_hd_depth_and_rejects_replaced_colour(self):
        for key in (6151, 6166):
            road = ROADS[key]
            size = road.size
            rgba = np.full((size, size, 4), 255, np.uint8)
            level = np.full((size, size), 128, np.uint8)
            result = bake(road, rgba, sidecar(level, MATERIALS[key].depth))
            tag, width, height, scale = struct.unpack_from('<4sHHf', result)
            self.assertEqual((tag, width, height), (b'S2R1', size, size))
            self.assertEqual(scale * size * 4, 32)
        with TemporaryDirectory() as work:
            root = Path(work)
            hd = ReleaseResources(root / 'hd')
            original = ReleaseResources(root / 'game' / 'res')
            for pack, message in [(original, 'original'), (hd, 'replacement')]:
                folder = pack.root / 'Textures'
                folder.mkdir(parents=True)
                (folder / '6151').write_bytes(b'changed')
                with self.assertRaisesRegex(ValueError, message):
                    native_road(hd, original, 6151)

    def test_coverage_mips_and_neutral_edges(self):
        road = ROADS[7408]
        size = road.size
        rgba = np.full((size, size, 4), 255, np.uint8)
        rgba[700:] = 0
        level = np.full((size, size), 128, np.uint8)
        level[:8] = 192
        level[450:463] = 64
        result = bake(road, rgba, sidecar(level, 0.007))
        tag, w, h, depth = struct.unpack_from('<4sHHf', result)
        self.assertEqual((tag, w, h, depth), (b'S2R1', size, size, 32 / size))
        expected = np.frombuffer(result, np.uint8, w * w, 12).reshape(w, w)
        self.assertLess(expected[455, 286], expected[400, 286])
        self.assertGreater(expected[400, 405], 128)
        np.testing.assert_array_equal(expected[700:, :], 128)
        np.testing.assert_array_equal(expected[[0, 1, -2, -1], :], 128)
        np.testing.assert_array_equal(expected[:, [0, 1, -2, -1]], 128)
        offset = 12
        while w:
            mip = np.frombuffer(result, np.uint8, w * w, offset).reshape(w, w)
            wanted = expected.reshape(w, size // w, w, size // w).mean((1, 3))
            np.testing.assert_array_equal(mip, np.rint(wanted))
            offset += w * w
            w //= 2
        self.assertEqual(offset, len(result))

    def test_prevent_reapplying_to_baked_or_truncated_map(self):
        rgba = np.full((1024, 1024, 4), 255, np.uint8)
        level = np.full((1024, 1024), 128, np.uint8)
        for payload in (sidecar(level, 0.03125), sidecar(level, 0.008)[:-1]):
            with self.assertRaisesRegex(ValueError, 'stage-three'):
                bake(ROADS[6258], rgba, payload)


if __name__ == '__main__':
    unittest.main()
