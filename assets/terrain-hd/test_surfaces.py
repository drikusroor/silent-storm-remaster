"""Small data-free tests of the additional surface baker and sidecar checks."""
from hashlib import sha256
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from audit_surfaces import analyse, decode_map
from build_relief import MATERIALS, Material, sidecar
from build_surfaces import (
    ANCHORS, FAMILIES, GUIDES, IDS, SURFACE, bake, check_corrections, guided_height, join_edges,
    parameters, plank_joints,
)


class SurfaceTests(unittest.TestCase):
    def test_selective_catalog(self):
        self.assertEqual(len(IDS), sum(map(len, FAMILIES.values())))
        self.assertEqual(set(SURFACE), set(FAMILIES))
        self.assertFalse(set(IDS) & set(MATERIALS))
        self.assertFalse(set(IDS) & {6494, 6935, 755, 6496, 1381, 2914, 1608, 777})
        self.assertTrue(set(GUIDES) <= set(IDS))
        self.assertTrue(set(ANCHORS) <= set(IDS))
        self.assertTrue(set(ANCHORS.values()) <= set(MATERIALS))

    def test_flat_hd_materials(self):
        smooth = {1101, 1102, 1103, 6202, 6205, *range(6267, 6271), 6275, 6283, 6284,
                  *range(1506, 1510), *range(1562, 1566), *range(6033, 6037), 6038,
                  *range(6044, 6048), 6049, 6050, 6051, *range(6057, 6061), 6064, *range(6068, 6072),
                  *range(6074, 6078), 6082}
        self.assertFalse(smooth.intersection(set(MATERIALS) | set(IDS)))
        self.assertTrue({3108, 3244, 6258, 7408, 4916} <= set(MATERIALS))
        self.assertTrue({277, 1397, 3710, 7273, 6288, 6418} <= set(IDS))

    def test_uncorrected_sources_rejected(self):
        manifest = {277: dict(mmp_sha256=sha256(b'base').hexdigest())}
        with self.assertRaises(ValueError):
            check_corrections([277], manifest, [], None)
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp)
            (path / 'Textures').mkdir()
            (path / 'Textures' / '277').write_bytes(b'corrected')
            check_corrections([277], manifest, [path], None)
            (path / 'Textures' / '277').write_bytes(b'base')
            with self.assertRaises(ValueError):
                check_corrections([277], manifest, [path], None)

    def test_uv_layout(self):
        earth = dict(id=672, physical_size=[1024, 256], calibration_grid=[4, 1], material='soil')
        self.assertEqual(parameters(earth, {'tile': 1}).cells, 4)
        for changes in (dict(physical_size=[1024, 512]), dict(calibration_grid=[1, 1])):
            with self.assertRaises(ValueError):
                parameters({**earth, **changes}, {'tile': 1})
        with self.assertRaises(ValueError):
            parameters(earth, {'wall': 1})

    def test_atlas_cells_independent(self):
        image = np.full((32, 128, 4), 255, np.uint8)
        image[..., 0] = np.repeat([10, 20, 30, 40], 32)
        with patch('build_surfaces.height_cell', side_effect=lambda part, *_: part[..., 0]) as fn:
            result = bake(image, Material('soil', .0025, .08, cells=4), 'earth', None)
            self.assertEqual(fn.call_count, 4)
            self.assertTrue(all(call.args[0].shape == (32, 32, 4) for call in fn.call_args_list))
            np.testing.assert_array_equal(result, image[..., 0])

    def test_opaque_and_premultiplied(self):
        image = np.full((32, 32, 4), 255, np.uint8)
        image[1, 2, 3] = 0
        with self.assertRaises(ValueError):
            bake(image, Material('brick', .016, .08), 'brick', None)
        with self.assertRaises(ValueError):
            bake(image, Material('path', .004, .08, 48), 'path', None)
        image[1, 2] = 0
        with patch('build_surfaces.height_cell', return_value=np.zeros((32, 32), np.uint8)):
            with self.assertRaises(ValueError):
                bake(image, Material('path', .004, .08, 48), 'path', None)

    def test_wood_only_follows_painted_seams(self):
        wood = np.full((64, 64, 4), 100, np.uint8)
        level = np.full((64, 64), 128, np.uint8)
        np.testing.assert_array_equal(plank_joints(wood, False), level)
        wood[:, 12:14, :3] = 10
        result = plank_joints(wood, False)
        self.assertLess(result[32, 12], result[32, 14])
        np.testing.assert_array_equal(plank_joints(wood.transpose(1, 0, 2), True), result.T)
        np.testing.assert_array_equal(result[:, 40:], level[:, 40:])

    def test_boards_have_no_relief_outside_joints(self):
        rng = np.random.default_rng(3589)
        wood = rng.integers(87, 113, (256, 256, 4), dtype=np.uint8)
        wood[..., 3] = 255
        wood[:, 50:52, :3] = 12
        wood[:, 101:103, :3] = 10
        wood[118:120, 52:101, :3] = 23  # one butt joint
        wood[81:88, 69:76, :3] = 10     # knot
        wood[:, 81, :3] = 75            # long grain inside a plank
        with patch('build_surfaces.height_cell', side_effect=AssertionError('unexpected inference')):
            z = bake(wood, Material('Deck01', .009, .11), 'deck', None)
        self.assertLess(z[45, 50], 50)
        self.assertLess(z[118, 79], 70)
        self.assertEqual(z.max(), 128)
        np.testing.assert_array_equal(z[:, 110:], 128)
        np.testing.assert_array_equal(z[:110, 58:94], 128)
        np.testing.assert_array_equal(z[[0, -1]], 128)

    def test_seam_anchor(self):
        first = np.random.default_rng(42).integers(256, size=(64, 32), dtype=np.uint8)
        opposite = 255 - first
        for anchor in (None, first):
            a = join_edges(first, anchor)
            b = join_edges(opposite, anchor)
            np.testing.assert_array_equal(a[0], b[-1])
            np.testing.assert_array_equal(a[:, 0], b[:, -1])
            np.testing.assert_array_equal(a[8:-8, 8:-8], first[8:-8, 8:-8])
        with self.assertRaises(ValueError):
            join_edges(first, first.T)

    def test_engine_normal_axis_signs(self):
        level = np.full((64, 64), 128, np.uint8)
        normal = np.empty((64, 64, 4), np.uint8)
        normal[:] = (128, 128, 255, 255)
        with self.assertRaises(ValueError):
            guided_height(level, normal, .08)
        for channel in (0, 1):
            guide = normal.copy()
            phase = np.indices(level.shape)[1 - channel] * (2*np.pi / 32.)
            guide[..., channel] = np.rint(128 + 50 * np.sin(phase))
            result = guided_height(level, guide, .08)
            self.assertGreater(np.corrcoef(result.ravel(), np.cos(phase).ravel())[0, 1], .99)

    def test_complete_mips_and_neutral_edges(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp)
            (path / 'relief').mkdir()
            target = path / 'relief' / '6294.s2h'
            field = np.full((32, 64), 128, np.uint8)
            field[4:-4, 4:-4] = 191
            data = sidecar(field, .007)
            target.write_bytes(data)
            record = dict(id=6294, family='path', matte=48, cells=1, size=[64, 32],
                          depth=.007, s2h_sha256=sha256(data).hexdigest())
            z = decode_map(path, record)
            rgba = np.full((32, 64, 4), 255, np.uint8)
            self.assertEqual(analyse(z, rgba, record, None)['seam'], [0, 0])
            z[0, 10] = 129
            with self.assertRaises(ValueError):
                analyse(z, rgba, record, None)
            target.write_bytes(data[:-1])
            record['s2h_sha256'] = sha256(data[:-1]).hexdigest()
            with self.assertRaises(ValueError):
                decode_map(path, record)


if __name__ == '__main__':
    unittest.main()
