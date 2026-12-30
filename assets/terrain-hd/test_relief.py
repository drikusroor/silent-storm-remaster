"""Height authoring checks that require neither a trained model nor game data."""
import struct
import unittest

import numpy as np

from build_relief import Material, gradients, height_cell, integrate, sidecar


class MockNormals:
    """Map intensity into a synthetic directional slope in each 256² patch."""
    def run(self, outputs, inputs):
        x = inputs['input']
        return [np.concatenate((x, x, np.ones_like(x)), axis=1)]


class ReliefTest(unittest.TestCase):
    def test_patch_overlap_and_orientation(self):
        gray = np.random.default_rng(42).random((256, 512), dtype=np.float32)
        dx, dy = gradients(gray, MockNormals())
        np.testing.assert_allclose(dx, 1 - 2 * gray, atol=1e-6)
        np.testing.assert_allclose(dy, 2 * gray - 1, atol=1e-6)

    def test_sine_wave_integration(self):
        # The same wavelength along each axis on a non-square material.
        y, x = np.indices((32, 64))
        f = 2 * np.pi / 16
        dx, dy = f * np.cos(x * f), -f * np.sin(y * f)
        cutoff = 0.07
        gain = f ** 2 / (f ** 2 + cutoff ** 2) * np.exp(-0.26 * f ** 2)
        expected = gain * (np.sin(x * f) + np.cos(y * f))
        np.testing.assert_allclose(integrate(dx, dy, cutoff), expected, atol=1e-6)

    def test_thin_mip_tails(self):
        for shape in ((2, 8), (8, 2), (1, 1)):
            values = np.arange(np.prod(shape), dtype=np.uint8).reshape(shape) * 4
            data = sidecar(values, 0.03125)
            h, w = shape
            self.assertEqual(struct.unpack_from('<4sHHf', data), (b'S2H1', w, h, 0.03125))
            pos = 12
            while True:
                expected = values.reshape(h, shape[0] // h, w, shape[1] // w).mean((1, 3))
                actual = np.frombuffer(data, np.uint8, w * h, pos).reshape(h, w)
                np.testing.assert_array_equal(actual, expected)
                pos += w * h
                if w == h == 1:
                    break
                w, h = max(1, w // 2), max(1, h // 2)
            self.assertEqual(len(data), pos)

    def test_reject_unsupported_data(self):
        for depth in (0, -0.5, 0.11, np.nan, np.inf):
            with self.assertRaises(ValueError):
                sidecar(np.zeros((8, 8), dtype=np.uint8), depth)
        for shape in ((5, 4), (0, 4), (2, 8192)):
            with self.assertRaises(ValueError):
                sidecar(np.zeros(shape, dtype=np.uint8), 0.025)
        with self.assertRaises(ValueError):
            sidecar(np.zeros((4, 4), dtype=np.float32), 0.025)

    def test_transparent_edges_and_atlas_boundaries(self):
        rgba = np.random.default_rng(42).integers(0, 256, (256, 256, 4), dtype=np.uint8)
        rgba[..., 3] = 255
        for matte, cells in ((0, 4), (65, 1)):
            if matte:
                rgba[80:140, 80:140, :] = 0
            material = Material('Fixture', 0.018, 0.08, matte, cells)
            z = height_cell(rgba, material, MockNormals())
            self.assertGreater(z.std(), 1)
            np.testing.assert_array_equal(z[:, [0, -1]], 128)
            np.testing.assert_array_equal(z[[0, -1], :], 128)
            if matte:
                np.testing.assert_array_equal(z[rgba[..., 3] == 0], 128)


if __name__ == '__main__':
    unittest.main()
