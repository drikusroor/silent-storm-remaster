"""Asset-independent regression tests for course registration and HD vector mips."""
import struct
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image
from scipy.signal import find_peaks

import repair_masonry as masonry


def rows(joints, base=85):
    y = np.arange(512)[:, None]
    distance = abs(y - np.asarray(joints)[None, :]).min(axis=1)
    luminance = base + 55 * np.exp(-0.5 * (distance / 1.6)**2)
    opaque = np.full((512, 256, 4), 255, dtype=np.uint8)
    opaque[..., :3] = np.rint(luminance)[:, None, None]
    return Image.fromarray(opaque)


def peaks(image):
    signal = np.asarray(image)[..., 1].mean(axis=1)
    return find_peaks(signal, distance=10, prominence=15)[0]


class MasonryRepairTest(unittest.TestCase):
    def test_extra_courses_removed_and_inputs_unchanged(self):
        target = [36, 86, 138, 189, 241, 291, 343, 393, 445, 496]
        native = rows(target).resize((64, 128), Image.Resampling.BOX)
        for key, positions in (
                (6926, [31, 70, 112, 152, 194, 234, 274, 314, 355, 396, 436, 476]),
                (6935, [26, 62, 98, 135, 173, 209, 248, 284, 323, 361, 400, 437, 475])):
            before = rows(positions)
            original = native.tobytes(), before.tobytes()
            after = masonry.repair_masonry(key, native, before)
            self.assertEqual((native.tobytes(), before.tobytes()), original)
            self.assertEqual(after.size, before.size)
            self.assertEqual(after.getextrema()[3], (255, 255))
            np.testing.assert_array_equal(peaks(after), target)
            self.assertEqual(after.tobytes(), masonry.repair_masonry(key, native, before).tobytes())

    def test_same_course_grid_for_distinct_brick07_variants(self):
        native = Image.new('RGBA', (64, 128), (90, 90, 90, 255))
        strips = []
        for key, pitch in ((7257, 15), (7258, 14), (7260, 16)):
            source = rows(range(8, 512, pitch))
            strips.append(peaks(masonry.repair_masonry(key, native, source)))
        self.assertEqual(len(strips[0]), 29)
        for positions in strips[1:]:
            np.testing.assert_array_equal(positions, strips[0])

    def test_sill_replaces_last_course(self):
        native = Image.new('RGBA', (64, 128), (100, 50, 25, 255))
        native.paste((175, 175, 175, 255), (0, 124, 64, 128))
        fixed = masonry.repair_masonry(6458, native, rows(range(11, 512, 17)))
        signal = np.asarray(fixed)[..., 1].mean(axis=1)
        self.assertGreater(signal[499:].mean() - signal[486:494].mean(), 85)

    def test_normal_mips_average_slopes_and_keep_axis_convention(self):
        # A directional gradient in image space must map to negative R,
        # positive G. Reversing the input also reverses both gradients.
        y, x = np.indices((512, 256))
        dx = np.where(x % 2, 0.1, 0.65)
        dy = np.where(y < 256, -0.22, -0.36)
        native = Image.new('RGBA', (64, 128), (205, 128, 229, 255))
        native.paste((51, 128, 229, 255), (0, 64, 64, 128))
        # Supply a zero-mean pattern over a scale much coarser than the
        # first mip but finer than the low-frequency normal filter.
        dx *= np.where(x % 16 < 8, 1, -1)
        dy *= np.where(y % 16 < 8, 1, -1)
        reverse = (-dx[::-1, ::-1], -dy[::-1, ::-1])
        with patch.object(masonry, 'gradients', side_effect=[(dx, dy), reverse]):
            data = masonry.repair_normal(6414, rows([10]), native, None)
        sig, fmt, average, width, height, count = struct.unpack_from('<6I', data)
        self.assertEqual((sig, fmt, width, height, count), (0x504d4d, 6, 256, 512, 9))
        offset = 24
        for level in range(count):
            bgra = np.frombuffer(data, 'u1', width*height*4, offset).reshape(height, width, 4)
            self.assertTrue(np.all(bgra[..., 3] == 255))
            normal = (bgra[..., 2::-1].astype(float) - 128) / 127
            np.testing.assert_allclose(np.linalg.norm(normal, axis=-1), 1, atol=0.007)
            if level == 0:
                self.assertEqual(average, int.from_bytes(np.rint(bgra.mean((0, 1))).astype('u1').tobytes(),
                                                         'little'))
                self.assertLess(normal[0, 0, 0], 0)
                self.assertGreater(normal[0, 0, 1], 0)
                slopes = normal[..., :2] / normal[..., 2:]
            else:
                slopes = slopes.reshape(height, 2, width, 2, 2).mean((1, 3))
                np.testing.assert_allclose(normal[..., :2] / normal[..., 2:], slopes, atol=0.014)
            offset += bgra.nbytes
            width //= 2
            height //= 2
        self.assertEqual(offset, len(data))

    def test_scope_and_invalid_inputs(self):
        self.assertEqual(masonry.NORMAL_IDS[757], 787)
        self.assertNotIn(6425, masonry.NORMAL_IDS)
        native = Image.new('RGBA', (64, 128), (100, 50, 25, 255))
        with self.assertRaises(ValueError):
            masonry.repair_normal(6425, rows([10]), native, None)
        with self.assertRaises(ValueError):
            masonry.repair_masonry(756, native, rows([10]))
        with self.assertRaises(ValueError):
            masonry.repair_masonry(7258, native, rows([10]))
        with self.assertRaises(ValueError):
            masonry.repair_masonry(6411, native, rows([10]).convert('RGB'))
        with self.assertRaises(ValueError):
            masonry.repair_masonry(6411, native, Image.new('RGBA', (256, 512)))


if __name__ == '__main__':
    unittest.main()
