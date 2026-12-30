"""Data-free checks for measured HD alignment fixes."""
import unittest

from PIL import Image

from repair_alignment import IDS, repair_alignment


class AlignmentTest(unittest.TestCase):
    def test_pockets_belt_and_hem(self):
        src = Image.new("RGBA", (128, 128))
        hd = Image.new("RGBA", (512, 512), (0, 0, 0, 255))
        rows = ((93, 112), (141, 160), (309, 328), (414, 430))
        for row, _ in rows:
            hd.paste((225, 75, 4, 17), (0, row - 2, 512, row + 2))
        repaired = repair_alignment(3870, src, hd)
        for row, expected in rows:
            self.assertEqual(repaired.getpixel((100, expected)), (225, 75, 4, 255))
            self.assertEqual(repaired.getpixel((100, row)), (0, 0, 0, 17))
        self.assertEqual(hd.getpixel((100, 141)), (225, 75, 4, 17))

    def test_grip_and_receiver_have_distinct_offsets(self):
        src = Image.new("RGBA", (128, 64))
        hd = Image.new("RGBA", (512, 256))
        marks = ((56, 49, 64, 52), (60, 170, 64, 177), (352, 201, 352, 208))
        for x, y, _, _ in marks:
            hd.paste((221, 100, 71, 255), (x - 2, y - 2, x + 2, y + 2))
        repaired = repair_alignment(1979, src, hd)
        for x, y, expected_x, expected_y in marks:
            # Fractional sampling near a sharp edge can overshoot the input.
            pixel = repaired.getpixel((expected_x, expected_y))
            self.assertGreater(pixel[0], 200)
            self.assertEqual(pixel[3], 0)
            self.assertEqual(repaired.getpixel((x, y)), (0, 0, 0, 255))

    def test_truck_edges(self):
        src = Image.new("RGBA", (256, 512), (94, 63, 48, 0))
        hd = Image.new("RGBA", (1024, 2048), (2, 3, 5, 177))
        for key in (6499, 6500, 6501):
            with self.subTest(key=key):
                repaired = repair_alignment(key, src, hd)
                self.assertEqual(repaired.getpixel((20, 2040)), (94, 63, 48, 177))
                self.assertEqual(repaired.getpixel((800, 1700)), (2, 3, 5, 177))
                self.assertEqual(repaired.getchannel("A").tobytes(), hd.getchannel("A").tobytes())
                self.assertEqual(hd.getpixel((20, 2040)), (2, 3, 5, 177))
                if key == 6499:
                    self.assertEqual(repaired.getpixel((40, 1560)), (94, 63, 48, 177))
                if key == 6500:
                    self.assertEqual(repaired.getpixel((40, 1900)), (2, 3, 5, 177))
                    self.assertTrue(2 < repaired.getpixel((40, 1980))[0] < 94)

    def test_loco_centre_preserved(self):
        src = Image.new("RGBA", (1024, 1024), (94, 63, 48, 0))
        hd = Image.new("RGBA", (4096, 4096), (2, 3, 5, 177))
        repaired = repair_alignment(6877, src, hd)
        self.assertEqual(repaired.getpixel((1800, 1800)), (2, 3, 5, 177))
        for xy in ((12, 144), (28, 2990), (3760, 3850), (2190, 4095)):
            self.assertEqual(repaired.getpixel(xy), (94, 63, 48, 177))

    def test_layout_validation_and_untouched_ids(self):
        src = Image.new("RGBA", (128, 64))
        hd = Image.new("RGBA", (512, 256))
        self.assertEqual(repair_alignment(6878, src, hd).tobytes(), hd.tobytes())
        self.assertFalse(set(IDS).intersection({3875, 3876, 3824, 3825}))
        for key, a, b in ((6499, src, hd), (1979, src.convert("RGB"), hd),
                          (1979, src, hd.convert("RGB")), (1979, hd, hd)):
            with self.assertRaises(ValueError):
                repair_alignment(key, a, b)


if __name__ == "__main__":
    unittest.main()
