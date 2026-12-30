"""Exercise the audit and packing guards without shipping retail assets."""
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
from PIL import Image

from audit_relief import apply_overlay
from audit_structure import compare, rank, registration, stored_level
from build_pack import mmp
from build_quality import check_mmp, recipes
from test_repair_steps import fixture
from repair_steps import repair_steps


class QualityTest(unittest.TestCase):
    def test_progressive_stair_drift(self):
        ref, hd = fixture(False), fixture(True)
        meta = dict(density=4, logical_size=ref.size)
        before = compare(ref, mmp(hd), meta)
        after = compare(ref, mmp(repair_steps(ref, hd)), meta)
        self.assertGreaterEqual(before['y']['drift'], 6)
        self.assertGreaterEqual(before['moved'], 6)
        self.assertLessEqual(after['y']['drift'], 1)
        self.assertGreater(after['correlation'], .9)
        metrics = [dict(id=4436, role='color', name='steps', errors=[], stripes=[])]
        flagged = rank([dict(id=4436, **before)], metrics)
        self.assertEqual(flagged[0]['priority'], 1)
        self.assertEqual(rank([dict(id=4436, **after)], metrics), [])
        with self.assertRaises(ValueError):
            rank([], metrics)

    def test_localize_lost_row_in_atlas(self):
        base = np.full((96, 96), 163, dtype='f')
        base[8::16] = 31
        rows = np.hstack([base, base])
        damaged = rows.copy()
        damaged[40, 96:] = 163
        ref = Image.fromarray(rows.astype('uint8')).convert('RGBA')
        hd = Image.fromarray(damaged.astype('uint8')).resize((768, 384), Image.Resampling.NEAREST)
        check = compare(ref, mmp(hd), dict(density=4, logical_size=ref.size, calibration_grid=(2, 1)))
        left, right = check['cells']
        self.assertEqual(left['y']['drift'], 0)
        self.assertEqual(len(right['y']['original']) - len(right['y']['hd']), 1)
        self.assertEqual(right['index'], [1, 0])
        self.assertEqual(registration(np.zeros((12, 12)), np.zeros((12, 12))), {})
        with self.assertRaises(ValueError):
            registration(base, rows)
        with self.assertRaises(ValueError):
            stored_level(mmp(ref), 12)

    def test_guard_lower_mips_and_premultiplication(self):
        entry = dict(id=6258, alpha_encoding='premultiplied')
        a = mmp(Image.new('RGBA', (8, 8), (32, 31, 30, 63)))
        b = mmp(Image.new('RGBA', (8, 8), (38, 31, 30, 63)))
        check_mmp(entry, a, b)
        for bad in (b[:-1] + bytes([64]), b[:-4], b[:-4] + bytes([255]) + b[-3:], a):
            with self.assertRaises(ValueError):
                check_mmp(entry, a, bad)
        self.assertEqual(recipes()[4436][0], 'steps')

    def test_overlay_requires_alias_and_exact_dependencies(self):
        with TemporaryDirectory() as work:
            root = Path(work)
            (root / 'manifest.json').write_bytes(b'old')
            (root / 'Textures').mkdir()
            (root / 'relief').mkdir()
            row = dict(id=7, before='a', after='b', height_sha256=sha256(b'h').hexdigest())
            plan = dict(base_sha256=sha256(b'old').hexdigest(), textures=[row])
            (root / 'quality.json').write_text(json.dumps(plan))
            (root / 'relief/7.s2h').write_bytes(b'h')
            (root / 'Textures/7').write_bytes(b'm')
            def check():
                return apply_overlay(root, root, {7: dict(mmp_sha256='a')})
            with self.assertRaises(ValueError):
                check()
            (root / 'Textures' / str(7 | 0x01000000)).write_bytes(b'm')
            self.assertEqual(len(check()), 2)
            (root / 'relief/7.s2h').write_bytes(b'wrong')
            with self.assertRaises(ValueError):
                check()


if __name__ == '__main__':
    unittest.main()
