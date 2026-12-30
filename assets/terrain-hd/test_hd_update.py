"""Exercise HD update packaging without any installed game assets."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from build_hd_update import DXT, HEIGHT, append_shard, sha, verify
from build_relief import MATERIALS, NATIVE_ROADS
from build_ruts import ROADS
from build_surfaces import IDS


class HDUpdate(unittest.TestCase):
    def test_native_keys_and_integrity(self):
        with TemporaryDirectory() as work:
            folder = Path(work)
            archives = []
            append_shard(folder, archives, 'Textures.res', [((277, 277 | DXT), b'colour')])
            append_shard(folder, archives, 'Textures-9000.res',
                         [((277 | HEIGHT,), b'wood'), ((6151 | HEIGHT,), b'road')])
            manifest = dict(archives=archives, textures=[dict(id=277, mmp_sha256=sha(b'colour'))],
                            heights=[dict(key=277 | HEIGHT, sha256=sha(b'wood')),
                                     dict(key=6151 | HEIGHT, sha256=sha(b'road'))])
            verify(folder, manifest)
            manifest['heights'].pop()
            with self.assertRaises(ValueError):
                verify(folder, manifest)
            (folder / 'Textures-9000.res').write_bytes((folder / 'Textures-9000.res').read_bytes()
                                                      .replace(b'wood', b'moss'))
            with self.assertRaisesRegex(ValueError, 'Textures-9000'):
                verify(folder, manifest)

    def test_reviewed_heights(self):
        plan = json.loads(Path(__file__).with_name('approved_heights.json').read_bytes())['maps']
        self.assertEqual(len(plan), 179)
        self.assertEqual(set(map(int, plan)), MATERIALS.keys() | IDS.keys())
        tracks = {int(k) for k, item in plan.items() if item['type'] == 'S2R1'}
        self.assertEqual(tracks, set(ROADS))
        for key, digest in NATIVE_ROADS.items():
            self.assertEqual(plan[str(key)]['color_sha'], digest)


if __name__ == '__main__':
    unittest.main()
