"""Assemble the approved v0.3 overlays into a fresh, installer-compatible pack."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import struct
import subprocess
import sys

from build_pack import chunk
from build_relief import MATERIALS, NATIVE_ROADS
from build_ruts import ROADS
from build_surfaces import IDS
from bush_sprites import DONORS
from prepare_sources import ReleaseResources

DXT = 0x01000000
HEIGHT = 0x02000000


def sha(data):
    return hashlib.sha256(data).hexdigest()


def check(condition, message):
    if not condition:
        raise ValueError(message)


def append_shard(output, archives, name, items):
    data = bytearray(8)
    entries = []
    for keys, raw in items:
        entries.extend((key, len(data), len(raw)) for key in keys)
        data.extend(raw)
    index = b''.join(chunk(1, struct.pack('<i', key)) + chunk(2, struct.pack('<II', pos, size))
                     for key, pos, size in sorted(entries))
    struct.pack_into('<II', data, 0, 0x96948a22, len(data))
    data.extend(chunk(1, chunk(1, index)))
    (output / name).write_bytes(data)
    archives.append(dict(file=name, bytes=len(data), keys=len(entries), sha256=sha(data)))


def stage(base, layer, quality, bush, tuning, output):
    original = (base / 'manifest.json').read_bytes()
    manifest = json.loads(original)
    check(manifest['release'] == 'hd-v0.2' and sha(original) == quality['base_sha256'], 'Wrong base')
    output.mkdir(parents=True, exist_ok=True)
    check(not any(output.iterdir()), 'Use an empty destination')
    pack = ReleaseResources(base)
    assets = {x['id']: x for x in manifest['textures']}
    changes = {}
    for entry in quality['textures']:
        key = entry['id']
        asset = assets[key]
        path, pos, length = pack.index[key]
        data = (layer / 'Textures' / str(key)).read_bytes()
        check(pack.index[key | DXT] == (path, pos, length) and len(data) == length and
              (layer / 'Textures' / str(key | DXT)).read_bytes() == data and
              sha(data) == entry['after'] and asset['mmp_sha256'] == entry['before'], key)
        changes.setdefault(path.name, []).append((pos, data))
        asset.update(base_mmp_sha256=entry['before'], mmp_sha256=entry['after'], repair=entry['group'])
        if 'png_sha256' in asset:
            asset['base_png_sha256'] = asset.pop('png_sha256')
    normals = [a for a in assets.values() if a.get('role') == 'normal']
    for asset in normals:
        color = assets[asset['color_id']]
        check(('repair' in asset) == ('repair' in color), asset['id'])
        asset['color_mmp_sha256'] = color['mmp_sha256']
    check(len(normals) == 43 and sum('repair' in a for a in normals) == 19 and
          sum('repair' in a for a in assets.values()) == 313, 'Unexpected repair selection')

    archives = manifest['archives']
    for a in archives:
        src = base / a['file']
        dst = output / a['file']
        check(sha(src.read_bytes()) == a['sha256'], src)
        if sys.platform != 'darwin' or subprocess.call(['/bin/cp', '-c', src, dst]) != 0:
            shutil.copyfile(src, dst)
        if src.name in changes:
            with dst.open('r+b') as handle:
                for pos, data in changes[src.name]:
                    handle.seek(pos)
                    handle.write(data)
            a['sha256'] = sha(dst.read_bytes())

    shrubs = []
    for key, donor in DONORS.items():
        data = (layer / 'Textures' / str(key)).read_bytes()
        audit = bush[str(key)]
        check(key not in assets and sha(data) == audit['mmp_sha256'] and
              audit['donor'] == donor and audit['alpha_identical_all_mips'] and
              (layer / 'Textures' / str(key | DXT)).read_bytes() == data, key)
        w, h, levels = struct.unpack_from('<III', data, 12)
        assets[key] = dict(id=key, material=f'Bush01_{key - 6130:02}', category='vegetation',
                           logical_size=[w // 4, h // 4], physical_size=[w, h], density=4,
                           mips=levels, mmp_sha256=sha(data), source_mmp_sha256=audit['native_sha256'],
                           donor_id=donor, alpha_encoding='premultiplied')
        shrubs.append(((key, key | DXT), data))
    append_shard(output, archives, 'Textures-0152.res', shrubs)

    heights, records = [], []
    check(set(map(int, tuning['maps'])) == MATERIALS.keys() | IDS.keys(), 'Unexpected relief selection')
    for key in sorted(map(int, tuning['maps'])):
        item = tuning['maps'][str(key)]
        raw = (layer / 'relief' / f'{key}.s2h').read_bytes()
        kind, w, h, scale = struct.unpack_from('<4sHHf', raw)
        color_sha = NATIVE_ROADS[key] if key in NATIVE_ROADS else assets[key]['mmp_sha256']
        check(sha(raw) == item['height_sha'] and color_sha == item['color_sha'] and
              kind == (b'S2R1' if key in ROADS else b'S2H1') and 0 < scale <= 0.1 and
              len(raw) == item['bytes'] and (key in NATIVE_ROADS or
              [w, h] == assets[key]['physical_size']), key)
        heights.append(((key | HEIGHT,), raw))
        records.append(dict(id=key, key=key | HEIGHT, format=kind.decode(), physical_size=[w, h],
                            sha256=sha(raw), color_mmp_sha256=color_sha))
    append_shard(output, archives, 'Textures-9000.res', heights)
    manifest.update(name='HD world textures, wall normals and surface relief',
                    generation='Corrected HD v0.2 textures with matched normals, foliage and offline heights.',
                    release='hd-v0.3', base_release='hd-v0.2', textures=list(assets.values()),
                    heights=records, pack_sha256=archives[0]['sha256'])
    verify(output, manifest)
    (output / 'manifest.json').write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + '\n',
                                          encoding='utf-8')


def verify(output, manifest):
    pack = ReleaseResources(output)
    expected = set()
    for a in manifest['archives']:
        data = (output / a['file']).read_bytes()
        check(len(data) == a['bytes'] and sha(data) == a['sha256'], a['file'])
    for asset in manifest['textures']:
        key = asset['id']
        check(key not in expected and pack.index[key] == pack.index[key | DXT] and
              sha(pack.read(key)) == asset['mmp_sha256'], key)
        expected.update((key, key | DXT))
    for item in manifest['heights']:
        key = item['key']
        check(key not in expected and sha(pack.read(key)) == item['sha256'], key)
        expected.add(key)
    check(set(pack.index) == expected, 'Unexpected resources')
    print(f'Validated {len(expected)} keys in {len(manifest["archives"])} archives')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('base', 'layer', 'quality', 'bush', 'output'):
        parser.add_argument('--' + name, type=Path, required=True)
    parser.add_argument('--tuning', type=Path, default=Path(__file__).with_name('approved_heights.json'))
    args = parser.parse_args()
    stage(args.base, args.layer, json.loads(args.quality.read_bytes()), json.loads(args.bush.read_bytes()),
          json.loads(args.tuning.read_bytes()), args.output)
