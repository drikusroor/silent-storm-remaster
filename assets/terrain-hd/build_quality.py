"""Build a reviewed loose-file overlay for a scratch copy of HD v0.2.

Use the unmodified pack and original game resources as inputs. Existing HD
normal pairs and pilot relief maps are rebuilt only when their colour changes.
Nothing here runs during a game or release build.
"""
import argparse
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from build_pack import mmp
from build_relief import MATERIALS, deepbump, height_cell, sidecar
from build_ruts import ROADS, bake
from prepare_sources import ReleaseResources, decode_mmp
import repair_alignment
import repair_edges
import repair_flowers
import repair_layout
import repair_boards
import repair_masonry
import repair_parts
import repair_props
import repair_regions
import repair_uv
import repair_leaf_streaks
from repair_end import repair_end
from repair_road import repair_road
from repair_steps import repair_steps


PACK_SHA256 = '9eb9af59eca40eb3b745dadf5bfd7ee4c296e3f781e78222cd4e24044ae865d0'
ALIAS = 0x01000000


def recipes():
    result = {4436: ('steps', repair_steps), 4434: ('end', repair_end), 6258: ('road', repair_road)}
    for group, module in [('boards', repair_boards), ('regions', repair_regions),
                          ('props', repair_props), ('parts', repair_parts), ('masonry', repair_masonry),
                          ('alignment', repair_alignment), ('layout', repair_layout), ('edges', repair_edges),
                          ('uv', repair_uv), ('leaf_streaks', repair_leaf_streaks)]:
        for key in module.IDS:
            if key in result:
                raise ValueError(f'{key}: overlapping corrections')
            result[key] = (group, getattr(module, 'repair_' + group))
    return result


def digest(blob):
    return sha256(blob).hexdigest()


def sources(original, pack, entry):
    key = entry['id']
    data = pack.read(key)
    if digest(data) != entry['mmp_sha256'] or pack.read(key | ALIAS) != data:
        raise ValueError(f'{key}: expected matching v0.2 inputs and alias')
    source = original.read(entry.get('source_resource_id', key))
    native = decode_mmp(source)
    if entry.get('role') == 'normal':
        field, ref = 'source_mmp_sha256', source
    elif 'source_rgba_sha256' in entry:
        field, ref = 'source_rgba_sha256', native.tobytes()
    else:
        field, ref = 'source_rgb_sha256', native.convert('RGB').tobytes()
    if digest(ref) != entry[field]:
        raise ValueError(f'{key}: unexpected original texture')
    return native, data


def check_mmp(entry, before, after):
    key = entry['id']
    if (len(before) != len(after) or before[:8] != after[:8] or before[12:24] != after[12:24]
            or before[27::4] != after[27::4]):
        raise ValueError(f'{key}: header, mip chain or alpha changed')
    if before == after:
        raise ValueError(f'{key}: correction had no effect')
    if entry.get('alpha_encoding') == 'premultiplied':
        pixels = np.frombuffer(after, np.uint8, offset=24).reshape(-1, 4)
        if (pixels[:, :3] > pixels[:, 3:]).any():
            raise ValueError(f'{key}: broken premultiplied colour')


def height(key, corrected, model):
    mat = MATERIALS[key]
    rgba = np.asarray(corrected)
    parts = np.split(rgba, mat.cells, axis=1)
    raw = sidecar(np.hstack([height_cell(p, mat, model) for p in parts]), mat.depth)
    return bake(ROADS[key], rgba, raw) if key in ROADS else raw


def assemble(game, hd, output, model_path, flowers=None):
    if output.exists() or any(output.resolve().is_relative_to(root.resolve()) for root in (game, hd)):
        raise ValueError('Specify a new overlay directory outside both inputs')
    manifest = (hd / 'manifest.json').read_bytes()
    if digest(manifest) != PACK_SHA256:
        raise ValueError('Expected the audited HD v0.2 manifest')
    entries = {item['id']: item for item in json.loads(manifest)['textures']}
    tasks = recipes()
    pairs = {k: v['id'] for v in entries.values() if (k := v.get('color_id')) in tasks}
    if pairs != repair_masonry.NORMAL_IDS:
        raise ValueError('Recheck the affected HD normal pairs')
    flower_art = repair_flowers.load_art(flowers) if flowers else None
    model = deepbump(model_path)
    original, release = ReleaseResources(game / 'res'), ReleaseResources(hd)
    output.parent.mkdir(exist_ok=True, parents=True)
    records = []
    with TemporaryDirectory(dir=output.parent) as tmp:
        stage = Path(tmp)
        (stage / 'Textures').mkdir()
        (stage / 'relief').mkdir()

        def emit(key, old, new, group):
            check_mmp(entries[key], old, new)
            for alias in (key, key | ALIAS):
                (stage / 'Textures' / str(alias)).write_bytes(new)
            row = dict(id=key, group=group, before=digest(old), after=digest(new))
            records.append(row)
            return row

        for key, (group, repair) in sorted(tasks.items()):
            native, old = sources(original, release, entries[key])
            hd_image = decode_mmp(old)
            args = (native, hd_image) if key in (4436, 4434, 6258) else (key, native, hd_image)
            # Already in storage space, including premultiplied roads.
            redraw = key == 1663 and flower_art is not None
            image = repair_flowers.sample_flowers(native, hd_image, flower_art) if redraw else repair(*args)
            data = mmp(image)
            row = emit(key, old, data, group)
            if redraw:
                row['art_sha256'] = repair_flowers.ART_SHA256
            corrected = decode_mmp(data)
            if key in MATERIALS:
                payload = height(key, corrected, model)
                (stage / 'relief' / f'{key}.s2h').write_bytes(payload)
                row['height_sha256'] = digest(payload)
            if key in pairs:
                normal = pairs[key]
                ref, prior = sources(original, release, entries[normal])
                new = repair_masonry.repair_normal(key, corrected, ref, model)
                pair = emit(normal, prior, new, 'normal')
                pair.update(color_id=key, color_mmp_sha256=row['after'])
            print(key, group, row['after'][:12], flush=True)
        index = dict(base_sha256=PACK_SHA256, textures=records)
        (stage / 'quality.json').write_text(json.dumps(index, indent=2) + '\n', encoding='utf-8')
        stage.rename(output)
    print(len(tasks), 'colours,', len(pairs), 'normals,', len(tasks.keys() & MATERIALS.keys()), 'heights')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--game-dir', type=Path, required=True)
    parser.add_argument('--hd-dir', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--model', type=Path, required=True)
    parser.add_argument('--flowers', type=Path,
                        help='Reviewed RGBA illustration for Flowers00. Omit for the original-colour fallback.')
    args = parser.parse_args()
    assemble(args.game_dir, args.hd_dir, args.output, args.model, args.flowers)
