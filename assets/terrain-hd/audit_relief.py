"""Audit a built HD overlay against a game copy. Requires Pillow, NumPy and SciPy.

Run with --game-dir <copy> --hd-dir <res-hd> --output <new.json>.
All similarity and seam metrics are triage hints, never automatic repair criteria.
"""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import struct

import numpy as np
from PIL import Image
from scipy.ndimage import find_objects, label

from audit_texture_groups import read_database
from prepare_sources import ReleaseResources, decode_mmp


def blocks(mask, minimum=3):
    labels, count = label(mask)
    if count:
        sizes = np.bincount(labels.ravel())
        for i, (sy, sx) in enumerate(find_objects(labels), 1):
            if sizes[i] >= minimum:
                yield int(sizes[i]), [sx.start * 16, sy.start * 16, sx.stop * 16, sy.stop * 16]


def stripes(pixels, native):
    """Repeated rows/columns in opaque 16x16 blocks. Ignore flat fills."""
    h, w = pixels.shape
    a = pixels[:h // 16 * 16, :w // 16 * 16].reshape(h // 16, 16, w // 16, 16)
    visible = (a >= 0xc0000000).sum((1, 3)) >= 241
    dx = (a[:, :, :, :-1] == a[:, :, :, 1:]).sum((1, 3))
    dy = (a[:, :-1, :, :] == a[:, 1:, :, :]).sum((1, 3))
    matches = []
    for axis, first, second in [('x', dx, dy), ('y', dy, dx)]:
        for size, box in blocks(visible & (first >= 228) & (second <= 48)):
            x, y, right, bottom = (i // 4 for i in box)
            rgb = native[y:bottom, x:right, :3].astype('f')
            variation = min(float(np.abs(np.diff(rgb, axis=i)).mean()) for i in (0, 1))
            matches.append(dict(axis=axis, blocks=size, box=box, native_variation=round(variation, 2)))
    return sorted(matches, key=lambda x: -x['blocks'])


def duplicates(pixels, native):
    # Find exact copies at aligned offsets only. A 32px HD block corresponds
    # to an 8px native block. Do not flag intentional repeats in the original.
    h, w = pixels.shape
    blocks_hd = pixels[:h // 32 * 32, :w // 32 * 32].reshape(h // 32, 32, w // 32, 32)
    visible = (blocks_hd >= 0xc0000000).sum((1, 3)) >= 964
    seen = {}
    matches = []
    for y, x in zip(*np.nonzero(visible)):
        stamp = blocks_hd[y, :, x, :].tobytes()
        if stamp not in seen:
            seen[stamp] = (y, x)
            continue
        i, j = seen[stamp]
        before = native[i*8:i*8+8, j*8:j*8+8, :3]
        other = native[y*8:y*8+8, x*8:x*8+8, :3]
        if mean_difference(before, other) < 12:
            continue
        # Flat fills and bands are already covered by the other checks.
        gray = np.frombuffer(stamp, 'u1').reshape(32, 32, 4)[:, :, :3].mean(axis=2)
        if gray.std() >= 4 and all(np.abs(np.diff(gray, axis=k)).mean() >= 1 for k in (0, 1)):
            matches.append([int(j * 32), int(i * 32), int(x * 32), int(y * 32)])
    return matches


def mean_difference(a, b):
    return float(np.abs(a.astype('f') - b).mean())


def seam(channel, axis):
    # Compare border jump to typical first differences in 8 adjacent lines.
    a = np.swapaxes(channel, axis, 0)
    edge = mean_difference(a[0], a[-1])
    inner = np.r_[a[:9].astype('f'), a[-9:].astype('f')]
    typical = (mean_difference(inner[:8], inner[1:9]) + mean_difference(inner[9:-1], inner[10:])) / 2
    return round(edge, 2), round(max(edge - typical, 0), 2)


def atlas_seams(image, variants, axis):
    # At terrain borders the next square can be any variant, including
    # the current one. Keep the worst transition across all pairs.
    cells = np.split(image, variants, axis=1)
    return [mean_difference(np.take(a, -1, axis=axis), np.take(b, 0, axis=axis))
            for a in cells for b in cells]


def color_metrics(entry, native, data, wrap, variants=1):
    im = decode_mmp(data)
    if im.size != tuple(x * 4 for x in native.size) or im.size != tuple(entry['physical_size']):
        raise ValueError(f"{entry['id']} needs a separate size audit")
    raw = np.frombuffer(data, '<u4', offset=24, count=im.width * im.height).reshape(im.height, im.width)
    alpha = im.getchannel('A')
    expected = native.getchannel('A').resize(im.size, Image.Resampling.LANCZOS)
    diff = np.abs(np.asarray(expected).astype('i2') - np.asarray(alpha))
    metrics = dict(native_mask=bool(entry.get('native_alpha_reference')),
                   native_coverage=round(float((np.asarray(native.getchannel('A')) >= 128).mean()) * 100, 2),
                   hd_coverage=round(float((np.asarray(alpha) >= 128).mean()) * 100, 2),
                   alpha_max=int(diff.max()), alpha_mean=round(float(diff.mean()), 4),
                   alpha_lost=int(((np.asarray(expected) >= 192) & (np.asarray(alpha) <= 64)).sum()))
    if entry.get('alpha_encoding') == 'premultiplied':
        a = raw >> 24
        metrics['bad_premultiplied'] = int(sum(np.count_nonzero(((raw >> k) & 255) > a)
                                               for k in (0, 8, 16)))
    ref = np.asarray(native)
    metrics['stripes'] = stripes(raw, ref)
    metrics['duplicates'] = duplicates(raw, ref)
    # Downsample each stored channel once. Resizing straight RGBA would
    # premultiply the RGB of already premultiplied sprites a second time.
    small = np.stack([np.asarray(c.resize(native.size, Image.Resampling.BOX)) for c in im.split()], 2)
    visible = (ref[:, :, 3] >= 192) & (small[:, :, 3] >= 192)
    metrics['rgb_pixels'] = int(visible.sum())
    if visible.any():
        old = ref[:, :, :3].astype('f')
        new = small[:, :, :3].astype('f')
        err = np.abs(new - old).mean(2)
        metrics['rgb_mae'] = round(float(err[visible].mean()), 2)
        metrics['rgb_large_pct'] = round(float((err[visible] > 45).mean()) * 100, 2)
        # Native detail missing from a rectangular patch, including gray
        # fills and stretched areas with no adjacent bit-identical pixels.
        def regions(a):
            h, w = a.shape
            return a[:h // 4 * 4, :w // 4 * 4].reshape(h // 4, 4, w // 4, 4)

        valid = regions(visible).all((1, 3))
        before = regions(old.mean(2)).std((1, 3))
        after = regions(new.mean(2)).std((1, 3))
        missing = valid & (before >= 6) & (after <= 1.0) & (regions(err).mean((1, 3)) >= 12)
        metrics['lost'] = sorted(blocks(missing), reverse=True)[:3]
        if variants > 1 and visible.all():
            metrics['terrain_seams'] = []
            for axis in (0, 1):
                before = atlas_seams(old, variants, axis)
                after = atlas_seams(new, variants, axis)
                i = int(np.argmax(np.subtract(after, before)))
                metrics['terrain_seams'].append(dict(axis='yx'[axis], pair=divmod(i, variants),
                                                     jump=round(after[i], 2), original_jump=round(before[i], 2),
                                                     extra=round(after[i] - before[i], 2)))
        elif wrap and visible.all() and min(native.size) >= 16:
            metrics['seams'] = []
            for axis in (0, 1):
                jump, excess = seam(new, axis)
                orig_jump, orig_excess = seam(old, axis)
                metrics['seams'].append(dict(axis='yx'[axis], jump=jump, original_jump=orig_jump,
                                             extra=round(excess - orig_excess, 2)))
    return metrics


def apply_overlay(hd_dir, overlay, textures):
    """Verify all delta files against their declared inputs before auditing the combined view."""
    plan = json.loads((overlay / 'quality.json').read_text(encoding='utf-8'))
    if sha256((hd_dir / 'manifest.json').read_bytes()).hexdigest() != plan['base_sha256']:
        raise ValueError('Overlay belongs to a different HD pack')
    expected, heights = set(), set()
    for row in plan['textures']:
        key = row['id']
        entry = textures[key]
        if str(key) in expected or entry['mmp_sha256'] != row['before']:
            raise ValueError(f'{key}: duplicate or incompatible override')
        expected.update((str(key), str(key | 0x01000000)))
        entry['mmp_sha256'] = row['after']
        if entry.get('role') == 'normal':
            if entry['color_id'] != row['color_id']:
                raise ValueError(f'{key}: unrelated normal pair')
            entry['color_mmp_sha256'] = row['color_mmp_sha256']
        if 'height_sha256' in row:
            path = overlay / 'relief' / f'{key}.s2h'
            heights.add(path.name)
            if sha256(path.read_bytes()).hexdigest() != row['height_sha256']:
                raise ValueError(f'{key}: height payload')
    for folder, files in [('Textures', expected), ('relief', heights)]:
        if {p.name for p in (overlay / folder).iterdir()} != files:
            raise ValueError(f'Missing or unexpected files in overlay {folder}')
    return expected


def audit(game_dir, hd_dir, overlay=None):
    game = ReleaseResources(game_dir / 'res')
    pack = ReleaseResources(hd_dir)
    manifest = json.loads((hd_dir / 'manifest.json').read_text(encoding='utf-8'))
    textures = {a['id']: a for a in manifest['textures']}
    if len(textures) != len(manifest['textures']):
        raise ValueError('Duplicate texture IDs in HD manifest')
    changed = apply_overlay(hd_dir, overlay, textures) if overlay else set()
    tables = read_database(game_dir / 'game.db')
    wrap = {r['TextureID'] for r in tables[9]['records'] if r['AddressMode'] == 'Wrap'}
    wrap.update(r['ID'] for r in tables[3]['records'] if r['AddrType'] == 'Wrap')
    variants = {r['TextureID']: r['TextureVariants'] for r in tables[14]['records']}
    wrap.update(variants)
    for n, (key, entry) in enumerate(textures.items(), 1):
        data = pack.read(key)
        source = game.read(entry.get('source_resource_id', key))
        row = dict(id=key, name=entry['material'], category=entry.get('category'),
                   role=entry.get('role', 'color'), errors=[])
        errors = row['errors']
        alias = key | 0x01000000
        if key not in pack.index or alias not in pack.index or pack.read(alias) != data:
            errors.append('alias')
        if str(key) in changed:
            before = data
            data = (overlay / 'Textures' / str(key)).read_bytes()
            if data != (overlay / 'Textures' / str(alias)).read_bytes():
                errors.append('overlay alias')
            if before[27::4] != data[27::4]:
                errors.append('overlay alpha')
        if sha256(data).hexdigest() != entry['mmp_sha256']:
            errors.append('HD payload')
        sig, fmt, _, w, h, levels = struct.unpack_from('<6I', data)
        if (sig != 0x504d4d or [w, h] != entry['physical_size'] or levels != entry['mips']
                or [w, h] != [d * entry['density'] for d in entry['logical_size']]
                or levels != min(w, h).bit_length() or not levels or fmt != 6):
            errors.append('header')
        elif 24 + sum((w >> i) * (h >> i) * 4 for i in range(levels)) != len(data):
            errors.append('chain size')
        if errors:
            yield row
            continue
        if row['role'] == 'normal':
            if sha256(source).hexdigest() != entry['source_mmp_sha256']:
                errors.append('native normal')
            if textures[entry['color_id']]['mmp_sha256'] != entry['color_mmp_sha256']:
                errors.append('normal pair')
        else:
            native = decode_mmp(source)
            if 'source_rgba_sha256' in entry:
                if sha256(native.tobytes()).hexdigest() != entry['source_rgba_sha256']:
                    errors.append('native RGBA')
            elif sha256(native.convert('RGB').tobytes()).hexdigest() != entry['source_rgb_sha256']:
                errors.append('native RGB')
            row.update(color_metrics(entry, native, data, key in wrap, variants.get(key, 1)))
            if row['native_mask'] and row['alpha_max']:
                errors.append('native mask')
            if row.get('bad_premultiplied'):
                errors.append('premultiplied RGB')
        if n % 250 == 0:
            print(n, '/', len(textures), flush=True)
        yield row


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--game-dir', required=True, type=Path)
    parser.add_argument('--hd-dir', required=True, type=Path)
    parser.add_argument('--overlay', type=Path, help='Also verify and apply a build_quality delta')
    parser.add_argument('--output', required=True, type=Path)
    args = parser.parse_args()
    rows = list(audit(args.game_dir, args.hd_dir, args.overlay))
    with args.output.open('x', encoding='utf-8') as out:
        json.dump(rows, out, ensure_ascii=False, indent=2)
    failures = sum(bool(r['errors']) for r in rows)
    print(len(rows), 'textures,', failures, 'integrity errors')
    if failures:
        raise SystemExit(1)
