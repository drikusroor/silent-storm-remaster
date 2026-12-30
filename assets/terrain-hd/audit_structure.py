"""Offline HD registration audit. Compare stored mip levels, not editing sources.

The ranking is for human review. A window's displacement is reported in HD
texels. Texture ID alone is never used to decide whether it is misregistered.
"""
import argparse
import json
from pathlib import Path
import struct

import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter, gaussian_filter1d
from scipy.signal import find_peaks

from prepare_sources import ReleaseResources, decode_mmp


def stored_level(data, level):
    magic, fmt, _, w, h, levels = struct.unpack_from('<6I', data)
    if magic != 0x504d4d or fmt != 6 or not 0 <= level < levels:
        raise ValueError('Expected BGRA MMP with a complete comparison level')
    pos = 24
    for _ in range(level):
        pos += w * h * 4
        w, h = w // 2, h // 2
    return Image.frombytes('RGBA', (w, h), data[pos:pos + w*h*4], 'raw', 'BGRA')


def luma(im):
    return np.asarray(im.convert('L'), dtype=np.float32)


def joints(profile):
    """Strong horizontal or vertical dark joints at the reference resolution."""
    smooth = gaussian_filter1d(profile.astype(float), 0.65)
    spread = float(np.percentile(smooth, 95) - np.percentile(smooth, 5))
    peaks = find_peaks(-smooth, distance=5, prominence=max(3.0, spread * 0.32))[0]
    return peaks[(peaks >= 3) & (peaks < len(profile) - 3)]


def courses(original, new):
    # Evaluate regular rows only. A different number also deserves review,
    # even when the remaining joints happen to line up.
    a = joints(original.mean(1))
    if len(a) < 4:
        return None
    pitch = float(np.median(np.diff(a)))
    if np.max(np.abs(np.diff(a) - pitch)) > pitch * .23:
        return None
    b = joints(new.mean(1))
    out = dict(original=a.tolist(), hd=b.tolist(), pitch=pitch)
    if len(b) == len(a):
        out['drift'] = int(np.max(np.abs(b - a)))
    return out


def registration(first, second, scale=4):
    """Robust local displacement after suppressing grain, on two equal grids."""
    if first.shape != second.shape or first.ndim != 2:
        raise ValueError('Reference and candidate need equal 2D sampling grids')
    h, w = first.shape
    result = {}
    for axis, ref, new in [('y', first, second), ('x', first.T, second.T)]:
        row = courses(ref, new)
        if row:
            result[axis] = row
    # Keep localization comparable on large atlases. Do not mix the channels
    # of premultiplied images by resizing RGBA a second time.
    factor = max(1, max(h, w) // 144)
    if factor > 1:
        size = (max(1, w // factor), max(1, h // factor))
        first, second = [np.asarray(Image.fromarray(a).resize(size, Image.Resampling.BOX))
                         for a in (first, second)]
    a, b = [gaussian_filter(a.astype('f'), .85) for a in (first, second)]
    h, w = a.shape
    if a.std() > 0.5 and b.std() > 0.5:
        result['correlation'] = round(float(np.mean((a-a.mean()) * (b-b.mean())) / (a.std()*b.std())), 4)
    if min(h,w) < 12:
        return result

    # Compare a grid of 16x16 native patches against a local search window.
    # Subtract the patch mean for each match. Reject ambiguous alternatives
    # by charging a small penalty for moving away from the zero offset.
    width = min(h, w, 16)
    radius = min(width//2, 8)
    ys = np.linspace(0, h-width, max(1, min(9, h//width)), dtype=int)
    xs = np.linspace(0, w-width, max(1, min(9, w//width)), dtype=int)
    yy, xx = np.meshgrid(ys, xs, indexing='ij')
    samples = np.mgrid[0:width:2, 0:width:2].reshape(2, -1)
    iy = yy.ravel()[:, None] + samples[0]
    ix = xx.ravel()[:, None] + samples[1]
    ref = a[iy, ix]
    sigma = ref.std(1)
    valid = sigma >= 4
    if not valid.any():
        return result
    ref = ref[valid]
    ref = (ref - ref.mean(1, keepdims=True)) / sigma[valid, None]
    iy, ix = iy[valid], ix[valid]
    sy, sx = np.mgrid[-radius:radius+1, -radius:radius+1].reshape(2, -1)
    zero = len(sx)//2
    padded = np.pad(b, radius, mode='edge')
    worst = []
    for lo in range(0, len(ref), 12):
        sl = slice(lo, lo+12)
        match = padded[iy[sl,None,:] + (sy+radius)[:,None], ix[sl,None,:] + (sx+radius)[:,None]]
        match -= match.mean(-1, keepdims=True)
        dev = np.sqrt(np.einsum('ijk,ijk->ij', match, match) / match.shape[-1])
        corr = np.einsum('ijk,ik->ij', match, ref[sl]) / (np.maximum(dev, 1.0)*match.shape[-1])
        dist = np.hypot(sx, sy)
        best = np.argmax(corr - .012*dist, 1)
        for i,j in enumerate(best):
            c0, peak = float(corr[i, zero]), float(corr[i,j])
            gain = peak - c0
            if dist[j] >= 2 and gain >= .18 and peak >= .74:
                worst.append((round(gain*peak, 4), lo+i, int(sx[j]), int(sy[j])))
    result.update(windows=int(len(ref)), moved=len(worst))
    if worst:
        gain,i,x,y = max(worst)
        unit = factor * scale
        result.update(offset=[x*unit, y*unit], location=[int(ix[i,0])*unit, int(iy[i,0])*unit],
                      gain=gain, fraction=round(len(worst)/len(ref), 4))
    return result


def compare(native, packed, entry):
    # The v0.2 pack uses 4x colours and 2x/4x derived normals. Work in the
    # native colour footprint so aliased thin features are not counted twice.
    if entry['density'] != 4 or tuple(entry['logical_size']) != native.size:
        raise ValueError('Expected 4x colour data')
    old, new = luma(native), luma(stored_level(packed, 2))
    nx, ny = entry.get('calibration_grid', [1, 1])
    result = registration(old, new)
    if (nx,ny) != (1,1):
        h,w = old.shape
        cells = []
        for j in range(ny):
            for i in range(nx):
                cell = np.s_[j*h//ny:(j+1)*h//ny, i*w//nx:(i+1)*w//nx]
                if min(old[cell].shape) > 0:
                    cells.append(dict(index=[i,j], **registration(old[cell],new[cell])))
        result['cells'] = cells
    return result


def review_flags(row, stats):
    """Review candidates, not an automatic reject list. 1 = inspect first."""
    hits = []
    if row['errors']:
        hits.append((1, 'integrity'))
    if row.get('role') == 'normal':
        return hits
    if row.get('lost'):
        n = row['lost'][0][0]
        hits.append((1 if n >= 10 else 2, f'missing detail in {n} blocks'))
    n = max((v['blocks'] for v in row['stripes'] if v['native_variation'] > 4), default=0)
    if n:
        hits.append((1 if n >= 6 else 2, f'constant streak in {n} blocks'))
    if row.get('duplicates'):
        hits.append((2, 'repeated region'))
    for axis in ('x', 'y'):
        if axis not in stats:
            continue
        band = stats[axis]
        if 'drift' not in band:
            hits.append((1 if stats.get('correlation', 1) < .70 else 2,
                         f"{axis} joint count {len(band['original'])} to {len(band['hd'])}"))
        elif band['drift'] >= 2:
            hits.append((1, f"{axis} joint drift {band['drift'] * 4} HD texels"))
    if stats.get('moved', 0) >= 3 and stats['fraction'] >= .25:
        severe = stats['fraction'] >= .80 and stats['moved'] >= 10
        hits.append((1 if severe else 2, f"patch displacement {stats['moved']}/{stats['windows']}"))
    if any(v.get('moved', 0) >= 4 and v['fraction'] >= .5 for v in stats.get('cells', [])):
        hits.append((2, 'atlas cell drift'))
    if any(v['extra'] > 8 for key in ('seams', 'terrain_seams') for v in row.get(key, [])):
        hits.append((2, 'edge discontinuity'))
    return hits


def rank(rows, metrics):
    if {r['id'] for r in rows} != {r['id'] for r in metrics if r['role'] != 'normal'}:
        raise ValueError('Run both audits against the same colour resources')
    stats = {r['id']: r for r in rows}
    out = []
    for row in metrics:
        sample = stats.get(row['id'], {})
        hits = review_flags(row, sample)
        if hits:
            out.append(dict(id=row['id'], name=row['name'], priority=min(p for p, _ in hits),
                            reasons=[msg for _, msg in hits], offset_hd=sample.get('offset'),
                            location_hd=sample.get('location')))
    return sorted(out, key=lambda x: (x['priority'], x['id']))


def scan(game, hd, overlay=None, ids=None):
    original, release = ReleaseResources(game / 'res'), ReleaseResources(hd)
    manifest = json.loads((hd/'manifest.json').read_text(encoding='utf-8'))
    rows = []
    for entry in manifest['textures']:
        key = entry['id']
        if entry.get('role') == 'normal' or (ids is not None and key not in ids):
            continue
        native = decode_mmp(original.read(entry.get('source_resource_id', key)))
        path = overlay / 'Textures' / str(key) if overlay else None
        raw = path.read_bytes() if path and path.is_file() else release.read(key)
        rows.append(dict(id=key, name=entry['material'], **compare(native, raw, entry)))
        if len(rows) % 250 == 0:
            print(len(rows), flush=True)
    return rows


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--game-dir', type=Path, required=True)
    parser.add_argument('--hd-dir', type=Path, required=True)
    parser.add_argument('--overlay', type=Path)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--ids', type=int, nargs='+')
    parser.add_argument('--metrics', type=Path, help='Full audit_relief JSON used for ranking')
    parser.add_argument('--ranked', type=Path, help='Write a prioritized review list')
    args = parser.parse_args()
    if bool(args.metrics) != bool(args.ranked) or (args.ranked and args.ids):
        parser.error('Use --metrics and --ranked together on a full scan')
    rows = scan(args.game_dir, args.hd_dir, args.overlay, args.ids)
    if args.ranked:
        candidates = rank(rows, json.loads(args.metrics.read_text(encoding='utf-8')))
        with args.ranked.open('x', encoding='utf-8') as f:
            json.dump(candidates, f, ensure_ascii=False, indent=2)
    with args.output.open('x', encoding='utf-8') as f:
        json.dump(rows, f, ensure_ascii=False, indent=2)
    print(len(rows), 'colour resources checked')
