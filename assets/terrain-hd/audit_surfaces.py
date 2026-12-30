"""Audit baked surfaces against the same material overlays used during baking."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import struct

import numpy as np
from scipy.ndimage import gaussian_filter

from build_relief import sidecar
from build_surfaces import IDS, load_texture
from prepare_sources import ReleaseResources, decode_mmp


def _corr(a, b):
    a = a - a.mean()
    b = b - b.mean()
    return round(float(np.mean(a*b) / max(np.sqrt(np.mean(a*a) * np.mean(b*b)), 1.e-6)), 4)


def _filtered(x):
    return gaussian_filter(x, 1, mode='wrap') - gaussian_filter(x, 5, mode='wrap')


def _slope(x):
    smooth = gaussian_filter(x, 1.5, mode='wrap')
    return np.dstack([np.roll(smooth, 1, axis) - np.roll(smooth, -1, axis) for axis in (1, 0)])


def decode_map(root, record):
    key = record['id']
    data = (root / 'relief' / f'{key}.s2h').read_bytes()
    sig, w, h, depth = struct.unpack_from('<4sHHf', data)
    if sig != b'S2H1' or [w, h] != record['size'] or abs(depth-record['depth']) > 1e-8:
        raise ValueError(f'{key}: incorrect header')
    z = np.frombuffer(data, np.uint8, count=w*h, offset=12).reshape(h, w)
    if sha256(data).hexdigest() != record['s2h_sha256'] or sidecar(z, depth) != data:
        raise ValueError(f'{key}: invalid mip chain or mismatched digest')
    return z.astype(np.float32)


def analyse(z, rgba, record, normal):
    key = record['id']
    valid = rgba[..., 3] > 170
    if not valid.any():
        raise ValueError(f'{key}: no opaque surface')
    if np.any(z[rgba[..., 3] == 0] != 128):
        raise ValueError(f'{key}: displacement outside the spot')
    cells = record['cells']
    boundary = []
    for cell in np.split(z, cells, axis=1):
        for plane in (cell, cell.T):
            if (cells > 1 or record['matte']) and np.any(plane[[0, -1]] != 128):
                raise ValueError(f'{key}: displacement on a road end or atlas edge')
            delta = np.diff(plane, axis=0)
            rms = np.sqrt(np.mean(delta ** 2))
            seam = np.sqrt(np.mean((plane[0]-plane[-1]) ** 2))
            boundary.append(round(float(seam / max(rms, .01)), 3))
    gray = rgba[..., :3].mean(axis=-1, dtype=np.float32)
    gray += record['matte'] * (1 - rgba[..., 3].astype(np.float32)/255)
    # Registration of fine details. Signed correlation is informative for
    # mortar, but contrast polarity is not a universal proof of convexity.
    high = _filtered(gray)
    field = _filtered(z)
    stride = max(1, z.shape[1]//256)
    mask = valid[::stride, ::stride]
    ref = high[::stride, ::stride][mask]
    def score(other):
        return _corr(ref, other[::stride, ::stride][mask])
    direct = score(field)
    shifted = [score(np.roll(field, k, axis)) for axis in (0, 1) for k in (-4, 4)]
    result = dict(id=key, family=record['family'], count=len(ref), seam=boundary, bandpass=direct,
                  shifted=shifted, std=round(float(z[valid].std()), 2))
    if normal is not None:
        n = np.asarray(decode_mmp(normal), dtype=np.float32)
        if n.shape != rgba.shape:
            raise ValueError(f'{key}: HD normal size does not match')
        xy = (n[..., :2]-128) / np.maximum(n[..., 2:3]-128, 40)
        slopes = gaussian_filter(xy, (1.5, 1.5, 0), mode='wrap')
        direction = _slope(z)
        result['normal'] = _corr(slopes, direction)
        result['normal_shifted'] = [_corr(slopes, np.roll(direction, k, axis))
                                    for axis in (0, 1) for k in (-4, 4)]
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--hd', type=Path, required=True)
    parser.add_argument('--overlay', type=Path, action='append', default=[])
    parser.add_argument('--input', type=Path, required=True)
    parser.add_argument('--report', type=Path, required=True)
    args = parser.parse_args()
    resources = ReleaseResources(args.hd)
    assets = json.loads((args.hd / 'manifest.json').read_text())['textures']
    colors = {a['id']: a for a in assets if not a.get('role')}
    normals = {a['color_id']: a['id'] for a in assets if a.get('role') == 'normal'}
    records = json.loads((args.input / 'catalog.json').read_text())
    output = []
    actual = {p.name for p in (args.input / 'relief').glob('*.s2h')}
    if actual != {f"{r['id']}.s2h" for r in records} or len(actual) != len(records):
        raise ValueError('Relief directory does not match the catalog')
    for record in records:
        key = record['id']
        if key not in IDS or record['family'] != IDS[key]:
            raise ValueError(f'{key}: unexpected surface')
        rgba, digest = load_texture(resources, colors[key], args.overlay)
        if digest != record['color_sha256']:
            raise ValueError(f'{key}: stale height map')
        normal = None
        if key in normals:
            nid = normals[key]
            if nid not in record['bumps']:
                raise ValueError(f'{key}: unexpected game normal mapping')
            normal = resources.read(nid)
            for root in args.overlay:
                path = root / 'Textures' / str(nid)
                if path.exists():
                    normal = path.read_bytes()
                    if normal != path.with_name(str(nid | 0x01000000)).read_bytes():
                        raise ValueError(f'{key}: HD normal alias mismatch')
        item = analyse(decode_map(args.input, record), rgba, record, normal)
        if normal is not None:
            item['normal_id'] = nid
            item['normal_sha256'] = sha256(normal).hexdigest()
            dependency = record['dependencies'].get('normal')
            if dependency and dependency != [nid, item['normal_sha256']]:
                raise ValueError(f'{key}: stale normal guide')
            if item['normal'] < .5 or max(item['normal_shifted']) >= item['normal']:
                raise ValueError(f'{key}: review normal/height registration')
        output.append(item)
    args.report.write_text(json.dumps(output, indent=2) + '\n')
    print(len(output), 'valid sidecars,', sum('normal' in x for x in output), 'HD normal pairs')


if __name__ == '__main__':
    main()
