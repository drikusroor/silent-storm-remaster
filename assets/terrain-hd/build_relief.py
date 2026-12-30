r"""Bake the experimental POM sidecars from an installed HD pack (offline only).

Requires Pillow, numpy, scipy, onnxruntime, and a local DeepBump 256 ONNX model.
Use a scratch copy of the game for --output, e.g.

    python assets/terrain-hd/build_relief.py --hd data/res-hd --model deepbump256.onnx \
        --output /path/to/test-copy/res-hd/relief --ids 3108 3244 6458

This tool never rewrites HD colour or normal resources. Each sidecar is
named by diffuse texture ID, independent of the normal texture ID or alias.
"""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import struct
from typing import NamedTuple

import numpy as np
from scipy.ndimage import gaussian_filter

from prepare_sources import ReleaseResources, decode_mmp


MODEL_SHA256 = '3a2ababc5fa652b19040a0f3d639b71826368e52ad805cf70ffb0e7c96a54d67'


class Material(NamedTuple):
    name: str
    depth: float  # Peak-to-valley distance as a fraction of the full texture width.
    cutoff: float  # Suppress broad changes in painted light and colour (rad/texel).
    matte: float = 0  # Grayscale background for premultiplied transparent roads.
    cells: int = 1  # Independently sampled squares along the U axis.


# The colour pack has no HD replacement for these two road spots. Accept
# only the original 1.2 bytes, never a loose substitute from a mod.
NATIVE_ROADS = {
    6151: '2da2ff07665db323624cc14d52bf1841c4109d0b1d62f7c0836df46fe1ce7263',
    6166: 'fcddb6c32eb54a4313a192da1b8f73081d34d1d303f886196ed64293b7e0deae',
}


def native_road(hd, original, key):
    if any(alias in hd.index or (hd.root / 'Textures' / str(alias)).exists()
           for alias in (key, key | 0x01000000)):
        raise ValueError(f'{key}: a replacement texture already exists in HD')
    data = original.read(key)
    if sha256(data).hexdigest() != NATIVE_ROADS[key]:
        raise ValueError(f'{key}: expected the original 1.2 texture')
    return data


MATERIALS = {
    6151: Material('Road_00', 0.008, 0.15, 51),
    6166: Material('Road_01', 0.004, 0.15, 51),
    **{6411 + i: Material(f'Brick06_02_0{i + 1}', 0.016, 0.085) for i in range(4)},
    **{6423 + i: Material(f'Brick06_01_0{i + 1}', 0.016, 0.085) for i in range(4)},
    6458: Material('Brick08_01_01', 0.016, 0.075),
    6527: Material('Stone01_01_01', 0.020, 0.055),
    **{1377 + i: Material(f'Tile01_0{i + 1}', 0.016, 0.094) for i in range(4)},
    **{6559 + i: Material(f'Stone02_01_0{i + 1}', 0.017, 0.065) for i in range(4)},
    **{6567 + i: Material(f'Stone02_02_0{i + 1}', 0.017, 0.065) for i in range(4)},
    3108: Material('CoarsePavement', 0.0075, 0.055),
    3244: Material('Pavement', 0.007, 0.090),
    6406: Material('Road_05', 0.004, 0.060, 51),
    6344: Material('Road_03', 0.002, 0.060, 51),
    7409: Material('RU_Snow_Road_01', 0.0035, 0.060, 115),
    7415: Material('RU_Snow_Road_05', 0.007, 0.060, 115),
    7416: Material('RU_Snow_Road_04', 0.00175, 0.060, 115),
    7407: Material('RU_Snow_Road_06', 0.0035, 0.060, 115),
    7408: Material('RU_Snow_Road_00', 0.007, 0.060, 115),
    7414: Material('RU_Snow_Road_03', 0.007, 0.060, 115),
    6353: Material('Road_04', 0.008, 0.060, 51),
    6258: Material('Road_02', 0.008, 0.060, 51),
    1970: Material('soil', 0.0025, 0.080, cells=4),
    4916: Material('Snow', 0.0025, 0.095),
}


def deepbump(path):
    if sha256(path.read_bytes()).hexdigest() != MODEL_SHA256:
        raise ValueError('Expected the DeepBump 256 model with SHA-256 ' + MODEL_SHA256)
    import onnxruntime as ort
    ort.disable_telemetry_events()
    options = ort.SessionOptions()
    options.intra_op_num_threads = 4
    return ort.InferenceSession(str(path), options, providers=['CPUExecutionProvider'])


def gradients(gray, model):
    """Blend overlapping 256² predictions with periodic edges and 50% overlap."""
    h, w = gray.shape
    if min(h, w) < 256 or h % 128 or w % 128:
        raise ValueError('Expected dimensions >=256 and divisible by 128')
    window = np.hanning(256).astype(np.float32)
    weights = np.outer(window, window)
    normals = np.zeros((h, w, 3), dtype=np.float32)
    # Each toroidal window is evaluated once. The common weight sum cancels
    # when computing the normal ratios, except at very grazing angles.
    total = np.zeros((h, w), dtype=np.float32)
    for y in range(0, h, 128):
        for x in range(0, w, 128):
            region = np.ix_(np.arange(y, y + 256) % h, np.arange(x, x + 256) % w)
            patch = gray[region][None, None]
            prediction = model.run(None, {'input': patch})[0][0].transpose(1, 2, 0)
            normals[region] += (2 * prediction - 1) * weights[..., None]
            total[region] += weights
    z = np.maximum(0.3 * total, normals[..., 2])
    # Positive height faces the viewer. Image rows grow downwards.
    return -normals[..., 0] / z, normals[..., 1] / z


def integrate(dx, dy, cutoff):
    """Regularised least-squares integration of periodic height gradients."""
    h, w = dx.shape
    u = 2 * np.pi * np.fft.rfftfreq(w)[None, :]
    v = 2 * np.pi * np.fft.fftfreq(h)[:, None]
    k2 = u * u + v * v
    divergence = 1j * (u * np.fft.rfft2(dx) + v * np.fft.rfft2(dy))
    spectrum = -divergence * np.exp(-0.26 * k2) / (k2 + cutoff ** 2)
    return np.fft.irfft2(spectrum, s=dx.shape, axes=(0, 1))


def height_cell(rgba, material, model):
    gray = rgba[..., :3].mean(axis=-1, dtype=np.float32)
    alpha = rgba[..., 3].astype(np.float32) / 255
    gray += material.matte * (1 - alpha)
    field = integrate(*gradients(gray / 255, model), material.cutoff)
    valid = alpha > 0.5
    if not valid.any() or not np.isfinite(field).all():
        raise ValueError(f'{material.name}: no valid height samples')
    lo, hi = np.percentile(field[valid], (0.5, 99.5))
    if hi - lo < 1e-6:
        raise ValueError(f'{material.name}: empty height range')
    level = np.clip((field - lo) / (hi - lo), 0, 1)
    if material.matte:
        # Keep the contour on the original plane. Suppress isolated alpha noise.
        opacity = np.minimum(alpha, gaussian_filter(alpha, 4, mode='wrap'))
        level = 0.5 + (level - 0.5) * opacity
    if material.matte or material.cells > 1:
        # Neighbours at road joins and atlas boundaries need not be the same
        # texture. Ease the displacement to zero, including visible road ends.
        h, w = level.shape
        y, x = np.ogrid[:h, :w]
        edge = np.minimum(np.minimum(x, w - x - 1), np.minimum(y, h - y - 1))
        t = np.clip(edge / max(16, 2 * material.depth * w), 0, 1)
        level = 0.5 + (level - 0.5) * (t * t * (3 - 2 * t))
    return np.rint(level * 255).astype(np.uint8)


def sidecar(height, depth):
    """S2H1, little-endian sizes and scale, R8 mips to 1x1 including thin tails."""
    h, w = height.shape
    if (height.dtype != np.uint8 or not 0 < depth <= 0.1 or min(w, h) < 1
            or max(w, h) > 4096 or w & (w - 1) or h & (h - 1)):
        raise ValueError('Invalid R8 power-of-two height map or relief scale')
    chunks = [struct.pack('<4sHHf', b'S2H1', w, h, depth)]
    level = height.astype(np.float32)
    while True:
        chunks.append(np.rint(level).astype(np.uint8).tobytes())
        if h == w == 1:
            break
        h, w = max(h // 2, 1), max(w // 2, 1)
        level = level.reshape(h, level.shape[0] // h, w, level.shape[1] // w).mean((1, 3))
    return b''.join(chunks)


def read_color(resources, asset, material, corrected):
    key = asset['id']
    data = resources.read(key)
    if sha256(data).hexdigest() != asset['mmp_sha256'] or asset['material'] != material.name:
        raise ValueError(f'{key}: unexpected HD colour resource or material')
    rgba = np.asarray(decode_mmp(data))
    if list(rgba.shape[1::-1]) != asset['physical_size']:
        raise ValueError(f'{key}: mismatched HD dimensions')
    if corrected:
        changed = np.asarray(decode_mmp(corrected.read_bytes()))
        if changed.shape != rgba.shape or not np.array_equal(changed[..., 3], rgba[..., 3]):
            raise ValueError(f'{key}: correction changed dimensions or alpha')
        rgba = changed
    if material.matte:
        if asset.get('alpha_encoding') != 'premultiplied' or (rgba[..., :3] > rgba[..., 3:]).any():
            raise ValueError(f'{key}: expected premultiplied colour')
    elif (rgba[..., 3] != 255).any():
        raise ValueError(f'{key}: expected opaque colour')
    return rgba


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--hd', type=Path, required=True, help='Read-only HD pack with manifest.json')
    parser.add_argument('--output', type=Path, required=True, help='New relief directory in a test copy')
    parser.add_argument('--model', type=Path, required=True)
    parser.add_argument('--corrected-6258', type=Path, help='Reviewed replacement MMP for the damaged road bend')
    parser.add_argument('--game-dir', type=Path, help='Also bake the two original-size road textures')
    parser.add_argument('--ids', type=int, nargs='+', choices=MATERIALS)
    args = parser.parse_args()
    ids = args.ids or [key for key in MATERIALS if (key != 6258 or args.corrected_6258)
                       and (key not in NATIVE_ROADS or args.game_dir)]
    if not args.game_dir and any(key in NATIVE_ROADS for key in ids):
        parser.error('Original-size roads require --game-dir')
    if len(set(ids)) != len(ids):
        parser.error('Each ID should be specified once')
    if 6258 in ids and not args.corrected_6258:
        parser.error('Texture 6258 has stretched columns. Supply --corrected-6258 or omit it.')
    if args.output.resolve().is_relative_to(args.hd.resolve()):
        parser.error('Output must be outside the source HD pack')
    model = deepbump(args.model)
    resources = ReleaseResources(args.hd)
    original = ReleaseResources(args.game_dir / 'res') if args.game_dir else None
    assets = {t['id']: t for t in json.loads((args.hd / 'manifest.json').read_text(encoding='utf-8'))['textures']}
    args.output.mkdir(parents=True, exist_ok=False)
    for key in ids:
        material = MATERIALS[key]
        if key in NATIVE_ROADS:
            rgba = np.asarray(decode_mmp(native_road(resources, original, key)))
        else:
            rgba = read_color(resources, assets[key], material, args.corrected_6258 if key == 6258 else None)
        parts = np.split(rgba, material.cells, axis=1)
        height = np.hstack([height_cell(part, material, model) for part in parts])
        payload = sidecar(height, material.depth)
        (args.output / f'{key}.s2h').write_bytes(payload)
        print(f'{key} {material.name} {height.shape[1]}x{height.shape[0]} {len(payload)} bytes', flush=True)


if __name__ == '__main__':
    main()
