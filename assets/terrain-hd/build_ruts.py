r"""Add two tyre impressions to selected stage-three POM sidecars.

    python assets/terrain-hd/build_ruts.py --hd data/res-hd \
        --overlay /path/to/stage3/overlay --output /path/to/stage4/overlay/relief

The input contains relief/*.s2h and Textures/6258 (the reviewed mud bend
repair). Run build_relief.py first for any missing base maps. Pass the same
--game-dir to both tools to include original-size road textures 6151/6166.
Their verified, unchanged MMPs are copied to a new sibling Textures directory
for the test overlay. All five original prototypes and the five new HD tracks
keep their existing colours. No ML model is needed for this pass.
"""
import argparse
from pathlib import Path
import struct
from typing import NamedTuple

import numpy as np
from scipy.ndimage import gaussian_filter

from build_relief import NATIVE_ROADS, native_road, sidecar
from prepare_sources import ReleaseResources, decode_mmp


class Road(NamedTuple):
    size: int
    path: str
    snow: bool
    # Contact-centre corrections measured in straightened strips, expressed
    # in HD texels along X or the bend radius, near and far lane.
    offsets: tuple[float, float]
    step: int = 1  # HD texels per source texel.


ROADS = {
    6151: Road(256, 'straight', False, (9, -6), 4),
    6166: Road(512, 's', False, (1, -3), 4),
    6258: Road(1024, 'right', False, (4, -7)),
    6344: Road(4096, 'left', False, (0, 0)),
    6353: Road(1024, 'straight', False, (0, 12)),
    6406: Road(2048, 'right', False, (-5, -6)),
    7407: Road(2048, 'right', True, (-5, -12)),
    7408: Road(1024, 'straight', True, (6, -2)),
    7409: Road(2048, 's', True, (-9, 0)),
    7414: Road(1024, 'right', True, (9, -5)),
    7415: Road(1024, 'straight', True, (4, 3)),
    7416: Road(4096, 'left', True, (0, 0)),
}
# S2R1 depth covers the full signed range, expressed as a fraction of map width.
RANGE = 32.0

# Radial correction at 1/16-turn intervals of the left-hand quarter turn.
# Measured from the common 70% coverage contours of the two original 1024²
# large bends. The central line moves inward by up to 123 HD texels.
LEFT_CORRECTION = (0, -28, -76, -116, -123, -120, -116, -98, -90,
                   -74, -69, -73, -79, -61, -31, -23, 0)


def smooth(s):
    t = np.clip(s, 0, 1)
    return t * t * (3 - 2 * t)


def section(distance, snow):
    """Compacted centre and two low banks. Positive heights face the viewer."""
    depth, half_width, shoulder, bank_width = (
        (11.5, 65, 117, 25) if snow else (13.0, 62, 111, 20))
    floor = -depth * np.exp(-0.5 * (distance / half_width) ** 3)
    bank = 0.235 * depth * np.exp(-0.5 * ((distance - shoulder) / bank_width) ** 2)
    return (floor + bank) * smooth((180 - distance) / 30)


def lateral(road, x, y):
    """Signed across-road coordinate in the same HD units for every tile."""
    width = road.size * road.step
    if road.path == 'right':
        return np.hypot(width - x, y) - (width - 1024)
    if road.path == 'left':
        angle = np.arctan2(y, x) * (32 / np.pi)
        delta = np.interp(angle, np.arange(17), LEFT_CORRECTION).astype(np.float32)
        return np.hypot(x, y) - (width - 1024) - delta
    if road.path == 's':
        # Two arcs of radius 1280 meet at (1024, 1024) with common tangent
        # (4, 3). The wheel spacing is constant even on the diagonal.
        return np.where(4 * (x - 1024) + 3 * (y - 1024) <= 0,
                        1792 - np.hypot(1792 - x, y),
                        np.hypot(x - 256, 2048 - y) - 768)
    if road.path == 'straight':
        return x
    raise ValueError(f'Unsupported track path {road.path}')


def road_profile(road):
    """Height in HD texels. Process in strips to limit memory on 4096² maps."""
    size = road.size
    result = np.empty((size, size), np.float32)
    axis = (np.arange(size, dtype=np.float32) + 0.5) * road.step
    border = np.minimum(axis, size * road.step - axis) - 0.5 * road.step
    for start in range(0, size, 256):
        rows = slice(start, start + 256)
        u = lateral(road, axis[None, :], axis[rows, None])
        edge = np.minimum(border[None, :], border[rows, None])
        offset = np.where(u < 512, *road.offsets).astype(np.float32)
        distance = np.abs(np.abs(u - smooth(edge / 110) * offset - 512) - 232)
        result[rows] = section(distance, road.snow) * smooth(edge / 52)
    return result


def bake(road, rgba, source):
    size = road.size
    magic, w, h, depth = struct.unpack_from('<4sHHf', source)
    source_range = 7.168 if road.snow else 8.192
    if (magic != b'S2H1' or (w, h) != (size, size)
            or len(source) != 12 + (4 * size * size - 1) // 3
            or not abs(depth * size * road.step - source_range) < 1e-4):
        raise ValueError('Expected the stage-three map with its original material scale')
    if rgba.shape != (size, size, 4) or not np.any(rgba[..., 3]):
        raise ValueError('Missing road coverage or unexpected HD dimensions')
    alpha = rgba[..., 3].astype(np.float32) / 255
    z = np.frombuffer(source, np.uint8, size * size, 12).reshape(size, size)
    detail = (z.astype(np.float32) - 128) * (depth * size * road.step / 255)
    # Remove broad changes in painted light. Retain DeepBump's imprint of the
    # tread. Soften the snow more than the mud.
    sigma = (1.65 if road.snow else 0.7) / road.step
    detail = gaussian_filter(detail, sigma) - gaussian_filter(detail, 15 / road.step)
    detail *= 0.79 if road.snow else 0.93
    covered = smooth((gaussian_filter(alpha, 9 / road.step) - 0.05) / 0.78)
    profile = road_profile(road) * covered
    # The high-pass filter mixes neighbours back into the zero border.
    # Return to the neutral plane before the sampler crosses a patch seam.
    edge = np.arange(size, dtype=np.float32)
    border = smooth(np.minimum(edge, edge[::-1]) * road.step / 22)
    detail = np.clip(detail, -2.95, 2.95) * border[:, None] * border[None, :]
    height = (profile + detail) * smooth(alpha / 0.25)
    level = np.rint(128 + height * (255 / RANGE)).astype(np.uint8)
    # Keep the R8 mip layout. Opt into broad directional slope lighting.
    return b'S2R1' + sidecar(level, RANGE / (size * road.step))[4:]


def build(hd, overlay, output, game_dir=None, ids=None):
    if any(output.resolve().is_relative_to(root.resolve()) for root in (hd, overlay)):
        raise ValueError('Output must be outside the input HD pack and overlay')
    ids = ids or [key for key in ROADS if key not in NATIVE_ROADS or game_dir]
    if len(set(ids)) != len(ids):
        raise ValueError('Each ID should be specified once')
    resources = ReleaseResources(hd)
    native = {}
    if set(ids).intersection(NATIVE_ROADS):
        if game_dir is None:
            raise ValueError('Use --game-dir with the two original-size tracks')
        original = ReleaseResources(game_dir / 'res')
        for key in set(ids).intersection(NATIVE_ROADS):
            native[key] = native_road(resources, original, key)
    output.mkdir(parents=True, exist_ok=False)
    if native:
        # Never overwrite loose files or install into an existing mod.
        textures = output.parent / 'Textures'
        textures.mkdir(exist_ok=False)
        for key, data in native.items():
            (textures / str(key)).write_bytes(data)
    for key in ids:
        road = ROADS[key]
        data = native[key] if key in native else resources.read(key)
        color = np.asarray(decode_mmp(data))
        if key == 6258:
            fixed = np.asarray(decode_mmp((overlay / 'Textures' / str(key)).read_bytes()))
            if fixed.shape != color.shape or not np.array_equal(fixed[..., 3], color[..., 3]):
                raise ValueError('Road_02 correction changed the original coverage')
            color = fixed
        data = bake(road, color, (overlay / 'relief' / f'{key}.s2h').read_bytes())
        (output / f'{key}.s2h').write_bytes(data)
        print(f'{key}: {road.size}x{road.size}, {len(data)} bytes', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--hd', required=True, type=Path)
    parser.add_argument('--overlay', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--game-dir', type=Path, help='Also include the two native colour resources and tracks')
    parser.add_argument('--ids', type=int, nargs='+', choices=ROADS)
    args = parser.parse_args()
    build(args.hd, args.overlay, args.output, args.game_dir, args.ids)
