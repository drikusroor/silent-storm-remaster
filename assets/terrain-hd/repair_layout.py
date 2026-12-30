"""Preserve native UV landmarks when HD has different counts of repeated elements."""
import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter, map_coordinates


_SIZES = {753: (128, 256), 920: (256, 256), 1423: (128, 256), 1664: (128, 64),
          2241: (256, 512), 3482: (512, 512), 4650: (128, 1024),
          1108: (256, 512), 1743: (256, 64), 2060: (128, 512), 4730: (128, 512)}
IDS = tuple(sorted(_SIZES))


def _warp(rgb, x=None, y=None):
    """Piecewise linear coordinates at HD texel centres, including the end edges."""
    v, u = np.indices(rgb.shape[:2], dtype='f')
    if x:
        u = np.interp(u, *x)
    if y:
        v = np.interp(v, *y)
    return np.dstack([map_coordinates(c, (v, u), order=3, mode='nearest')
                      for c in np.moveaxis(rgb, -1, 0)])


def _align(key, rgb):
    if key == 753:
        # Keep the first and last sash. Reuse an interior rail for the missing pane.
        x = ((0, 10, 28, 72, 94, 103, 127), (0, 9, 29, 90, 105, 114, 127))
        upper = _warp(rgb, x, ((0, 9, 40, 63, 86, 116, 135),
                               (0, 8, 39, 88, 110, 142, 175)))
        lower = _warp(rgb, x, ((126, 145, 169, 187, 227, 246, 255),
                               (61, 88, 110, 142, 224, 246, 255)))
        weight = np.clip((np.arange(256)[:, None, None] - 126) / 9, 0, 1)
        return upper + weight * (lower - upper)
    if key == 920:
        # Eleven courses wrap from right to left. Select complete HD tiles.
        return _warp(rgb, ((0, 22, 46, 70, 93, 116, 139, 162, 186, 209, 233, 255),
                           (0, 17, 35, 52, 68, 85, 103, 121, 138, 155, 173, 190)))
    if key == 1108:
        # Twenty-one brick joints. Restore the spacing of the original bump.
        return _warp(rgb, y=((0, 22, 46, 70, 94, 118, 142, 166, 190, 214, 238, 259,
                              286, 310, 334, 358, 382, 406, 430, 451, 475, 502, 511),
                             (0, 18, 37, 56, 74, 95, 113, 133, 151, 171, 190, 209,
                              229, 246, 266, 285, 304, 324, 344, 362, 381, 401, 409)))
    if key == 1743:
        return _warp(rgb, x=((0, 30, 62, 94, 129, 165, 201, 234, 255),
                             (0, 30, 62, 94, 128, 163, 196, 227, 255)))
    if key in (2060, 4730):
        # Seven fasteners alongside the rail, independently of the metal strip.
        out = _warp(rgb, y=((0, 41, 113, 186, 262, 338, 414, 486, 511),
                            (0, 38, 102, 167, 234, 301, 368, 434, 461)))
        out[:, 64:] = rgb[:, 64:]
        return out
    if key == 1423:
        return _warp(rgb, ((0, 24, 42, 44, 87, 97, 122, 127),
                           (0, 18, 26, 28, 63, 67, 82, 85)),
                     ((0, 30, 32, 223, 226, 255), (0, 20, 23, 228, 230, 255)))
    if key == 1664:
        # Original pot unwraps to one band and a half circle on the right.
        return _warp(rgb, ((0, 93, 96, 127), (0, 89, 92, 111)),
                     ((0, 52, 55, 63), (0, 30, 32, 37)))
    if key == 2241:
        return _warp(rgb, ((0, 44, 85, 128, 167, 213, 255), (0, 36, 71, 106, 138, 176, 212)),
                     ((0, 92, 112, 421, 446, 511), (0, 77, 95, 375, 396, 458)))
    if key == 3482:
        # Drain grille was shifted upwards. The brick on the left has no HD
        # counterpart in the outer columns, so use the native brick pattern.
        return _warp(rgb, y=((0, 32, 212, 247, 308, 446, 511), (0, 32, 204, 239, 298, 437, 511)))
    if key == 4650:
        # Five mortar joints in the opaque half of Border_00.
        return _warp(rgb, y=((0, 265, 444, 616, 800, 964, 1023),
                             (10, 254, 411, 546, 693, 841, 895)))
    raise ValueError(f'No UV layout for {key}')


def repair_layout(key, native, hd):
    if (hd.size != _SIZES.get(key) or hd.size != tuple(d*4 for d in native.size)
            or native.mode != 'RGBA' or hd.mode != 'RGBA'):
        raise ValueError(f'{key}: expected the reviewed v0.2 layout')
    base = np.asarray(native.convert('RGB').resize(hd.size, Image.Resampling.BICUBIC), dtype='f')
    raw = np.asarray(hd.convert('RGB'), dtype='f')
    aligned = _align(key, raw)
    # Anchor broad colour and shade to the original. Limit unregistered
    # detail near empty regions to avoid ghosts across the UV boundaries.
    strength = {2060: .21, 4730: .21, 3482: .10, 1664: .20, 1423: .35, 753: .45, 920: .42}.get(key, .64)
    low = gaussian_filter(aligned, (2.1, 2.1, 0))
    detail = np.clip(aligned - low, -34, 34)
    pixels = base + strength * (low - base) + detail
    if key == 3482:
        pixels = base + np.clip(detail, -10, 10) * np.minimum(1, base / 20)
    if key == 1108:
        pixels = base + .23 * (low - base) + detail * .85
    if key == 4650:
        pixels[:, 64:] = raw[:, 64:]
    if key == 920:
        # Both tile edges are centred on the same dark joint.
        pixels[:, [0, -1]] = pixels[:, [0, -1]].mean(axis=1, keepdims=True)
    mask = np.asarray(hd.getchannel('A')) > 0
    delta = (pixels - raw).mean(axis=(0, 1))
    pixels[mask] -= delta / max(.1, mask.mean())
    if key in (2060, 4730):
        pixels[:, 64:] = raw[:, 64:]
    result = Image.fromarray(np.uint8(np.clip(np.rint(pixels), 0, 255)))
    result.putalpha(hd.getchannel('A'))
    return result
