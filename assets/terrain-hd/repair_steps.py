"""Offline UV correction for the HD v0.2 StairsSmall resource (4436)."""
import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter, map_coordinates


# Texel centres, not boundaries. The eight dark joints at native rows
# 12/26/40/54/68-69/83/97/112 should continue into 4431, 4495 and 4496.
# The targets are within 2 HD texels of every one of those three materials.
_NATIVE_ROWS = (12, 26, 40, 54, 68, 83, 97, 112)
_HD_ROWS = (54, 116, 177, 238, 297, 357, 416, 479)
_TARGET_ROWS = (49, 105, 161, 217, 275, 332, 388, 448)


def _smooth(t):
    t = np.clip(t, 0, 1)
    return t * t * (3 - 2 * t)


def _sample(rgb, y, x):
    return np.dstack([map_coordinates(c, (y, x), order=3, mode='nearest')
                      for c in np.moveaxis(rgb, -1, 0)])


def _check(image, size, joints, radius):
    if image.mode != 'RGBA' or image.size != size or image.getextrema()[3] != (255, 255):
        raise ValueError(f'4436 needs an opaque RGBA image at {size}')
    rgb = np.asarray(image, dtype=np.float64)[:, :, :3]
    profile = rgb.mean(axis=1) @ [0.2126, 0.7152, 0.0722]
    for joint in joints:
        band = profile[joint - radius:joint + radius + 1]
        if abs(band.argmin() - radius) > 1 or band.mean() - band.min() < 3:
            raise ValueError('4436 joint positions do not match the reviewed input')
    return rgb


def repair_steps(native, hd):
    """Return a new RGBA image. Check the source hashes in the caller."""
    _check(native, (32, 128), _NATIVE_ROWS, 3)
    rgb = _check(hd, (128, 512), _HD_ROWS, 12)
    reference = np.asarray(native.resize(hd.size, Image.Resampling.LANCZOS),
                           dtype=np.float64)[:, :, :3]
    y, x = np.indices(rgb.shape[:2], dtype=np.float64)

    # Keep both ends of each course attached to the adjacent stones. The
    # last joint and highlight survive in the source at 479 and 498.
    sy = np.interp(y, [0, *_TARGET_ROWS, 467, 479], [0, *_HD_ROWS, 498, 510])
    # Six distinct vertical joints, plus three unbroken courses. Centre
    # each on the original texel and taper the offset to zero at both edges.
    cuts = np.array([0, *_TARGET_ROWS, 511])
    centres = (cuts[:-1] + cuts[1:]) / 2
    dx = np.interp(y, centres, [0, 3, 2, 0, 3, 0, 4, 2, 3])
    sx = x - dx * _smooth(np.minimum(x, 127 - x) / 28)
    registered = _sample(rgb, sy, sx)

    # The generator cropped off half the final course. Extend its stone
    # grain using a reflected strip from the third course of this same
    # resource. Align its mortar at x=68 with the native joint at x=61.
    tail = slice(469, None)
    grain_x = np.interp(x[tail], [0, 61, 127], [127, 68, 0])
    grain_y = 134 + (y[tail] - 467) * 0.79
    grain = _sample(rgb, grain_y, grain_x)
    registered[tail] += (grain - registered[tail]) * _smooth((y[tail] - 469) / 10)[:, :, None]

    # Transfer only broad colour from the original, more strongly in the
    # missing area. Keep HD grain, colour balance and the authored U seam.
    weight = 0.59 + 0.33 * _smooth((y - 454) / 25)
    registered += gaussian_filter(reference - registered, (2.7, 2.7, 0)) * weight[:, :, None]
    gap = (registered[:, 0] - registered[:, -1]) - (reference[:, 0] - reference[:, -1])
    taper = _smooth(1 - x / 6) - _smooth((x - 121) / 6)
    registered -= 0.30 * gap[:, None, :] * taper[:, :, None]
    registered += rgb.mean(axis=(0, 1)) - registered.mean(axis=(0, 1))

    out = np.array(hd)
    out[:, :, :3] = np.clip(np.rint(registered), 0, 255).astype(np.uint8)
    return Image.fromarray(out)
