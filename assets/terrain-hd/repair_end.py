"""Offline UV correction for the HD v0.2 StairsEnd03 atlas (4434)."""
import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter

from repair_steps import _sample, _smooth


def _check_end(image, scale, strip, shaft):
    if (image.mode != 'RGBA' or image.size != (128 * scale, 256 * scale)
            or image.getextrema()[3] != (255, 255)):
        raise ValueError('4434 requires the opaque RGBA StairsEnd03 layout')
    rgb = np.asarray(image, dtype=np.float64)[:, :, :3]
    # Check two isolated UV islands before transforming any texels. Bounds
    # are in HD units so a corrected input cannot be registered twice.
    for left, right, y0, y1, bounds in [(224, 316, 692, 796, strip),
                                      (120, 208, 924, 1024, shaft)]:
        k = 4 // scale
        band = rgb[y0 // k:y1 // k, left // k:right // k].mean(axis=(1, 2))
        lit = np.flatnonzero(band > 10)
        if (not len(lit) or abs(y0 + lit[0] * k - bounds[0]) > 4
                or abs(y0 + (lit[-1] + 1) * k - bounds[1]) > 4):
            raise ValueError('4434 island positions do not match the reviewed input')
    return rgb


def repair_end(native, hd):
    """Align the stone and metal islands. Check source hashes in the caller."""
    _check_end(native, 1, (724, 764), (940, 976))
    rgb = _check_end(hd, 4, (736, 776), (954, 997))
    reference = np.asarray(native.resize(hd.size, Image.Resampling.BICUBIC),
                           dtype=np.float64)[:, :, :3]
    y, x = np.indices(rgb.shape[:2], dtype=np.float64)

    # Inverse lookup in source texels from registration of masonry, rim,
    # side panel, rectangular cap, fittings and bottom shaft. The final
    # knot absorbs the remaining drift inside the empty bottom margin.
    sy = np.interp(y, [0, 284, 500, 630, 800, 930, 982, 1023],
                   [0, 289, 508, 639, 813, 946, 1001, 1023])
    dx = np.interp(y, [0, 284, 500, 620, 730, 810, 925, 984],
                   [3.6, 3.8, 3.0, 3.6, 3.2, 1.3, 1.8, 0.5])
    # The two smaller islands have different U scales. Only blend offsets
    # across their black gutters, keeping the outer stone boundary inside.
    rod = _smooth((y - 917) / 15)
    dx += rod * (np.interp(x, [0, 42, 270, 350], [0, -1.7, 2.8, 0]) - dx)
    side = _smooth((x - 340) / 31) * _smooth((y - 600) / 24)
    dx += side * (4.8 - dx)
    registered = _sample(rgb, sy, x + dx * _smooth((511 - x) / 37))

    # Preserve the black gutters, original low-frequency shape and HD
    # grain. Multiplicative calibration keeps zero padding exactly zero.
    registered += 0.4 * gaussian_filter(reference - registered, (3, 3, 0))
    registered[(y > 510) & (reference.max(axis=2) == 0)] = 0
    registered = np.clip(registered, 0, 255)
    mean = registered.mean(axis=(0, 1))
    gain = np.divide(rgb.mean(axis=(0, 1)), mean, out=np.ones_like(mean), where=mean > 0)
    out = np.array(hd)
    out[:, :, :3] = np.clip(np.rint(registered * gain), 0, 255).astype(np.uint8)
    return Image.fromarray(out)
