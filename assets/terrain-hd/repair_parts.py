"""Register selected smaller UV islands. Positions in HD texels, output to input."""
import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter

from repair_layout import _warp


# Anchors are measured separately for intact and destroyed objects. In
# particular Roof04Br1/2 have replaced the foot of the wall with a large band.
_ARCH = ((0, 20, 84, 105, 255), (0, 16, 74, 91, 254))
_STRIP = ((0, 41, 47, 127), (0, 34, 39, 123))
_MAP = {
    1118: (((0, 45, 99, 158, 211, 255), (0, 45, 92, 138, 183, 254)),
           ((0, 91, 235, 315, 473, 511), (0, 76, 214, 286, 479, 511))),
    1484: (((0, 40, 48, 255), (0, 32, 40, 255)), _STRIP),
    1485: (((0, 40, 48, 255), (0, 32, 40, 255)), _STRIP),
    1489: (((0, 96, 176, 255), (0, 80, 148, 248)),
           ((0, 120, 171, 224, 255), (0, 101, 144, 187, 225))),
    1490: (_ARCH, ((0, 114, 236, 255), (0, 103, 232, 255))),
    1491: (_ARCH, ((0, 114, 228, 238, 255), (0, 104, 210, 214, 231))),
    1492: (_ARCH, ((0, 114, 228, 238, 255), (0, 106, 217, 223, 241))),
    1493: (((0, 32, 160, 194, 255), (0, 30, 141, 156, 255)),
           ((0, 132, 150, 247, 255), (0, 123, 140, 226, 242))),
    1494: (((0, 38, 156, 193, 255), (0, 36, 164, 194, 255)),
           ((0, 132, 153, 246, 255), (0, 145, 167, 251, 255))),
    1667: (((0, 141, 255), (0, 128, 255)),
           ((0, 33, 69, 125, 169, 233, 255), (0, 30, 63, 114, 152, 218, 230))),
    1851: (((0, 109, 119, 124, 255), (0, 104, 114, 121, 251)),
           ((0, 150, 207, 255), (0, 151, 208, 253))),
    2191: (((0, 129, 255), (0, 110, 251)), ((0, 57, 429, 511), (0, 47, 408, 511))),
    5602: (((0, 52, 207, 255), (0, 38, 216, 255)),
           ((0, 64, 203, 255), (0, 52, 204, 255))),
    7502: (((0, 14, 34, 54, 74, 94, 114, 134, 154, 178, 210, 255),
            (0, 8, 25, 45, 57, 70, 90, 110, 126, 151, 176, 216)), None),
    7503: (((0, 14, 34, 54, 74, 94, 114, 134, 154, 178, 210, 255),
            (0, 9, 29, 42, 60, 75, 91, 108, 123, 143, 166, 207)), None),
}
IDS = tuple(sorted(_MAP))


def repair_parts(key, native, hd):
    height = 512 if key in (1118, 2191) else 128 if key in (1484, 1485) else 256
    if (key not in _MAP or hd.size != (256, height) or native.size != (64, height // 4)
            or native.mode != 'RGBA' or hd.mode != 'RGBA' or hd.getextrema()[3] != (255, 255)):
        raise ValueError(f'{key}: expected an opaque v0.2 atlas of the reviewed size')
    ref = np.asarray(native.convert('RGB').resize(hd.size, Image.Resampling.BICUBIC), dtype='f')
    art = _warp(np.asarray(hd.convert('RGB'), dtype='f'), *_MAP[key])
    # Some islands have no intact colour left at all. Rebuild their broad
    # shapes from the original, suppressing the bleed of unrelated HD edges.
    lo = gaussian_filter(art, (2.1, 2.1, 0))
    weight = np.clip(1 - np.abs(lo - ref).mean(2, keepdims=True) / 58, 0, 1)
    result = ref + .48 * weight * (lo - ref) + (.2 + .8 * weight) * np.clip(art - lo, -44, 44)
    if key == 5602:
        # Keep the original thin outline around the sign, absent in HD.
        result = art
        result[:5] = ref[:5]
        result[-5:] = ref[-5:]
        result[:, :5] = ref[:, :5]
        result[:, -5:] = ref[:, -5:]
    return Image.fromarray(np.uint8(np.clip(np.rint(result), 0, 255))).convert('RGBA')
