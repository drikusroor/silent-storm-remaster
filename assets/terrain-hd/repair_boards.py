"""Register reviewed HD v0.2 timber courses to the original UV layout.

Each texture provides its own grain. No neighbour, game model or additional
image file is required. Validate hashes in the caller before invoking.
"""
import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter, gaussian_filter1d, map_coordinates
from scipy.optimize import linear_sum_assignment


# Full-height joints measured in the archived HD images. Keep materials
# where the board count changed or a joint moved by >=2 native texels.
# Ignore short knots, nail heads and transverse joints in this list.
_HD_JOINTS = {
    277: (29, 61, 94, 126, 159, 191, 222),
    278: (27, 56, 82, 113, 142, 170, 200, 230),
    279: (24, 50, 72, 97, 121, 144, 192, 225),
    280: (32, 64, 97, 128, 159, 192, 223),
    1397: (37, 70, 106, 148, 185, 221),
    1398: (37, 72, 108, 146, 183, 219),
    1399: (38, 75, 110, 146, 182, 217),
    1400: (25, 58, 90, 125, 161, 192, 226),
    1401: (39, 77, 113, 151, 187, 224),
    1402: (38, 73, 109, 146, 182, 218),
    1404: (38, 75, 109, 144, 183, 218),
    1444: (40, 82, 126, 169, 211),
    1445: (35, 72, 108, 145, 184, 220),
    1446: (36, 73, 110, 146, 183, 219),
    1447: (41, 83, 127, 169, 212),
    1635: (38, 73, 109, 146, 182, 219),
    1636: (39, 76, 112, 150, 191, 228),
    1637: (36, 72, 108, 145, 183, 219),
    1638: (38, 83, 127, 171, 214),
    1740: (43, 87, 129, 171, 213),
    1741: (43, 87, 129, 171, 213),
    5965: (40, 82, 126, 169, 211),
    5966: (39, 81, 128, 174, 218),
    5968: (48, 101, 145, 193),
    5971: (42, 85, 127, 170, 213),
    5972: (42, 99, 155, 210),
    5979: (37, 96, 159, 216),
    5983: (41, 93, 149, 208),
    5984: (41, 83, 125, 168, 211),
    5985: (44, 90, 134, 177, 222),
    6003: (41, 84, 127, 170, 214),
    6005: (40, 97, 151, 200),
    6006: (40, 83, 127, 170, 213),
    6008: (38, 74, 110, 146, 183, 219),
    6011: (48, 94, 139, 203),
    6013: (38, 81, 124, 169, 213),
    6014: (42, 85, 127, 170, 212),
    6015: (40, 84, 128, 170, 214),
    6017: (44, 91, 138, 184, 231),
    6018: (38, 94, 156, 202),
    6019: (39, 92, 144, 195),
    6020: (43, 85, 126, 169, 211),
    6021: (38, 81, 127, 171, 218),
    7270: (30, 59, 87, 116, 145, 179, 216),
    7271: (36, 70, 104, 137, 171, 211),
    7272: (32, 64, 97, 129, 161, 193, 225),
    7273: (33, 67, 101, 134, 170, 208, 241),
    7423: (28, 77, 103, 154, 200, 230),
    7424: (51, 102, 153, 204),
    7425: (49, 99, 150, 202),
    7426: (53, 104, 151, 202),
    7428: (46, 101, 155, 209),
    7429: (52, 103, 153, 203),
    7430: (47, 100, 154, 206),
    7431: (51, 102, 153, 204),
    7433: (27, 58, 104, 151, 197, 228),
    7434: (53, 104, 152, 202),
    7435: (51, 102, 152, 204),
    7436: (53, 102, 153, 202),
    7437: (44, 91, 138, 184, 231),
    7438: (27, 83, 107, 145, 171, 232),
    7439: (51, 104, 152, 203),
    7440: (50, 101, 151, 204),
    7441: (52, 103, 151, 202),
}
IDS = tuple(sorted(_HD_JOINTS))
_PAINT = (1401, 1402, 1404)
_BORDER = (1740, 1741, 5971, 5985, 6017, 7437)
_VERTICAL = (1397, 1398, 1399, 1400, *_PAINT, 7270, 7271, 7272, 7273)


def _layout(key):
    # Wall boards run top to bottom. Panel variants are different original
    # drawings, including the snow version. Keep their native irregularities.
    if key in _VERTICAL:
        if key in (1400, 1404, 7273):
            return 128, (10, 20, 31, 41, 53)
        return 128, (11, 21 if key in (1398, 1399, 1402, 7271) else 22,
                     32, 43 if key in (1399, 7272) else 42, 53)
    if key in _BORDER:
        return 16, (12, 25, 38, 50)
    if 277 <= key <= 280 or key >= 7423:
        # Deck06 uses reversed variants of the seven-board Deck01 layout.
        variant = key - 277 if key < 281 else 3 - (key - 7423) % 5
        return 64, (9, 18, 26 if variant in (1, 2) else 27, 36, 45, 54)
    return 64, (12, 25, 38, 50)


def _luma(rgb):
    return rgb @ [0.2126, 0.7152, 0.0722]


def _read(image, height, scale, joints):
    if (image.mode != 'RGBA' or image.size != (64 * scale, height * scale)
            or image.getextrema()[3] != (255, 255)):
        raise ValueError('Expected an opaque RGBA board texture at the reviewed dimensions')
    rgb = np.asarray(image, dtype=np.float64)[:, :, :3]
    profile = _luma(rgb.mean(axis=0))
    darkness = gaussian_filter1d(profile, 2 * scale) - gaussian_filter1d(profile, 0.22 * scale)
    if np.min(darkness[list(joints)]) < 2:
        raise ValueError('Board joints do not match the reviewed input')
    return rgb


def _splices(key, rgb, edges, lanes):
    # Five-board decks have staggered butt joints. Select each source
    # strip at most once, preferring ends at similar heights. Use native
    # shading alone where the HD drawing omitted a transverse cut.
    variant = 0 if key == 5965 else next(
        key - first for first in (1444, 1635, 5966, 5972, 5976, 5981, 6003, 6008, 6013, 6018)
        if 0 <= key - first < 4)
    native = np.array([[49, 20, 32, 48, 19], [56, 16, 32, 49, 16],
                       [32, 17, 31, 40, 47], [15, 50, 33, 20, 48]])[variant]
    target = 4 * native + 1.5
    source = []
    for left, right in zip(edges, edges[1:]):
        p = _luma(rgb[:, left + 6:right - 5].mean(axis=1))
        band = gaussian_filter1d(p, 6) - gaussian_filter1d(p, 0.5)
        cut = band[16:-16].argmax() + 16
        source.append(cut if band[cut] > 6 else 0)
    source = np.array(source)
    cost = np.abs(target[:, None] - source[None, :])
    cost[:, source == 0] = 68
    cost += 14 * np.abs(lanes[:, None] - np.arange(len(source))[None, :])
    order = linear_sum_assignment(cost)[1]
    return order, list(zip(target, source[order]))


def _paint_y(native, hd, u, v):
    # The original diagonal paint repeats 4 times across and 8 times down.
    # HD v0.2 added a ninth cycle. Follow the measured phase of each source
    # column to straighten the stripes independently of the vertical joints.
    base = np.fft.fft(_luma(native), axis=0)[8]
    phase = np.angle(np.mean(base * np.exp(-2j * np.pi * np.arange(64) / 16)))
    phase -= 2 * np.pi * 3 / 64  # two 1.5-texel centre offsets
    source = np.fft.fft(_luma(hd), axis=0)[9]
    angle = gaussian_filter1d(np.unwrap(np.angle(source)), 1.35)
    start = phase + 2 * np.pi * np.arange(256) / 64 - np.interp(u[0], np.arange(256), angle)
    start *= 512 / (2 * np.pi * 9)
    if start.mean() < 0:
        start += 512 / 9
    return v * (8 / 9) + np.clip(start, 0, 511 / 9)


def repair_boards(key, native, hd):
    """Return registered RGBA at HD size for an explicitly reviewed ID."""
    if key not in _HD_JOINTS:
        raise ValueError(f'{key}: not a reviewed board texture')
    height, joints = _layout(key)
    original = _read(native, height, 1, joints)
    src = _read(hd, height, 4, _HD_JOINTS[key])
    ref = np.asarray(native.resize(hd.size, Image.Resampling.BICUBIC),
                     dtype=np.float64)[:, :, :3]
    target = np.r_[0, 4 * np.array(joints) + 1.5, 255]
    edges = [0, *_HD_JOINTS[key], 255]
    n, m = len(target) - 1, len(edges) - 1
    lanes = np.floor((np.arange(n) + 0.5) * m / n).astype(int)
    splices = [(0, 0)] * n
    if n == 5 and height == 64:
        lanes, splices = _splices(key, src, edges, lanes)
    if n == 7 and m == 5:
        lanes = np.array([0, 1, 3, 2, 1, 3, 4])  # space repeated Deck06 samples apart
    if key in _PAINT:
        lanes = np.arange(n)  # continuous source phase across the painted panel

    y, x = np.indices(src.shape[:2], dtype=np.float64)
    u, v = x.copy(), y.copy()
    for j, lane in enumerate(lanes):
        strip = (x >= target[j]) & (x <= target[j + 1])
        u[strip] = np.interp(x[strip], target[j:j + 2], edges[lane:lane + 2])
        dst_y, src_y = splices[j]
        if src_y:
            v[strip] = np.interp(y[strip], [0, dst_y, 255], [0, src_y, 255])
        elif lane in lanes[:j]:
            # When the HD artist supplied too few boards, reverse the second
            # sample along the grain. Its colour still comes from its own UV.
            v[strip] = hd.height - 1 - y[strip]
    if key in _PAINT:
        v = _paint_y(original, src, u, v)
    grain = np.dstack([map_coordinates(c, (v, u), order=3, mode='reflect')
                       for c in np.moveaxis(src, -1, 0)])

    # Retain grain and nails while restoring the native broad shading. At
    # the outer edge, honour the authored seam instead of forcing equal RGB.
    strength = 0.48 if key in _PAINT else 0.82
    registered = grain + strength * gaussian_filter(ref - grain, (2.65, 2.65, 0))
    fine = registered - gaussian_filter(registered, (1, 1, 0))
    source_fine = src - gaussian_filter(src, (1, 1, 0))
    boost = np.clip(source_fine.std() / max(fine.std(), 1e-6) - 1, 0, 0.42)
    registered += boost * fine
    margin = np.minimum.reduce([x, y, 255 - x, hd.height - 1 - y])
    t = np.clip(margin / 6, 0, 1)
    # At the outermost texels avoid the extrapolation of bicubic filtering.
    ref[:, 0] = ref[:, 1:3].mean(axis=1)
    ref[:, -1] = ref[:, -3:-1].mean(axis=1)
    ref[0] = ref[1:3].mean(axis=0)
    ref[-1] = ref[-3:-1].mean(axis=0)
    registered = ref + (registered - ref) * (0.05 + 0.95 * t * t * (3 - 2 * t))[:, :, None]
    registered = np.clip(registered, 0, 255)
    mean = registered.mean(axis=(0, 1))
    gain = np.divide(src.mean(axis=(0, 1)), mean, out=np.ones_like(mean), where=mean > 0)
    result = np.array(hd)
    result[:, :, :3] = np.clip(np.rint(registered * gain), 0, 255).astype(np.uint8)
    return Image.fromarray(result)
