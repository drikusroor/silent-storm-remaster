"""Offline registration for HD v0.2 wall variants. Input hashes are checked by the packer."""
import struct

import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter, map_coordinates
from scipy.signal import find_peaks

from build_relief import gradients


# HD texel centres, not boundaries. Each template draws a random material per
# construction fragment. Register a whole number of courses to the common
# native bed joints. Crop the extra courses instead of blending two layouts.
_BRICK04 = (34, 69, 105, 141, 176, 213, 249, 285, 321, 357, 396, 434, 473)
_BRICK06 = (8, 25, 43, 59, 77, 94, 111, 128, 146, 165, 184, 202, 219, 237,
            254, 274, 292, 310, 326, 344, 361, 378, 395, 413, 432, 450, 467, 486, 503)
_BRICK08 = (16, 36, 56, 75, 96, 116, 135, 154, 173, 192, 212, 231, 250,
            270, 289, 308, 327, 346, 365, 384, 403, 422, 442, 461, 480)
_BRICK10 = (36, 86, 138, 189, 241, 291, 343, 393, 445, 496)
_ROWS = {
    # Brick04_02 (756) already follows the original.
    6349: (_BRICK04, (28, 56, 83, 110, 138, 166, 193, 220, 248, 276, 305, 334, 363)),
    757: (_BRICK04, (31, 63, 97, 129, 161, 194, 227, 260, 294, 327, 361, 397, 430)),
    758: (_BRICK04, (27, 58, 89, 121, 150, 181, 212, 242, 274, 304, 336, 371, 401)),
    6411: (_BRICK06, (6, 23, 40, 56, 73, 90, 105, 122, 140, 156, 176, 193, 211, 228,
                      244, 263, 280, 297, 313, 331, 348, 364, 382, 400, 418, 435, 452, 469, 487)),
    6412: (_BRICK06, (6, 22, 39, 55, 71, 87, 102, 118, 135, 151, 169, 185, 201, 217,
                      234, 251, 268, 284, 299, 315, 329, 347, 361, 379, 396, 413, 429, 446, 461)),
    6413: (_BRICK06, (6, 19, 34, 46, 61, 76, 91, 103, 117, 131, 147, 161, 174, 190,
                      203, 220, 234, 248, 260, 276, 290, 303, 317, 332, 345, 360, 373, 387, 402)),
    6414: (_BRICK06, (5, 17, 30, 45, 58, 70, 84, 97, 111, 125, 140, 153, 167, 181,
                      194, 208, 222, 236, 249, 262, 277, 290, 304, 318, 332, 346, 359, 373, 388)),
    6423: (_BRICK06, (16, 33, 45, 58, 73, 87, 102, 117, 132, 147, 161, 177, 191, 204,
                      220, 234, 249, 262, 275, 290, 303, 317, 332, 347, 361, 375, 391, 404, 420)),
    6424: (_BRICK06, (60, 71, 82, 93, 107, 125, 144, 158, 174, 188, 206, 219, 236, 254,
                      270, 284, 298, 313, 327, 341, 359, 374, 391, 407, 421, 435, 450, 464, 480)),
    6425: (_BRICK06, (15, 36, 50, 66, 83, 101, 121, 137, 155, 171, 188, 208, 227, 242,
                      259, 280, 296, 312, 330, 344, 361, 378, 397, 415, 432, 449, 465, 483, 501)),
    6426: (_BRICK06, (23, 38, 49, 61, 75, 89, 104, 119, 134, 148, 163, 176, 191, 205,
                      219, 234, 249, 261, 274, 288, 303, 317, 332, 345, 363, 376, 391, 405, 422)),
    # Brick07_01_03 uses dark mortar beneath the moss. Its native joints
    # differ from the high-contrast variants in the top half.
    6442: ((11, 27, 44, 61, 79, 98, 116, 135, 155, 177, 198, 219, 238, 254,
            270, 286, 301, 318, 334, 352, 372, 388, 405, 423, 442, 459, 476, 495),
           (16, 28, 44, 59, 76, 92, 109, 126, 144, 161, 179, 196, 213, 230,
            247, 265, 283, 300, 317, 335, 352, 370, 387, 404, 421, 437, 454, 471)),
    6458: (_BRICK08, (11, 28, 44, 60, 76, 93, 110, 127, 143, 160, 178, 194, 211,
                      228, 245, 263, 280, 298, 316, 332, 350, 367, 384, 401, 419)),
    6459: (_BRICK08, (13, 28, 43, 60, 80, 96, 111, 127, 141, 158, 174, 191, 206,
                      223, 239, 254, 270, 285, 301, 317, 334, 350, 365, 381, 398)),
    6460: (_BRICK08, (15, 31, 48, 66, 86, 103, 121, 138, 154, 172, 189, 206, 223,
                      240, 256, 275, 291, 308, 326, 342, 361, 378, 397, 412, 430)),
    6461: (_BRICK08, (14, 31, 48, 64, 84, 101, 118, 135, 151, 168, 186, 201, 219,
                      236, 253, 270, 285, 304, 319, 336, 355, 372, 387, 406, 422)),
    6926: (_BRICK10, (31, 70, 112, 152, 194, 234, 274, 314, 355, 396)),
    6927: (_BRICK10, (30, 69, 110, 150, 191, 231, 273, 312, 354, 395)),
    6928: (_BRICK10, (29, 71, 111, 153, 196, 237, 278, 320, 362, 404)),
    6929: (_BRICK10, (29, 70, 111, 151, 193, 232, 273, 314, 354, 395)),
    6934: (_BRICK10, (30, 69, 110, 150, 193, 232, 273, 313, 354, 395)),
    6935: (_BRICK10, (26, 62, 98, 135, 173, 209, 248, 284, 323, 361)),
    6936: (_BRICK10, (27, 69, 111, 151, 192, 232, 273, 315, 355, 396)),
    6937: (_BRICK10, (27, 69, 111, 151, 192, 232, 273, 315, 355, 396)),
}

# Brick10 also has a precisely repeating half-brick offset. Use three
# full bricks per repeat, with the half-bricks continuing over the U seam.
_COLUMNS = {
    6926: (7, 41, 75, 111, 145, 181), 6927: (6, 40, 75, 110, 144, 179),
    6928: (6, 41, 76, 112, 147, 183), 6929: (7, 41, 75, 110, 144, 179),
    6934: (7, 40, 75, 109, 143, 177), 6935: (6, 37, 68, 100, 131, 162),
    6936: (6, 40, 74, 109, 144, 180), 6937: (6, 40, 74, 109, 144, 180),
}

# High-contrast Brick07 variants have reliable profiles, apart from two
# worn joints where the gap is twice the local pitch. Do not touch the
# already registered T_Brick07_01_04 (6640).
_BRICK07 = {6637, 6441, 6639, *range(6448, 6452), *range(7253, 7261)}
# Separate source IDs contain the same two brick variants. Keep the two
# colour payloads identical without adding a normal mapping for the copies.
_DUPLICATES = {6351: 757, 6352: 758}
IDS = tuple(sorted(_ROWS.keys() | _BRICK07 | _DUPLICATES.keys()))
# Only these paired HD normals exist. Keep all other native bump maps.
NORMAL_IDS = {k: (k + 30 if k in (757, 758) else k - 4)
              for k in _ROWS if k != 6442 and not 6423 <= k <= 6426}


def _rgb(image, expected):
    if image.mode != 'RGBA' or image.size != expected or image.getextrema()[3] != (255, 255):
        raise ValueError(f'Expected an opaque RGBA image at {expected}')
    return np.asarray(image, dtype=np.float64)[..., :3]


def _warp(length, target, source):
    scale = (source[-1] - source[0]) / (target[-1] - target[0])
    return np.interp(np.arange(length), [0, *target, length - 1],
                     [source[0] - scale * target[0], *source,
                      source[-1] + scale * (length - 1 - target[-1])])


def _smooth(t):
    t = np.clip(t, 0, 1)
    return t * t * (3 - 2 * t)


def _brick07(rgb):
    profile = rgb.mean(axis=(1, 2))
    contrast = gaussian_filter(profile, 1.3) - gaussian_filter(profile, 7)
    peaks, _ = find_peaks(contrast, distance=11, prominence=contrast.std() * 0.38)
    gaps = np.where(np.diff(peaks) >= 25)[0]
    rows = np.insert(peaks, gaps + 1, (peaks[gaps] + peaks[gaps + 1]) // 2)
    if len(rows) < len(_BRICK06) or np.any(np.diff(rows) > 22):
        raise ValueError('Brick07 does not match the reviewed mortar spacing')
    return _BRICK06, rows[:len(_BRICK06)]


def repair_masonry(key, native, hd):
    """Align the colour before deriving its relief and, if present, HD normals."""
    if key not in IDS:
        raise ValueError(f'Unreviewed masonry {key}')
    key = _DUPLICATES.get(key, key)
    _rgb(native, (64, 128))
    rgb = _rgb(hd, (256, 512))
    reference = _rgb(native.resize(hd.size, Image.Resampling.LANCZOS), hd.size)
    target, source = _brick07(rgb) if key in _BRICK07 else _ROWS[key]
    y = _warp(512, target, source)
    x = _warp(256, (9, 51, 94, 137, 179, 222), _COLUMNS[key]) if key in _COLUMNS else np.arange(256)
    positions = np.meshgrid(y, x, indexing='ij')
    color = np.dstack([map_coordinates(c, positions, order=3, mode='reflect')
                       for c in np.moveaxis(rgb, -1, 0)])

    # Restore large-scale weathering, and the original gradient at each side
    # where a different random variant may be drawn. Keep HD mortar and grain.
    color += gaussian_filter(reference - color, (9, 9, 0))
    if 6423 <= key <= 6426:
        # Tiny false courses are superimposed on the actual rows. Use the
        # native courses for the broad relief and keep non-directional grit.
        fine = color - gaussian_filter(color, (1, 1, 0))
        color += 0.20 * gaussian_filter(reference - color, (2.1, 2.1, 0))
        color -= 0.32 * gaussian_filter(fine, (0, 3, 0))
    if target is _BRICK06 and key < 7253:
        # A few worn fragments lack strong bed joints. Keep the existing
        # texture variation and reconstruct only the mean course profile.
        cy = np.array(target)
        offsets = np.arange(-8, 9)
        profile = color.mean(axis=(1, 2))
        high = profile - gaussian_filter(profile, 6)
        indices = cy[:, None] + offsets[None, :]
        mean = np.median(high[indices], axis=0)
        mean *= np.clip(18 / max(np.ptp(mean), 0.1), 0.82, 3.2)
        if 6423 <= key <= 6426:
            # Recover the sharper edge of the surviving joints in this worn
            # family. Keep the width of the bed distinct from the face.
            mean = np.interp(offsets * 1.3, offsets, mean)
            mean -= np.gradient(mean) * 1.2
            mean = np.roll(mean, -1)
            mean += 0.65 * (mean - gaussian_filter(mean, 2))
            mean -= mean.mean()
        # Stretch a median bed-joint profile between consecutive centres.
        # This avoids adding a second join through a worn fragment.
        phase = np.interp(np.arange(512), np.r_[-9, cy, 520], np.arange(-1, len(cy) + 1))
        mean[0] = mean[-1] = (mean[0] + mean[-1]) / 2
        expected = np.interp((phase - np.rint(phase)) * 16, offsets, mean)
        color += 0.72 * (expected - high)[:, None, None]
    if target is _BRICK08:
        # HD v0.2 painted brick over the stone sill (last four native rows).
        # Reuse the grain between courses, avoiding another brick edge.
        grain = rgb[8:40] - gaussian_filter(rgb, (1, 1, 0))[8:40]
        grain -= gaussian_filter(grain, (0, 4, 0))
        factor = _smooth((np.arange(480, 512) - 485) / 8)[:, None, None]
        color[480:] += (reference[480:] + 0.6 * grain - color[480:]) * factor
    color += rgb.mean(axis=(0, 1)) - color.mean(axis=(0, 1))
    # Keep authored variation between edges while tapering extraneous
    # deviations from the original seam, including on self-repeats.
    err = color - reference
    edge = err[:, :1] - err[:, -1:]
    u = _smooth(1 - np.arange(256) / 5)
    color -= 0.31 * edge * (u - u[::-1])[None, :, None]
    out = np.array(hd)
    out[..., :3] = np.clip(np.rint(color), 0, 255).astype(np.uint8)
    return Image.fromarray(out)


def _downsample(slopes, factor):
    h, w, _ = slopes.shape
    return slopes.reshape(h // factor, factor, w // factor, factor, 2).mean(axis=(1, 3))


def _p90(slopes):
    return float(np.percentile(np.linalg.norm(slopes, axis=-1), 90))


def _normal_mmp(slopes):
    """Filter floating-point slopes and reconstruct a unit normal at each mip."""
    height, width, _ = slopes.shape
    levels = []
    while True:
        z = 1 / np.sqrt(1 + (slopes ** 2).sum(axis=-1, keepdims=True))
        bgr = np.concatenate((z, slopes[..., ::-1] * z), axis=-1)
        bgra = np.full((*slopes.shape[:2], 4), 255, dtype=np.uint8)
        bgra[..., :3] = np.rint(128 + 127 * bgr)
        if not levels:
            average = np.rint(bgra.mean(axis=(0, 1))).astype(np.uint8).tobytes()
        levels.append(bgra.tobytes())
        if min(slopes.shape[:2]) == 1:
            break
        slopes = _downsample(slopes, 2)
    header = struct.pack('<2I4s3I', 0x504d4d, 6, average, width, height, len(levels))
    return header + b''.join(levels)


def repair_normal(key, corrected, native_normal, model):
    """Rebake only existing HD DeepBump pairs in the engine's (-dx, -dy, 1) convention."""
    if key not in NORMAL_IDS:
        raise ValueError(f'No HD normal pair for {key}')
    _rgb(corrected, (256, 512))
    _rgb(native_normal, (64, 128))
    gray = np.asarray(corrected, dtype=np.float32)[..., :3].mean(axis=-1) / 255
    # Undo the half-turn on positions and vector directions before averaging.
    forward = np.dstack(gradients(gray, model))
    reverse = np.dstack(gradients(gray[::-1, ::-1], model))[::-1, ::-1]
    slopes = (reverse - forward) / 2
    slopes -= gaussian_filter(slopes, (12, 12, 0), mode='wrap')
    old = (np.asarray(native_normal, dtype=np.float32)[..., :3] - 128) / 127
    old = old[..., :2] / np.maximum(old[..., 2:], 0.3)
    old -= old.mean(axis=(0, 1))
    # Compare the same texel density, bound amplification and cap steep slopes.
    measured = _p90(_downsample(slopes, 4))
    if not np.isfinite(slopes).all() or measured < 1e-4:
        raise ValueError(f'{key}: degenerate normal prediction')
    slopes *= min(1.6, _p90(old) / measured)
    slopes /= np.maximum(1, np.linalg.norm(slopes, axis=-1, keepdims=True) / 0.85)
    return _normal_mmp(slopes)
