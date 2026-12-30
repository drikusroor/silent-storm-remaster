"""Re-register reviewed object atlases in the 4x HD v0.2 pack.

All coordinates are pixel boundaries at the top HD level. Each pair of
landmarks gives an original UV position and its counterpart in the HD art.
Do not apply these measurements to other pack revisions.
"""

import numpy as np
from PIL import Image, ImageFilter

# Width lost to black side margins. The body and its fittings share the
# horizontal squeeze and retain their original vertical positions.
_GAS = (7068, 7070, 7071, 7072, 7073, 7074)
_CROPS = {**{k: (32, 224) for k in _GAS}, 5777: (12, 116)}

# (destination X, measured X), (destination Y, measured Y). The intervening
# UVs vary linearly. One warp per atlas avoids independent island crop seams.
_FOLDERS = (((68, 61), (148, 129)), ((112, 106), (164, 152), (232, 235)))
_LANDMARKS = {
    # Seat, lab fittings and shelves
    935: (((24, 20), (176, 161), (192, 174)), ((160, 146), (224, 210))),
    1047: (((44, 37), (148, 123), (176, 144), (216, 190)),
           ((56, 49), (128, 114), (160, 140), (188, 165), (204, 182))),
    1052: (((52, 42), (168, 147), (224, 193)),
           ((44, 39), (64, 57), (100, 89), (116, 105), (172, 155), (192, 171))),
    1053: (((112, 104), (212, 195), (232, 219)),
           ((68, 56), (136, 115), (164, 139), (212, 184), (228, 197))),
    # Lamps. The loose clip on the small lamp is missing in the HD art.
    1010: (((128, 116), (176, 160), (212, 184), (228, 205)),
           ((72, 66), (132, 120), (176, 166), (220, 211))),
    1472: ((), ((44, 38), (112, 98), (216, 204), (248, 235), (256, 243))),
    # Peg: the original has four holes. Skip the generated fifth at y=362,
    # between the end of the wooden strip and its adjoining trim.
    1862: (((100, 71), (128, 94)), ((81, 72), (169, 144), (257, 214),
                                      (345, 296), (395, 337), (396, 406), (420, 428))),
    # Radio speaker centres, wires and the lower controls
    3492: (((88, 76), (172, 154), (296, 281), (404, 384)),
           ((92, 87), (204, 190), (344, 325), (372, 351), (500, 478))),
    # Flagpole fittings
    3547: (((0, 10), (48, 43), (128, 118)), ((164, 163), (280, 254), (500, 475))),
    3548: (((0, 14), (48, 55)), ((164, 184), (280, 309), (368, 393))),
    3549: (((0, 15), (48, 45), (128, 116)), ((164, 162), (304, 312))),
    # Switch plate and buttons. The damaged variant has a narrower panel.
    3875: (((256, 257), (364, 359), (396, 395), (472, 466), (504, 503)),
           ((204, 198), (348, 336), (496, 480), (512, 496))),
    3876: (((256, 254), (360, 348), (504, 490)),
           ((204, 200), (348, 338), (496, 477), (512, 493))),
    # Shower valves and side panels
    4232: (((44, 35), (88, 77), (112, 89)),
           ((80, 72), (160, 143), (272, 244), (412, 366), (496, 437))),
    4233: (((44, 35), (88, 77), (112, 89)),
           ((80, 72), (160, 143), (272, 241), (416, 366), (496, 427))),
    # Bins, drill and fittings
    4769: ((), ((212, 205), (296, 281), (392, 380))),
    4770: ((), ((212, 190), (296, 263), (396, 358), (512, 478))),
    5022: (((112, 108), (372, 349), (424, 399), (496, 465)),
           ((56, 53), (220, 212), (272, 263), (380, 361), (420, 402), (448, 424))),
    5573: (((148, 125), (256, 221)), ((132, 115), (264, 227), (352, 303))),
    # Case fasteners, bottle labels and crown caps
    5126: (((112, 96), (212, 178)), ((160, 132), (224, 186))),
    5158: (((136, 117), (212, 176)), ((156, 136), (224, 191))),
    5162: (((24, 16), (52, 37), (68, 48), (92, 70), (128, 102)),
           ((68, 47), (96, 74), (104, 81), (128, 99))),
    5761: (((24, 20), (88, 72), (152, 123), (256, 237)),
           ((28, 24), (148, 122), (164, 140), (256, 253))),
    # Folders. Four native resource IDs share the first layout.
    **{k: _FOLDERS for k in (1860, 5164, 5165, 5166)},
    5328: (((80, 67), (148, 133)), ((112, 111), (172, 170))),
    5339: (((68, 58), (148, 133)), ((112, 104), (164, 152), (232, 213))),
}
# For these solid, well-delimited rectangles even the fine HD contours fit
# after registration. Retain the registered artwork at these locations.
_RECTANGULAR = (935, 1047, 1052, 1053, 1860, 1862, 3875, 3876, 5126, 5158, 5162, 5164, 5165, 5166, 5328, 5339)
# A mask or a whole UV island survived but no corresponding colour detail
# can be registered there (flowers, corroded pipe and fittings).
_MISSING = (1663, 4200)
_LIFT = (3824, 3825)
IDS = tuple(sorted((*_LANDMARKS, *_CROPS, *_MISSING, *_LIFT)))
_SIZES = {
    **{k: (256, 1024) for k in _GAS},
    **{k: (128, 512) for k in (1862, 3547, 3548, 3549, 5777)},
    **{k: (256, 512) for k in (4232, 4233, 4769, 4770, 5573)},
    **{k: (1024, 1024) for k in _LIFT},
    1472: (512, 256), 3875: (512, 512), 3876: (512, 512),
    1663: (256, 128), 4200: (1024, 512),
    3492: (512, 512), 5022: (512, 512), 5162: (128, 128),
}


def _warp(rgb, axes):
    def segments(size, pairs):
        points = {0: 0, size: size, **dict(pairs)}
        entries = sorted(points.items())
        return list(zip(entries, entries[1:]))

    xs, ys = (segments(size, pairs) for size, pairs in zip(rgb.size, axes))
    mesh = []
    for (x, sx), (right, end_x) in xs:
        for (y, sy), (bottom, end_y) in ys:
            bounds = x, y, right, bottom
            quad = sx, sy, sx, end_y, end_x, end_y, end_x, sy
            mesh.append((bounds, quad))
    return rgb.transform(rgb.size, Image.Transform.MESH, mesh, Image.Resampling.BICUBIC)


def _tone_match(base, rgb):
    # Side padding in the old atlas biased the global brightness fit.
    # Preserve the HD surface where the registered pixels agree in colour.
    source = np.asarray(base, dtype=np.float32)
    aligned = np.asarray(rgb, dtype=np.float32)
    source_mean = source.mean((0, 1))
    gain = source_mean / np.maximum(aligned.mean((0, 1)), 1)
    return _rgb(aligned * gain)


def _rgb(pixels):
    return Image.fromarray(np.rint(pixels).clip(0, 255).astype(np.uint8))


def _detail(base, aligned):
    # Lock the silhouettes and island borders to native RGB. Retain the
    # HD spatial detail, suppressing ghosts at unmatched grooves and seams.
    source = np.asarray(base, dtype=np.float32)
    art = np.asarray(aligned, dtype=np.float32)
    local = np.asarray(aligned.filter(ImageFilter.GaussianBlur(4)), dtype=np.float32)
    bound = np.minimum(np.minimum(source, 255 - source) * 0.6, 44)
    agreement = np.abs(local - source).mean(2, keepdims=True)
    amount = np.clip(1 - agreement / 85, 0.15, 1)
    return _rgb(source + np.clip(amount * (art - local), -bound, bound))


def repair_props(key, native, hd):
    """Return a new RGBA image with unchanged dimensions and packed alpha."""
    if key not in IDS:
        return hd.copy()
    size = _SIZES.get(key, (256, 256))
    if (native.mode != 'RGBA' or hd.mode != 'RGBA' or hd.size != size
            or tuple(4 * n for n in native.size) != size):
        raise ValueError(f'{key}: expected matching native RGBA and 4x HD {size} RGBA')
    base = native.convert('RGB').resize(size, Image.Resampling.LANCZOS)
    rgb = hd.convert('RGB')
    if key in _CROPS:
        left, right = _CROPS[key]
        registered = rgb.crop((left, 0, right, hd.height)).resize(size, Image.Resampling.LANCZOS)
        result = _tone_match(base, registered)
    elif key in _LIFT:
        # Left vertical rail and bottom lip. Keep the intact HD grille.
        result = rgb
        result.paste(base.crop((0, 0, 164, hd.height)), (0, 0))
        result.paste(base.crop((164, 1016, 304, hd.height)), (164, 1016))
    elif key == 1663:
        # The new flowers belong to different UV positions than the cutout.
        result = base
    elif key == 4200:
        # The fittings are entirely absent below this row.
        result = _detail(base, rgb)
        result.paste(base.crop((0, 340, hd.width, hd.height)), (0, 340))
    else:
        aligned = _warp(rgb, _LANDMARKS[key])
        result = _detail(base, aligned)
        if key == 1010:
            result.paste(base.crop((176, 132, hd.width, hd.height)), (176, 132))
        if key in _RECTANGULAR:
            result = Image.blend(result, _tone_match(base, aligned), 0.60)
    result.putalpha(hd.getchannel('A'))
    return result
