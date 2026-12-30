"""Reviewed UV corrections for the archived HD v0.2 pack.

The packer must run build_quality.sources and check_mmp, as for other
v0.2 recipes. Coordinates are top-level HD texels, not native UV units.
No lookup or inference from a filename or texture type at run time.
"""

import numpy as np
from PIL import Image, ImageFilter

from repair_edges import _runs
from repair_props import _warp, _detail


# Register painted colour boundaries, mouldings and slab joints. Each pair
# gives the native 4x UV coordinate and its location in the exported art.
_ROWS = {
    1381: ((60, 49), (296, 253), (410, 351)),
    1382: ((60, 49), (296, 252), (416, 352)),
    1383: ((232, 221), (440, 416)),
    1439: ((27, 19), (187, 170)),
    1440: ((28, 22), (187, 172)),
    2914: ((108, 92), (250, 211), (382, 337), (456, 412), (512, 468)),
    2915: ((108, 100), (249, 240), (382, 370), (456, 446), (512, 502)),
    2916: ((108, 98), (248, 227), (382, 348), (456, 422), (512, 478)),
    3628: ((199, 184), (487, 453), (512, 477)),
    3629: ((200, 177), (407, 364), (488, 437), (512, 461)),
    3630: ((195, 174), (487, 436), (512, 461)),
    3843: ((252, 217), (488, 418), (512, 439)),
    6581: ((205, 178),), 6582: ((206, 195),), 6583: ((205, 193),),
    6625: ((205, 157),), 6626: ((207, 164),), 6627: ((200, 167),),
    6982: ((199, 168),), 6983: ((206, 163),), 6985: ((209, 166),),
    7580: ((207, 187),),
}
# Wallpaper motifs registered on their full repeat. Window, lamp fittings,
# labels and drawers use the same piecewise-linear sampling convention.
_AXES = {
    815: (((0, 1), (256, 230)), ((32, 29), (493, 500))),
    1063: ((), ((192, 178), (512, 497))),
    1064: ((), ((192, 175), (512, 472))),
    1065: (((0, 0), (256, 181)), ((512, 380),)),
    1608: (((0, 1), (256, 219)), ((512, 439),)),
    1609: (((256, 229),), ((512, 461),)),
    5996: (((256, 219),), ((512, 430),)),
    6108: ((), ((44, 35), (512, 494))),
    6111: (((256, 216),), ((512, 452),)),
    6112: (((16, 14), (104, 97), (184, 178), (256, 244)), ((0, 3), (512, 483))),
    1129: (((40, 35), (48, 41), (84, 78), (124, 120)),
           ((120, 130), (172, 168), (192, 177), (256, 232))),
    5768: ((), ((70, 69), (158, 164), (325, 314), (455, 438), (512, 484))),
    5770: ((), ((25, 30), (191, 178), (287, 285), (343, 339), (455, 438), (512, 487))),
    5774: ((), ((98, 97), (225, 228), (340, 319), (455, 427), (512, 475))),
    6087: ((), ((126, 122), (189, 167), (264, 244), (332, 307), (455, 431), (512, 476))),
    7466: (((59, 56), (104, 104), (144, 140), (219, 216)),
           ((20, 12), (39, 34), (71, 64), (103, 94), (144, 136))),
}
# A complete island or a portion of one was replaced by edge extrusion.
# Only these boxes can change. Restore original colours in the voids.
_PARTS = {
    644: ((0, 1840, 1024, 1984),),  # lower metal trim
    2066: ((0, 0, 162, 124), (0, 760, 190, 1024), (892, 852, 1024, 1024)),
    2240: ((2672, 2096, 3552, 3060),),
    2308: ((2672, 2096, 3552, 3060), (1936, 2100, 2088, 2432)),
    2414: ((458, 514, 952, 996), (788, 0, 918, 241)),
    2649: ((692, 450, 965, 512),),
    3162: ((328, 350, 512, 512), (88, 123, 212, 236), (28, 462, 90, 512)),
    3167: ((366, 240, 444, 314),),
    3174: ((429, 124, 512, 216),),
    3176: ((0, 0, 48, 358), (429, 124, 512, 216)),
    3178: ((1240, 438, 1432, 596),),
    3331: ((424, 468, 512, 512),),
    4102: ((0, 394, 512, 512), (460, 0, 512, 394)),
    4103: ((0, 394, 512, 512), (460, 0, 512, 394)),
    4105: ((0, 395, 512, 512), (0, 0, 72, 299)),
    4701: ((1784, 1232, 1994, 1328),),
    5184: ((0, 0, 126, 1024),),
    5401: ((448, 76, 512, 236),),
    7297: ((96, 178, 128, 256),),
}
_PIPES = (3980, 3981, 7065, 7066)
_SIZES = {
    **{k: (256, 512) for k in _ROWS},
    **{k: (256, 512) for k in _AXES},
    **{k: (512, 512) for k in _PARTS},
    **{k: (256, 1024) for k in (*_PIPES, 4990)},
    **{k: (128, 512) for k in (5768, 5770, 5774, 6087)},
    1106: (512, 256), 1129: (128, 256), 7466: (256, 256), 7297: (128, 256),
    644: (1024, 2048), 2649: (1024, 512), 3178: (2048, 1024), 4701: (2048, 2048),
    2066: (1024, 1024), 2414: (1024, 1024), 5184: (1024, 1024),
    2240: (4096, 4096), 2308: (4096, 4096),
}
IDS = tuple(sorted(_SIZES))
_LANCZOS = Image.Resampling.LANCZOS


def _recover(rgb, native, key):
    # Crop first so a locomotive patch doesn't need a full 4k float image.
    for rect in _PARTS[key]:
        x, y, right, bottom = rect
        part = rgb.crop(rect)
        base = native.resize(part.size, _LANCZOS, box=tuple(t / 4 for t in rect))
        if key in (5184, 7297):
            # The cartridge strip has 34 slots. Fine detail is reliable
            # in the middle, but the end rounds have disappeared.
            part = _detail(base, part)
        elif ((key == 2066 and y > 700 and x == 0) or (key == 3162 and x > 300)
              or (key in (4102, 4103, 4105) and y > 350)):
            # Fade at the intact end only. Preserve grain away from padding.
            yy = np.arange(y, bottom)[:, None]
            xx = np.arange(x, right)[None, :]
            if key == 2066:
                amount = np.clip((yy - 766) / 38, 0, 1) * np.clip((188 - xx) / 26, 0, 1)
            elif key == 3162:
                amount = np.clip((yy - 356) / 24, 0, 1) * np.clip((xx - 330) / 20, 0, 1)
            else:
                start = 425 if key == 4105 else 404
                amount = np.broadcast_to(np.clip((yy - start) / 34, 0, 1), (bottom - y, right - x))
            mask = Image.fromarray(np.uint8(amount * 255))
            part.paste(base, mask=mask)
        elif key in (3331, 5401):
            part = base
        else:
            # Restrict restoration to extruded texels and a narrow transition
            # on their boundary. Covers the locomotive recess and press lip
            # without blurring the neighbouring control panels.
            runs = _runs(np.asarray(part))
            mask = Image.fromarray(runs.astype('uint8') * 255)
            mask = mask.filter(ImageFilter.MaxFilter(9)).filter(ImageFilter.GaussianBlur(2))
            part.paste(base, mask=mask)
        rgb.paste(part, rect)
    return rgb


def _fittings(rgb, base, key):
    # Only the last two pipes have global side margins. Broken variants
    # keep the native strip width and need the valve and voids registered.
    if key in (7065, 7066):
        inset = 30 if key == 7065 else 28
        strip = np.asarray(rgb.crop((0, 0, 256, 256)))
        runs = np.all(strip[:, 1:] == strip[:, :-1], axis=2)
        if not (runs[:, :inset].all() and runs[:, -inset:].all()):
            raise ValueError(f'{key}: expected the extruded pipe edges')
        art = rgb.crop((inset, 0, 256 - inset, 1024)).resize(rgb.size, _LANCZOS)
        source = (33, 814, 157, 997)
        nut = (164, 933, 218, 997)
    else:
        art = rgb.copy()
        source = (6, 816, 168, 997)
        nut = (171, 928, 249, 998)
    art.paste(rgb.crop(source).resize((172, 192), _LANCZOS), (0, 832))
    art.paste(rgb.crop(nut).resize((84, 80), _LANCZOS), (172, 944))
    corrected = _detail(base, art)
    if key == 3980:
        corrected.paste(rgb.crop((0, 0, 256, 256)))
    return corrected


def repair_uv(key, native, hd):
    """Return a new RGBA image. Preserve the original HD mask byte-for-byte."""
    if key not in _SIZES:
        return hd.copy()
    if (native.mode != 'RGBA' or hd.mode != 'RGBA' or hd.size != _SIZES[key]
            or tuple(4 * v for v in native.size) != hd.size):
        raise ValueError(f'{key}: expected matching native and 4x RGBA inputs')
    rgb = hd.convert('RGB')
    ref = native.convert('RGB')
    if key in _PARTS:
        result = _recover(rgb, ref, key)
    else:
        base = ref.resize(hd.size, _LANCZOS)
        if key in _ROWS:
            result = _warp(rgb, ((), _ROWS[key]))
        elif key in _PIPES:
            result = _fittings(rgb, base, key)
        elif key == 4990:
            # Measured 37/38 px repeated borders, incl. the mast and nut.
            aligned = rgb.crop((37, 0, 218, 1024)).resize(rgb.size, _LANCZOS)
            result = _detail(base, aligned)
        elif key == 1106:
            # Five rails are misaligned with the original alpha cutouts.
            axes = (((162, 162), (372, 362), (440, 431)),
                    ((37, 30), (81, 69), (125, 109), (169, 150), (213, 191), (244, 232)))
            result = _detail(base, _warp(rgb, axes))
        else:
            result = _warp(rgb, _AXES[key])
            if key == 1065:
                # The bottom moulding is independent of the flower repeat.
                result.paste(rgb.crop((0, 504, 256, 512)), (0, 504))
            if key in (1129, 5768, 5770, 5774, 6087):
                result = _detail(base, result)
    result.putalpha(hd.getchannel('A'))
    return result
