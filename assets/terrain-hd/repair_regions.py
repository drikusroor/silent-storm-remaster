"""Repair reviewed HD 0.2 texture islands from the matching native and packed RGBA.

Both inputs and the result are in MMP storage space. In particular, alpha may
be a reflection mask on an opaque surface. Never premultiply these textures.
Coordinates below are half-open pixel bounds on the 4x top mip.
"""

import numpy as np
from PIL import Image, ImageFilter

_CLOCKS = tuple(range(3194, 3202))
_STREET_LIGHTS = (3593, 3594, 3595)
_OPAQUE = (*_CLOCKS, *_STREET_LIGHTS, 7332)
# Entirely absent islands. Leave the undamaged UV neighbours byte-identical.
_MISSING = {
    943: (0, 464, 168, 512),    # RoundTable02 lower rail
    2502: (0, 468, 448, 512),  # straw below the damaged planks
    4776: (0, 212, 220, 256),  # Lamp grille
    7091: (0, 468, 448, 512),
}
# Upper boundary of the stretched metal at the foot of three atlases.
# Knots follow the intact edge of each part, with a soft transition above it.
_BOTTOM = {
    5019: ((0, 412), (95, 490), (185, 515), (314, 506),
           (395, 470), (457, 448), (512, 385)),
    5183: ((0, 1100), (122, 1100), (136, 960), (265, 981), (425, 994),
           (572, 990), (680, 964), (833, 913), (956, 854), (1024, 845)),
    5201: ((0, 938), (124, 980), (353, 1010), (580, 1000),
           (705, 971), (810, 953), (1024, 935)),
}
_TOP = {
    5019: ((0, -50), (255, -30), (322, 6), (376, 28), (440, 82), (512, 130)),
    5183: ((0, -50), (492, -30), (624, 17), (835, 54), (913, 36), (1024, -30)),
    5201: ((0, -50), (560, -30), (735, 26), (840, 44), (1024, -30)),
}
_SIZES = {
    **{k: (512, 512) for k in (*_CLOCKS, *_STREET_LIGHTS, 943, 5019)},
    **{k: (1024, 512) for k in (2502, 7091)},
    **{k: (1024, 1024) for k in (5183, 5201)},
    813: (512, 256), 1668: (256, 128), 4776: (256, 256),
    5219: (256, 128), 7332: (128, 256),
}
IDS = tuple(sorted(_SIZES))
_LANCZOS = Image.Resampling.LANCZOS


def _bytes(pixels):
    return Image.fromarray(np.rint(pixels).clip(0, 255).astype(np.uint8))


def _detail(base, aligned, weight):
    # The original whole-image brightness fit overexposed the surviving islands
    # to compensate for the black voids. Anchor the colour to the original and
    # transfer only bounded, registered high frequencies where they survived.
    rgb = np.asarray(base, dtype=np.float32)
    detail = np.asarray(aligned, dtype=np.float32) - np.asarray(aligned.filter(ImageFilter.GaussianBlur(3)))
    local = np.minimum(np.minimum(rgb, 255 - rgb) * 0.55, 42)
    return _bytes(rgb + np.clip(detail * 0.65, -local, local) * weight)


def _gate(base, rgb):
    # Gate01 has five bars. The generated rows drift progressively downwards
    # while the original cutout stays at y = 28, 72, 116, 160 and 204.
    registered = base.copy()
    for i, top in enumerate((29, 79, 128, 177, 225)):
        bar = rgb.crop((0, top, 406, top + 24))
        registered.paste(bar.resize((372, 20), _LANCZOS), (0, 28 + 44*i))
    post = rgb.crop((481, 57, 508, 256))
    registered.paste(post.resize((60, 200), _LANCZOS), (452, 56))
    return _detail(base, registered, 1.0)


def repair_regions(key, native, hd):
    """Return a new PIL RGBA image. Unknown IDs pass through unchanged."""
    if key not in _SIZES:
        return hd.copy()
    if (native.mode != 'RGBA' or hd.mode != 'RGBA' or hd.size != _SIZES[key]
            or tuple(4 * n for n in native.size) != hd.size):
        raise ValueError(f'{key}: expected matching native RGBA and 4x HD {_SIZES[key]} RGBA')
    alpha = hd.getchannel('A')
    # Convert *before* resizing. Pillow RGBA resampling otherwise drops RGB
    # under zero-alpha texels, precisely where the clock dials must be visible.
    base = native.convert('RGB').resize(hd.size, _LANCZOS)
    rgb = hd.convert('RGB')
    if key in _OPAQUE:
        # Clock faces, lamp junction boxes and the plaque behind the ram's head.
        # Alpha controls reflections on the clocks and lamps. The plaque ignores it.
        mask = np.asarray(alpha, dtype=np.float32)
        weight = np.clip((mask - 8) / 72, 0, 1)
        rgb = _detail(base, rgb, weight[..., None])
    elif key in _MISSING:
        box = _MISSING[key]
        rgb.paste(base.crop(box), box)
        if key == 4776:
            # The missing bright grille caused a global gain error in this atlas.
            # Remove that gain only from the surviving part of the lamp.
            y = box[1]
            top = np.asarray(rgb, dtype=np.float32)[:y]
            gain = np.asarray(base, dtype=np.float32)[:y].sum((0, 1)) / np.maximum(top.sum((0, 1)), 1)
            rgb.paste(_bytes(top * gain))
    elif key in _BOTTOM:
        x = np.arange(hd.width)
        y = np.arange(hd.height)[:, None]
        bottom = np.interp(x, *zip(*_BOTTOM[key]))
        top = np.interp(x, *zip(*_TOP[key]))
        distance = np.minimum(bottom - y, y - top)
        t = np.clip(1 - distance / 30, 0, 1)
        if key == 5183:
            # Cartridge spacing in the generated belt drifts off the fixed cutout.
            t[:, :128] = 1
        rgb = Image.composite(base, rgb, _bytes(255 * t*t*(3 - 2*t)))
    elif key == 813:
        rgb = _gate(base, rgb)
    elif key == 1668:
        # FlowersPot05: the entire front board ends at 106 instead of 128.
        # The small upper-right trim survives only in the native atlas.
        board = rgb.crop((0, 25, 256, 106)).resize((256, 104), _LANCZOS)
        registered = base.copy()
        registered.paste(board, (0, 24))
        rgb = _detail(base, registered, 1.0)
    elif key == 5219:
        # Both bark and end grain were packed into just the top-left two thirds.
        aligned = rgb.crop((0, 0, 172, 86)).resize(hd.size, _LANCZOS)
        rgb = _detail(base, aligned, 1.0)
    rgb.putalpha(alpha)
    return rgb
