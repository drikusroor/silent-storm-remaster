"""Measured texture registration and edge recovery for HD v0.2 only."""
import numpy as np
from PIL import Image

_SIZES = {
    1979: (512, 256),
    3870: (512, 512),
    6499: (1024, 2048),
    6500: (1024, 2048),
    6501: (1024, 2048),
    6877: (4096, 4096),
}
IDS = tuple(sorted(_SIZES))


def _register(key, art):
    # HD pixel boundaries. For each original row use its measured HD row
    # and horizontal landmarks. A continuous mesh avoids island seams.
    if key == 3870:
        # Collar, breast pockets, belt, lower pockets, hem.
        xs = (0, 512)
        rows = [(y, sy, xs) for y, sy in ((0, 0), (16, 7), (32, 21), (112, 93),
                                           (160, 141), (328, 309), (430, 414), (512, 497))]
    else:
        # MP38: upper grip is displaced further left than the receiver.
        xs = (0, 24, 96, 116, 212, 352, 512)
        grip = (0, 16, 88, 108, 214, 351, 512)
        receiver = (0, 21, 92, 112, 212, 352, 512)
        rows = [(0, 0, grip), (32, 29, grip), (92, 88, grip),
                (140, 133, receiver), (208, 201, receiver), (256, 248, receiver)]
    mesh = []
    for (y, sy, top), (end, ey, bottom) in zip(rows, rows[1:]):
        for i, x in enumerate(xs[:-1]):
            rect = x, y, xs[i + 1], end
            quad = top[i], sy, bottom[i], ey, bottom[i + 1], ey, top[i + 1], sy
            mesh.append((rect, quad))
    return art.transform(art.size, Image.Transform.MESH, mesh, Image.Resampling.BICUBIC)


def _recover_edges(key, native, art):
    # Mask ramps start at intact art, then reach 1 inside the visibly
    # stretched bands. Keep the centre and adjacent UV islands unmodified.
    x = np.arange(art.width, dtype=np.float32)[None, :]
    y = np.arange(art.height, dtype=np.float32)[:, None]

    def ramp(v, start, end):
        return np.clip((v - start) / (end - start), 0, 1)

    if key == 6877:
        # Loco cab side, snow-covered footboard and missing red end panel.
        mask = np.maximum(ramp(x, 500, 140), ramp(x, 3680, 4032))
        mask = np.maximum(mask, ramp(y, 3700, 4032))
        corner = np.maximum(ramp(x, 2950, 3510), ramp(x, 710, 380))
        mask = np.maximum(mask, corner * ramp(y, 2950, 3470))
    elif key == 6499:
        # Winter truck: left side, plate, lower trim and rear axle.
        mask = ramp(x, 214, 80) * ramp(y, 1250, 1480)
        mask = np.maximum(mask, ramp(x, 456, 325) * ramp(y, 1632, 1810))
        mask = np.maximum(mask, ramp(y, 1864, 1990))
        mask = np.maximum(mask, ramp(x, 742, 912) * ramp(y, 1808, 1856))
    elif key == 6501:
        mask = np.maximum(ramp(y, 1810, 1920), ramp(x, 224, 50) * ramp(y, 1624, 1808))
    else:
        # First damage stage has a much thinner trailing band.
        mask = np.broadcast_to(ramp(y, 1952, 2024), (art.height, art.width))
    blend = Image.fromarray(np.rint(mask * 255).astype(np.uint8))
    base = native.convert("RGB").resize(art.size, Image.Resampling.LANCZOS)
    art.paste(base, (0, 0), blend)
    return art


def repair_alignment(key, native, hd):
    """Correct a reviewed RGB layout and preserve its full HD alpha plane."""
    if key not in IDS:
        return hd.copy()
    if (native.mode != "RGBA" or hd.mode != "RGBA" or hd.size != _SIZES[key]
            or tuple(4 * n for n in native.size) != hd.size):
        raise ValueError(f"{key}: expected matching native RGBA and 4x HD {_SIZES[key]} RGBA")
    art = hd.convert("RGB")
    if key in (1979, 3870):
        result = _register(key, art)
    else:
        result = _recover_edges(key, native, art)
    result.putalpha(hd.getchannel("A"))
    return result
