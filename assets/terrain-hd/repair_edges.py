"""Repair opaque areas replaced by colour padding in seven v0.2 atlases."""
import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter, maximum_filter1d, minimum_filter1d, maximum_filter


# HD rectangles containing confirmed losses. Leave other atlas islands alone.
_AREAS = {
    1850: ((512, 512), ((0, 460, 254, 512),)),       # stove bottom rail
    4108: ((512, 512), ((0, 272, 512, 512),)),       # lower cabinet panels
    5024: ((1024, 512), ((0, 0, 64, 512), (0, 328, 608, 512))),
    5025: ((1024, 512), ((0, 328, 608, 512),)),
    5027: ((1024, 512), ((0, 328, 608, 512),)),
    7063: ((256, 1024), ((0, 256, 256, 1024),)),      # pipe fittings and wheel
    7064: ((256, 1024), ((0, 256, 256, 1024),)),
}
IDS = tuple(sorted(_AREAS))


def _runs(rgb):
    """Mark colour runs from nearest-pixel extrusion, including flat corners."""
    mask = np.zeros(rgb.shape[:2], dtype=bool)
    for axis in (0, 1):
        eq = np.all(np.diff(rgb, axis=axis) == 0, axis=2)
        core = minimum_filter1d(eq, 7, axis=axis, mode='constant')
        band = maximum_filter1d(core, 7, axis=axis, mode='constant')
        np.swapaxes(mask, 0, axis)[:-1] |= np.swapaxes(band, 0, axis)
        np.swapaxes(mask, 0, axis)[1:] |= np.swapaxes(band, 0, axis)
    return mask


def repair_edges(key, native, hd):
    """Restore only the reviewed atlas regions. HD alpha is always authoritative."""
    if key not in _AREAS:
        raise ValueError(f'Unsupported edge repair: {key}')
    size, boxes = _AREAS[key]
    if (hd.size != size or tuple(v * 4 for v in native.size) != size
            or native.mode != 'RGBA' or hd.mode != 'RGBA'):
        raise ValueError(f'{key}: expected the original RGBA atlas and its 4x HD version')

    result = np.array(hd)
    rgb = result[:, :, :3]
    target = np.asarray(native.convert('RGB').resize(size, Image.Resampling.BICUBIC),
                        dtype=np.float32)
    region = np.zeros(rgb.shape[:2], dtype=bool)
    for x, y, right, bottom in boxes:
        region[y:bottom, x:right] = True
    mask = _runs(rgb) & region
    if not 0.04 <= mask.sum() / region.sum() < 0.98:
        raise ValueError(f'{key}: unexpected padding layout')

    if key in (7063, 7064):
        # The complete top metal swatch was squeezed between two extruded
        # columns. Restore its UV extent using its own high-resolution pixels.
        inset = 24 if key == 7063 else 31
        runs = _runs(rgb[:256])
        if min(runs[:, :inset].mean(), runs[:, -inset:].mean()) < 0.95:
            raise ValueError(f'{key}: wrong pipe swatch')
        # Register the longitudinal compression first, before recovering
        # smaller losses around the fittings. Preserve the authored mask.
        source = hd.convert('RGB')
        rgb[:256] = np.asarray(source.crop((inset, 0, 256 - inset, 256))
                               .resize((256, 256), Image.Resampling.LANCZOS))
        edge = 27 if key == 7063 else 31
        rgb[256:] = np.asarray(source.crop((edge, 256, 256 - edge, 1024))
                               .resize((256, 768), Image.Resampling.LANCZOS))
        # Register the valve and its square nut independently. The valve
        # centre moved vertically, and its right rim shifted toward the nut.
        right, top, end = (154, 815, 1000) if key == 7063 else (158, 822, 1010)
        rgb[832:, :172] = np.asarray(source.crop((31, top, right, end))
                                    .resize((172, 192), Image.Resampling.LANCZOS))
        rgb[944:, 172:] = np.asarray(source.crop((164, 932, 220, end))
                                    .resize((84, 80), Image.Resampling.LANCZOS))
        mask = _runs(rgb) & region
        # The original cut-outs live in alpha. The old RGB layer also
        # contained cut-outs at its own, incompatible spoke positions.
        wheel = np.s_[832:, :172]
        mask[wheel] |= (rgb[wheel][:, :, 0] < 12) & (target[wheel][:, :, 0] > 28)
    elif key == 1850:
        # A horizontal bar and its dark backing vanished as one island.
        if mask[469:490, 24:215].mean() < 0.9:
            raise ValueError(f'{key}: expected a missing rail')
        mask = region
    else:
        # Carry fine grain from the same material onto the restored shading.
        # Limit the residual so no hinge or neighbouring island is copied.
        base = rgb.astype(np.float32)
        grain = base - gaussian_filter(base, (1.1, 1.1, 0))
        yy = np.arange(size[1])
        donor = 296 + (yy % 48) if key == 4108 else 32 + (yy % 246)
        target += np.clip(grain[donor], -5, 5) * 0.8

    # Extend a few pixels over the ragged edge, then taper into preserved HD.
    radius = 12 if key in (4108, 5024, 5025, 5027) else 2
    weight = gaussian_filter(maximum_filter(mask, 4 * radius + 1).astype(np.float32), radius)
    weight *= region & (result[:, :, 3] > 0)
    rgb[:] = np.rint(np.clip(rgb + weight[:, :, None] * (target - rgb), 0, 255))
    return Image.fromarray(result)
