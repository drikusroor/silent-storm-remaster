"""Recover the inner tyre on the Road_02 bend from its own intact HD lane.

Work on stored, premultiplied RGBA. No external images, model weights, or
intermediate PNGs are required for this colour correction.
"""
import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter, minimum_filter, maximum_filter, uniform_filter
from scipy.spatial import cKDTree


def _smoothstep(t):
    t = np.clip(t, 0, 1)
    return t * t * (3 - 2 * t)


def _detail(source, target, alpha, radius, mask):
    """Match small patches by broad shape, transfer only their fine texture."""
    half = 16
    size = 2 * half
    height, width = alpha.shape
    # Stay away from transparency and damaged edges in the outer tyre.
    donors = ((minimum_filter(alpha, size + 8, mode='constant') > 0.97)
              & (radius > 621) & (radius < 863))
    yy, xx = np.mgrid[0:height:4, 0:width:4]
    sy, sx = yy[donors[::4, ::4]], xx[donors[::4, ::4]]
    if not sy.size:
        raise ValueError('Road_02 has no usable outer tyre')
    yy, xx = np.mgrid[0:height + 1:half, 0:width + 1:half]
    need = maximum_filter(mask, size=size, mode='nearest') > 0
    active = np.pad(need, ((0, 1), (0, 1)), mode='edge')[::half, ::half]
    ty, tx = yy[active], xx[active]

    def descriptors(image, y, x, middle):
        # Nine coarse tones describe the orientation of a tread indentation.
        # Compare these relative to the local mean, plus the distance from
        # the tyre axis so shoulders are matched to other shoulders.
        gray = gaussian_filter(image.mean(axis=2), 3.2)
        offsets = np.array([-9, 0, 9])
        iy = np.clip(y[:, None, None] + offsets[:, None], 0, height - 1)
        ix = np.clip(x[:, None, None] + offsets[None, :], 0, width - 1)
        cells = gray[iy, ix].reshape(len(y), 9)
        means = cells.mean(axis=1, keepdims=True)
        shape = (cells - means) / np.maximum(5, cells.std(axis=1, keepdims=True))
        r = radius[np.minimum(height - 1, y), np.minimum(width - 1, x)]
        return np.column_stack((shape, means / 18, np.minimum(abs(r - middle), 135) / 55))

    pool = descriptors(source, sy, sx, 737)
    queries = descriptors(target, ty, tx, 284)
    _, choices = cKDTree(pool).query(queries, k=min(12, len(pool)))
    choices = choices.reshape(len(queries), -1)
    # Prefer unused patches. A deterministic tie-breaker avoids repeating one
    # patch down a row of similar tread marks.
    uses = np.zeros(len(pool), np.int32)
    fine = source - gaussian_filter(source, (2.65, 2.65, 0))
    detail = np.zeros((height + size, width + size, 3), np.float32)
    power = np.zeros(detail.shape[:2], np.float32)
    window = np.hanning(size).astype(np.float32)
    weight = np.outer(window, window)
    for y, x, candidates in zip(ty, tx, choices):
        k = candidates[uses[candidates].argmin()]
        uses[k] += 1
        top = sy[k] - half
        left = sx[k] - half
        patch = fine[top:top + size, left:left + size]
        detail[y:y + size, x:x + size] += patch * weight[..., None]
        power[y:y + size, x:x + size] += weight ** 2

    # Overlapping, unrelated high frequencies add in power. Normalising by
    # the sum of weights instead would leave a visible grid of soft spots.
    crop = np.s_[half:-half, half:-half]
    return detail[crop] / np.sqrt(np.maximum(power[crop], 0.05))[..., None]


def repair_road(native, hd):
    """Return a repaired premultiplied 1024² RGBA Road_02. Do not mutate inputs."""
    if (native.mode, native.size, hd.mode, hd.size) != ('RGBA', (256, 256), 'RGBA', (1024, 1024)):
        raise ValueError('Expected Road_02 RGBA at native and 4x resolution')
    packed = np.asarray(hd)
    if not np.array_equal(native.getchannel('A').resize(hd.size, Image.Resampling.LANCZOS), packed[..., 3]):
        raise ValueError('Road_02 HD coverage differs from the native mask')
    if (packed[..., :3] > packed[..., 3:]).any():
        raise ValueError('Expected premultiplied HD colour')
    # Resample stored channels separately. Pillow would otherwise multiply
    # colour by alpha again. The original tread sets the geometry and tone.
    native_rgb = np.stack([np.asarray(c.resize(hd.size, Image.Resampling.LANCZOS))
                           for c in native.split()[:3]], axis=-1).astype(np.float32)
    alpha = packed[..., 3].astype(np.float32) / 255
    source = packed[..., :3].astype(np.float32)
    y, x = np.indices(alpha.shape, dtype=np.float32) + 0.5
    radius = np.hypot(1024 - x, y)
    # Blend in the gap between the wheels. Also cover small stretched
    # remnants outside the bend, without changing the intact outer tread.
    mask = _smoothstep((536 - radius) / 62)
    gray = source.mean(axis=2) / np.maximum(0.25, alpha)
    grain = uniform_filter(abs(gray - gaussian_filter(gray, 1.8)), 9)
    weak = ((alpha > 0.32) & (grain < 2.8) & ((radius < 658) | (radius > 860)))
    extension = gaussian_filter(maximum_filter(weak.astype(np.float32), 13), 3)
    mask = np.maximum(mask, extension)
    fine = _detail(source, native_rgb, alpha, radius, mask)
    tone = native_rgb.mean(axis=2) / np.maximum(alpha, 0.25)
    # Preserve the dark grooves and transparent fringe. Local illumination
    # changes the contrast of the material, never its alpha.
    gain = (0.32 + 0.80 * _smoothstep(tone / 48)) * alpha
    reconstructed = native_rgb + fine * gain[..., None]
    result = packed.copy()
    rgb = source + (reconstructed - source) * mask[..., None]
    result[..., :3] = np.rint(np.clip(rgb, 0, packed[..., 3:])).astype(np.uint8)
    return Image.fromarray(result)
