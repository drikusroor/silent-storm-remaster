"""Repair verified visible repetitions in premultiplied leaf sprites."""
import numpy as np
from PIL import Image
from scipy.ndimage import maximum_filter1d, minimum_filter1d, uniform_filter1d, maximum_filter, gaussian_filter

# Include all byte-identical aliases. Tree 3370/5747 only has a marginal
# 60-texel signal, and sheet 1906 has no qualifying streaks.
IDS = (687, 688, 689, 690, 719, 720, 721, 1973, 1978, 2599,
       3344, 3345, 3346, 3367, 3368, 3369, 5130, 5175, 5176, 5744, 5745, 5746)


def visible_streaks(hd, width=13):
    rgba = np.asarray(hd).astype(np.int32)
    rgb, alpha = rgba[:, :, :3], rgba[:, :, 3:]
    a = np.maximum(1, alpha)
    # Pillow ImageChops.multiply stores floor(c*a/255). Recover all possible
    # straight RGBs for every pixel rather than threshold quantisation noise.
    lo = (255 * rgb + a - 1) // a
    hi = np.minimum(255, (255 * (rgb + 1) - 1) // a)
    mask = np.zeros(hd.size[::-1], bool)
    for axis in (0, 1):
        bottom = maximum_filter1d(lo, width, axis=axis, mode="constant", cval=256)
        top = minimum_filter1d(hi, width, axis=axis)
        flat = (bottom <= top).all(axis=2)
        flat &= minimum_filter1d(alpha[:, :, 0], width, axis=axis) >= 96
        # A uniformly painted region has no stripes. Require at least four
        # parallel runs and contrasting colours across the runs.
        channel = (lo[:, :, 1] + hi[:, :, 1]) * .5
        hi_c = maximum_filter1d(np.where(flat, channel, -256.), 7, axis=1-axis)
        lo_c = minimum_filter1d(np.where(flat, channel, 256.), 7, axis=1-axis)
        bundle = uniform_filter1d(flat.astype('f'), 7, axis=1-axis) >= .55
        core = flat & bundle & (hi_c - lo_c >= 6)
        mask |= maximum_filter1d(core, width, axis=axis)
    return mask


def repair_leaf_streaks(key, native, hd):
    """Repair only local bands of repeated colour under visible leaves."""
    if key not in IDS:
        return hd.copy()
    side = {1978: 64, 2599: 256}.get(key, 128)
    if (native.mode != "RGBA" or hd.mode != "RGBA" or native.size != (side, side)
            or hd.size != (4 * side, 4 * side)):
        raise ValueError(f"{key}: expected premultiplied native and 4x HD RGBA")
    alpha = hd.getchannel("A")
    if native.getchannel("A").resize(hd.size, Image.Resampling.LANCZOS).tobytes() != alpha.tobytes():
        raise ValueError(f"{key}: different sprite mask")
    for image in (native, hd):
        a = np.asarray(image)
        if np.any(a[:, :, :3] > a[:, :, 3:4]):
            raise ValueError(f"{key}: non-premultiplied sprite")
    # Several hay blades and tiny flower stems are narrower than the normal
    # 13-texel test. Use their reviewed minimum widths on those sheets only.
    width = {1973: 5, 1978: 7, 2599: 7}.get(key, 13)
    core = visible_streaks(hd, width)
    if not core.any():
        return hd.copy()
    # Nearby fine HD regions stay intact. Feather the transition in stored
    # channel space. Pillow RGBA resampling would multiply the pixels twice.
    weight = gaussian_filter(maximum_filter(core, 11).astype('f'), 2)
    weight[core] = 1
    weight[np.asarray(alpha) < 96] = 0
    base = native.convert("RGB").resize(hd.size, Image.Resampling.LANCZOS)
    limit = np.asarray(alpha)[:, :, None]
    # The original and the HD pine, in particular, have different exposure.
    # Preserve the local HD colour and borrow only the registered variations
    # from native. Divide by locally filtered coverage to avoid dark rims.
    opacity = limit.astype('f') / 255
    blur_alpha = gaussian_filter(opacity[:, :, 0], 4.5)[:, :, None]
    def local(field):
        return gaussian_filter(field, (4.5, 4.5, 0)) * opacity / np.maximum(blur_alpha, .01)
    ref = np.minimum(np.asarray(base), limit).astype('f')
    low = local(np.asarray(hd)[:, :, :3].astype('f'))
    detail = ref - local(ref)
    bound = 1 + .35 * low
    patch = low + np.clip(.85 * detail, -bound, bound)
    native_rgb = Image.fromarray(np.rint(np.clip(patch, 0, limit)).astype(np.uint8))
    result = Image.composite(native_rgb, hd.convert("RGB"),
                             Image.fromarray(np.rint(weight * 255).astype(np.uint8)))
    result.putalpha(alpha)
    return result
