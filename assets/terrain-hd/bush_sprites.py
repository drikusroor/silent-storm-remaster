"""Audit the four UK shrub variants and restore high-resolution native art.

All RGB inputs and outputs are in the stored, premultiplied representation.
Uses the build_pack.mmp writer directly without a second alpha multiplication.
"""
import argparse
import hashlib
import json
from pathlib import Path
import struct
import numpy as np
from PIL import Image

DONORS = {6130: 687, 6131: 688, 6132: 690, 6133: 689}
IDS = tuple(DONORS)


def _lowpass(values):
    # Separable five-tap binomial filter. Clamp at the source image border.
    for axis in (0, 1):
        a = np.swapaxes(values, axis, 0)
        a = np.pad(a, ((2, 2), (0, 0)), mode="edge")
        a = (a[4:] + 4 * a[3:-1] + 6 * a[2:-2] + 4 * a[1:-3] + a[:-4]) / 16
        values = np.swapaxes(a, 0, axis)
    return values


def _local_contrast(a, passes):
    # Remove the silhouette from the contrast check by normalising luminance
    # by local alpha. Weighting by alpha again suppresses quantisation noise.
    lum = a[:, :, 0] * .299 + a[:, :, 1] * .587 + a[:, :, 2] * .114
    alpha = a[:, :, 3]
    l, w = lum, alpha
    for _ in range(passes):
        l, w = _lowpass(l), _lowpass(w)
    return lum - alpha * l / np.maximum(w, .01)


def _score(a, b):
    return float((a * b).sum() / np.sqrt(np.sum(a * a) * np.sum(b * b) + 1e-8))


def registration(native, other):
    """Compare local contrast at every source pixel with nonzero coverage."""
    src = np.asarray(native, dtype=np.float64)
    dst = np.asarray(other, dtype=np.float64)
    if other.size == (512, 512):
        dst = dst.reshape(128, 4, 128, 4, 4).mean(axis=(1, 3))
    if native.size != (128, 128) or dst.shape != src.shape:
        raise ValueError("unexpected registration layout")
    a, b = (_local_contrast(image, 4) for image in (src, dst))
    b[src[:, :, 3] == 0] = 0
    local = []
    for y in range(0, 128, 16):
        for x in range(0, 128, 16):
            p = np.s_[y:y+16, x:x+16]
            if ((src[p][:, :, 3] / 255) ** 2).sum() >= 3:
                local.append(_score(a[p], b[p]))
    return dict(pixels=int(np.count_nonzero(src[:, :, 3])), contrast=_score(a, b),
                blocks=len(local), minimum=min(local, default=0),
                negative=sum(s < 0 for s in local), rgb_mae=float(np.abs(src - dst)[:, :, :3].mean()))


def _validate(key, native, donor_native, donor_hd):
    if key not in DONORS:
        raise ValueError("unreviewed shrub sprite")
    for image, size in ((native, 128), (donor_native, 128), (donor_hd, 512)):
        if image.mode != "RGBA" or image.size != (size, size):
            raise ValueError(f"{key}: expected {size}x{size} stored RGBA")
        a = np.asarray(image)
        if (a[:, :, :3].max(axis=2) > a[:, :, 3]).any():
            raise ValueError(f"{key}: expected premultiplied input")
    alpha = native.getchannel("A")
    if donor_native.getchannel("A").tobytes() != alpha.tobytes():
        raise ValueError(f"{key}: original masks disagree")
    target = alpha.resize((512, 512), Image.Resampling.LANCZOS)
    if donor_hd.getchannel("A").tobytes() != target.tobytes():
        raise ValueError(f"{key}: unexpected donor atlas mask")
    score = registration(native, donor_native)
    if score["contrast"] < .94 or score["minimum"] < .48:
        raise ValueError(f"{key}: source leaf contrast mismatch")


def build_bush(key, native, donor_native, donor_hd):
    _validate(key, native, donor_native, donor_hd)
    # The donor HD mask agrees, but its RGB veins are unregistered. Enlarge
    # this variant's own stored channels and enhance only its original edges.
    channels = [np.asarray(c.resize((512, 512), Image.Resampling.LANCZOS),
                           dtype=np.float32) for c in native.split()]
    a = np.stack(channels, axis=2)
    alpha = a[:, :, 3]
    lum = a[:, :, 0] * .299 + a[:, :, 1] * .587 + a[:, :, 2] * .114
    detail = _local_contrast(a, 3)
    gain = 1 + np.clip(.62 * detail / np.maximum(lum, 4), -.18, .18)
    a[:, :, :3] = np.clip(a[:, :, :3] * gain[:, :, None], 0, alpha[:, :, None])
    result = Image.fromarray(np.rint(a).astype(np.uint8))
    check = registration(native, result)
    if check["contrast"] < .98 or check["minimum"] < .9:
        raise ValueError(f"{key}: reconstructed leaf contrast mismatch")
    return result


def main():
    from prepare_sources import ReleaseResources, decode_mmp
    from build_pack import mmp
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--res", required=True, type=Path)
    parser.add_argument("--hd", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    base, hd = ReleaseResources(args.res), ReleaseResources(args.hd)
    output = args.output
    if output.exists():
        raise FileExistsError(output)
    payloads, results = {}, {}
    archive = lambda resources, key: resources.read(key)
    donors = {k: decode_mmp(archive(base, k)) for k in DONORS.values()}
    sha = lambda data: hashlib.sha256(data).hexdigest()
    for key, donor in DONORS.items():
        raw = archive(base, key)
        donor_raw = archive(hd, donor)
        native = decode_mmp(raw)
        donor_hd = decode_mmp(donor_raw)
        matching = [k for k, image in donors.items()
                    if image.getchannel("A").tobytes() == native.getchannel("A").tobytes()]
        if matching != [donor]:
            raise ValueError(f"{key}: expected a unique source mask, found {matching}")
        fixed = build_bush(key, native, donors[donor], donor_hd)
        payload = mmp(fixed)
        if struct.unpack_from("<6I", payload)[3:] != (512, 512, 10) or payload[27::4] != donor_raw[27::4]:
            raise ValueError(f"{key}: alpha mip chain does not match donor")
        payloads[key] = payload
        results[key] = dict(donor=donor, alpha_identical_all_mips=True,
                            native_sha256=sha(raw), donor_native_sha256=sha(archive(base, donor)),
                            donor_hd_sha256=sha(donor_raw), mmp_sha256=sha(payload),
                            native_pair=registration(native, donors[donor]),
                            hd_donor=registration(native, donor_hd), result=registration(native, fixed))
    (output / "Textures").mkdir(parents=True)
    for k, payload in payloads.items():
        (output / "Textures" / str(k)).write_bytes(payload)
        (output / "Textures" / str(k | 0x01000000)).write_bytes(payload)
    (output / "bush-audit.json").write_text(json.dumps(results, indent=2) + "\n")


if __name__ == "__main__":
    main()
