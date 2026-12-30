"""Write a new scratch directory with the reviewed Road_02 HD v0.2 fallback.

--balanced-png is the author's 6258-balanced.png before native alpha replacement.
The generated alpha still shows where HD RGB was missing. No pack is changed.
"""
import argparse
from hashlib import sha256
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter, label, maximum_filter

from audit_relief import color_metrics
from build_pack import mmp
from prepare_sources import ReleaseResources, decode_mmp


HD_SHA = '8c9f744c2fd0a258f0f9e7b1f28b87f29c9145029e39abc26af2246d5f3a1fc2'
PNG_SHA = 'e3d68cf1f9eb9db7e838c6ec8928c7146a5c425e09023d37b56016747a8f9771'
SOURCE_RGBA_SHA = '955a10bf7fef8779e13711003a4486823a40cd050990f10e216ea3c65093eded'


def repair_road(game_dir, hd_dir, balanced_png, output):
    data = ReleaseResources(hd_dir).read(6258)
    source = decode_mmp(ReleaseResources(game_dir / 'res').read(6258))
    if (sha256(data).hexdigest() != HD_SHA or sha256(source.tobytes()).hexdigest() != SOURCE_RGBA_SHA
            or sha256(balanced_png.read_bytes()).hexdigest() != PNG_SHA):
        raise ValueError('This correction is specific to the reviewed Road_02 HD v0.2 sources')

    hd_image = decode_mmp(data)
    packed = np.asarray(hd_image)
    alpha = packed[:, :, 3]
    with Image.open(balanced_png) as generated:
        missing = (np.asarray(generated.getchannel('A')) < 32) & (alpha > 38)
    labels, _ = label(missing)
    missing &= np.bincount(labels.ravel())[labels] > 100
    coverage = gaussian_filter(maximum_filter(missing.astype('f'), size=19), 4)
    # The entire inner tyre is absent on this bend. Blend in the gap between
    # tracks, including isolated transparent holes in the generated image.
    y, x = np.indices(alpha.shape, dtype='f') + 0.5
    blend = np.clip((533 - np.hypot(1024 - x, y)) / 62, 0, 1)
    amount = np.maximum(blend * blend * (3 - 2 * blend), coverage)[:, :, None]
    # Original RGB is already premultiplied. Resample stored channels independently.
    native = np.stack([np.asarray(c.resize(hd_image.size, Image.Resampling.LANCZOS))
                       for c in source.split()[:3]], axis=2)
    result = packed.copy()
    rgb = np.rint(packed[:, :, :3] * (1 - amount) + native * amount)
    result[:, :, :3] = np.minimum(rgb, alpha[:, :, None]).astype('u1')
    image = Image.fromarray(result)
    payload = mmp(image)
    entry = dict(id=6258, physical_size=list(image.size), alpha_encoding='premultiplied')
    qa = color_metrics(entry, source, payload, False)
    if (qa['stripes'] or qa['lost'] or qa['alpha_max'] or qa['bad_premultiplied']
            or len(payload) != len(data)):
        raise ValueError(f'Unexpected fallback result: {qa}')

    output.mkdir(parents=True, exist_ok=False)
    (output / 'Textures').mkdir()
    (output / 'Textures' / '6258').write_bytes(payload)
    image.save(output / '6258.png')  # Premultiplied RGBA for offline height baking.
    print('Road_02', sha256(payload).hexdigest(), qa)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--game-dir', required=True, type=Path)
    parser.add_argument('--hd-dir', required=True, type=Path)
    parser.add_argument('--balanced-png', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    args = parser.parse_args()
    repair_road(args.game_dir, args.hd_dir, args.balanced_png, args.output)
