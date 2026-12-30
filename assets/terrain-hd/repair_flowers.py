"""UV sampler for the reviewed transparent Flowers00 artwork and v0.2 cutout."""
from hashlib import sha256
import numpy as np
from PIL import Image
from scipy.ndimage import distance_transform_edt, gaussian_filter, map_coordinates

ART_SHA256 = 'f58781b245f782a44691c3d665fed3621f8bdee5cbefa8a28462a492a7129754'


def flower_uv(x, y):
    """Map the native cutouts to the seven stems and six blossoms in the HD sheet."""
    u = np.zeros_like(x)
    v = np.zeros_like(y)

    def mesh(left, right, tx, ty, rows, sy):
        # Rows specify a continuous map from logical UV landmarks to art.
        # Avoid bringing the next sprite into the mip gutter.
        region = (x[0] >= left) & (x[0] < right)
        a = x[0, region]
        t = y[:, 0]
        uv = np.array([np.interp(a, tx, row) for row in rows])
        j = np.interp(t, ty, np.arange(len(ty)))
        i = np.minimum(j.astype(int), len(ty)-2)
        u[:, region] = uv[i] + (j-i)[:, None]*(uv[i+1]-uv[i])
        v[:, region] = np.interp(t, ty, sy)[:, None]

    # Two blossoms at different heights on the left.
    mesh(0, 11.6, (0, 3, 5, 6, 7, 8.5, 10, 11.6),
         (0, 7.3, 11.6, 14.6, 18.5, 21, 24.2, 29, 32),
         ((0, 75, 148, 166, 232, 243, 254, 330),
          (0, 77, 146, 165, 230, 242, 254, 330),
          (0, 83, 136, 158, 190, 237, 255, 330),
          (0, 85, 140, 159, 200, 237, 250, 330),
          (0, 68, 151, 187, 220, 232, 247, 325),
          (0, 70, 131, 171, 209, 234, 264, 325),
          (0, 72, 133, 171, 211, 243, 272, 325),
          (0, 72, 135, 174, 211, 242, 272, 325),
          (0, 72, 135, 174, 211, 242, 272, 325)),
         (0, 223, 331, 405, 516, 582, 666, 807, 886))
    # Small side bloom and main open flower. The two stems must not merge.
    mesh(11.6, 28, (11.6, 12.5, 14.8, 16, 17, 20, 23.8, 28),
         (0, 9.5, 12.2, 14, 18.5, 22.2, 32),
         ((345, 381, 404, 475, 495, 575, 698, 778),
          (345, 381, 404, 473, 495, 575, 698, 778),
          (345, 363, 422, 461, 493, 575, 698, 778),
          (345, 366, 424, 481, 510, 575, 698, 778),
          (345, 365, 429, 465, 506, 575, 698, 778),
          (345, 365, 429, 465, 506, 575, 698, 778),
          (345, 365, 429, 465, 506, 575, 698, 778)),
         (0, 277, 354, 406, 543, 642, 886))
    # Right-hand group. The upright stem bends back under the open flower.
    mesh(28, 64, (28, 30, 34.6, 37.5, 39, 41, 43, 44, 45, 46, 48, 51.3, 55, 64),
         (0, 9.6, 13.8, 17, 20, 24, 27.1, 30, 32),
         ((789, 828, 957, 1033, 1090, 1128, 1150, 1252, 1262, 1288, 1346, 1445, 1520, 1773),
          (789, 828, 957, 1033, 1090, 1131, 1152, 1255, 1266, 1294, 1337, 1445, 1520, 1773),
          (789, 828, 957, 1033, 1085, 1137, 1196, 1225, 1256, 1286, 1345, 1433, 1520, 1773),
          (789, 828, 957, 1033, 1086, 1133, 1155, 1254, 1272, 1285, 1366, 1439, 1520, 1773),
          (789, 828, 957, 1033, 1086, 1134, 1153, 1241, 1276, 1290, 1323, 1439, 1520, 1773),
          (789, 828, 957, 1033, 1086, 1124, 1146, 1253, 1309, 1335, 1372, 1444, 1518, 1773),
          (789, 828, 957, 1033, 1095, 1133, 1167, 1237, 1294, 1325, 1373, 1447, 1518, 1773),
          (789, 828, 957, 1033, 1095, 1133, 1167, 1237, 1294, 1325, 1373, 1447, 1518, 1773),
          (789, 828, 957, 1033, 1095, 1133, 1167, 1237, 1294, 1325, 1373, 1447, 1518, 1773)),
         (0, 281, 403, 498, 566, 646, 741, 813, 886))
    # The bud curves away from the stem. Its short local UV run is not
    # compressed with the long stem belonging to the other flower.
    bud = (y >= 19) & (x >= 47)
    v[bud] = 641 + (y[bud] - 24.0)*16 + (x[bud] - 51.3)*2.1
    u[bud] = 1437 + (x[bud] - 51.3)*20
    return v, u


def load_art(path):
    if sha256(path.read_bytes()).hexdigest() != ART_SHA256:
        raise ValueError('Expected the reviewed 1663 source illustration')
    with Image.open(path) as image:
        if image.size != (1774, 887) or image.mode != 'RGBA':
            raise ValueError('Expected the 1774x887 RGBA flower sheet')
        return np.asarray(image)


def sample_flowers(native, hd, art):
    if (native.size != (64, 32) or hd.size != (256, 128)
            or native.mode != 'RGBA' or hd.mode != 'RGBA'):
        raise ValueError('Unexpected Flowers00 atlas dimensions')
    if native.getchannel('A').getextrema()[1] < 128 or hd.getchannel('A').getextrema()[1] < 128:
        raise ValueError('Empty Flowers00 mask')
    if art.shape != (887, 1774, 4) or not np.any(art[..., 3] > 192):
        raise ValueError('Missing source or opaque texels')
    # Straight RGB, alpha test. Clamp the source sampling footprint to colour
    # under the generated cutout. Transparent black produces black mip fringes.
    _, near = distance_transform_edt(art[..., 3] < 145, return_indices=True)
    pixels = art[near[0], near[1], :3].astype('f')
    pixels = gaussian_filter(pixels, (.72, .72, 0))
    y, x = (np.indices((512, 1024), dtype='f') + .5) / 16
    uv = flower_uv(x, y)
    rgb = np.dstack([map_coordinates(c, uv, order=1, mode='nearest')
                     for c in np.moveaxis(pixels, 2, 0)])
    coverage = map_coordinates(art[..., 3].astype('f'), uv, order=1, mode='nearest') / 255
    coverage = coverage.reshape(128, 4, 256, 4).mean(axis=(1, 3))
    rgb = rgb.reshape(128, 4, 256, 4, 3).mean(axis=(1, 3))
    rgb += 1.08 * (rgb - gaussian_filter(rgb, (.83, .83, 0)))
    alpha = np.asarray(hd)[..., 3]
    visible = alpha >= 128
    ref = np.asarray(native)
    target = ref[ref[..., 3] >= 128, :3].mean(0)
    rgb *= (.48 + .52 * coverage[..., None])
    mean = rgb[visible].mean(0)
    if (mean < 1).any():
        raise ValueError('Missing colour under Flowers00 mask')
    rgb *= target / mean
    # Pad the material into the transparent gutter for the downsampled levels.
    result = np.zeros_like(np.asarray(hd))
    # Retain high-resolution petal colours even just outside the original
    # cutout. Fill small uncovered edges using their nearest petal or stem.
    bleed = np.maximum(coverage, alpha.astype('f') / 255)
    result[..., :3] = np.clip(np.rint(rgb * np.minimum(1, bleed[..., None]*2)), 0, 255)
    result[..., 3] = alpha
    return Image.fromarray(result)
