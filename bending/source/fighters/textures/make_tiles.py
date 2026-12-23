"""Turn scanned CC0 fabrics and leathers into small neutral tiles that a palette colour can tint (numpy + Pillow).

    python make_tiles.py <folder with the 2k maps of polyhaven.com, one sub-folder per scan>

The tiles are kept in the repository, so this is only needed to change them. Each scan gives three pictures:
  <name>_color.jpg   the scan's own light and dark, freed from its colour and from large stains, darker between the threads
  <name>_normal.jpg  relief of the weave or the grain (OpenGL direction, as glTF wants it)
  <name>_orm.jpg     occlusion, roughness, metalness (none)
"""
import os
import sys

import numpy as np
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
# tile: (scan, pixels, how much of the scan's own colour stays, contrast, roughness from..to, relief)
TILES = {
    'wool': ('poly_wool_herringbone', 1024, .55, 1.15, (.80, .97), 1.0),
    'felt': ('caban', 1024, .10, 1.5, (.84, .97), 1.6),
    'linen': ('rough_linen', 1024, .15, 1.25, (.74, .93), 1.0),
    'twill': ('terlenka', 1024, .10, 1.4, (.66, .86), 1.0),
    'cotton': ('stretch_poplin', 1024, .10, 1.5, (.76, .92), 1.2),
    'gauze': ('hessian_380', 1024, .30, 1.0, (.80, .96), .8),
    'leather': ('brown_leather', 1024, .30, .9, (.38, .74), 1.0),
}


def linear(c):
    c = np.asarray(c, float) / 255
    return np.where(c <= .04045, c / 12.92, ((c + .055) / 1.055) ** 2.4)


def srgb(c):
    c = np.clip(c, 0, 1)
    return np.where(c <= .0031308, c * 12.92, 1.055 * c ** (1 / 2.4) - .055)


def soften(a, sigma):
    """Gaussian blur that runs over the tile's edges."""
    h, w = a.shape[:2]
    g = np.exp(-2 * (np.pi * sigma) ** 2 * (np.fft.fftfreq(h)[:, None] ** 2 + np.fft.rfftfreq(w)[None] ** 2))
    a3 = a.reshape(h, w, -1)
    return np.stack([np.fft.irfft2(np.fft.rfft2(a3[..., k]) * g, (h, w)) for k in range(a3.shape[2])], -1).reshape(a.shape)


def load(folder, *names, size):
    for n in names:
        p = os.path.join(folder, n + '.jpg')
        if os.path.exists(p):
            return np.asarray(Image.open(p).convert('RGB').resize((size, size), Image.LANCZOS))
    raise FileNotFoundError(f'{names} in {folder}')


def save(name, a, quality):
    p = os.path.join(HERE, name + '.jpg')
    Image.fromarray(np.round(np.clip(a, 0, 1) * 255).astype(np.uint8)).save(p, quality=quality, subsampling=2, optimize=True)
    return os.path.getsize(p) // 1024


def make(raw, name):
    scan, size, keep, contrast, rough, relief = TILES[name]
    folder = os.path.join(raw, scan)
    ao = linear(load(folder, 'AO', size=size))[..., :1]
    c = linear(load(folder, 'Diffuse', 'coll1', size=size)) * (.35 + .65 * ao / ao.mean())
    c = c / np.maximum(soften(c, size / 12), 1e-4)                 # no stains: they would show that the tile repeats
    grey = c @ np.array([.2126, .7152, .0722])
    c = grey[..., None] * (1 - keep) + c * keep
    c = np.clip(c, .02, None) ** contrast
    c *= .62 / c.mean()                                           # leaves room for bright threads under a factor of 1
    n = load(folder, 'nor_gl', size=size) / 127.5 - 1
    n[..., :2] = (n[..., :2] - soften(n[..., :2], size / 12)) * relief
    n /= np.linalg.norm(n, axis=-1, keepdims=True)
    r = load(folder, 'Rough', size=size)[..., 0] / 255.
    r = (r - soften(r, size / 12)) / max(r.std() * 4, 1e-3) + .5
    r = rough[0] + (rough[1] - rough[0]) * np.clip(r, 0, 1)
    orm = np.stack([np.clip(ao[..., 0] / np.quantile(ao, .9), 0, 1), r, 0 * r], -1)
    small = np.asarray(Image.fromarray(np.round(orm * 255).astype(np.uint8)).resize((512, 512), Image.BOX)) / 255.
    return save(name + '_color', srgb(c), 84), save(name + '_normal', n / 2 + .5, 88), save(name + '_orm', small, 80)


if __name__ == '__main__':
    for tile in sys.argv[2:] or TILES:
        print(tile, 'kB: colour %d, normal %d, orm %d' % make(sys.argv[1], tile))
