"""Two modern cloths, woven by arithmetic instead of scanned (numpy + Pillow):   python make_tech_tiles.py

  knit     the fine ribbed knit of a sports shirt that carries sweat outward, with rows of small air holes
  ripstop  the hard-wearing plain weave of work trousers, with a thicker thread every few millimetres

Like the scans (make_tiles.py) they are neutral, so that a palette colour can tint them, and they repeat at their edges. Made for this
project, free for any use (CC0) like the rest.
"""
import numpy as np

from make_tiles import save, soften

SIZE = 1024


def grain(seed, sigma):
    a = soften(np.random.default_rng(seed).standard_normal((SIZE, SIZE)), sigma)
    return (a - a.mean()) / a.std()


def write(name, height, light, rough, relief):
    """height: about -1 .. 1; light: around 1; rough 0..1."""
    dx = (np.roll(height, -1, 1) - np.roll(height, 1, 1)) / 2 * relief
    dy = (np.roll(height, -1, 0) - np.roll(height, 1, 0)) / 2 * relief
    n = np.stack([-dx, dy, np.ones_like(dx)], -1)
    n /= np.linalg.norm(n, axis=-1, keepdims=True)
    light = light / light.mean() * .62                            # the brightness that all tiles share: materials.GREY
    c = np.where(light <= .0031308, light * 12.92, 1.055 * np.clip(light, 0, 1) ** (1 / 2.4) - .055)
    dark = np.clip(1 + .35 * np.minimum(height, 0), 0, 1)
    print(name, save(name + '_color', np.repeat(c[..., None], 3, 2), 84), save(name + '_normal', n / 2 + .5, 86),
          save(name + '_orm', np.stack([dark, np.clip(rough, 0, 1), 0 * rough], -1), 80), 'kB')


def knit():
    y, x = np.mgrid[:SIZE, :SIZE] / SIZE
    ribs, loops = 128, 128                                        # wales and courses on a tile of 11 cm
    u, v = x * ribs, y * loops
    v = v + .28 * np.abs(((u % 1) - .5) * 2)                      # the arms of each loop slant: small Vs
    rib = np.abs(np.sin(np.pi * u))
    loop = .5 + .5 * np.cos(2 * np.pi * v)
    height = .75 * rib ** .7 + .45 * loop * rib - .6
    a, b = x * 32, y * 16                                         # air holes, every other row shifted by half
    a = a + .5 * (np.floor(b) % 2)
    hole = np.exp(-(((a % 1 - .5) / .13) ** 2 + ((b % 1 - .5) / .085) ** 2) ** 2)
    zone = np.clip(np.sin(2 * np.pi * y * 2) * 3, 0, 1)           # in bands, as body-mapped shirts have them
    height = height - 1.0 * hole * zone
    wear = .035 * grain(1, 60) + .03 * grain(2, 9)
    write('knit', height, (.86 + .20 * height) * (1 - .45 * hole * zone) * (1 + wear), .74 - .06 * height + .03 * grain(3, 14), 1.5)


def ripstop():
    y, x = np.mgrid[:SIZE, :SIZE] / SIZE
    threads, every = 192, 12                                      # on a tile of 16 cm: a thick thread each centimetre
    u, v = x * threads, y * threads
    over = (np.floor(u) + np.floor(v)) % 2
    warp, weft = np.sqrt(np.clip(1 - (2 * (u % 1) - 1) ** 2, 0, 1)), np.sqrt(np.clip(1 - (2 * (v % 1) - 1) ** 2, 0, 1))
    height = np.where(over > 0, warp * (.55 + .45 * np.sin(np.pi * (v % 1))), weft * (.55 + .45 * np.sin(np.pi * (u % 1)))) - .55
    thick = lambda q: np.exp(-(((q % every) - every / 2) / .85) ** 4)
    grid = np.maximum(thick(u), thick(v))
    height = height + .95 * grid
    slub = soften(np.random.default_rng(4).standard_normal((SIZE, SIZE)), .8)
    slub = soften(np.repeat(slub.mean(0, keepdims=True), SIZE, 0), 1.) + np.repeat(slub.mean(1, keepdims=True), SIZE, 1)
    wear = .05 * grain(5, 70) + .035 * grain(6, 12) + .03 * slub / slub.std()
    write('ripstop', height, (.88 + .16 * height + .05 * grid) * (1 + wear), .86 - .07 * grid + .03 * grain(7, 10), 1.1)


if __name__ == '__main__':
    knit(), ripstop()
