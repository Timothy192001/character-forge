"""What the clothes are made of: scanned fabrics tinted with palette colours, leather, metal, and one sheet of trims per fighter.

The scans (textures/, CC0) are neutral, so a colour in recipes.json decides what they look like. Trims, belts and straps share one
picture, the trim sheet: strips that repeat along the band, with embroidery, seams and stitches as real relief. Everything is
plain glTF.
"""
import os
from functools import lru_cache

import numpy as np
from PIL import Image

from parts import Material

HERE = os.path.dirname(os.path.abspath(__file__))
# metres per tile
SIZE = {'wool': .270, 'felt': .274, 'linen': .271, 'twill': .266, 'cotton': .286, 'gauze': .160, 'leather': .300, 'knit': .110,
        'ripstop': .105, 'plate': .150}
GREY = .62                                                        # mean brightness of the tiles
# vertex colours of clean, open cloth: leaves room for worn, lighter edges
SHADE = .78
LENGTH = .24                                                      # metres along a trim before its picture repeats
# widths in metres
STRIPS = {'collar': .044, 'edge': .040, 'hem': .030, 'belt': .050, 'strap': .042}
METALS = {'iron': ((.075, .073, .072), .60), 'steel': ((.56, .57, .58), .36), 'brass': ((.72, .52, .24), .40),
          'gold': ((.93, .66, .28), .33), 'silver': ((.46, .46, .45), .38), 'bronze': ((.50, .33, .19), .46),
          'ember': ((.78, .30, .11), .37), 'seasteel': ((.33, .41, .47), .36), 'gunmetal': ((.17, .17, .18), .44)}


def linear(colour):
    """'#rrggbb' -> linear 0..1"""
    c = np.array([int(colour[i:i + 2], 16) for i in (1, 3, 5)]) / 255
    return np.where(c <= .04045, c / 12.92, ((c + .055) / 1.055) ** 2.4)


def srgb(c):
    c = np.clip(c, 0, 1)
    return np.where(c <= .0031308, c * 12.92, 1.055 * c ** (1 / 2.4) - .055)


def picture(name, kind):
    return os.path.join(HERE, 'textures', f'{name}_{kind}.jpg')


@lru_cache(None)
def scan(name):
    """A tile as arrays: brightness (1 = its mean), slopes of the relief, roughness."""
    c = np.asarray(Image.open(picture(name, 'color')).convert('RGB'), float) / 255
    c = np.where(c <= .04045, c / 12.92, ((c + .055) / 1.055) ** 2.4)
    n = np.asarray(Image.open(picture(name, 'normal')).convert('RGB'), float) / 127.5 - 1
    r = np.asarray(Image.open(picture(name, 'orm')).convert('RGB').resize(c.shape[1::-1], Image.BICUBIC), float)[..., 1] / 255
    return c / c.mean((0, 1)), n[..., :2] / np.maximum(n[..., 2:], .2), r


def fabric(tile, colour, sheen=.35, relief=1.):
    """Woven cloth in a palette colour; the sheen is the soft fuzz of its fibres seen against the light."""
    base = linear(colour) / GREY / SHADE
    fuzz = np.clip(linear(colour) * .5 + .04, 0, 1)
    soft = {'sheenColorFactor': [round(float(v) * sheen / .35, 4) for v in fuzz], 'sheenRoughnessFactor': .6}
    return Material(base=(*np.minimum(base, 1), 1.), color=picture(tile, 'color'), normal=picture(tile, 'normal'),
                    orm=picture(tile, 'orm'), normal_scale=relief, double=True, extensions={'KHR_materials_sheen': soft})


# leather and trims at full strength would shine white where the light comes from behind
SOFT = {'KHR_materials_specular': {'specularFactor': .5}}


def leather(colour, relief=1.):
    return Material(base=(*np.minimum(linear(colour) / GREY / SHADE, 1), 1.), color=picture('leather', 'color'),
                    normal=picture('leather', 'normal'), orm=picture('leather', 'orm'), normal_scale=relief, double=True,
                    extensions=SOFT)


def noise(n, scale, seed):
    """Smooth random picture that repeats at its edges, about -1 .. 1."""
    f = np.hypot(np.fft.fftfreq(n)[:, None], np.fft.rfftfreq(n)[None]) * n / scale
    w = np.fft.irfft2(np.fft.rfft2(np.random.default_rng(seed).standard_normal((n, n))) * np.exp(-f * f), (n, n))
    return w / w.std() / 2


def metal(kind, n=512):
    """Worn metal: hammered, scratched, dull where hands never polish it."""
    colour, rough = METALS[kind]
    r = np.random.default_rng(4)
    dents, spots, grain = noise(n, 9, 1), noise(n, 26, 2), noise(n, 150, 3)
    lines = np.zeros((n, n))
    x, y = np.meshgrid(np.arange(n), np.arange(n))
    for _ in range(110):                                          # fine scratches
        a, cx, cy, long = r.uniform(0, np.pi), r.uniform(0, n), r.uniform(0, n), r.uniform(12, 70)
        dx, dy = (x - cx + n / 2) % n - n / 2, (y - cy + n / 2) % n - n / 2
        along, off = dx * np.cos(a) + dy * np.sin(a), -dx * np.sin(a) + dy * np.cos(a)
        lines = np.maximum(lines, np.clip(1.2 - np.abs(off), 0, 1) * (np.abs(along) < long) * r.uniform(.3, 1))
    height = dents * 1.4 + spots * .35 + grain * .10 - lines * .5
    tone = np.clip(1 - .22 * np.clip(spots, 0, 1.5) - .10 * np.clip(-dents, 0, 1) + .10 * lines + .04 * grain, .4, 1.1)
    rr = np.clip(rough + .16 * np.clip(spots, -.5, 1.4) + .05 * grain - .12 * lines, .15, .95)
    orm = np.stack([np.ones((n, n)), rr, np.ones((n, n))], -1)
    return Material(base=(*np.minimum(np.array(colour) / SHADE, 1), 1.),
                    color=image(srgb(np.repeat(tone[..., None], 3, 2) / 1.1)),
                    normal=relief_picture(height, .55), orm=image(orm), metallic=1., double=True, quality=84)


def lacquer(colour, n=512):
    """Many thin coats of lacquer over leather or iron: deep and glossy, with a few chips and rubbed spots."""
    spots, grain = noise(n, 22, 8), noise(n, 170, 9)
    chips = np.clip((noise(n, 40, 10) - 1.05) * 5, 0, 1)
    tone = (np.clip(1 + .05 * spots, .8, 1.1)[..., None] * (1 - chips[..., None])
            + chips[..., None] * np.array([.30, .26, .22]) / np.maximum(linear(colour), .05) * .4)
    orm = np.stack([np.ones((n, n)), np.clip(.42 + .10 * spots + .4 * chips, .2, 1), np.zeros((n, n))], -1)
    return Material(base=(*np.minimum(linear(colour) / SHADE, 1), 1.), color=image(srgb(tone / 1.1)), orm=image(orm), double=True,
                    normal=relief_picture(grain * .12 + spots * .3 - chips * 1.2, .5), quality=84,
                    extensions={'KHR_materials_clearcoat': {'clearcoatFactor': .55, 'clearcoatRoughnessFactor': .22}})


def plate(kind, colour, second, n=512):
    """Armour plates with a surface of their own. kind: 'slate' (cleft stone in layers, second: the sandstone in its veins and worn places),
    'seasteel' (blued steel, ground in one direction, second: the salt that dried on it), 'charcoal' (pressed carbon cloth, second: heat
    stains), 'ivory' (polished horn, second: its darker grain)."""
    a, b = linear(colour), linear(second)
    y, x = np.mgrid[:n, :n] / n
    big, mid, fine = noise(n, 5, 31), noise(n, 24, 32), noise(n, 190, 33)
    metallic, clear = np.zeros((n, n)), None
    if kind == 'slate':
        level = 5 * (y + .10 * big + .035 * mid)
        step = level % 1
        ledge = smooth(step / .16) * (1 - smooth((step - .82) / .18))
        pits = np.clip(noise(n, 70, 34) - .85, 0, 1)
        height = 2.6 * ledge + .9 * mid + .55 * fine - 3.4 * pits
        share = np.clip(.12 + .55 * np.clip(big + .5 * mid - .25, 0, 1) + .42 * (1 - ledge) + .10 * fine, 0, 1)
        tone, rough = 1 + .16 * mid + .10 * fine - .35 * pits - .10 * (1 - ledge), .86 + .05 * fine - .08 * ledge
        strength = .42
    elif kind == 'seasteel':
        lines = np.fft.irfft2(np.fft.rfft2(np.random.default_rng(35).standard_normal((n, n)))
                              * np.exp(-(np.fft.rfftfreq(n)[None] * n / 7) ** 2 - (np.fft.fftfreq(n)[:, None] * n / 260) ** 2), (n, n))
        lines /= lines.std()
        dents = np.clip(noise(n, 12, 36) - .7, 0, 1)
        salt = np.clip(1.6 * big + .9 * mid + .5 * fine - 1.0, 0, 1)
        height, share = .22 * lines - 1.2 * dents + .3 * salt * fine, .55 * salt
        tone, rough = 1 + .06 * lines + .05 * mid, .36 + .04 * lines + .10 * np.clip(mid, 0, 1) + .34 * salt
        metallic, strength = 1 - .75 * salt, .5
    elif kind == 'charcoal':
        u, v = x * 80, y * 80                                     # a twill of flat bundles, two over and two under
        way = (np.floor(u) + np.floor(v)) % 4 < 2
        bundle = np.where(way, np.sin(np.pi * (u % 1)), np.sin(np.pi * (v % 1))) ** .5
        scuffs = np.clip(noise(n, 45, 37) - .95, 0, 1)
        height = .8 * bundle + .15 * fine - 1.2 * scuffs
        share = np.clip(.9 * (big - .75), 0, .5)
        tone, rough = np.where(way, 1.12, .84) * (.80 + .25 * bundle) + .8 * scuffs, .44 + .06 * mid + .35 * scuffs
        strength, clear = .40, (.35, .30)
    else:
        rings = np.sin(2 * np.pi * (6 * y + 1.1 * big + .20 * mid))
        cracks = np.clip(1 - np.abs(noise(n, 9, 38) * 9 + 1.2 * mid), 0, 1) * np.clip(big + .3, 0, 1)
        height = .10 * rings + .16 * mid - 1.1 * cracks
        share = np.clip(.14 + .12 * rings + .55 * cracks + .16 * np.clip(mid, 0, 2), 0, 1)
        tone, rough = 1 + .03 * mid + .02 * fine, .42 + .06 * mid + .25 * cracks
        strength, clear = .5, (.25, .25)
    c = (a * (1 - share[..., None]) + b * share[..., None]) * np.clip(tone, .3, 1.6)[..., None]
    top = max(float(np.percentile(c, 99.8)), .02)                 # the picture uses its whole range, the factor brings it back
    more = {'KHR_materials_clearcoat': {'clearcoatFactor': clear[0], 'clearcoatRoughnessFactor': clear[1]}} if clear else SOFT
    orm = np.stack([np.ones((n, n)), np.clip(rough, .15, 1), np.broadcast_to(metallic, (n, n))], -1)
    return Material(base=(*[min(top / SHADE, 1.)] * 3, 1.), color=image(srgb(c / max(top, SHADE))) if top > SHADE else image(srgb(c / top)),
                    normal=relief_picture(height, strength), orm=image(orm), metallic=1., double=True, extensions=more, quality=84)


def smooth(x):
    x = np.clip(x, 0, 1)
    return x * x * (3 - 2 * x)


def image(a):
    return Image.fromarray(np.round(np.clip(a, 0, 1) * 255).astype(np.uint8))


def relief_picture(height, strength, slopes=None):
    """Heights in pixels -> normal picture (green = up in the picture)."""
    dx = (np.roll(height, -1, 1) - np.roll(height, 1, 1)) / 2 * strength
    dy = (np.roll(height, -1, 0) - np.roll(height, 1, 0)) / 2 * strength
    n = np.stack([-dx, dy, np.ones_like(dx)], -1)
    if slopes is not None:
        n[..., :2] += slopes
    return image(n / np.linalg.norm(n, axis=-1, keepdims=True) / 2 + .5)


# ------------------------------------------------------------------------------------------------ trims

def spiral(x, y, r, start, turns, shrink=.24, n=40):
    a = np.linspace(0, 2 * np.pi * turns, n)
    q = r * np.exp(-shrink * a)
    return np.c_[x + q * np.cos(start - a), y + q * np.sin(start - a)]


def bezier(a, b, c, d, n=14):
    """A soft curve from a to d; b and c pull it."""
    t = np.linspace(0, 1, n)[:, None]
    a, b, c, d = np.array([a, b, c, d], float)
    return (1 - t) ** 3 * a + 3 * t * (1 - t) ** 2 * b + 3 * t ** 2 * (1 - t) * c + t ** 3 * d


def motif(name, w):
    """Embroidery as lines (points in metres along x and across y, 0 .. w) with their thickness: [(line, width)]. It repeats every
    LENGTH."""
    out = []
    if name == 'plain':                                           # only the seams
        return out
    if name == 'wave':                                            # curling crests, one after the other, over a calm line
        for k in range(5):
            x, p = (k + .55) * LENGTH / 5, LENGTH / 5
            curl = spiral(x, w * .52, w * .27, np.radians(205), 1.35, .20)
            rise = np.c_[np.linspace(x - p * .78, curl[0, 0], 12), w * (.17 + .27 * np.linspace(0, 1, 12) ** 2.2)]
            low = np.c_[np.linspace(x - .30 * p, x + .42 * p, 14), w * (.15 + .05 * np.sin(np.linspace(0, np.pi, 14)))]
            out += [(np.r_[rise, curl[1:]], .0020), (low, .0012)]
    # tongues that lean over at their tip, a small one between two tall
    elif name == 'flame':
        for k in range(6):
            p = LENGTH / 6
            for x, wide, tall in (((k + .5) * p, .86, .80), ((k + .5) * p, .44, .46), ((k + 1.) * p, .30, .34)):
                at = lambda a, b, x=x, wide=wide, tall=tall: (x + a * wide * p, w * (.13 + b * tall))
                left = bezier(at(-.50, 0), at(-.72, .42), at(.02, .50), at(.26, 1))
                right = bezier(at(.26, 1), at(.16, .62), at(.62, .40), at(.44, 0))
                out.append((np.r_[left, right[1:]], .0013 + .0007 * (wide > .8)))
    elif name == 'mountain':                                      # two ranges, one behind the other
        for k in range(6):
            x, p = (k + .5) * LENGTH / 6, LENGTH / 6
            out += [(np.array([[x - p / 2, w * .20], [x, w * .74], [x + p / 2, w * .20]]), .0022),
                    (np.array([[x - p * .20, w * .20], [x, w * .44], [x + p * .20, w * .20]]), .0014),
                    (np.array([[x + p * .22, w * .66], [x + p / 2, w * .40], [x + p * .78, w * .66]]), .0012)]
    elif name == 'wind':                                          # gusts that roll up at their end
        for k in range(4):
            x, p, up = (k + .5) * LENGTH / 4, LENGTH / 4, 1 if k % 2 else -1
            curl = spiral(x + .10 * p, 0, w * .23, np.radians(265), 1.2, .22)
            tail = np.c_[np.linspace(x - .62 * p, curl[0, 0], 12), curl[0, 1] + w * .05 * np.sin(np.linspace(0, 2 * np.pi, 12))]
            a = np.r_[tail, curl[1:]]
            b = np.c_[np.linspace(x - .30 * p, x + .52 * p, 12), w * .33 + w * .04 * np.sin(np.linspace(0, 2 * np.pi, 12))]
            out += [(np.c_[a[:, 0], w * .5 + up * a[:, 1]], .0017), (np.c_[b[:, 0], w * .5 + up * b[:, 1] * .85], .0011)]
    else:                                                         # stone: a square meander
        for k in range(8):
            x, p = k * LENGTH / 8, LENGTH / 8
            q = np.array([[0, .26], [.72, .26], [.72, .72], [.22, .72], [.22, .46], [.48, .46]])
            out += [(np.c_[x + q[:, 0] * p, q[:, 1] * w], .0016), (np.array([[x + .72 * p, .26 * w], [x + p, .26 * w]]), .0016)]
    return out


def distance_to(lines, x, y):
    """For every pixel: signed distance to the nearest thick line (negative inside), and the direction of that line."""
    d, way = np.full(x.shape, 1.), np.zeros(x.shape)
    for line, width in lines:
        for a, b in zip(line[:-1], line[1:]):
            for shift in (-LENGTH, 0, LENGTH):
                p, q = a + [shift, 0], b + [shift, 0]
                reach = width + .002
                i = np.where((x[0] > min(p[0], q[0]) - reach) & (x[0] < max(p[0], q[0]) + reach))[0]
                if not len(i):
                    continue
                s, v = slice(i[0], i[-1] + 1), q - p
                t = np.clip(((x[:, s] - p[0]) * v[0] + (y[:, s] - p[1]) * v[1]) / (v @ v), 0, 1)
                e = np.hypot(x[:, s] - p[0] - t * v[0], y[:, s] - p[1] - t * v[1]) - width / 2
                near = e < d[:, s]
                d[:, s] = np.where(near, e, d[:, s])
                way[:, s] = np.where(near, np.arctan2(v[1], v[0]), way[:, s])
    return d, way


def stitches(x, y, at, count=50, thick=.0011, length=.62):
    """A row of stitches across `at`: 0 .. 1 height."""
    s = (x / LENGTH * count) % 1
    along = np.clip(np.minimum(s, length - s) / .12, 0, 1) * (s < length)
    return along * np.sqrt(np.clip(1 - ((y - at) / (thick / 2)) ** 2, 0, 1))


@lru_cache(None)
def layout(n=1024):
    """{strip: (first row, last row)} of the sheet, in pixels."""
    wide = {k: int(round(w / LENGTH * n)) for k, w in STRIPS.items()}
    gap, y, out = (n - sum(wide.values())) / len(wide), 0., {}
    for k, h in wide.items():
        a = int(round(y + gap / 2))
        out[k], y = (a, a + h), y + gap + h
    return out


def trims(look, n=1024):
    """The trim sheet: 'collar', 'edge' and 'hem' of cloth with embroidery, 'belt' and 'strap' of stitched leather."""
    t = look['trim']
    cloth, thread = linear(t['cloth']), linear(t['thread'])
    hide, seam = linear(look['leather']), linear(t.get('stitch', '#a8946f'))
    shiny = float(t.get('metallic', 0))
    weave, leather_ = scan(t.get('tile', 'twill')), scan('leather')
    colour, height, slopes = np.zeros((n, n, 3)), np.zeros((n, n)), np.zeros((n, n, 2))
    rough, metallic = np.full((n, n), .9), np.zeros((n, n))
    px = n / LENGTH
    rows = layout(n)
    for k, (a, b) in rows.items():
        lo, hi = max(a - 14, 0), min(b + 14, n)
        x, y = np.meshgrid((np.arange(n) + .5) / px, (np.arange(lo, hi) - a + .5) / px)
        w, s = STRIPS[k], slice(lo, hi)
        edge = np.minimum(y, w - y)
        if k in ('belt', 'strap'):
            c, g, r = leather_
            wear = np.clip(1 - edge / .0035, 0, 1) ** 2
            fold = .35 * np.exp(-((edge - .0042) / .0016) ** 2)
            colour[s] = hide * c[s] ** .8 * (1 - fold)[..., None] * (1 + .9 * wear[..., None])
            slopes[s], rough[s] = g[s] * .9, np.clip(r[s] * .95 + .10 * wear, .3, 1)
            sew = np.maximum(stitches(x, y, .0052), stitches(x, y, w - .0052))
            groove = np.exp(-((edge - .0052) / .0011) ** 2) * .9
            crease = np.exp(-((edge - .0085) / .0006) ** 2) * .5
            height[s] = 1.8 * np.clip(edge / .003, 0, 1) - groove - crease + sew * 2.4
            mask = np.clip(sew * 2.2, 0, 1)[..., None]
            colour[s] = colour[s] * (1 - mask) + seam * (.75 + .25 * c[s]) * mask
            rough[s] = rough[s] * (1 - mask[..., 0]) + .85 * mask[..., 0]
            continue
        c, g, r = weave
        plain = k == 'hem' and not t.get('hem', True)
        colour[s], slopes[s], rough[s] = cloth * c[s], g[s] * .9, r[s]
        sew = np.maximum(stitches(x, y, .0032, 66, .0009), stitches(x, y, w - .0032, 66, .0009))
        lines = [] if plain else motif(t['motif'], w)
        d, way = distance_to(lines, x, y) if lines else (np.full(x.shape, 1.), np.zeros(x.shape))
        inside = np.clip(.5 - d * px, 0, 1)
        dome = np.sqrt(np.clip(-d / .0011, 0, 1))
        # threads, slanting across the line
        satin = np.sin(2 * np.pi * (x * np.cos(way + 1.1) + y * np.sin(way + 1.1)) / .00115)
        height[s] = -.8 * np.exp(-((edge - .0032) / .0012) ** 2) + sew * 1.3 + inside * (1.1 + 1.5 * dome + .42 * satin)
        mask = np.maximum(inside, np.clip(sew * 1.8, 0, 1) * .85)[..., None]
        colour[s] = colour[s] * (1 - mask) + thread * (.88 + .16 * satin * inside)[..., None] * mask
        colour[s] *= (1 - .45 * np.exp(-(np.maximum(d, 0) / .0007) ** 2) * (1 - inside))[..., None]
        slopes[s] *= (1 - inside)[..., None]
        rough[s] = rough[s] * (1 - inside) + (.50 if shiny else .62) * inside
        metallic[s] = inside * shiny
    orm = np.stack([np.ones((n, n)), rough, metallic], -1)
    top = max(1., float(np.percentile(colour, 99.7)) / .92)
    return Material(base=(*[min(top / SHADE, 1.)] * 3, 1.), color=image(srgb(colour / max(top, SHADE))),
                    normal=relief_picture(height, .55, slopes), orm=image(orm), metallic=1., double=True, extensions=SOFT)


def place(piece, tile_of):
    """Where a piece lies on its picture: uv from metres, or from (metres, 0..1 across) on the trim sheet."""
    uv = piece['uv']
    if piece['material'] == 'trim':
        a, b = layout()[piece['strip']]
        return np.stack([uv[:, 0] / LENGTH, (a + 1 + np.clip(uv[:, 1], 0, 1) * (b - a - 2)) / 1024], -1)
    return uv * [1, -1] / SIZE.get(tile_of.get(piece['material']), .12)


def lightest(look, material):
    """The colour that, darkened, gives all those that pieces of this material have in an outfit."""
    all_ = [look[material][1], *(c for k, c in look.get('tints', {}).items() if k.endswith(':' + material))]
    return '#' + ''.join('%02x' % max(int(c[i:i + 2], 16) for c in all_) for i in (1, 3, 5))


def table(look):
    """The materials of an outfit, and which scan each of them uses."""
    (coat, coat_colour), (under, under_colour), (wrap, wrap_colour) = look['coat'], look['under'], look['wrap']
    if look.get('panels'):                                        # vertex colours only darken: the material takes the lightest of its colours
        coat_colour, under_colour, wrap_colour = (lightest(look, k) for k in ('coat', 'under', 'wrap'))
    m = {'coat': fabric(coat, coat_colour, look.get('sheen', .35)), 'under': fabric(under, under_colour, .22),
         'leather': leather(look['leather']), 'trim': trims(look), 'wrap': fabric(wrap, wrap_colour, .2),
         'metal': metal(look['metal'])}
    if 'guard' in look:
        g = look['guard']
        m['guard'] = lacquer(g) if isinstance(g, str) else plate(*g)
    return m, {**({} if isinstance(look.get('guard', ''), str) else {'guard': 'plate'}), 'coat': coat, 'under': under, 'leather': 'leather', 'wrap': wrap}
