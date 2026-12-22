"""Hair, brows and lashes: thin sheets and cards that carry painted strands (one alpha-tested material for all of it).

Every hairstyle starts with `sheet`s: smooth covers that follow the skull a few millimetres above it, laid along the way the hair is
combed, so the strands of the picture run where real strands would. Their edges thin out into single hairs over a scalp that is
painted in the skin picture (skin.py), so no bald skin shines through and no edge shows. Cards on top break up the outline.

The picture (1024 px, periodic from left to right): long strands, tiers of short hair, single cards, fuzz, brow and lash cards.
"""
import os
import tempfile

import numpy as np
from PIL import Image

import body as human
from body import N, base_mesh, step, unit, unpose
from head import rims
from parts import Material, Part, vertex_normals
from skin import blur, brow_middle, flood, hairline, hidden_from_sky, layout, linear, srgb

SIZE = 1024
ROWS = {'long': (0, 320), 'tier': (320, 496), 'cards': (496, 736), 'fuzz': (736, 864), 'small': (864, 1024)}   # pixel rows of the picture's parts
CARD = 128                                                        # width of one card in pixels: 8 different ones side by side
CUTOFF = .38


# ------------------------------------------------------------------------------------------------ the picture

def strands(h, w, across, seed, start=(0., .03), end=(.7, 1.02), thick=(.75, .25), wave=.5, layers=3, period=True, point=0.):
    """Painted strands running down a (h, w) picture: (brightness, alpha). `across`: how many side by side; start / end: range of the
    share of the height where a strand begins / ends; thick: its width at the root and at the tip, as a share of its place; point: length
    over which it grows from a hair to that width."""
    rng = np.random.default_rng(seed)
    y, x = (np.mgrid[:h, :w] + .5) / [[[h]], [[w]]]
    light, alpha = np.zeros((h, w)), np.zeros((h, w))
    for k in range(layers):                                       # back to front
        n = int(across * (1 - .18 * k))
        bend = sum(rng.normal(0, wave / (j + 1)) * np.sin(2 * np.pi * (j * y * .5 + (x if period else 0) * rng.integers(1, 4) + rng.random())) for j in (1, 2, 3))
        s = x * n + bend * (.35 + y) + rng.random()
        i = np.floor(s).astype(int) % n
        side = np.abs(s - np.floor(s) - .5 + rng.uniform(-.15, .15, n)[i]) * 2
        a, b = rng.uniform(*start, n)[i], rng.uniform(*end, n)[i]
        t = np.clip((y - a) / np.maximum(b - a, 1e-3), 0, 1)
        width = (thick[0] + (thick[1] - thick[0]) * t ** 1.6) * (step((y - a) / point) ** .7 if point else 1)
        on = step((width - side) / .3 + .35) * step((y - a) / .02) * step((b - y) / .05)
        tone = rng.normal(0, .16, n)[i] + .30 * (1 - side ** 2) + .06 * np.sin(9 * y + rng.uniform(0, 6, n)[i]) - .34 * (1 - k / max(layers - 1, 1))
        light = light * (1 - on) + tone * on
        alpha = alpha + on * (1 - alpha)
    return light, alpha


def picture(colour, seed):
    """The whole hair picture for one hair colour (sRGB 0..255): RGBA."""
    rng = np.random.default_rng(seed)
    light, alpha = np.zeros((SIZE, SIZE)), np.zeros((SIZE, SIZE))
    a, b = ROWS['long']
    y = (np.arange(b - a) + .5)[:, None] / (b - a)
    thick, cover = strands(b - a, SIZE, 400, seed, start=(-.02, .12), end=(1.1, 1.2), thick=(1., 1.1), wave=1.1, layers=4, point=.10)
    fine, single = strands(b - a, SIZE, 420, seed + 1, start=(-.02, .10), end=(.10, .30), thick=(.62, .3), wave=1.1, layers=2, point=.03)
    light[a:b] = np.where(cover > single, thick, fine)
    alpha[a:b] = np.maximum(np.maximum(cover, single), step((y - .10) / .08))              # single hairs at the hairline, closed behind it
    a, b = ROWS['tier']
    light[a:b], alpha[a:b] = strands(b - a, SIZE, 380, seed + 5, start=(-.1, .02), end=(.62, 1.04), thick=(1.05, .22), wave=1.2, layers=4)
    a, b = ROWS['cards']
    for k in range(SIZE // CARD):
        l, c = strands(b - a, CARD, [40, 36, 32, 28, 24, 18, 13, 9][k], seed + 10 + k, start=(-.05, .02), end=((.8, .72, .7, .62, .55, .5, .5, .6)[k], 1.), thick=(
            .95 - .05 * k, .25), wave=.6, period=False)
        x = np.abs((np.arange(CARD) + .5) / CARD * 2 - 1)
        light[a:b, k * CARD:(k + 1) * CARD], alpha[a:b, k * CARD:(k + 1) * CARD] = l, c * step((1 - x) / .12)
    a, b = ROWS['fuzz']
    curl = np.fft.irfft2(np.fft.rfft2(rng.normal(0, 1, (b - a, SIZE))) * np.exp(-((np.hypot(np.fft.fftfreq(b - a)[:, None], np.fft.rfftfreq(SIZE)[None]) - .16) / .05) ** 2))
    curl /= curl.std()
    fade = np.linspace(0, 1, (b - a) // 2)[:, None]               # upper half: closed; lower half: thins out towards the hairline
    light[a:b], alpha[a:b] = .20 * curl - .05, step(.56 + .42 * curl - np.concatenate([fade * 0, fade * .9]))
    a, b = ROWS['small']
    light[a:b], alpha[a:b] = small_cards(b - a, seed + 40)
    base = np.log(linear(np.array(colour, float) / 255))
    warm = blur(rng.normal(0, 1, (SIZE, SIZE)).astype(np.float32), 24) * 6
    rgb = np.exp(base + (1.5 * light + .08 * warm)[..., None] * [1, .97, .92])
    rgb = flood(rgb.astype(np.float32), alpha > .25)
    return np.round(np.dstack([srgb(rgb), np.clip(alpha, 0, 1)]) * 255).astype(np.uint8)


def small_cards(h, seed):
    """Lower right part of the picture. Rows: brow (left half), upper lashes (right half); lower lashes below."""
    rng = np.random.default_rng(seed)
    light, alpha = np.zeros((h, SIZE)), np.zeros((h, SIZE))

    def stroke(x, y, dx, dy, bend, wide, n=26, tone=0.):
        t = np.linspace(0, 1, n)
        px, py = x + dx * t + bend * t * t * -dy, y + dy * t + bend * t * t * dx
        for q, u, v in zip(t, px, py):
            r = wide * (1 - .75 * q)
            i, j = int(u), int(v)
            for jj in range(max(j - 2, 0), min(j + 3, h)):
                for ii in range(i - 2, i + 3):
                    a = np.clip(r + .5 - np.hypot(ii + .5 - u, jj + .5 - v), 0, 1)
                    alpha[jj, ii % SIZE] = max(alpha[jj, ii % SIZE], a)
                    if a > .3:
                        light[jj, ii % SIZE] = tone
    for _ in range(120):                                          # brow: 512 x 96, from the nose (left) to the temple
        u = rng.beta(1.25, 1.7)
        half = np.interp(u, [0, .15, .4, .7, 1], [24, 30, 28, 18, 5])
        v = rng.uniform(-1, 1)
        up = np.interp(u, [0, .15, .4, .7, 1], [1.2, .75, .3, -.05, -.35]) - .45 * v * (u < .8)
        d = rng.uniform(.75, 1.15) * np.interp(u, [0, .3, .7, 1], [44, 48, 38, 20])
        stroke(14 + u * 410, 50 + v * half * .75, d / np.hypot(1, up), -d * up / np.hypot(1, up), rng.normal(0, .12), rng.uniform(.65, 1.15), tone=rng.normal(.12, .15))
    y, x = np.mgrid[:h, 512:SIZE] + .5
    for up, root, long, count in ((True, 92, 84, 30), (False, 100, 50, 24)):        # lashes: 512 wide; bunches that join to a dark line at the lid
        t = (root - y if up else y - root) / long
        for g in range(count):
            u = (g + .5 + rng.uniform(-.25, .25)) / count
            size = np.interp(u, [0, .2, .7, 1], [.45, .8, 1., .75]) * rng.uniform(.8, 1.05)
            q = np.clip(t / size, 0, 1)
            middle = 522 + u * 490 + (u - .42) * 62 * size * q ** 1.4 + rng.normal(0, 3) * q
            wide = (490 / count * .62) * (1 - q) ** 1.5 + 1.1
            on = np.clip(wide + .5 - np.abs(x - middle), 0, 1) * (t >= -.02) * (t < size)
            alpha[:, 512:] = np.maximum(alpha[:, 512:], on)
            light[:, 512:] = np.where(on > .1, -.25, light[:, 512:])
    return light, alpha


# ------------------------------------------------------------------------------------------------ the skull under the hair

class Skull:
    """The head as a distance in every direction from a middle point, smoother than the skin mesh and never inside it. Hair is laid out in
    directions (unit vectors) and lifted off this surface."""
    ACROSS, UP = 64, 40

    def __init__(self, person, recede=0.):
        self.person, self.recede = person, recede
        use, piece, _ = layout()
        f = human.skin_faces()[0][use[piece == 0]]
        self.tris = np.concatenate([f[:, [0, 1, 2]], f[:, [0, 2, 3]]])
        ears = (person.landmarks['ear_l'] + person.landmarks['ear_r']) / 2
        self.middle = np.array([0, ears[1] + .035, ears[2] + .012])
        turn, rise = np.meshgrid(np.arange(self.ACROSS) / self.ACROSS * 2 * np.pi - np.pi, (np.arange(self.UP) + .5) / self.UP * np.pi - np.pi / 2)
        way = np.stack([np.cos(rise) * np.sin(turn), np.sin(rise), np.cos(rise) * np.cos(turn)], -1).reshape(-1, 3)
        far, _, _ = shoot(self.middle, way, person.design[self.tris])
        r = far.reshape(self.UP, self.ACROSS)
        hole = ~np.isfinite(r)
        r[hole] = np.median(r[~hole])
        soften = lambda a: (np.roll(a, 1, 1) + np.roll(a, -1, 1) + 2 * a + np.concatenate([a[:1], a[:-1]]) + np.concatenate([a[1:], a[-1:]])) / 6
        for _ in range(300):
            r = np.where(hole, soften(r), r)
        smooth = r
        for _ in range(6):
            smooth = soften(smooth)
        self.far = soften(np.maximum(r, smooth))

    def radius(self, way):
        x = (np.arctan2(way[..., 0], way[..., 2]) + np.pi) / (2 * np.pi) * self.ACROSS
        y = ((np.arcsin(np.clip(way[..., 1], -1, 1)) + np.pi / 2) / np.pi * self.UP - .5).clip(0, self.UP - 1.001)
        i, j = np.floor(x).astype(int), np.floor(y).astype(int)
        a, b = x - i, y - j
        at = lambda jj, ii: self.far[jj, ii % self.ACROSS]
        return (at(j, i) * (1 - a) + at(j, i + 1) * a) * (1 - b) + (at(j + 1, i) * (1 - a) + at(j + 1, i + 1) * a) * b

    def place(self, way, lift=0.):
        return self.middle + way * (self.radius(way) + lift)[..., None]

    def spot(self, degrees, height):
        """The direction of a place given as in skin.py: degrees round the head (left +), height on the neutral head (dm)."""
        a = np.radians(np.atleast_1d(np.asarray(degrees, float)))
        height = np.broadcast_to(height, a.shape)
        way = np.stack([np.sin(a), np.zeros_like(a), np.cos(a)], 1)
        neutral = base_mesh()[0]
        out = []
        for w, h in zip(way, height):
            far, tri, share = shoot(np.array([0, h, .55]), w[None], neutral[self.tris])
            out.append(share[0] @ self.person.design[self.tris[tri[0]]])
        return unit(np.array(out) - self.middle)

    def hairline(self, degrees, more=0.):
        d = np.atleast_1d(np.asarray(degrees, float))
        return self.spot(d, hairline(d, self.recede) + more)


def shoot(start, ways, tri):
    """Rays from one point: (distance or inf, triangle hit first, shares of its corners)."""
    e1, e2, s = tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0], start - tri[:, 0]
    q = np.cross(s, e1)
    far, hit, share = np.full(len(ways), np.inf), np.zeros(len(ways), int), np.zeros((len(ways), 3))
    for a in range(0, len(ways), 256):
        w = ways[a:a + 256]
        h = np.cross(w[:, None], e2[None])
        det = (h * e1).sum(2)
        inv = 1 / np.where(np.abs(det) < 1e-14, np.inf, det)
        u, v, t = (h * s).sum(2) * inv, (w @ q.T) * inv, (e2 * q).sum(1) * inv
        t = np.where((u >= -1e-6) & (v >= -1e-6) & (u + v <= 1 + 1e-6) & (t > 1e-6), t, np.inf)
        k = t.argmin(1)
        r = np.arange(len(w))
        far[a:a + 256], hit[a:a + 256] = t[r, k], k
        share[a:a + 256] = np.stack([1 - u[r, k] - v[r, k], u[r, k], v[r, k]], 1)
    return far, hit, share


def between(a, b, t):
    """The way t (0..1) of the turn from direction a to direction b."""
    angle = np.arccos(np.clip((a * b).sum(-1), -1, 1))[..., None]
    s = np.maximum(np.sin(angle), 1e-6)
    return unit(np.sin((1 - t) * angle) / s * a + np.sin(t * angle) / s * b)


# ------------------------------------------------------------------------------------------------ pieces of hair

class Pile:
    """Collects sheets and cards of one part."""

    def __init__(self):
        self.points, self.normals, self.uv, self.tris, self.count = [], [], [], [], 0

    def sheet(self, p, uv, out, lean=1.2):
        """A grid of points (rows, columns, 3); rows run from the roots to the tips. out: which way is outside at every point; the triangles
        are turned to face there and the shading leans to it, so that a pile of cards is lit like one soft body."""
        r, c = p.shape[:2]
        k = np.arange(r * c).reshape(r, c)
        a, b, d, e = k[:-1, :-1].ravel(), k[:-1, 1:].ravel(), k[1:, :-1].ravel(), k[1:, 1:].ravel()
        t = np.concatenate([np.stack([a, d, b], 1), np.stack([b, d, e], 1)])
        q, out = p.reshape(-1, 3), out.reshape(-1, 3)
        face = np.cross(q[t[:, 1]] - q[t[:, 0]], q[t[:, 2]] - q[t[:, 0]])
        t = t[np.linalg.norm(face, axis=1) > 1e-9]
        if (face * np.r_[out[a], out[b]]).sum() < 0:
            t = t[:, ::-1]
        self.points.append(q)
        self.normals.append(unit(vertex_normals(q, t) + lean * out))
        self.uv.append(uv.reshape(-1, 2))
        self.tris.append(t + self.count)
        self.count += len(q)

    def part(self, person, name, occluders):
        points, normals, uv, tris = (np.concatenate(a) for a in (self.points, self.normals, self.uv, self.tris))
        joints, weights = np.zeros((len(points), 4), np.uint8), np.zeros((len(points), 4))
        joints[:, 0], weights[:, 0] = N['Head'], 1
        rest, turned = unpose(points, joints, weights, person.design_world, normals)
        light = 1 - hidden_from_sky(points, normals, [(person.design, person.tris), *occluders])
        return Part(name, rest, tris, joints, weights, 'hair', uv=uv, normals=turned, uv1=np.c_[light * .98 + .01, np.full(len(light), .5)], kind='hair')


def rows(part, share):
    """The v coordinate in the picture of a share 0 (roots) .. 1 (tips) of one of its parts."""
    a, b = ROWS[part]
    return (a + 1 + np.asarray(share, float) * (b - a - 2)) / SIZE


def combed(pile, skull, pole, lift=.005, around=44, along=9, wide=.24):
    """Long hair combed from the whole hairline to one point, where it is tied."""
    turn = np.linspace(-180, 180, around + 1)
    start = skull.hairline(turn, -.02)
    t = np.linspace(0, 1, along + 1)[:, None] ** 1.15
    way = np.stack([between(start, np.broadcast_to(pole, start.shape), k) for k in t[:, 0]])
    rise = np.interp(t[:, 0], [0, .10, .3, 1], [.0004, .55 * lift, lift, 1.15 * lift])[:, None]
    p = skull.place(way, np.broadcast_to(rise, way.shape[:2]) + 0)
    edge = np.r_[0, np.cumsum(np.linalg.norm(np.diff(p[0], axis=0), axis=1))]
    u = np.broadcast_to(np.round(edge[-1] / wide * 4) / 4 * edge / edge[-1], way.shape[:2])
    pile.sheet(p, np.stack([u, np.broadcast_to(rows('long', t), u.shape)], -1), way)


def tiers(pile, skull, whorl, length, lift, count=9, around=40, wide=.24, first=.04, seed=0, low=.0015, sweep=0., quiff=0.):
    """Short hair in rings from the whorl to the hairline, each overlapping the next like roof tiles. Neighbouring strands keep together in
    clumps of uneven length. sweep: degrees by which the hair over the forehead is brushed to one side; quiff: metres it stands up there."""
    rng = np.random.default_rng(seed)
    turn = np.linspace(-180, 180, around + 1)
    ahead = np.exp(-(turn / 62) ** 4)
    end = skull.hairline(turn)
    whorl = np.broadcast_to(whorl, end.shape)
    arc = np.arccos(np.clip((end * whorl).sum(1), -1, 1)) * skull.radius(end)
    aside = [skull.hairline((turn + sweep * ahead * k + 180) % 360 - 180) for k in (0, .5, 1)]
    for k, r in enumerate(np.linspace(first, 1, count)):
        late = np.interp(k / (count - 1), [0, .6, 1], [0, .3, 1]) * ahead
        clump = rng.normal(0, 1, around)
        clump = (clump + .7 * np.roll(clump, 1)) / 1.22
        clump = np.r_[clump, clump[0]] * (.14 + .16 * late)
        root = r - .5 * length / arc.mean() * (k == count - 1)
        reach = np.clip(length / arc, 0, .6) * (np.interp(k / (count - 1), [0, .8, 1], [1, 1, .55]) + .25 * late * (k == count - 1)) * (1 + clump)
        t = np.stack([np.full(around + 1, root), root + reach * .5, root + reach])
        way = np.stack([between(whorl, e, x[:, None]) for e, x in zip(aside, t)])
        up = np.stack([np.full(around + 1, low), low + .8 * lift * (1 + clump) + .8 * quiff * late, low + lift * (1 + 1.5 * clump) + quiff * late * (1 - .5 * (k == count - 1))])
        p = skull.place(way, up)
        edge = np.r_[0, np.cumsum(np.linalg.norm(np.diff(p[1], axis=0), axis=1))]
        u = np.broadcast_to(np.maximum(np.round(edge[-1] / wide * 4), 1) / 4 * edge / max(edge[-1], 1e-6) + rng.random(), way.shape[:2])
        v = np.broadcast_to(rows('tier', [[0.], [.5], [1.]]), u.shape)
        pile.sheet(p, np.stack([u, v], -1), way)


def shells(pile, skull, whorl, lifts, around=36, along=10, tile=.03):
    """Tight curls cropped short: a few closed skins above each other, full of holes, so that the outline is fuzzy."""
    turn = np.linspace(-180, 180, around + 1)
    end = skull.hairline(turn, .03)
    t = np.linspace(0, 1, along + 1)
    way = np.stack([between(np.broadcast_to(whorl, end.shape), end, np.full((around + 1, 1), k)) for k in t])
    for n, lift in enumerate(lifts):
        up = lift * np.interp(t, [0, .85, 1], [1, 1, .12])[:, None]
        p = skull.place(way, np.broadcast_to(up, way.shape[:2]) + 0)
        for i in range(along):                                    # every row of the grid shows the whole height of the picture's fuzz
            edge = np.r_[0, np.cumsum(np.linalg.norm(np.diff(p[i + 1], axis=0), axis=1))]
            u = np.broadcast_to(edge / tile * (128 / SIZE) + .37 * n + .21 * i, (2, around + 1))
            v = np.broadcast_to(rows('fuzz', [[.5], [1.]] if i == along - 1 else [[.01], [.49]] if i % 2 else [[.49], [.01]]), u.shape)
            pile.sheet(p[i:i + 2], np.stack([u, v], -1), way[i:i + 2], lean=30)


def cards(pile, skull, roots, ways, length, wide, lift, seed, segments=3, kinds=(0, 6), curl=0., low=.002):
    """Single cards: roots and combing directions as unit vectors from the skull's middle (n, 3); length / wide in metres."""
    rng = np.random.default_rng(seed)
    for root, way in zip(roots, ways):
        long, half = length * rng.uniform(.75, 1.2), wide * rng.uniform(.8, 1.2) / 2
        r = skull.radius(root[None])[0]
        side = unit(np.cross(way, root))
        line = []
        for t in np.linspace(0, 1, segments + 1):
            d = unit(root + (way * long * t + side * curl * long * t * t * rng.uniform(-1, 1)) / r)
            line.append(d)
        line = np.array(line)
        t = np.linspace(0, 1, segments + 1)
        up = low + lift * rng.uniform(.6, 1.3) * np.sin(np.pi * np.clip(t * .75 + .02, 0, 1)) ** .8
        across = unit(np.cross(np.gradient(line, axis=0), line))
        width = half * np.interp(t, [0, .3, 1], [.8, 1, .7])
        p = skull.place(line, up)
        grid = np.stack([p - across * width[:, None], p + across * width[:, None]], 1)
        k = rng.integers(*kinds)
        u = np.array([k * CARD + 2, (k + 1) * CARD - 2]) / SIZE
        u = u if rng.random() < .5 else u[::-1]
        uv = np.stack([np.broadcast_to(u, (segments + 1, 2)), np.broadcast_to(rows('cards', t)[:, None], (segments + 1, 2))], -1)
        pile.sheet(grid, uv, np.repeat(line[:, None], 2, 1))


def parted(pile, skull, pole, lift=.005, around=22, along=10, wide=.24):
    """Long hair with a parting in the middle, combed down the sides, over the tops of the ears, to the nape."""
    t = np.linspace(0, 1, along + 1)[:, None]
    for sg in (1, -1):
        back = skull.spot([0, 0], [8.07, 8.40])
        part = between(back[:1], unit(np.array([[0, 1, -.35]])), np.linspace(1, 0, 8)[:, None])
        side = skull.hairline(sg * np.linspace(4, 176, around - 6), -.02)
        start = np.concatenate([part, side])
        q = np.linspace(0, 1, len(start))
        via = np.stack([np.interp(q, [0, .3, .55, .8, 1], x) for x in (sg * np.array([180, 122, 104, 126, 172.]), np.array([7.9, 7.75, 7.55, 7.30, 6.95]))])
        via = np.concatenate([skull.spot([a], h) for a, h in via.T])
        way = np.stack([unit((1 - k) ** 2 * start + 2 * k * (1 - k) * via + k * k * pole) for k in t[:, 0] ** 1.1])
        rise = np.interp(t[:, 0], [0, .10, .3, 1], [.0004, .6 * lift, lift, 1.1 * lift])[:, None]
        p = skull.place(way, np.broadcast_to(rise, way.shape[:2]) + 0)
        edge = np.r_[0, np.cumsum(np.linalg.norm(np.diff(p[2], axis=0), axis=1))]
        u = np.broadcast_to(edge / wide + .3 * (sg > 0), way.shape[:2])
        uv = np.stack([u, np.broadcast_to(rows('long', t), u.shape)], -1)
        pile.sheet(p, uv, way)


def bun(pile, skull, pole, wide=.030, high=.026, seed=0, around=18, along=9):
    """A knot of wound hair standing on the skull at `pole`."""
    foot, up = skull.place(pole[None], .002)[0], pole
    x = unit(np.cross(up, [1., 0, 0]) if abs(up[0]) < .8 else np.cross(up, [0, 0, 1.]))
    y = np.cross(up, x)
    a, b = np.linspace(0, 2 * np.pi, around + 1), np.linspace(-.35, np.pi / 2, along + 1)
    A, B = np.meshgrid(a, b)
    ridge = 1 + .07 * np.sin(2 * A + 5 * B) + .035 * np.sin(5 * A - 3 * B + seed)
    p = foot + (wide * np.cos(B) * ridge)[..., None] * (np.cos(A)[..., None] * x + np.sin(A)[..., None] * y) + (high * (np.sin(B) * ridge + .35))[..., None] * up
    way = unit(p - foot - .2 * high * up)
    uv = np.stack([.1 + (B + .35) / 1.92 * .16 + .012 * A, rows('long', .2 + .75 * A / (2 * np.pi))], -1)
    pile.sheet(p, uv, way)


def on_face(person, places):
    """Points and normals of this person's skin at places (x, y) of the neutral face seen from the front (dm)."""
    f = human.skin_faces()[0][layout()[0]]
    v = base_mesh()[0]
    f = f[(v[f][:, :, 2].min(1) > .6) & (v[f][:, :, 1].min(1) > 5.9) & (np.abs(v[f][:, :, 0]).max(1) < .8)]
    tri = np.concatenate([f[:, [0, 1, 2]], f[:, [0, 2, 3]]])
    p, n = [], []
    for x, y in places:
        a = v[tri] - [x, y, 0]
        d = lambda i, j: a[:, i, 0] * a[:, j, 1] - a[:, i, 1] * a[:, j, 0]
        s = np.stack([d(1, 2), d(2, 0), d(0, 1)], 1)
        total = s.sum(1)
        ok = np.flatnonzero((s >= -1e-9).all(1) & (total > 1e-12))
        s = s[ok] / total[ok, None]
        k = np.argmax((s * v[tri[ok]][:, :, 2]).sum(1))
        p.append(s[k] @ person.design[tri[ok[k]]])
        n.append(s[k] @ person.design_normals[tri[ok[k]]])
    return np.array(p), unit(np.array(n))


def brows(pile, person, width=1., arch=.4):
    """One curved card per eyebrow just above the painted one, with single hairs that stand off the skin."""
    place = np.linspace(4, 480, 10)
    x = .105 + (place - 14) / 440 * .415
    top = ROWS['small'][0]
    for sg in (1, -1):
        grid, uv, soft = [], [], []
        for row, lift in ((94, .0004), (50, .0009), (6, .0016)):
            p, n = on_face(person, np.stack([sg * x, brow_middle(x, arch) + (50 - row) * .00092 * width], 1))
            grid.append(p + n * lift)
            soft.append(n)
            uv.append(np.stack([place / SIZE, np.full(len(x), (top + row) / SIZE)], 1))
        pile.sheet(np.array(grid), np.array(uv), np.array(soft))


def lashes(pile, person, upper=.0085, lower=.0042):
    """Curved strips of lashes that grow from the front edge of each lid."""
    e = human.edges()
    top = ROWS['small'][0]
    for s, sg in (('l', 1), ('r', -1)):
        ring = rims()[s]
        near = [np.setdiff1d(np.r_[e[e[:, 0] == i, 1], e[e[:, 1] == i, 0]], ring) for i in ring]
        root = np.array([person.design[k[np.argmax(person.design[k, 2])]] for k in near])
        root = .35 * person.design[ring] + .65 * root + [0, 0, .0003]
        x = root[:, 0] * sg
        inner, outer = x.argmin(), x.argmax()
        level = np.interp(x, (x[inner], x[outer]), (root[inner, 1], root[outer, 1]))
        for above, long, base, tip in ((True, upper, 91, 4), (False, lower, 101, 148)):
            pick = np.flatnonzero((root[:, 1] > level) == above)
            pick = np.unique(np.r_[pick, inner, outer])
            line = root[pick[np.argsort(x[pick])]]
            d = np.r_[0, np.cumsum(np.linalg.norm(np.diff(line, axis=0), axis=1))] / np.linalg.norm(np.diff(line, axis=0), axis=1).sum()
            q = np.linspace(.03, .99, 13)
            line = np.stack([np.interp(q, d, line[:, k]) for k in range(3)], 1)
            fan = np.stack([sg * (q - .42) * .55, np.zeros(len(q)), np.zeros(len(q))], 1)
            sign = 1 if above else -1
            grid = [line, line + long * (.55 * fan + [0, sign * .02 - .03, .52]), line + long * (fan + [0, sign * (.42 if above else .30), .82])]
            u = (522 + q * 490) / SIZE
            uv = [np.stack([u, np.full(len(q), (top + base + (tip - base) * k) / SIZE)], 1) for k in (0, .5, 1)]
            soft = np.tile(unit(np.array([0, .35, 1.])), (3, len(q), 1))
            pile.sheet(np.array(grid), np.array(uv), soft)


# ------------------------------------------------------------------------------------------------ a whole head of hair

def build(person, look, skin=None, occluders=()):
    """-> ([Part], {name: Material}). look: the recipe's `hair` settings; skin: its `skin` settings, for the shape of the brows and the
    hairline; occluders: [(points, tris)] of the clothes in the design pose, a hood above all, that keep light off the hair."""
    look = dict(style='crop', colour=(28, 22, 19), length=.03, lift=.006, seed=1, lashes=(.0075, .0036), strands=0, sweep=0., quiff=0.) | look
    skin, top, face, lids = skin or {}, Pile(), Pile(), Pile()
    skull = Skull(person, skin.get('recede', 0.))
    whorl = skull.spot([180], 8.32)[0]
    if look['style'] == 'crop':
        shells(top, skull, whorl, (.0016, .0034))
    elif look['style'] == 'short':
        combed(top, skull, whorl, lift=.0022, around=36, along=6)
        tiers(top, skull, whorl, look['length'], look['lift'], seed=look['seed'], sweep=look['sweep'], quiff=look['quiff'])
    elif look['style'] == 'bun':
        pole = skull.spot([180], 8.12)[0]
        combed(top, skull, pole, lift=look['lift'])
        bun(top, skull, pole, seed=look['seed'])
    else:                                                         # back or parted: gathered at the nape, flat enough for a hood
        pole = skull.spot([180], 6.95)[0]
        (parted if look['style'] == 'parted' else combed)(top, skull, pole, lift=look['lift'])
        bun(top, skull, pole, wide=.034, high=.009, seed=look['seed'])
    rng = np.random.default_rng(look['seed'])
    for sg in (1, -1) if look['strands'] else ():                 # a few loose strands in front of the ears
        n = look['strands']
        cards(top, skull, skull.hairline(sg * rng.uniform(46, 62, n), .02), unit(np.array([sg * .10, -1., .10]) + rng.normal(0, .05, (n, 3))),
              .085, .008, .006, look['seed'] + 2 + sg, 5, (5, 8), .1)
    brows(face, person, skin.get('brow_width', 1.), skin.get('brow_arch', .4))
    lashes(lids, person, *look['lashes'])
    return [pile.part(person, name, occluders) for name, pile in (('Hair', top), ('Brows', face), ('Lashes', lids))], {'hair': material(look['colour'], look['seed'])}


def material(colour, seed):
    """One picture with see-through places, and a small one for gloss: its rows are those of the hair picture (curls are matt, strands
    shine a little), its red channel is a ramp from dark to light in which every point looks up how much of the sky it sees."""
    picked = Image.fromarray(picture(colour, seed)).quantize(256, method=Image.Quantize.FASTOCTREE, dither=Image.Dither.NONE)
    file = os.path.join(tempfile.gettempdir(), f'forge_hair_{os.getpid()}_{seed}.png')
    picked.save(file, optimize=True)                              # a palette picture is a quarter of the size
    gloss = np.zeros((256, 256, 3), np.uint8)
    gloss[..., 0] = np.arange(256)
    gloss[..., 1] = 150
    for name, rough in (('fuzz', 240), ('small', 190)):
        gloss[ROWS[name][0] // 4:ROWS[name][1] // 4, :, 1] = rough
    shine = {'KHR_materials_anisotropy': {'anisotropyStrength': .4, 'anisotropyRotation': 0.},
             'KHR_materials_specular': {'specularFactor': .45, 'specularColorFactor': [.8, .7, .62]}}
    return Material(color=file, orm=gloss, occlusion=True, occlusion_uv=1, alpha='MASK', cutoff=CUTOFF, double=True, extensions=shine, quality=95)
