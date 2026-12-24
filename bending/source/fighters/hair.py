"""Hair, brows and lashes: thin sheets and cards that carry painted strands (one alpha-tested material for all of it).

Every hairstyle starts with `sheet`s: smooth covers that follow the skull a few millimetres above it, laid along the way the hair
is combed, so the strands of the picture run where real strands would. Their edges thin out into single hairs over a scalp that is
painted in the skin picture (skin.py), so no bald skin shines through and no edge shows.

The picture (1024 px, periodic from left to right): long strands, tiers of short hair, tight curls, and the brow and lash cards.
"""
import os
import tempfile

import numpy as np
from PIL import Image

import body as human
from body import N, base_mesh, step, unit, unpose
from head import balls, lids
from parts import Material, Part, vertex_normals
from skin import blur, brow_middle, flood, hairline, hidden_from_sky, layout, linear, srgb

SIZE = 1024
ROWS = {'long': (0, 416), 'tier': (416, 720), 'fuzz': (720, 864), 'small': (864, 1024)}      # pixel rows of the picture's parts
CUTOFF = .38


# ------------------------------------------------------------------------------------------------ the picture

def strands(h, w, across, seed, start=(0., .03), end=(.7, 1.02), thick=(.75, .25), wave=.5, layers=3, point=0.):
    """Painted strands running down a (h, w) picture: (brightness, alpha). `across`: how many side by side; start / end: range of
    the share of the height where a strand begins / ends; thick: its width at the root and at the tip, as a share of its place;
    point: length over which it grows from a hair to that width."""
    rng = np.random.default_rng(seed)
    y, x = (np.mgrid[:h, :w] + .5) / [[[h]], [[w]]]
    light, alpha = np.zeros((h, w)), np.zeros((h, w))
    for k in range(layers):                                       # back to front
        n = int(across * (1 - .18 * k))
        bend = sum(rng.normal(0, wave / (j + 1)) * np.sin(2 * np.pi * (j * y * .5 + x * rng.integers(1, 4) + rng.random()))
                   for j in (1, 2, 3))
        s = x * n + bend * (.35 + y) + rng.random()
        i = np.floor(s).astype(int) % n
        side = np.abs(s - np.floor(s) - .5 + rng.uniform(-.15, .15, n)[i]) * 2
        a, b = rng.uniform(*start, n)[i], rng.uniform(*end, n)[i]
        t = np.clip((y - a) / np.maximum(b - a, 1e-3), 0, 1)
        width = (thick[0] + (thick[1] - thick[0]) * t ** 1.6) * (step((y - a) / point) ** .7 if point else 1)
        on = step((width - side) / .3 + .35) * step((y - a) / .02) * step((b - y) / .05)
        tone = (rng.normal(0, .16, n)[i] + .30 * (1 - side ** 2) + .06 * np.sin(9 * y + rng.uniform(0, 6, n)[i])
                - .34 * (1 - k / max(layers - 1, 1)))
        light = light * (1 - on) + tone * on
        alpha = alpha + on * (1 - alpha)
    return light, alpha


def picture(colour, seed):
    """The whole hair picture for one hair colour (sRGB 0..255): RGBA."""
    rng = np.random.default_rng(seed)
    light, alpha = np.zeros((SIZE, SIZE)), np.zeros((SIZE, SIZE))
    a, b = ROWS['long']
    y = (np.arange(b - a) + .5)[:, None] / (b - a)
    thick, cover = strands(b - a, SIZE, 400, seed, start=(-.02, .12), end=(1.1, 1.2), thick=(1., 1.1), wave=1.1, layers=4,
                           point=.10)
    fine, single = strands(b - a, SIZE, 420, seed + 1, start=(-.02, .10), end=(.10, .30), thick=(.62, .3), wave=1.1, layers=2,
                           point=.03)
    light[a:b] = np.where(cover > single, thick, fine)
    # single hairs at the hairline, closed behind it
    alpha[a:b] = np.maximum(np.maximum(cover, single), step((y - .10) / .08))
    a, b = ROWS['tier']
    light[a:b], alpha[a:b] = strands(b - a, SIZE, 520, seed + 5, start=(-.02, .30), end=(.55, 1.03), thick=(.95, .16), wave=1.2,
                                     layers=6, point=.06)
    # short hair lies in all directions: soft locks, no streaks
    lock = blur(rng.normal(0, 1, (b - a, SIZE)).astype(np.float32), 9) * 9
    light[a:b] = np.minimum(.75 * light[a:b] + .16 * lock, .30)
    a, b = ROWS['fuzz']
    curl = np.fft.irfft2(np.fft.rfft2(rng.normal(0, 1, (b - a, SIZE)))
                         * np.exp(-((np.hypot(np.fft.fftfreq(b - a)[:, None], np.fft.rfftfreq(SIZE)[None]) - .16) / .05) ** 2))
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
    for _ in range(250):                                          # brow: 512 x 96, from the nose (left) to the temple
        u = rng.beta(1.45, 1.6)
        half = np.interp(u, [0, .15, .4, .7, 1], [24, 30, 27, 17, 4])
        v = np.clip(rng.normal(0, .5), -1.1, 1.1)                 # dense in the middle, single hairs at the edges
        up = np.interp(u, [0, .15, .4, .7, 1], [1.05, .75, .3, -.08, -.38]) - .5 * v * (u < .8)
        d = rng.uniform(.6, 1.15) * np.interp(u, [0, .3, .7, 1], [36, 44, 36, 20])
        stroke(14 + u * 414, 50 + v * half * .78, d / np.hypot(1, up), -d * up / np.hypot(1, up), rng.normal(0, .12),
               rng.uniform(.5, .85), tone=rng.normal(.40, .16))
    y, x = np.mgrid[:h, 512:SIZE] + .5
    # lashes: 512 wide; single hairs that lean together in small groups, out of a dark line along the lid
    for up, root, long, count, group in ((True, 92, 84, 96, 4), (False, 102, 46, 54, 3)):
        t = (root - y if up else y - root) / long
        lean, tall = rng.normal(0, 1, count), rng.uniform(.62, 1.05, count)
        for g in range(count):
            u = (g + .5 + rng.uniform(-.3, .3)) / count
            meet = ((g // group + .5) * group - g - .5) * 490 / count
            size = np.interp(u, [0, .2, .7, 1], [.45, .8, 1., .75]) * tall[g]
            q = np.clip(t / size, 0, 1)
            middle = 522 + u * 490 + (u - .42) * 70 * size * q ** 1.4 + (.62 * meet + 2.2 * lean[g]) * q ** 1.5
            wide = (1.75 if up else 1.25) * (1 - q) ** .8 + .45
            on = np.clip(wide + .5 - np.abs(x - middle), 0, 1) * (t >= -.02) * (t < size)
            alpha[:, 512:] = np.maximum(alpha[:, 512:], on)
            light[:, 512:] = np.where(on > .1, -.25 if up else .25, light[:, 512:])
        k = np.interp(x, [522, 560, 960, 1012], [.3, 1, 1, .5]) * (6.5 if up else 2.2)
        line = np.clip(k - np.where(t >= 0, t * long, np.abs(t * long) * 1.6) + .5, 0, 1) * ((x > 518) & (x < 1016))
        alpha[:, 512:] = np.maximum(alpha[:, 512:], line)
        light[:, 512:] = np.where(line > .3, -.3 if up else .1, light[:, 512:])
    return light, alpha


# ------------------------------------------------------------------------------------------------ the skull under the hair

class Skull:
    """The head as a distance in every direction from a middle point, smoother than the skin mesh and never inside it. Hair is
    laid out in directions (unit vectors) and lifted off this surface."""
    ACROSS, UP = 64, 40

    def __init__(self, person, recede=0.):
        self.person, self.recede = person, recede
        use, piece, _ = layout()
        f = human.skin_faces()[0][use[piece == 0]]
        self.tris = np.concatenate([f[:, [0, 1, 2]], f[:, [0, 2, 3]]])
        ears = (person.landmarks['ear_l'] + person.landmarks['ear_r']) / 2
        self.middle = np.array([0, ears[1] + .035, ears[2] + .012])
        turn, rise = np.meshgrid(np.arange(self.ACROSS) / self.ACROSS * 2 * np.pi - np.pi,
                                 (np.arange(self.UP) + .5) / self.UP * np.pi - np.pi / 2)
        way = np.stack([np.cos(rise) * np.sin(turn), np.sin(rise), np.cos(rise) * np.cos(turn)], -1).reshape(-1, 3)
        far, _, _ = shoot(self.middle, way, person.design[self.tris])
        r = far.reshape(self.UP, self.ACROSS)
        hole = ~np.isfinite(r)
        r[hole] = np.median(r[~hole])
        soften = lambda a: (np.roll(a, 1, 1) + np.roll(a, -1, 1) + 2 * a + np.concatenate([a[:1], a[:-1]])
                            + np.concatenate([a[1:], a[-1:]])) / 6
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
            _, tri, share = shoot(np.array([0, h, .55]), w[None], neutral[self.tris])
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
        self.after = {}                                           # {expression: [points and normals of every sheet]}

    def sheet(self, p, uv, out, lean=1.2, both=False, after=None):
        """A grid of points (rows, columns, 3); rows run from the roots to the tips. out: which way is outside at every point; the
        triangles are turned to face there and the shading leans to it, so that a pile of cards is lit like one soft body.
        both: a loose card that shows its back as well. It gets a second set of triangles with the same normals, because a
        double-sided material would turn them round there: lit from inside the head, card tips draw a black outline.
        after: {expression: the same grid with that face}."""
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
        for name, there in (after or {}).items():
            there = there.reshape(-1, 3)
            self.after.setdefault(name, []).append((there, unit(vertex_normals(there, t) + lean * out)))
        self.uv.append(uv.reshape(-1, 2))
        self.tris.append((np.concatenate([t, t[:, ::-1]]) if both else t) + self.count)
        self.count += len(q)

    def part(self, person, name, occluders):
        points, normals, uv, tris = (np.concatenate(a) for a in (self.points, self.normals, self.uv, self.tris))
        joints, weights = np.zeros((len(points), 4), np.uint8), np.zeros((len(points), 4))
        joints[:, 0], weights[:, 0] = N['Head'], 1
        rest, turned = unpose(points, joints, weights, person.design_world, normals)
        light = 1 - hidden_from_sky(points, normals, [(person.design, person.tris), (points, tris), *occluders])
        pairs = np.concatenate([tris[:, [i, j]] for i, j in ((0, 1), (1, 2), (2, 0), (1, 0), (2, 1), (0, 2))])
        # evened out over each sheet: single points must not show as triangles
        for _ in range(4):
            light = (light + np.bincount(pairs[:, 0], light[pairs[:, 1]], len(light))
                     / np.bincount(pairs[:, 0], minlength=len(light)).clip(1)) / 2
        shapes = {}
        for k, there in self.after.items():
            p, n = (np.concatenate(a) for a in zip(*there))
            if np.abs(p - points).max() > 1e-4:
                a, b = unpose(p, joints, weights, person.design_world, n)
                shapes[k] = a - rest, b - turned
        return Part(name, rest, tris, joints, weights, 'hair', uv=uv, normals=turned,
                    uv1=np.c_[light * .98 + .01, np.full(len(light), .5)], kind='hair', shapes=shapes or None)


def rows(part, share):
    """The v coordinate in the picture of a share 0 (roots) .. 1 (tips) of one of its parts."""
    a, b = ROWS[part]
    return (a + 1 + np.asarray(share, float) * (b - a - 2)) / SIZE


# dm behind the painted hairline: there the modelled long hair begins
INSIDE = .07


def combed(pile, skull, pole, lift=.005, around=44, along=9, wide=.24):
    """Long hair combed from the whole hairline to one point, where it is tied."""
    turn = np.linspace(-180, 180, around + 1)
    start = skull.hairline(turn, INSIDE)
    t = np.linspace(0, 1, along + 1)[:, None] ** 1.15
    way = np.stack([between(start, np.broadcast_to(pole, start.shape), k) for k in t[:, 0]])
    rise = np.interp(t[:, 0], [0, .10, .3, 1], [.0004, .55 * lift, lift, 1.15 * lift])[:, None]
    p = skull.place(way, np.broadcast_to(rise, way.shape[:2]) + 0)
    edge = np.r_[0, np.cumsum(np.linalg.norm(np.diff(p[0], axis=0), axis=1))]
    u = np.broadcast_to(np.round(edge[-1] / wide * 4) / 4 * edge / edge[-1], way.shape[:2])
    pile.sheet(p, np.stack([u, np.broadcast_to(rows('long', t), u.shape)], -1), way, both=True)


def tiers(pile, skull, whorl, length, lift, count=9, around=40, wide=.24, first=.04, seed=0, low=.0015, sweep=0., quiff=0.):
    """Short hair in rings from the whorl to the hairline, each overlapping the next like roof tiles. Neighbouring strands keep
    together in clumps of uneven length. sweep: degrees by which the hair over the forehead is brushed to one side; quiff: metres
    it stands up there."""
    rng = np.random.default_rng(seed)
    turn = np.linspace(-180, 180, around + 1)
    ahead = np.exp(-(turn / 46) ** 4)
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
        reach = (np.clip(length / arc, 0, .6)
                 * (np.interp(k / (count - 1), [0, .8, 1], [1, 1, .55]) + .12 * late * (k == count - 1)) * (1 + clump))
        t = np.stack([np.full(around + 1, root), root + reach * .5, root + reach])
        way = np.stack([between(whorl, e, x[:, None]) for e, x in zip(aside, t)])
        up = np.stack([np.full(around + 1, low), low + .8 * lift * (1 + clump) + .8 * quiff * late,
                       low + lift * (1 + 1.5 * clump) + quiff * late * (1 - .5 * (k == count - 1))])
        p = skull.place(way, up)
        edge = np.r_[0, np.cumsum(np.linalg.norm(np.diff(p[1], axis=0), axis=1))]
        u = np.broadcast_to(np.maximum(np.round(edge[-1] / wide * 4), 1) / 4 * edge / max(edge[-1], 1e-6) + rng.random(),
                            way.shape[:2])
        v = np.broadcast_to(rows('tier', [[0.], [.5], [1.]]), u.shape)
        pile.sheet(p, np.stack([u, v], -1), way, lean=5, both=True)


def shells(pile, skull, whorl, lifts, around=36, along=10, tile=.03):
    """Tight curls cropped short: a few closed skins above each other, full of holes, so that the outline is fuzzy."""
    turn = np.linspace(-180, 180, around + 1)
    end = skull.hairline(turn, .03)
    t = np.linspace(0, 1, along + 1)
    way = np.stack([between(np.broadcast_to(whorl, end.shape), end, np.full((around + 1, 1), k)) for k in t])
    for n, lift in enumerate(lifts):
        up = lift * np.interp(t, [0, .85, 1], [1, 1, .12])[:, None]
        p = skull.place(way, np.broadcast_to(up, way.shape[:2]) + 0)
        # every row of the grid shows the whole height of the picture's fuzz
        for i in range(along):
            edge = np.r_[0, np.cumsum(np.linalg.norm(np.diff(p[i + 1], axis=0), axis=1))]
            u = np.broadcast_to(edge / tile * (128 / SIZE) + .37 * n + .21 * i, (2, around + 1))
            v = np.broadcast_to(rows('fuzz', [[.5], [1.]] if i == along - 1 else [[.01], [.49]] if i % 2 else [[.49], [.01]]),
                                u.shape)
            pile.sheet(p[i:i + 2], np.stack([u, v], -1), way[i:i + 2], lean=30)


def parted(pile, skull, pole, lift=.005, around=22, along=10, wide=.24):
    """Long hair with a parting in the middle, brushed down the sides, over the tops of the ears and back to the pole."""
    t = np.linspace(0, 1, along + 1)[:, None]
    for sg in (1, -1):
        side = sg * np.linspace(4, 180, around - 6)
        start = np.concatenate([between(skull.hairline(0, INSIDE), unit(np.array([[0, 1, -.35]])), np.linspace(1, 0, 8)[:, None]),
                                skull.hairline(side, INSIDE)])
        q = np.linspace(0, 1, len(start))
        turn, height = (np.interp(q, [0, .3, .5, .75, 1], x) for x in ([165, 108, 100, 128, 180], [8.0, 7.86, 7.70, 7.40, 7.05]))
        via = np.concatenate([skull.spot([sg * a], h) for a, h in zip(turn, height)])
        way = np.stack([unit((1 - k) ** 2 * start + 2 * k * (1 - k) * via + k * k * pole) for k in t[:, 0] ** 1.1])
        rise = np.interp(t[:, 0], [0, .10, .3, 1], [.0004, .6 * lift, lift, 1.1 * lift])[:, None]
        p = skull.place(way, np.broadcast_to(rise, way.shape[:2]) + 0)
        edge = np.r_[0, np.cumsum(np.linalg.norm(np.diff(p[2], axis=0), axis=1))]
        u = np.broadcast_to(edge / wide + .3 * (sg > 0), way.shape[:2])
        pile.sheet(p, np.stack([u, np.broadcast_to(rows('long', t), u.shape)], -1), way, both=True)


def bun(pile, skull, pole, wide=.030, high=.026, seed=0, around=18, along=9):
    """A knot of wound hair standing on the skull at `pole`."""
    foot, up = skull.place(pole[None], .002)[0], pole
    x = unit(np.cross(up, [1., 0, 0]) if abs(up[0]) < .8 else np.cross(up, [0, 0, 1.]))
    y = np.cross(up, x)
    a, b = np.linspace(0, 2 * np.pi, around + 1), np.linspace(-.35, np.pi / 2, along + 1)
    A, B = np.meshgrid(a, b)
    ridge = 1 + .07 * np.sin(2 * A + 5 * B) + .035 * np.sin(5 * A - 3 * B + seed)
    p = (foot + (wide * np.cos(B) * ridge)[..., None] * (np.cos(A)[..., None] * x + np.sin(A)[..., None] * y)
         + (high * (np.sin(B) * ridge + .35))[..., None] * up)
    way = unit(p - foot - .2 * high * up)
    uv = np.stack([.1 + (B + .35) / 1.92 * .16 + .012 * A, rows('long', .2 + .75 * A / (2 * np.pi))], -1)
    pile.sheet(p, uv, way)


def on_face(places):
    """Where places (x, y) of the neutral face seen from the front (dm) lie on the skin: the corners of their triangles and the shares."""
    f = human.skin_faces()[0][layout()[0]]
    v = base_mesh()[0]
    f = f[(v[f][:, :, 2].min(1) > .6) & (v[f][:, :, 1].min(1) > 5.9) & (np.abs(v[f][:, :, 0]).max(1) < .8)]
    tri = np.concatenate([f[:, [0, 1, 2]], f[:, [0, 2, 3]]])
    corners, shares = [], []
    for x, y in places:
        a = v[tri] - [x, y, 0]
        d = lambda i, j: a[:, i, 0] * a[:, j, 1] - a[:, i, 1] * a[:, j, 0]
        s = np.stack([d(1, 2), d(2, 0), d(0, 1)], 1)
        total = s.sum(1)
        ok = np.flatnonzero((s >= -1e-9).all(1) & (total > 1e-12))
        s = s[ok] / total[ok, None]
        k = np.argmax((s * v[tri[ok]][:, :, 2]).sum(1))
        corners.append(tri[ok[k]])
        shares.append(s[k])
    return np.array(corners), np.array(shares)


def expressions(person):
    """{name: the same person with that face}, for whatever grows on the face."""
    import faces
    return {k: faces.moved(person, d) for k, d in faces.shapes(person)[0].items() if k not in faces.HANDS}


def brows(pile, person, width=1., arch=.4):
    """One curved card per eyebrow just above the painted one, with single hairs that stand off the skin."""
    place = np.linspace(4, 480, 10)
    x = .105 + (place - 14) / 440 * .415
    top = ROWS['small'][0]
    others = expressions(person)
    for sg in (1, -1):
        rows_ = [(lift, *on_face(np.stack([sg * x, brow_middle(x, arch) + (50 - row) * .00092 * width], 1)))
                 for row, lift in ((94, .0004), (50, .0009), (6, .0016))]
        skin = lambda who, tri, s: unit(np.einsum('nk,nkc->nc', s, who.design_normals[tri]))
        card = lambda who: np.array([np.einsum('nk,nkc->nc', s, who.design[tri]) + skin(who, tri, s) * lift for lift, tri, s in rows_])
        uv = [np.stack([place / SIZE, np.full(len(x), (top + row) / SIZE)], 1) for row in (94, 50, 6)]
        pile.sheet(card(person), np.array(uv), np.array([skin(person, tri, s) for _, tri, s in rows_]),
                   after={k: card(who) for k, who in others.items()})


def lashes(pile, person, upper=.0085, lower=.0042):
    """Curved strips of lashes that grow from the front edge of each lid, and turn with it round the eyeball."""
    top = ROWS['small'][0]
    others = expressions(person)
    for s, sg in (('l', 1), ('r', -1)):
        ring, middle = lids()[s], balls(person)[s][0]
        roots = lambda who: who.design[ring] + [0, 0, .0002]
        root = roots(person)
        x = root[:, 0] * sg
        inner, outer = x.argmin(), x.argmax()
        level = np.interp(x, (x[inner], x[outer]), (root[inner, 1], root[outer, 1]))
        for above, long, base, tip in ((True, upper, 94, 4), (False, lower, 101, 148)):
            pick = np.flatnonzero((root[:, 1] > level) == above)
            pick = np.unique(np.r_[pick, inner, outer])
            pick = pick[np.argsort(x[pick])]
            line = root[pick]
            d = (np.r_[0, np.cumsum(np.linalg.norm(np.diff(line, axis=0), axis=1))]
                 / np.linalg.norm(np.diff(line, axis=0), axis=1).sum())
            q = np.linspace(.03, .99, 13)
            along = lambda who: np.stack([np.interp(q, d, roots(who)[pick, k]) for k in range(3)], 1)
            fan = np.stack([sg * (q - .42) * .55, np.zeros(len(q)), np.zeros(len(q))], 1)
            sign = 1 if above else -1
            tilt = lambda at: np.arctan2(at[:, 1] - middle[1], at[:, 2] - middle[2])

            def card(who):
                at = along(who)
                a = tilt(at) - tilt(along(person))                # the lid turns round the ball and takes its lashes along
                c, z = np.cos(a), np.sin(a)
                roll = lambda w: np.stack([w[:, 0], c * w[:, 1] + z * w[:, 2], c * w[:, 2] - z * w[:, 1]], 1)
                return np.array([at, at + long * roll(.55 * fan + [0, sign * .02 - .03, .52]),
                                 at + long * roll(fan + [0, sign * (.42 if above else .30), .82])])
            u = (522 + q * 490) / SIZE
            uv = [np.stack([u, np.full(len(q), (top + base + (tip - base) * k) / SIZE)], 1) for k in (0, .5, 1)]
            soft = np.tile(unit(np.array([0, .35, 1.])), (3, len(q), 1))
            pile.sheet(card(person), np.array(uv), soft, both=True, after={k: card(who) for k, who in others.items()})


# ------------------------------------------------------------------------------------------------ a whole head of hair

def build(person, look, skin=None, occluders=()):
    """-> ([Part], {name: Material}). look: the recipe's `hair` settings; skin: its `skin` settings, for the shape of the brows
    and the hairline; occluders: [(points, tris)] of the clothes in the design pose, a hood above all, that keep light off the
    hair."""
    look = (dict(style='crop', colour=(28, 22, 19), length=.03, lift=.006, seed=1, lashes=(.0075, .0036), sweep=0., quiff=0.)
            | look)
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
    else:                                                         # back or parted: gathered behind, flat enough for a hood
        pole = skull.spot([180], 7.40)[0]
        (parted if look['style'] == 'parted' else combed)(top, skull, pole, look['lift'])
        bun(top, skull, pole, wide=.034, high=.009, seed=look['seed'])
    brows(face, person, skin.get('brow_width', 1.), skin.get('brow_arch', .4))
    lashes(lids, person, *look['lashes'])
    return ([pile.part(person, name, occluders) for name, pile in (('Hair', top), ('Brows', face), ('Lashes', lids))],
            {'hair': material(look['colour'], look['seed'])})


def material(colour, seed):
    """One picture with see-through places, and a small one for gloss: its rows are those of the hair picture (curls are matt,
    strands shine a little), its red channel is a ramp from dark to light in which every point looks up how much of the sky it
    sees."""
    picked = Image.fromarray(picture(colour, seed)).quantize(256, method=Image.Quantize.FASTOCTREE, dither=Image.Dither.NONE)
    file = os.path.join(tempfile.gettempdir(), f'forge_hair_{os.getpid()}_{seed}.png')
    picked.save(file, optimize=True)                              # a palette picture is a quarter of the size
    gloss = np.zeros((256, 256, 3), np.uint8)
    gloss[..., 0] = np.arange(256)
    gloss[..., 1] = 150
    for name, rough in (('fuzz', 240), ('small', 190)):
        gloss[ROWS[name][0] // 4:ROWS[name][1] // 4, :, 1] = rough
    # high index, low factor: a gloss seen from the front, no grey rim at the edges
    shine = {'KHR_materials_ior': {'ior': 2.1},
             'KHR_materials_specular': {'specularFactor': .22, 'specularColorFactor': [.85, .74, .66]}}
    return Material(color=file, orm=gloss, occlusion=True, occlusion_uv=1, alpha='MASK', cutoff=CUTOFF, extensions=shine,
                    quality=95)
