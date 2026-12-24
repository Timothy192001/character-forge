"""Hairstyles that every fighter can wear instead of their own hair, in every outfit and every hair colour (numpy).

Each style is made of up to two parts on the fighter's own head:
  Hair       what lies on the skull: it hangs on the head bone alone. It has two more shapes (morph targets): `hood` lies flat enough for a
             raised hood, `band` gives way where a headband sits.
  HairLoose  what hangs free: a tail, the ends of locs or braids. It follows the head, the neck, the upper back and the shoulders; under a raised hood it is hidden.
The picture is that of hair.py in one light neutral colour. A game multiplies it with the colour it wants (see ../../game/looks.ts).
"""
import numpy as np

import hair
from body import N, unit, unpose
from garments_cut import mix, smooth01
from garments_cloth import rays
from hair import INSIDE, Pile, Skull, between, bun, combed, rows, tiers

NEUTRAL = 176, 160, 146                                           # the colour of the picture (sRGB)
FLAT, BAND = .0042, .0020                                         # metres above the skull: room in a hood, and below a headband
# id: (title, how much of the scalp is painted: 0 none .. 1 cropped hair; whether that fades out toward the neck and ears)
STYLES = {'shaved': ('Shaved head', 0., False), 'buzz': ('Buzz cut with a fade', .85, True), 'crop': ('Textured crop', 1., False),
          'topknot': ('Warrior topknot', 1., False), 'swept': ('Shoulder length, swept back', 1., False),
          'braids': ('Warrior braids', .42, False), 'locs': ('Locs', .9, False), 'ponytail': ('High ponytail', 1., False)}
# what the hair can be coloured (sRGB)
COLOURS = {'black': ('Black', (22, 19, 18)), 'espresso': ('Dark brown', (44, 31, 24)), 'chestnut': ('Chestnut', (82, 53, 36)),
           'auburn': ('Auburn', (104, 45, 27)), 'copper': ('Copper', (158, 82, 40)), 'blond': ('Blond', (184, 146, 96)),
           'ash': ('Ash grey', (128, 124, 120)), 'white': ('White', (218, 212, 202))}


def tube(pile, line, radius, out, sides=6, turns=0., share=(.16, .96), shift=0., bulge=None):
    """A rope of hair along a line (n, 3); radius (n,); out (n, 3): away from the head. bulge: (n, sides + 1) factors of the radius."""
    way = unit(np.gradient(line, axis=0))
    up = unit(out - way * (out * way).sum(1, keepdims=True))
    side = np.cross(way, up)
    a = np.linspace(0, 2 * np.pi, sides + 1)
    d = np.cos(a)[None, :, None] * up[:, None] + np.sin(a)[None, :, None] * side[:, None]
    r = np.asarray(radius)[:, None] * (1. if bulge is None else bulge)
    s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(line, axis=0), axis=1))]
    s = s / s[-1]
    u = a[None] / 2 / np.pi * .075 + shift + turns * s[:, None]
    v = np.broadcast_to(rows('long', mix(*share, s))[:, None], u.shape)
    pile.sheet(line[:, None] + d * r[..., None], np.stack([u, v], -1), d, lean=.35)


def plait(n, pitch, sides=6):
    """How the outline of a braid of three strands swells: (n, sides + 1)."""
    a = np.linspace(0, 2 * np.pi, sides + 1)
    t = np.arange(n)[:, None] / pitch * np.pi
    left, right = np.clip(np.sin(a), 0, 1), np.clip(-np.sin(a), 0, 1)
    return .84 + .42 * (left * np.abs(np.sin(t)) + right * np.abs(np.cos(t))) + .10 * (1 - left - right) * np.abs(np.sin(2 * t))


class Back:
    """The surface of neck and back, which hanging hair stays clear of."""

    def __init__(self, person):
        self.p, self.t = person.design, person.tris
        arm = np.abs(self.p[:, 0]) > .20
        self.t = self.t[~arm[self.t].any(1)]
        self.neck = person.design_world[N['neck_01'], :3, 3]
        self.low = person.tris[(self.p[person.tris][:, :, 1] < self.neck[1] + .05).all(1)]     # shoulders and back, seen from above

    def ground(self, q, gap):
        """How high the shoulder is below each point: hair that falls beside the neck comes to rest on it."""
        top = q * [1, 0, 1] + [0, self.neck[1] + .10, 0]
        return np.nan_to_num(top[:, 1] - rays(self.p, self.low, top, [0, -1., 0], .5)[0], nan=-9.) + gap

    def clear(self, q, gap):
        """Points q set back (or aside, beside the neck) until they are `gap` away from the body and what is worn at the collar."""
        q = q.copy()
        axis = self.neck * [0, 0, 1] + q * [0, 1, 0]
        d = (q - axis) * [1, 0, 1]
        r = np.linalg.norm(d, axis=1)
        far = np.nan_to_num(rays(self.p, self.t, axis, d / np.maximum(r, 1e-6)[:, None], .4, last=True)[0])
        want = far + gap + .016 * smooth01((self.neck[1] + .045 - q[:, 1]) / .05)      # a collar has room below it
        return axis + d / np.maximum(r, 1e-6)[:, None] * np.maximum(r, want)[:, None]


def hang(person, back, start, way, low, gap, rows_, swing=.0):
    """A line from a place on the head that falls down to height `low`."""
    wide = np.hypot(start[0], start[2] - back.neck[2]) + .028
    for _ in range(16):                                           # shorter where it would end inside the shoulder, or lie along it
        q = fall(back, start, way, low, gap, rows_, swing)
        i = np.flatnonzero(q[:, 1] < start[1] - .05)
        over = (back.ground(q[i], gap) - q[i, 1]).max(initial=0.)
        if np.hypot(q[-1, 0], q[-1, 2] - back.neck[2]) > wide and low < start[1] - .07:
            over = max(over, .009)
        if over < .001:
            break
        low += over + .001
    return q


def fall(back, start, way, low, gap, rows_, swing):
    n = rows_
    t = np.linspace(0, 1, n)
    long = start[1] - low
    q = np.stack([start[0] + way[0] * .020 * np.sin(t * np.pi / 2) + swing * t ** 1.5, start[1] - long * t ** 1.25, start[2] + way[2] * .020 * np.sin(t * np.pi / 2)], 1)
    for _ in range(3):
        p = back.clear(q, gap)
        p[0] = start
        p[1:-1] = (p[:-2] + 2 * p[1:-1] + p[2:]) / 4
        q = p
    return q


def on_skull(skull, path, lift):
    """Directions (n, 3) -> points `lift` above the skull."""
    return skull.place(path, np.broadcast_to(lift, len(path)) + 0.)


def curtain(pile, person, skull, back, high, low, spread, lift, seed, columns=26, along=9, wide=.24):
    """Hair that falls from the back of the head like a cloth: a sheet with ragged ends."""
    r = np.random.default_rng(seed)
    turn = 180 + np.linspace(-spread, spread, columns)
    top = skull.spot((turn + 180) % 360 - 180, high - .52 * np.abs(np.linspace(-1, 1, columns)) ** 1.6)
    start = skull.place(top, lift + 0 * turn)
    ends = low + r.normal(0, .010, columns) + .020 * np.abs(np.linspace(-1, 1, columns)) ** 3
    lines = np.stack([hang(person, back, a, w, e, .006 + lift, along) for a, w, e in zip(start, top, ends)], 1)
    out = unit((lines - back.neck) * [1, 0, 1] + 1e-6)
    lines = lines + out * (.0030 * np.sin(np.arange(columns) * 1.9 + seed) * np.linspace(0, 1, along)[:, None])[..., None]
    edge = np.r_[0, np.cumsum(np.linalg.norm(np.diff(lines[along // 2], axis=0), axis=1))]
    u = np.broadcast_to(edge / wide + r.random(), lines.shape[:2])
    v = np.broadcast_to(rows('tier', np.linspace(0, 1, along))[:, None], u.shape)
    pile.sheet(lines, np.stack([u, v], -1), out, lean=2, both=True)


def make(person, style, seed=3, recede=0.):
    """-> [Part] of one style."""
    skull, back = Skull(person, recede), Back(person)
    cap, loose = Pile(), Pile()
    r = np.random.default_rng(seed + 11)
    whorl = skull.spot([180], 8.32)[0]
    neck = back.neck[1]
    if style == 'buzz':
        turn = np.linspace(-180, 180, 41)
        end = skull.hairline(turn, .03)
        whole = end
        for n, lift in enumerate((.0008, .0014, .0022)):         # the longer the hair, the sooner it ends on the way down
            short = np.interp(np.abs(turn), [0, 48, 72, 110, 180], [1, 1, .92 - .09 * n, .78 - .12 * n, .80 - .13 * n])
            end = between(np.broadcast_to(whorl, whole.shape), whole, short[:, None])
            t = np.linspace(0, 1, 10)
            way = np.stack([between(np.broadcast_to(whorl, end.shape), end, np.full((41, 1), k)) for k in t])
            p = skull.place(way, np.broadcast_to(lift * np.interp(t, [0, .8, 1], [1, 1, .1])[:, None], way.shape[:2]) + 0)
            for i in range(9):
                edge = np.r_[0, np.cumsum(np.linalg.norm(np.diff(p[i + 1], axis=0), axis=1))]
                u = np.broadcast_to(edge / .024 * .125 + .37 * n + .21 * i, (2, 41))
                v = np.broadcast_to(rows('fuzz', [[.5 + .25 * (i - 7)], [.75 + .25 * (i - 7)]] if i > 6 else [[.01], [.49]] if i % 2 else [[.49], [.01]]), u.shape)
                cap.sheet(p[i:i + 2], np.stack([u, v], -1), way[i:i + 2], lean=30)
    elif style == 'crop':
        combed(cap, skull, whorl, lift=.0024, around=36, along=6)
        tiers(cap, skull, whorl, .036, .0085, seed=seed, sweep=16, quiff=.010)
    elif style == 'topknot':
        pole = skull.spot([180], 8.26)[0]
        combed(cap, skull, pole, lift=.0050)
        wound(loose, skull.place(pole[None], .002)[0], unit(pole + [0, .5, -.1]), seed)
    elif style == 'swept':
        pole = skull.spot([180], 7.50)[0]
        combed(cap, skull, pole, lift=.0075, around=60, along=12)
        for k, (high, low, spread, lift) in enumerate(((7.62, neck - .055, 76, .0045), (7.84, neck - .030, 70, .0075), (8.02, neck - .005, 64, .0095))):
            curtain(loose, person, skull, back, high, low, spread, lift, seed + k)
    elif style == 'ponytail':
        pole = skull.spot([180], 7.98)[0]
        combed(cap, skull, pole, lift=.0050)
        foot = skull.place(pole[None], .004)[0]
        s = np.linspace(0, 1, 13)
        q = np.stack([.006 * np.sin(2.4 * s), foot[1] + .020 * np.sin(np.pi * np.clip(s / .32, 0, 1)) - (foot[1] - neck + .075) * smooth01((s - .10) / .9) ** .85,
                      foot[2] - .050 * np.sin(np.pi / 2 * np.clip(s / .30, 0, 1)) + .006 * s], 1)
        for _ in range(3):
            c = back.clear(q, .022)
            q = np.where((s > .3)[:, None], c, q)
            q[1:-1] = (q[:-2] + 2 * q[1:-1] + q[2:]) / 4
        out = np.broadcast_to(np.array([0, .35, -1.]), q.shape)
        thick = np.interp(s, [0, .10, .35, .7, 1], [.0105, .0125, .0185, .0145, .0050])
        tube(loose, q, thick, out, 10, share=(.12, .98), bulge=1 + .07 * np.sin(np.arange(11) / 10 * 2 * np.pi * 3 + s[:, None] * 5))
        for k in range(9):                                        # loose strands around it, thin at their ends
            a = k / 9 * 2 * np.pi
            way = unit(np.gradient(q, axis=0))
            up = unit(out - way * (out * way).sum(1, keepdims=True))
            side = np.cross(way, up)
            first = r.integers(2, 6)
            i = np.unique(np.linspace(first, 12, 6).astype(int))
            d = lambda b: np.cos(b) * up[i] + np.sin(b) * side[i]
            lift = thick[i] * np.linspace(1.03, 1.35, len(i)) + .0012
            card = np.stack([q[i] + d(a + e) * lift[:, None] + way[i] * np.linspace(0, .022, len(i))[:, None] for e in (-.55, -.18, .18, .55)], 1)
            u = np.broadcast_to(np.linspace(0, .10, 4)[None] + r.random(), card.shape[:2])
            v = np.broadcast_to(rows('tier', np.linspace(.05, 1, len(i)))[:, None], u.shape)
            loose.sheet(card, np.stack([u, v], -1), np.stack([d(a)] * 4, 1), lean=2, both=True)
        a = np.linspace(0, 2 * np.pi, 13)                         # wound with a strand of its own
        w = unit(q[1] - q[0])
        x = unit(np.cross(w, [1., 0, 0]))
        ring = q[1] + .0132 * (np.cos(a)[:, None] * x + np.sin(a)[:, None] * np.cross(w, x))
        tube(loose, ring, np.full(13, .0052), unit(ring - q[1]), 5)
    elif style == 'braids':
        rope(cap, loose, person, skull, back, r, neck)
    elif style == 'locs':
        combed(cap, skull, skull.spot([180], 7.45)[0], lift=.0022, around=36, along=7)
        locs(cap, loose, person, skull, back, r, neck)
    out = []
    if cap.count:
        out.append(shaped(cap.part(person, 'Hair', ()), person, skull))
    if loose.count:
        out.append(hanging(loose, person, neck))
    return out


def wound(pile, foot, up, seed):
    """A topknot: hair gathered in a short neck and wound into a knot above it."""
    x = unit(np.cross(up, [1., 0, 0]))
    y = np.cross(up, x)
    s = np.linspace(-.006, .016, 4)
    tube(pile, foot + s[:, None] * up, np.array([.021, .0135, .0120, .0150]), np.broadcast_to(x, (4, 3)), 12)
    a = np.linspace(0, 2 * np.pi, 13)
    ring = foot + .007 * up + .0125 * (np.cos(a)[:, None] * x + np.sin(a)[:, None] * y)
    tube(pile, ring, np.full(13, .0042), unit(ring - foot - .007 * up), 5)
    t = np.linspace(0, 1, 40)                                     # a thick strand laid in two turns, the end tucked in
    a = t * 2 * np.pi * 2.15 + seed
    wide, high = np.interp(t, [0, .45, .85, 1], [.0165, .0170, .0080, .002]), np.interp(t, [0, .45, .9, 1], [.022, .028, .040, .040])
    q = foot + (wide * np.cos(a))[:, None] * x + (wide * np.sin(a))[:, None] * y + high[:, None] * up
    tube(pile, q, np.interp(t, [0, .1, .8, 1], [.0095, .0122, .0115, .0050]), unit(q - foot - .018 * up), 8, share=(.12, .97))


def rope(cap, loose, person, skull, back, r, neck):
    """Braids that start at the hairline, lie on the scalp up to the back of the head and hang down from there."""
    many = 13
    for a in np.linspace(-1, 1, many):                            # side by side, each in a plane of its own from front to back
        start = skull.hairline(np.sign(a) * np.interp(abs(a), [0, .4, .8, 1], [0, 22, 48, 68]), .015)[0]
        end = skull.spot([180 - 66 * a if a > 0 else -180 - 66 * a], 7.20 + .16 * abs(a))[0]
        t = np.linspace(0, 1, 34)[:, None]
        aside = mix(start[0], end[0], t[:, 0]) + .10 * a * np.sin(np.pi * t[:, 0]) * (1 - abs(a))
        rise = lambda d: np.arctan2(d[1], d[2]) % (2 * np.pi)
        first, last = rise(start), rise(end)
        turn = mix(first if first < 4 else first - 2 * np.pi, last, t[:, 0])
        flat = np.sqrt(np.maximum(1 - aside ** 2, 0))
        path = np.stack([aside, flat * np.sin(turn), flat * np.cos(turn)], 1)
        path = unit(mix(path, between(np.broadcast_to(start, path.shape), np.broadcast_to(end, path.shape), t) + [0, .10, 0] * np.sin(np.pi * t), abs(a) ** 3))
        size = .0074 * np.interp(t[:, 0], [0, .12, .3, 1], [.45, .8, 1., 1.])
        p = on_skull(skull, path, size * .45)
        tube(cap, p, size, path, 6, turns=.25, bulge=plait(34, 2.6))
        fall = hang(person, back, p[-1], end, neck - .045 - .035 * (1 - abs(a)) + r.normal(0, .006), .012, 30, swing=.006 * r.normal())
        thin = .0074 * np.interp(np.linspace(0, 1, 30), [0, .85, .93, 1], [1, .82, .95, .30])
        o = unit((fall - back.neck) * [1, 0, 1] + 1e-6)
        o[0] = path[-1]
        tube(loose, fall, thin, o, 6, turns=.25, bulge=np.r_[plait(34, 2.6)[-1:], plait(29, 2.6)])


def locs(cap, loose, person, skull, back, r, neck):
    """Ropes of hair from all over the head, laid back from the face and falling behind the ears."""
    seeds = []
    for high, count, layer in ((8.12, 9, 2), (7.86, 13, 1), (7.62, 16, 0)):
        for a in np.linspace(-1, 1, count):
            seeds.append((a * (150 if layer else 172) + r.normal(0, 3), high + r.normal(0, .03), layer, a))
    for a in np.linspace(-1, 1, 11):                              # the front row, from the hairline
        seeds.append((a * 46, None, 1 + (abs(a) < .5), a))
    for turn, high, layer, a in seeds:
        start = skull.hairline(turn, .05)[0] if high is None else skull.spot([turn], high)[0]
        if start[1] < (edge := skull.hairline(turn, .05)[0])[1]:
            if abs(turn) < 100:
                continue                                          # that would be the forehead or the temple
            start = edge
        side = np.sign(a) if a else 1.
        aim = side * np.interp(abs(turn), [0, 60, 110, 180], [172, 116, 128, 178]) + r.normal(0, 4)
        if abs(turn) < 22:
            aim = side * (150 + 26 * r.random())
        end = skull.spot([(aim + 180) % 360 - 180], 7.12 + .05 * layer)[0]
        n = 10
        t = np.linspace(0, 1, n)[:, None]
        over = unit(start + end + np.array([0, .55, -.25]) * (abs(turn) < 100))
        path = unit((1 - t) ** 2 * start + 2 * t * (1 - t) * over * 1.1 + t * t * end)
        size = r.uniform(.0044, .0058)
        lift = np.interp(t[:, 0], [0, .15, .4, 1], [0, .4, 1, 1]) * (.0036 + .0042 * layer)
        p = on_skull(skull, path, lift)
        lump = lambda m: 1 + .10 * r.normal(0, 1, (m, 1)) + .05 * r.normal(0, 1, (m, 6))
        closed = lambda b: np.c_[b, b[:, 0]]
        tube(cap, p, size * np.interp(t[:, 0], [0, .3, 1], [.4, 1, 1]), path, 5, shift=r.random(), bulge=np.clip(closed(lump(n)[:, :5]), .8, 1.25))
        m = 9
        fall = hang(person, back, p[-1], end, neck - .050 + .022 * layer + r.normal(0, .014), .010 + .0055 * layer, m, swing=.010 * r.normal())
        o = unit((fall - back.neck) * [1, 0, 1] + 1e-6)
        o[0] = path[-1]
        tube(loose, fall, size * np.interp(np.linspace(0, 1, m), [0, .8, .95, 1], [1, 1.02, .8, .25]), o, 5, shift=r.random(), bulge=np.clip(closed(lump(m)[:, :5]), .8, 1.25))


def shaped(part, person, skull):
    """The other shapes of what lies on the skull: flat for a hood, and pressed down along the line of a headband."""
    p = pose_head(part, person)
    d = p - skull.middle
    r = np.linalg.norm(d, axis=1)
    way = d / r[:, None]
    lift = r - skull.radius(way)
    m = person.landmarks
    turn = np.arctan2(p[:, 0], p[:, 2] - m['ear_l'][2] - .012)
    middle = m['eye_l'][1] + .052 - .020 * (1 - np.cos(turn)) / 2      # as in garments_armour.headband
    near = 1 - smooth01((np.abs(p[:, 1] - middle) - .021) / .016)
    flat = np.minimum(lift, FLAT + .15 * np.clip(lift - FLAT, 0, .006))
    band = mix(lift, np.minimum(lift, BAND + .10 * np.clip(lift - BAND, 0, .01)), near)
    part.shapes = {}
    for name, goal in (('hood', flat), ('band', band)):
        q = skull.middle + way * (skull.radius(way) + goal)[:, None]
        move = unpose(q, part.joints, part.weights, person.design_world) - part.points
        part.shapes[name] = move, np.zeros_like(move)              # it lies flatter; the light on it stays
    return part


def pose_head(part, person):
    import body as human
    return human.pose(part.points, part.joints, part.weights, person.design_world)


def hanging(pile, person, neck):
    """The loose part: near the head it follows the head, further down neck, back and collarbones."""
    part = pile.part(person, 'HairLoose', ())
    q, n = pose_head(part, person), np.concatenate(pile.normals)
    y = q[:, 1]
    head = smooth01((y - neck - .045) / .060)
    chest = smooth01((neck + .025 - y) / .060)
    beside = .85 * smooth01((np.abs(q[:, 0]) - .030) / .055)      # on the shoulder it goes up with a raised arm
    w = np.stack([head, (1 - head) * (1 - chest), (1 - head) * chest * (1 - beside), (1 - head) * chest * beside], 1)
    w /= w.sum(1, keepdims=True)
    joints = np.tile(np.array([N['Head'], N['neck_01'], N['spine_03'], N['clavicle_l']], np.uint8), (len(q), 1))
    joints[q[:, 0] < 0, 3] = N['clavicle_r']
    part.points, part.normals = unpose(q, joints, w, person.design_world, n)
    part.joints, part.weights = joints, w
    return part


def material(seed):
    return hair.material(NEUTRAL, seed)
