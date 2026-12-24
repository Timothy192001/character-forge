"""Armour: laced scales, shoulder plates, tassets, greaves, gauntlets, a war mask, a headband and a cape (numpy).

Everything here is shaped onto what is worn already, like the pieces of garments_gear.py, and lies on the armour sheet (materials.armour).
The first half makes the shapes. Then come the garments of the samurai outfit, which a recipe names under "wear" (w: Wardrobe), and last
the gear that a fighter can put on over any outfit (f: Fitted, a fighter who is dressed already; see build_gear.py).

A plate is a grid with its foot in row 0 and its top in the last one; plates of a row lie with their foot over the top of the next lower row.
"""
import numpy as np

import garments_cut as cut
import garments_gear as gear
from garments_cloth import nearest, rays
from garments_cut import N, bulge, curve, mix, smooth01, unit
from garments_tailor import AXIS, WAIST, finish_edges
from garments_weights import LIMB, Field
from materials import LENGTH, SCALE_WIDTH

ARMS = [N[b] for b in N if b.startswith(('clavicle', 'upperarm', 'lowerarm', 'hand', 'thumb', 'index', 'middle', 'ring', 'pinky'))]
FINGERS = 'index', 'middle', 'ring', 'pinky'


# ------------------------------------------------------------------------------------------------ shapes

def panel(g, centre, thick=.003, closed=False, lips='foot', whole=False, v=(0., 1.), tuck=.004):
    """A grid (rows from the foot up, columns, 3) as a plate with rounded lips; u runs along its columns in metres, v from v[0] to v[1]
    across the strip. lips: 'foot' (and the sides) or 'all'. whole: stretched so that whole scales fit."""
    g = np.asarray(g, float)
    nr, nc = g.shape[:2]
    middle = g[nr // 2]
    u = np.r_[0, np.cumsum(np.linalg.norm(np.diff(middle, axis=0), axis=1))]
    if whole:
        u *= max(round(u[-1] / SCALE_WIDTH), 1) * SCALE_WIDTH / u[-1]
    up = np.r_[0, np.cumsum(np.linalg.norm(np.diff(g.mean(1), axis=0), axis=1))]
    uv = np.stack(np.broadcast_arrays(u[None], mix(v[0], v[1], up / max(up[-1], 1e-9))[:, None]), -1)
    centre = np.broadcast_to(centre, g.shape)
    m = gear.orient(gear.grid_mesh(g, uv, closed), centre.reshape(-1, 3))
    i = np.arange(nr * nc).reshape(nr, nc)
    if closed:
        i[:, -1] = i[:, 0]
    edge = np.ones(nr * nc, bool)
    if lips == 'foot':
        edge[i[-1]] = False
        edge[i[-1, [0, -1]]] = True
    m = finish_edges({**m, 'id': i.ravel()}, edge, thick, tuck)
    m.pop('id')
    return m


def joined(pieces):
    """Several (mesh, rule) as one: the mesh and the rule for all of its points."""
    first = np.cumsum([0] + [len(m['p']) for m, _ in pieces])
    return gear.join([m for m, _ in pieces]), lambda p: np.concatenate([r(p[a:b]) for (_, r), a, b in zip(pieces, first, first[1:])])


def stiff(weights):
    """All points move as one."""
    return lambda p: np.repeat(np.asarray(weights).reshape(1, -1), len(p), 0)


def on(bone):
    return stiff(np.eye(len(N))[N[bone]])


def splint(p, t, frames, a0, a1, lift=.002, thick=.0026, columns=4, taper=.8, ridge=0., closed=()):
    """A long plate that runs down a limb, from angle a0 to a1 (degrees) around it, narrower at its ends. The strip runs along the limb.
    ridge: how high its middle stands. Returns the mesh and the grid (along, across, 3)."""
    turn = np.radians(np.linspace(a0, a1, columns))
    _, g = gear.shell(p, t, frames, turn, np.full(len(frames), lift), thick)
    k, across = np.linspace(-1, 1, len(g)), np.linspace(-1, 1, columns)
    mid = g.mean(1, keepdims=True)
    centre = np.array([f[0] for f in frames])[:, None]
    g = mid + (g - mid) * mix(taper, 1, 1 - np.abs(k) ** 4)[:, None, None]
    g = g + unit(g - centre) * (ridge * (1 - np.abs(across)))[None, :, None]
    return panel(np.swapaxes(g, 0, 1), np.repeat(np.swapaxes(centre, 0, 1), columns, 0), thick, lips='all'), g


def bead(line, radius, ups, closed=False, sides=5):
    """A rolled edge or a cord: a rod with its strip once around it, and u along it."""
    m = gear.tube(line, radius, sides, closed, ups=ups)
    m['uv'] = np.c_[m['uv'][:, 0], np.clip(m['uv'][:, 1] / (2 * np.pi * radius), 0, 1)]
    return m


def dorsal(form, side):
    """The hand: its axis from the wrist to the knuckles, the way out of its back, and how long it is."""
    a, b = form.j['hand_' + side], form.j['middle_01_' + side]
    axis = unit(b - a)
    way = np.cross(axis, unit(form.j['pinky_01_' + side] - form.j['index_01_' + side]))
    way = unit(way - axis * (way @ axis))
    return axis, way * np.sign(way @ np.array([LIMB[side], .35, 0])), np.linalg.norm(b - a)


# ------------------------------------------------------------------------------------------------ the samurai outfit

class Barrel:
    """How far a stiff cuirass stands from the middle of the body, at every height and in every direction: tight around the chest without
    its arms, without hollows."""

    def __init__(self, p, t, low, high, gap):
        self.y, self.a = np.linspace(low, high, 44), np.linspace(-np.pi, np.pi, 73)
        way = np.stack([np.sin(self.a), 0 * self.a, np.cos(self.a)], -1)
        r = []
        for y in self.y:
            q, _ = rays(p, t, AXIS * [1, 0, 1] + [0, y, 0], way, .4, last=True)
            ok = ~np.isnan(q)
            r.append(np.interp(self.a, self.a[ok], q[ok]) if ok.sum() > 36 else r[-1])     # above the neckline: as below it
        r = bulge(np.array(r), self.a)
        for _ in range(30):
            r[1:-1] = np.maximum(r[1:-1], (r[:-2] + r[2:]) / 2) * .5 + (r[:-2] + 2 * r[1:-1] + r[2:]) / 8
        r = np.maximum(r, 0)
        for _ in range(3):
            r[:, :-1] = (np.roll(r[:, :-1], 1, 1) + 2 * r[:, :-1] + np.roll(r[:, :-1], -1, 1)) / 4
            r[:, -1] = r[:, 0]
        self.r = r + gap

    def at(self, y, a, lift=0.):
        """Points at heights y and angles a (radians from the front to the left; the same shape)."""
        y, a = np.broadcast_arrays(np.asarray(y, float), np.asarray(a, float))
        w = (a + np.pi) % (2 * np.pi) - np.pi
        i = np.clip((y - self.y[0]) / (self.y[1] - self.y[0]), 0, len(self.y) - 1.001)
        k = np.clip((w + np.pi) / (self.a[1] - self.a[0]), 0, len(self.a) - 1.001)
        i0, k0 = i.astype(int), k.astype(int)
        r = mix(mix(self.r[i0, k0], self.r[i0, k0 + 1], k - k0), mix(self.r[i0 + 1, k0], self.r[i0 + 1, k0 + 1], k - k0), i - i0) + lift
        return np.stack([np.sin(a) * r, y, AXIS[2] + np.cos(a) * r], -1)


def trunk_of(w):
    """The shirt without its sleeves, and the skin of the trunk."""
    _, x, e = w.cloth['tunic']
    t, arm = w.layers['tunic'][1], np.zeros(len(x), bool)
    for s in 'lr':
        arm[np.unique(e['sleeve_' + s][3:])] = True
    own, r = w.body.tris, w.body.regions
    own = own[(r['torso'] & (w.body.full_weights[:, ARMS].sum(1) < .3))[own].all(1)]
    return np.concatenate([x, w.body.design]), np.concatenate([t[~arm[t].any(1)], own + len(x)])


def plated(w, line, firm=.5):
    """The rule of a row of plates around the trunk (line: its middle, column by column): the arms do not move it, every column goes nearly
    as its neighbours do, and nothing shears."""
    def rule(p):
        own = w.field.near(line, 'trunk')
        own[:, ARMS] *= .15
        own /= own.sum(1, keepdims=True)
        own = w.field.belted(line, mix(own, own.mean(0), firm), .10)
        a = np.arctan2(line[:, 0], line[:, 2] - AXIS[2])
        a, order = np.unique(a, return_index=True)
        q = np.arctan2(p[:, 0], p[:, 2] - AXIS[2])
        return np.stack([np.interp(q, a, own[order, k], period=2 * np.pi) for k in range(own.shape[1])], 1)
    return rule


def cuirass(w, spec):
    """Rows of laced scales around the trunk up to the armpits, more of them on the chest and the back, a solid plate above those, and
    straps over the shoulders. row: how much of each row shows; crest: whether the breast plate carries the sign of the element."""
    row, thick, gap = spec.get('row', .036), spec.get('thick', .0026), spec.get('gap', .0045)
    p, t = trunk_of(w)
    _, x, e = w.cloth['tunic']
    f, low = w.form, WAIST[1] - .026
    neck = f.j['neck_01'][1]
    holes = {k: np.concatenate([x[e[f'{k}_{s}'][24:, 0]] * [LIMB[s], 1, 1] for s in 'lr']) for k in ('front', 'back')}
    pit = min(h[:, 1].min() for h in holes.values()) - spec.get('below', .024)
    b = Barrel(p, t, low - .02, neck + .02, gap)
    many = int(round((pit - low) / row))
    row = (pit - low) / many
    tall = row * .052 / .036                                      # the part under the row above
    lean = lambda n: np.linspace(1, 0, n)[:, None] * (thick + .0022)      # the foot stands off, over the row below
    pieces = []
    for k in range(many):
        y, a = low + k * row + np.linspace(0, tall, 3), np.linspace(-np.pi, np.pi, 61)
        g = b.at(y[:, None], a[None], lean(3))
        pieces.append((panel(g, AXIS * [1, 0, 1] + [0, y[1], 0], thick, True, whole=True), plated(w, g[1, :-1]), 'scales'))
    for part, turn, top, wide in (('front', 0, neck - spec.get('neck', .058), 50.), ('back', np.pi, neck - .030, 56.)):
        plate = spec.get('plate', .066)
        rows_ = max(int(round((top - plate - pit) / row)), 1)
        step = (top - plate - pit) / rows_
        h = holes[part]
        order = np.argsort(h[:, 1])
        aside = np.abs(np.arctan2(h[:, 0], (h[:, 2] - AXIS[2]) * (1 if part == 'front' else -1)))[order]
        reach = lambda y: np.minimum(np.interp(y, h[order, 1], aside) - np.radians(9),
                                     np.radians(np.interp(y, [pit, top], [80, wide])))
        for k in range(rows_ + 1):
            last = k == rows_
            y = pit + k * step + (np.linspace(0, plate, 5) if last else np.linspace(0, step * .052 / .036, 3))
            s, n = np.linspace(-1, 1, 25), len(y)
            a = s[None] * reach(y)[:, None]
            up = np.repeat(y[:, None], 25, 1)
            if last:                                              # its upper edge sinks toward the throat
                up = up - spec.get('dip', .016 if part == 'front' else .004) * np.linspace(0, 1, n)[:, None] * (1 - np.abs(s)[None] ** 2.5)
            g = b.at(up, turn + a, lean(n) + (.0016 if last else 0.))
            c = AXIS * [1, 0, 1] + [0, y[n // 2], 0]
            pieces.append((panel(g, c, thick + .0006 * last, lips='all' if last else 'foot', whole=not last), plated(w, g[n // 2]),
                           'plate' if last else 'scales'))
            if last:
                out = unit(g[-1] - c * [1, 0, 1] - g[-1] * [0, 1, 0])
                pieces.append((bead(g[-1] + out * .0006, .0032, out), plated(w, g[-1]), 'rim'))
                if part == 'front' and spec.get('crest', True):
                    i, k_ = np.linspace(.18, .72, 3), slice(3, -3)
                    q = np.stack([g[int(v * 4)] * (1 - v * 4 % 1) + g[min(int(v * 4) + 1, 4)] * (v * 4 % 1) for v in i])[:, k_]
                    q = q + unit(q - c * [1, 0, 1] - q * [0, 1, 0]) * .0016
                    pieces.append((panel(q, c, .0016, lips='all', tuck=0.), plated(w, q[1]), 'crest'))
    for strip in ('scales', 'plate', 'crest', 'rim'):
        some = [(m, r) for m, r, s in pieces if s == strip]
        if some:
            m, rule = joined(some)
            w.piece('Cuirass', m, 'armour', rule, layer='cuirass_' + strip if strip != 'rim' else None, strip=strip)
    # the shoulder straps: from plate to plate, close over the shoulder
    p, t = w.worn('tunic', *[k for k in w.layers if k.startswith('cuirass')])
    trunk = np.zeros(len(p), bool)
    trunk[:] = np.abs(p[:, 0]) < .20
    t = t[trunk[t].all(1)]
    width = spec.get('strap', .044)
    for s in 'lr':
        at = LIMB[s] * spec.get('strap_at', .092)
        turn = np.radians(np.linspace(64, -58, 22))              # from the chest over the top (0) to the back
        c = np.array([at, neck - .13, AXIS[2] - .005])
        d = np.stack([0 * turn, np.cos(turn), np.sin(turn)], -1)
        r = np.nanmax([rays(p, t, c + [q, 0, 0], d, .3, last=True)[0] for q in np.linspace(-.5, .5, 5) * width], 0)
        ok = ~np.isnan(r)
        r = np.interp(np.arange(len(r)), np.flatnonzero(ok), r[ok])
        for _ in range(4):
            r[1:-1] = np.maximum(r[1:-1], (r[:-2] + r[2:]) / 2)
            r[1:-1] = (r[:-2] + 2 * r[1:-1] + r[2:]) / 4
        line = c + d * (r + .0022)[:, None]
        prof, v = gear.strap_profile(width, .0036)
        way = unit(np.gradient(line, axis=0))
        ups = unit(d - way * (d * way).sum(1, keepdims=True))
        m = gear.orient(gear.sweep(line, ups, prof, v), c)
        rule = lambda p_, line=line, n=len(prof): np.tile(w.field.belted(line, w.grip(line, ('tunic',)), .05), (n, 1))
        w.piece('Cuirass', m, 'armour', rule, strip='crest', layer='cuirass_strap_' + s)
        for k in (2, -3):
            stud = gear.place(gear.rivet(.0072, .0036, 9), line[k] + ups[k] * .0044, way[k], ups[k])
            w.piece('Cuirass', stud, 'metal', lambda p_, q=line[k]: np.repeat(w.grip(q[None], ('tunic',)), len(p_), 0))


def tassets(w, spec):
    """Panels of laced scales that hang from the waist over the hips and thighs. at: (from, to) of each in degrees from the front to the
    left, the other side is its mirror; rows, row: how many rows and how much of each shows."""
    rows, row, thick = spec.get('rows', 6), spec.get('row', .035), .0024
    panels = spec.get('at', ((9, 47), (51, 93), (97, 134), (138, 175)))
    top, p, t = WAIST[0] + .020, *w.worn('trousers')
    keep = np.abs(p[:, 0]) < .30
    t = t[keep[t].all(1) & (p[t][..., 1] > .55).all(1) & (p[t][..., 1] < 1.12).all(1)]
    body = w.body.regions
    arm = np.r_[body['arm'] | body['forearm'] | body['hand'], np.zeros(len(p) - len(w.body.design), bool)]
    t = t[~arm[t].any(1)]
    y = np.linspace(top, top - rows * row - .03, 24)
    a = np.linspace(-np.pi, np.pi, 91)
    way = np.stack([np.sin(a), 0 * a, np.cos(a)], -1)
    r = np.array([np.nan_to_num(rays(p, t, AXIS * [1, 0, 1] + [0, h, 0], way, .4, last=True)[0]) for h in y])
    r = np.maximum.accumulate(bulge(r, a), 0)
    for _ in range(6):
        r[1:-1] = np.maximum((r[:-2] + r[2:]) / 2, r[1:-1])
        r[:, :-1] = (np.roll(r[:, :-1], 1, 1) + 2 * r[:, :-1] + np.roll(r[:, :-1], -1, 1)) / 4
        r[:, -1] = r[:, 0]
    pieces, tall = {'scales': [], 'rim': []}, row * .052 / .036
    for s, sg in LIMB.items():
        for a0, a1 in panels:
            for k in range(rows):                                 # from the top down
                foot = top - (k + 1) * row
                ys, turn = foot + np.linspace(0, tall, 3), sg * np.radians(np.linspace(a0, a1, 7))
                far = np.array([np.interp(turn, a, [np.interp(-h, -y, q) for q in r.T]) for h in ys])
                g_r = far + spec.get('gap', .007) + np.linspace(1, 0, 3)[:, None] * (thick + .003)
                g = np.stack([np.sin(turn) * g_r, np.repeat(ys[:, None], 7, 1), AXIS[2] + np.cos(turn) * g_r], -1)
                c = AXIS * [1, 0, 1] + [0, foot, 0]
                mid = g[0, [1, 3, 5]]
                rule = lambda p_, q=mid, k=k: np.repeat(mix(w.field.girth, w.grip(q, ('trousers',)).mean(0),
                                                             smooth01((k + .6) / 2.2))[None], len(p_), 0)
                pieces['scales'].append((panel(g, c, thick, whole=True), rule))
                if k == rows - 1:
                    out = unit((g[0] - c) * [1, 0, 1])
                    pieces['rim'].append((bead(g[0] - out * .0008, .0026, out, sides=4), rule))
    for strip, some in pieces.items():
        m, rule = joined(some)
        w.piece('Tassets', m, 'armour', rule, strip=strip, layer='tassets' if strip == 'scales' else None)


def greaves(w, spec):
    """Shin guards of five splints on a leather backing, held by two straps. start, end: shares of the shin."""
    start, end = spec.get('start', .24), spec.get('end', .80)
    for s in 'lr':
        p, t = w.worn('boot_' + s, 'trousers', skin=False)
        side = p[:, 0] * LIMB[s] > 0
        t = t[side[t].all(1)]
        rule = on('calf_' + s)
        frames = gear.along(w.form, ('calf', 'foot'), s, start, end, 9, [LIMB[s] * .10, 0, 1.])
        turn = np.radians(np.linspace(-94, 94, 17))
        back, g = gear.shell(p, t, frames, turn, np.full(9, .0022) + .003 * np.linspace(1, -1, 9).clip(0) ** 2, .0022, .004)
        w.piece('Greaves', back, 'leather', rule, layer='greave_' + s)
        p, t = w.worn('greave_' + s, skin=False)
        plates = []
        for lo, hi, ridge, lift in ((-20, 20, .0060, .0022), (-54, -24, .002, .0008), (24, 54, .002, .0008), (-88, -58, .002, .0008), (58, 88, .002, .0008)):
            short = abs(lo + hi) / 2 / 90
            fr = gear.along(w.form, ('calf', 'foot'), s, mix(start, end, .02 + .06 * short), mix(start, end, .98 - .10 * short), 8,
                            [LIMB[s] * .10, 0, 1.])
            m, q = splint(p, t, fr, lo, hi, lift, .0026, 5 if ridge > .003 else 4, .74, ridge)
            w.piece('Greaves', m, 'armour', rule, strip='plate')
            plates.append(m)
            for k in (1, -2):
                c = q.shape[1] // 2
                out = unit(q[k, c] - fr[k][0])
                w.piece('Greaves', gear.place(gear.rivet(.0036, .0022, 6), q[k, c] + out * .0004, fr[k][1], out), 'metal', rule)
        plates = gear.join(plates)
        for share in (.17, .78):
            c, axis, _ = gear.along(w.form, ('calf', 'foot'), s, mix(start, end, share), 1, 1, [0, 0, 1.])[0]
            p, t = w.worn('boot_' + s, 'trousers', 'greave_' + s, skin=False)
            t = np.r_[t[(p[t][..., 0] * LIMB[s] > 0).all(1)], plates['t'] + len(p)]      # they lie on the splints
            m, line, ways = gear.belt(np.r_[p, plates['p']], t, c, None, .016, thick=.0026, n=26, gap=.0004, axis=axis)
            w.piece('Greaves', m, 'trim', rule, strip='strap')


def pauldron_rows(form, p, t, side, first='plate', others='scales', rims=True, **shape):
    """The plates of a shoulder: [(mesh, material, strip, middle of its plate)]."""
    a, out = form.j['upperarm_' + side], []
    some = gear.lames(form, p, t, side, **shape)
    for k, (_, g) in enumerate(some):
        g = g[::-1]
        c = mix(a, g[0].mean(0), .5)
        middle, strip = g[len(g) // 2, g.shape[1] // 2], others if k else first
        out.append((panel(g, c, shape.get('thick', .0030), lips='foot' if strip == 'scales' else 'all', whole=strip == 'scales'), 'armour', strip, middle))
        way = unit(g[0] - c)
        if rims and (strip != 'scales' or k == len(some) - 1):
            out.append((bead(g[0] - way * .0006, .0028, way), 'armour', 'rim', middle))
        if strip != 'scales':
            for i in (1, g.shape[1] // 2, -2):
                at = mix(g[0, i], g[1, i], .75)
                out.append((gear.place(gear.rivet(.0050, .0028, 7), at + way[i] * .0002, g[0, i] - g[1, i], way[i]), 'metal', None, middle))
    return out


def sode(w, spec):
    """Large shoulder guards of laced scales under a solid top plate."""
    shape = {'count': 5, 'start': -.040, 'long': .050, 'lap': .015, 'spread': 60, 'gap': .005, 'thick': .0028, 'columns': 13, 'rows': 4, 'dip': .010,
             'flare': .003, **spec}
    for s in 'lr':
        for k, (m, material, strip, middle) in enumerate(pauldron_rows(w.form, *w.worn(), s, **shape)):
            rule = lambda p, q=middle: np.repeat(w.grip(q[None]), len(p), 0)
            w.piece('ShoulderGuard', m, material, rule, layer=f'guard_{s}{k}' if strip in ('plate', 'scales') else None,
                    **({'strip': strip} if strip else {}))


# ------------------------------------------------------------------------------------------------ arms: shared by the outfit and the gear

def sleeve_of_mail(p, t, form, side, start, end, gap=.0050, columns=20):
    """A tube of chain mail around the forearm; its picture goes to and fro from ring to ring."""
    a, b = form.j['lowerarm_' + side], form.j['hand_' + side]
    rows = int(round(np.linalg.norm(b - a) * (end - start) / .024)) + 1
    turn = np.linspace(0, 2 * np.pi, columns, endpoint=False)
    lift = gap + .0022 * np.abs(np.linspace(-1, 1, rows)) ** 6
    _, g = gear.shell(p, t, gear.along(form, ('lowerarm', 'hand'), side, start, end, rows), turn, lift, .002, reach=.12, closed=True)
    c = np.repeat(np.array([f[0] for f in gear.along(form, ('lowerarm', 'hand'), side, start, end, rows)])[:, None], columns + 1, 1)
    m = panel(g, c, .0024, True, lips='all', v=(0, 0), tuck=.004)
    along = (m['p'] - a) @ unit(b - a) / np.linalg.norm(b - a)
    k = np.clip((along - start) / (end - start), 0, 1) * (rows - 1)
    m['uv'][:, 1] = np.abs((k + 1) % 2 - 1)
    return m, g


def hand_plate(form, p, t, side, lames=1, spread=50, lift=.0022, thick=.0022, reach=(.10, .93)):
    """Plates over the back of the hand, from the wrist to the knuckles: [mesh], and the grid of the last."""
    axis, way, long = dorsal(form, side)
    a = form.j['hand_' + side]
    out, ends = [], np.linspace(*reach, lames + 1)
    for k in range(lames):
        s = np.linspace(ends[k], ends[k + 1] + (.10 if k < lames - 1 else 0), 5)
        frames = [(a + axis * long * x - way * .004, axis, way) for x in s]
        wide = np.radians(np.linspace(-spread, spread, 7))
        _, g = gear.shell(p, t, frames, wide, np.full(5, lift + (lames - 1 - k) * (thick + .0008)), thick, reach=.08)
        across = np.linspace(-1, 1, 5)
        mid = g[:, 3:4]
        g = mid + (g - mid) * (1 - .16 * np.abs(across) ** 3)[:, None, None]
        out.append(panel(g[::-1], np.repeat(np.array([f[0] for f in frames])[::-1, None], 7, 1), thick, lips='all', tuck=.002))
    return out, g


def finger_plates(form, p, t, side, thick=.0008, lift=-.0001, bones=(1, 2)):
    """Small plates on the backs of the fingers, one to each bone: [(mesh, bone)]."""
    _, way, _ = dorsal(form, side)
    out = []
    for f in FINGERS:
        for k in bones:
            a, b = (form.j[f'{f}_0{n}_{side}'] for n in (k, k + 1))
            axis = unit(b - a)
            up = unit(way - axis * (way @ axis))
            frames = [(mix(a, b, s), axis, up) for s in ((.10, .5, 1.0) if k == 1 else (.14, .5, .92))]
            _, g = gear.shell(p, t, frames, np.radians(np.linspace(-46, 46, 5)), np.full(3, lift), thick, reach=.018)
            out.append((panel(g[::-1], np.repeat(np.array([q[0] for q in frames])[::-1, None], 5, 1), thick, lips='all', tuck=0.),
                        f'{f}_0{k}_{side}'))
    return out


def kote_plates(form, p, t, side, start, end):
    """Five splints down the outside of the forearm, over a sleeve of mail: [(mesh, material, strip)]."""
    out = []
    for k, (lo, hi) in enumerate(((-17, 17), (-49, -21), (21, 49), (-80, -53), (53, 80))):
        short = 0 if k == 0 else .03 if k < 3 else .07
        frames = gear.along(form, ('lowerarm', 'hand'), side, start + short, end - short, 7)
        m, g = splint(p, t, frames, lo, hi, .0010 + .0008 * (k == 0), .0024, 4, .72, .0022 if k == 0 else .0012)
        out.append((m, 'armour', 'crest' if k == 0 else 'plate'))
        for i in (1, -2) if k else (0, -1):
            at = (g[i, 1] + g[i, 2]) / 2
            if k:
                way = unit(at - frames[i][0])
                out.append((gear.place(gear.rivet(.0028, .0018, 6), at + way * .0002, frames[i][1], way), 'metal', None))
    return out


def kote(w, spec):
    """The forearms of the samurai outfit: mail, splints and a plate on the back of the hand, over the gloves (mitts)."""
    start, end = spec.get('start', .36), spec.get('end', .96)
    w.snug = start
    for s in 'lr':
        rule = on('lowerarm_' + s)
        m, _ = sleeve_of_mail(*w.skin, w.form, s, start, end)
        w.piece('Bracers', m, 'armour', rule, layer='bracer_' + s, strip='mail')
        w.weights['bracer_' + s] = rule(m['p'])
        for m, material, strip in kote_plates(w.form, *w.worn('bracer_' + s, skin=False), s, start + .04, end - .02):
            w.piece('Plates', m, material, rule, **({'strip': strip} if strip else {}))
        for share in (.12, .90):
            c, axis, _ = gear.along(w.form, ('lowerarm', 'hand'), s, mix(start, end, share), 1, 1)[0]
            b, _, _ = gear.belt(*w.worn('bracer_' + s, skin=False), c, None, .012, thick=.0060, n=18, axis=axis)
            w.piece('Plates', b, 'trim', rule, strip='strap')
        for m in hand_plate(w.form, *w.worn('mitt_' + s), s)[0]:
            w.piece('Plates', m, 'armour', on('hand_' + s), strip='crest')


# ------------------------------------------------------------------------------------------------ gear that goes over any outfit

class Fitted:
    """A fighter who is dressed already. meshes: {name of a part: [(p, t, weights (points, 78))]} in the design pose."""

    def __init__(self, body, meshes, start, clear, hooded):
        self.body, self.form, self.meshes = body, cut.Form(body), meshes
        self.field = Field(self.form, WAIST)
        self.start, self.clear, self.hooded = start, clear, hooded      # where the sleeves end in the bracers; from where on nothing hangs over them
        t = body.tris
        self.skin = (body.design, t[~body.regions['head'][t].any(1)])
        self.pieces = []

    def worn(self, *names, skin=True, without=()):
        """The named parts (all if none are named) and the skin, as one mesh."""
        some = [self.skin] if skin else []
        some += [(p, t) for n, q in self.meshes.items() if (not names or n in names) and n not in without for p, t, _ in q]
        k = np.r_[0, np.cumsum([len(p) for p, _ in some])]
        return np.concatenate([p for p, _ in some]), np.concatenate([t + a for (_, t), a in zip(some, k)])

    def grip(self, points, *names):
        some = [q for n in names for q in self.meshes.get(n, ())]
        if not some:                                              # nothing but skin there
            return self.field.near(points, 'trunk')
        k = np.r_[0, np.cumsum([len(p) for p, _, _ in some])]
        p, w = np.concatenate([q[0] for q in some]), np.concatenate([q[2] for q in some])
        t = np.concatenate([q[1] + a for q, a in zip(some, k)])
        i, share, _ = nearest(p, t, points, 1.)
        return (w[t[i]] * share[..., None]).sum(1)

    def reach(self, points, name):
        """How far points are from a part."""
        return np.min([nearest(p, t, points, 1.)[2] for p, t, _ in self.meshes[name]], 0)

    def piece(self, name, mesh, material, rule, strip=None, **more):
        """A finished piece; rule: its points -> their weights, or the weights."""
        w65 = rule(mesh['p']) if callable(rule) else rule
        self.pieces.append(dict(mesh, name=name, material=material, w65=w65, **({'strip': strip} if strip else {}), **more))

    def wear(self, name, p, t, w):
        """Something of this gear that more of it will lie on."""
        self.meshes.setdefault(name, []).append((p, t, w))


def forged(f):
    """Heavy gauntlets: a leather sleeve, three plates around the forearm with rolled edges, the upper one flaring out, jointed plates on
    the back of the hand, a bar over the knuckles and plates on the fingers."""
    for s in 'lr':
        rule, end = on('lowerarm_' + s), .965
        glove, w = gear.palm(f.body, s, .0026)
        f.piece('HandWraps', glove, 'leather', w)
        f.wear('glove_' + s, glove['p'], glove['t'], w)
        m, g = gear.bracer(f.form, *f.skin, s, max(f.start + .08, f.clear), end, gap=.0062)
        f.piece('Bracers', m, 'leather', rule, dark=.8)
        f.wear('tube_' + s, m['p'], m['t'], rule(m['p']))
        p, t = f.worn('tube_' + s, skin=False)
        first = max(f.start + .12, f.clear + .06)                       # the elbow end presses against the ribs when the arms are crossed
        many = 3 if first < .5 else 2
        long = (end - .01 - first) / many
        for k in range(many):                                     # from the elbow to the wrist, each over the next one
            s_ = first + k * long + np.linspace(0, long + (.05 if k < many - 1 else 0), 5)
            bell = .010 * (1 - np.linspace(0, 1, 5)) ** 2 if k == 0 and f.clear <= f.start else np.zeros(5)
            lift = .0012 + (many - 1 - k) * .0022 + .0016 * np.linspace(0, 1, 5) ** 3
            frames = gear.along(f.form, ('lowerarm', 'hand'), s, s_, None, 0)
            turn = np.radians(np.linspace(-98, 98, 17) if k else np.linspace(-72, 72, 17))
            lift = lift[:, None] + bell[:, None] * smooth01((np.radians(75) - np.abs(turn)) / .7)      # it flares on the outside only
            _, g = gear.shell(p, t, frames, turn, lift, .0028, reach=.12)
            c = np.repeat(np.array([q[0] for q in frames])[::-1, None], 17, 1)
            f.piece('Plates', panel(g[::-1], c, .0028, lips='all'), 'armour', rule, 'plate')
            for line, at in ((g[0], 0),) if k == 0 else ():
                way = unit(line - frames[at][0])
                f.piece('Plates', bead(line, .0034, way), 'armour', rule, 'rim')
            way = unit(g[-1] - frames[-1][0])
            f.piece('Plates', bead(g[-1], .0026, way), 'armour', rule, 'rim')
            for i in (2, 8, -3):
                at = mix(g[-1, i], g[-2, i], .8)
                f.piece('Plates', gear.place(gear.rivet(.0036, .0024, 6), at + way[i] * .0004, frames[-1][1], way[i]), 'metal', rule)
        p, t = f.worn('glove_' + s)
        plates, g = hand_plate(f.form, p, t, s, 2, 54, .0024, .0024)
        for m in plates:
            f.piece('Plates', m, 'armour', on('hand_' + s), 'crest' if m is plates[-1] else 'plate')
        way = dorsal(f.form, s)[1]
        f.piece('Plates', bead(g[-1] + way * .0014, .0040, way, sides=6), 'armour', on('hand_' + s), 'rim')
        for m, bone in finger_plates(f.form, *f.skin, s):
            f.piece('Plates', m, 'armour', on(bone), 'plate')


def bracers(f):
    """Samurai kote: a sleeve of mail with splints, laced below, and a plate on the back of the hand over a cloth glove."""
    for s in 'lr':
        rule, end = on('lowerarm_' + s), .96
        glove, w = gear.palm(f.body, s, .0026)
        f.piece('HandWraps', glove, 'wrap', w)
        f.wear('glove_' + s, glove['p'], glove['t'], w)
        m, _ = sleeve_of_mail(*f.skin, f.form, s, f.start, end)
        f.piece('Bracers', m, 'armour', rule, 'mail')
        f.wear('tube_' + s, m['p'], m['t'], rule(m['p']))
        p, t = f.worn('tube_' + s, skin=False)
        for m, material, strip in kote_plates(f.form, p, t, s, f.start + .04, end - .02):
            f.piece('Plates', m, material, rule, strip)
        for share in (.10, .36, .64, .91):                        # cords instead of buckled straps
            c, axis, _ = gear.along(f.form, ('lowerarm', 'hand'), s, mix(f.start, end, share), 1, 1)[0]
            line, ways = gear.girdle(p, t, c, axis, [0, 0, 1], .008, .0046, 20)
            f.piece('Plates', bead(line, .0022, ways, True), 'armour', rule, 'cord')
        for m in hand_plate(f.form, *f.worn('glove_' + s), s, 1, 52)[0]:
            f.piece('Plates', m, 'armour', on('hand_' + s), 'crest')


def wraps(f):
    """Cloth wound around the forearms and twice around the hands."""
    for s in 'lr':
        a, b = f.form.j['lowerarm_' + s], f.form.j['hand_' + s]
        wide = .030
        first = f.start + wide / 2 / np.linalg.norm(b - a)
        m = gear.wraps(f.form, *f.skin, s, first, .985, max(int(round((.985 - first) * 14)), 6), wide, seed=9)
        f.piece('Wraps', m, 'wrap', f.field.near(m['p'], 'arm_' + s))
        glove, w = gear.palm(f.body, s, .0030, 300)
        f.piece('HandWraps', glove, 'wrap', w)
        axis, way, long = dorsal(f.form, s)
        hand = f.body.design, f.body.tris[(f.body.full_weights[:, [N[q] for q in N if q.startswith('thumb')]].sum(1) < .3)[f.body.tris].all(1)]
        for k, (share, lean) in enumerate(((.34, .30), (.66, -.22))):
            ax = unit(axis + lean * unit(np.cross(axis, way)))
            line, ways = gear.girdle(*hand, f.form.j['hand_' + s] + axis * long * share, ax, way, .020, .0052 + .0014 * k, 20)
            prof = np.array([[-.012, 0], [-.0122, .0016], [.0122, .0014], [.012, 0]])
            m = gear.orient(gear.sweep(line, ways, prof, prof[:, 0], closed=True), line.mean(0))
            f.piece('HandWraps', m, 'wrap', f.grip_hand(m['p'], s))


def grip_hand(self, p, side):
    """The hand without its fingers."""
    w = self.field.near(p, 'arm_' + side, firm=True)
    keep = np.zeros(w.shape[1])
    keep[[N['hand_' + side], N['lowerarm_' + side]]] = 1
    w = w * keep
    w[:, N['hand_' + side]] += 1e-4
    return w / w.sum(1, keepdims=True)


Fitted.grip_hand = grip_hand


def face_rays(f, y, turn, hair=False):
    """How far the head reaches from its upright middle line, at heights y and angles from the front (the same shape)."""
    m = f.body.landmarks
    c = np.stack([0 * y, y, np.full(y.shape, m['ear_l'][2] + .012)], -1)
    d = np.stack([np.sin(turn), 0 * turn, np.cos(turn)], -1)
    head = f.body.tris[f.body.regions['head'][f.body.tris].all(1)]
    return c, d, rays(f.body.design, head, c, d, .25, last=True)[0]


def menpo(f):
    """A half mask from the bridge of the nose to below the chin: nose, cheeks, a moustache ridge and a grim mouth in lacquered iron."""
    m = f.body.landmarks
    eye, chin = m['eye_l'][1], m['chin'][1]
    rows, columns = 25, 41
    face = eye - chin
    turn = np.radians(np.linspace(-84, 84, columns))
    k = np.abs(np.degrees(turn))
    top = np.interp(k, [0, 7, 15, 28, 45, 66, 84], eye - face * np.array([.10, .16, .29, .31, .27, .24, .24]))
    low = np.interp(k, [0, 16, 34, 58, 84], chin + face * np.array([.05, .06, .14, .26, .42] if f.hooded else [-.03, -.01, .08, .22, .40]))
    v = np.linspace(0, 1, rows)[:, None]
    y = mix(low[None], top[None], v)
    c, d, r = face_rays(f, y, np.repeat(turn[None], rows, 0))
    for row in r.T:
        ok = ~np.isnan(row)
        row[:] = np.interp(np.arange(rows), np.flatnonzero(ok), row[ok]) if ok.any() else np.nan
    r = np.where(np.isnan(r), np.nanmedian(r), r)
    skin = r.copy()
    for _ in range(10):                                           # lips and nostrils do not show
        q = np.pad(r, 1, mode='edge')
        r = np.maximum((q[:-2, 1:-1] + q[2:, 1:-1] + q[1:-1, :-2] + q[1:-1, 2:]) / 4, skin - .001) * .6 + r * .4
    up = (y - chin) / face                                        # 0 chin .. 1 eyes
    a = k[None] / 84
    bump = lambda x, wide: np.exp(-(x / wide) ** 2)
    mouth = .355 - .55 * a ** 1.5                                 # its corners hang
    inside = smooth01((.36 - a) / .10)
    slot = bump(up - mouth, .040) * inside
    relief = (.0052 * bump(up - mouth - .105 + .10 * a, .050) * smooth01((.52 - a) / .15)            # moustache
              + .0040 * bump(up - mouth + .085, .038) * inside - .0060 * slot                          # under lip, the open mouth
              + .0045 * bump(up - .60 - .10 * a, .10) * bump(a - .42, .16)                             # cheekbone
              + .0026 * bump(np.sin((up * 1.1 + a * .9) * 15), .45) * smooth01((a - .44) / .1) * smooth01((.62 - up) / .1)    # furrows
              + .0040 * bump(up - .06, .07) * bump(a, .16))                                            # chin
    g = c + d * (r + .0064 + relief)[..., None]
    mesh = panel(g, c, .0024, lips='all', tuck=.003)
    rule = on('Head')
    near = np.linalg.norm(mesh['p'][:, None] - g.reshape(-1, 3)[None], axis=2).argmin(1)
    dim = {'dark': .5} if f.hooded else {}                        # the shadow that the hood throws on the face
    f.piece('Mask', mesh, 'armour', rule, 'plate', **dim, shade=(1 - .88 * slot ** .8).ravel()[near])
    for line, back in ((g[-1], c[-1]), (g[0], c[0])):
        way = unit(line - back)
        f.piece('Mask', bead(line - way * .0006, .0024, way), 'armour', rule, 'rim', **dim)
    # the cord that holds it, around the back of the head under everything else
    for share in (.62,):
        side = g[int(share * rows)]
        a0, a1 = np.radians(82), np.radians(278)
        t = np.linspace(a0, a1, 22)
        at = np.full(22, side[-1, 1]) + .010 * np.sin(np.linspace(0, np.pi, 22))
        c_, d_, r_ = face_rays(f, at, t)
        hair = f.head_rays(c_, d_)
        r_ = np.fmax(np.nan_to_num(r_), np.minimum(np.nan_to_num(hair), np.nan_to_num(r_) + .012))
        r_ = np.where(r_ < .03, np.median(r_), r_)
        for _ in range(4):
            r_[1:-1] = np.maximum(r_[1:-1], (r_[:-2] + r_[2:]) / 2)
        line = c_ + d_ * (r_ + .003)[:, None]
        line[0], line[-1] = side[-1], side[0]
        f.piece('Mask', bead(line, .0024, d_), 'armour', rule, 'cord')


def head_rays(self, c, d):
    """How far the hair reaches."""
    some = self.meshes.get('Hair', ())
    if not some:
        return np.full(len(c), np.nan)
    p, t = np.concatenate([q[0] for q in some]), np.concatenate([q[1] + a for q, a in zip(some, np.r_[0, np.cumsum([len(q[0]) for q in some])])])
    return rays(p, t, c, d, .25, last=True)[0]


Fitted.head_rays = head_rays


def headband(f):
    """A band of cloth around the brow with a plate that carries the sign of the element; knotted behind, with two loose ends."""
    m = f.body.landmarks
    n, wide = 56, .034
    turn = np.linspace(0, 2 * np.pi, n, endpoint=False)
    y = m['eye_l'][1] + .052 - .020 * (1 - np.cos(turn)) / 2
    r = []
    for h in np.linspace(-.5, .5, 5) * wide:
        c, d, skin = face_rays(f, y + h, turn)
        skin = np.where(np.isnan(skin), np.nanmedian(skin), skin)
        r.append(np.maximum(skin, np.minimum(np.nan_to_num(f.head_rays(c, d)), skin + .011)))
    r = bulge(np.max(r, 0)[None], turn)[0]
    for _ in range(3):
        r = (np.roll(r, 1) + 2 * r + np.roll(r, -1)) / 4
    c, d, _ = face_rays(f, y, turn)
    line, rule = c + d * (r + .0016)[:, None], on('Head')
    prof = np.array([[-wide / 2, 0], [-wide / 2 - .0004, .0016], [-wide / 5, .0030], [wide / 8, .0020], [wide / 2 + .0004, .0018], [wide / 2, 0]])
    f.piece('Headband', gear.orient(gear.sweep(line, d, prof, prof[:, 0], closed=True), c.mean(0)), 'wrap', rule)
    k = np.r_[np.arange(-7, 8)]                                   # the plate on the brow
    tall = np.linspace(-.5, .5, 4)[:, None] * (.031 * (1 - .22 * np.abs(np.linspace(-1, 1, 15)) ** 3))[None]
    g = (line + d * .0042)[k][None] + np.array([0, 1., 0]) * tall[..., None]
    f.piece('Headband', panel(g, np.repeat(c[k][None], 4, 0), .0022, lips='all', tuck=.002), 'armour', rule, 'crest')
    for i in (0, -1):
        at, way = (line + d * .0050)[k[i] + (1 if i == 0 else -1)], d[k[i]]
        f.piece('Headband', gear.place(gear.rivet(.0034, .0020, 7), at, [0, 1., 0], way), 'metal', rule)
    if f.hooded:
        return                                                    # under a hood there is no room for a knot
    back = line[n // 2]
    f.piece('Headband', gear.place(gear.blob((.026, .022, .016)), back + [0, 0, -.006], [1, 0, 0], [0, 0, -1.]), 'wrap', rule)
    for sg, long in ((1, .17), (-1, .14)):                        # the ends lie down the back of the head, clear of the neck
        s = np.linspace(0, 1, 9)
        q = back + np.c_[sg * (.004 + .026 * s), -.004 - long * s, -.012 - .020 * np.sin(np.pi * .6 * s)]
        side = unit(np.c_[np.ones(9), .25 * sg * s, .35 * sg * np.sin(3 * s)])
        w = .024 * np.interp(s, [0, .2, 1], [.5, .9, 1.])
        g = q[:, None] + side[:, None] * (w[:, None] * np.linspace(-.5, .5, 4))[..., None]
        u = np.stack(np.broadcast_arrays((s * long)[:, None], np.linspace(0, .024, 4)[None]), -1)
        f.piece('Headband', gear.orient(gear.grid_mesh(g, u), np.array([0, g[..., 1].mean(), 0.])), 'wrap', rule)


def pauldrons(f):
    """Heavy shoulders: a domed cap with the sign of the element and three broad plates below it, all with rolled edges."""
    for s in 'lr':
        # over a robe they end behind the ridge of the shoulder: the landing roll goes over that spot
        size = dict(long=.052, back=10) if 'Coat' in f.meshes else dict(long=.060, back=46)
        shape = dict(count=4, start=-.050, lap=.017, spread=70, **size, gap=.0030, thick=.0018, step=.0008, columns=15, rows=5, dip=.012, flare=.003)
        p, t = f.worn(without=('ShoulderGuard', 'Bracers', 'Plates', 'HandWraps', 'Wraps'))
        for m, material, strip, middle in pauldron_rows(f.form, p, t, s, 'plate', 'plate', **shape):
            f.piece('ShoulderGuard', m, material, stiff(f.grip(middle[None], 'Tunic', 'Coat', 'Hood')), strip)


def cape(f):
    """A cloak on the back, held by two round clasps and a cord over the chest."""
    rows, columns, hem = 34, 33, .50
    neck, field = f.form.j['neck_01'], f.field
    p, t = f.worn(without=('Hair', 'SashEnds', 'Bracers', 'Plates', 'HandWraps', 'Wraps') if not f.hooded
                  else ('Hair', 'SashEnds', 'Bracers', 'Plates', 'HandWraps', 'Wraps'))
    arm = np.abs(p[:, 0]) > .215
    t = t[~arm[t].any(1)]
    if f.hooded:                                                  # over the mantle, below the hood itself
        high = p[:, 1] > neck[1] - .005
        t = t[~high[t].any(1)]
    k = np.linspace(-1, 1, columns)
    x0 = .150 * np.sign(k) * np.abs(k) ** .9
    g = np.zeros((rows, columns, 3))
    c = np.array([0, neck[1] - .13, -.02])
    tops = 9
    behind = -40 if f.hooded else -14                             # below a hood it begins where the hood lies on the shoulders
    lead = mix(behind, 4 if f.hooded else 26, smooth01((np.abs(x0) - (.095 if f.hooded else .06)) / .05))       # over the shoulder first: degrees before the ridge where it begins
    turn = np.radians(np.linspace(lead, np.full(columns, -72.), tops))
    d = np.stack([0 * turn, np.cos(turn), np.sin(turn)], -1)
    at = c + np.stack([x0, 0 * x0, 0 * x0], -1)
    far = np.stack([rays(p, t, at[None] + [q, 0, 0], d, .4, last=True)[0] for q in (-.012, 0, .012)])
    r = np.where(np.isnan(far).all(0), np.nan, np.fmax.reduce(far, 0))
    for i in range(columns):
        ok = ~np.isnan(r[:, i])
        r[:, i] = np.interp(np.arange(tops), np.flatnonzero(ok), r[ok, i])
    g[:tops] = at[None] + d * (r + (.010 if 'Hood' not in f.meshes else .018 if f.hooded else .020))[..., None]
    y = np.linspace(0, 1, rows - tops + 1)[1:]
    start = g[tops - 1]
    down = mix(start[None, :, 1], hem, y[:, None])
    flare = 1 + .42 * y[:, None]
    wide, room = np.linspace(-.03, .03, 5), .034 if 'Coat' in f.meshes else .016      # a robe's skirt swings below it
    q = np.stack(np.broadcast_arrays((x0[None] * flare)[..., None] + wide, down[..., None], 0.), -1)
    back = np.fmax.reduce(np.nan_to_num(rays(p, t, q, np.array([0, 0, -1.]), .4, last=True)[0]), 2)
    g[tops:, :, 2] = np.minimum.accumulate(np.minimum(-back - .012 - room * smooth01((WAIST[0] - down) / .3), start[None, :, 2]), 0)
    g[tops:, :, 0], g[tops:, :, 1] = x0[None] * flare, down
    for _ in range(14):                                           # it falls evenly, and hangs in hollows
        q = g[1:-1].copy()
        q = (g[:-2] + g[2:]) / 2
        z = np.minimum(q[..., 2], g[1:-1, :, 2])
        g[1:-1, :, 2] = np.where(np.arange(1, rows - 1)[:, None] >= tops - 2, z, g[1:-1, :, 2])
        g[tops - 2:, 1:-1, 2] = np.minimum(g[tops - 2:, 1:-1, 2], (g[tops - 2:, :-2, 2] + g[tops - 2:, 2:, 2]) / 2) * .5 + g[tops - 2:, 1:-1, 2] * .5
    g[:tops] = (g[:tops] + (np.concatenate([g[:tops, :1], g[:tops, :-1]], 1) + np.concatenate([g[:tops, 1:], g[:tops, -1:]], 1)) / 2) / 2
    fall = smooth01(np.linspace(-.12, 1, rows))[:, None]
    g[..., 2] -= fall * (.020 + .015 * cut.waves(columns, 5, 3) + .006 * cut.waves(columns, 9, 8))[None]
    g[..., 0] += fall * .010 * cut.waves(columns, 5, 5)[None]
    g[-1, :, 1] += .006 * cut.waves(columns, 4, 2)

    def rule(q):
        w = field.near(q, 'trunk')
        w[:, ARMS] *= .35
        w /= w.sum(1, keepdims=True)
        if 'Hood' in f.meshes:                                    # on a hood it goes with the hood, but not with the head
            own, far = f.grip(q, 'Hood'), f.reach(q, 'Hood')
            own[:, [N['Head'], N['neck_01']] if f.hooded else [N['Head']]] = 0
            own += 1e-6 * w
            own /= own.sum(1, keepdims=True)
            w = mix(own, w, smooth01((far - .03) / .05)[:, None])
        low = field.hanging(q * [.55, 1, 1], swing=.06, seam=.16)      # both sides swing nearly as one
        for a in 'lr':                                            # a bent knee pushes it only a little: more would roll up its corners
            calf = (.35 if 'Coat' in f.meshes else .7) * low[:, N['calf_' + a]]
            low[:, N['calf_' + a]] -= calf
            low[:, N['thigh_' + a]] += calf
        return mix(field.belted(q, w, .10), low, smooth01((WAIST[0] + .03 - q[:, 1]) / .08)[:, None])

    trim = 3                                                      # columns of the border, and rows of the one along the hem
    away = np.broadcast_to([0, 1.1, .1], g.shape) * [0, 0, 1] + g * [1, 1, 0]
    whole = gear.orient(gear.grid_mesh(g, np.stack([np.cumsum(np.r_[0, np.linalg.norm(np.diff(g.mean(0), axis=0), axis=1)])[None].repeat(rows, 0),
                                                    -np.cumsum(np.r_[0, np.linalg.norm(np.diff(g.mean(1), axis=0), axis=1)])[:, None].repeat(columns, 1)], -1)),
                        away.reshape(-1, 3))
    m = finish_edges({**whole, 'id': np.arange(rows * columns)}, None, .0022, .012)
    m.pop('id')
    f.piece('Cape', m, 'wrap', rule)
    edge = lambda line, inner: np.stack([line + (inner - line) * (q * .024 / np.linalg.norm(inner - line, axis=1).clip(1e-6))[:, None] for q in (0., .5, 1.)])
    n = whole['n'].reshape(g.shape)
    for line, inner, normal in ((g[:, 0], g[:, 2], n[:, 0]), (g[:, -1], g[:, -3], n[:, -1]), (g[-1], g[-3], n[-1])):
        for sg in (1,):
            q = edge(line, inner) + normal[None] * .0016 * sg
            s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(q[1], axis=0), axis=1))]
            b = gear.grid_mesh(q, np.stack(np.broadcast_arrays(s[None], np.linspace(0, 1, 3)[:, None]), -1))
            if (b['n'] * np.tile(normal, (3, 1))).sum() < 0:
                b = {**b, 't': b['t'][:, ::-1], 'n': -b['n']}
            f.piece('Cape', b, 'trim', rule, 'edge')
    ends = []
    for i, sg in ((0, -1), (-1, 1)):                              # clasps at the front corners
        at, out = g[0, i], unit(np.array([sg * .15, .45, 1.]))
        grip = stiff(rule(at[None]))
        f.piece('Cape', gear.place({**(b := gear.medallion(.021, .006, 14)), 'p': b['p'] + [0, .021, 0]}, at + out * .002, [1., 0, 0], out), 'metal', grip)
        ends.append(at)
    s = np.linspace(0, 1, 19)
    q = mix(ends[0], ends[1], s[:, None]) - np.array([0, 1, 0]) * (.055 * (1 - (2 * s - 1) ** 2))[:, None]
    z = [np.nan_to_num(rays(p, t, q * [1, 1, 0] + [0, h, 0], np.array([0, 0, 1.]), .4, last=True)[0]) for h in (-.008, 0, .008)]
    q[:, 2] = np.maximum(q[:, 2], np.max(z, 0) + .006)
    q[1:-1] = (q[:-2] + 2 * q[1:-1] + q[2:]) / 4
    f.piece('Cape', bead(q, .0034, np.array([0, 0, 1.])), 'armour', rule, 'cord')


# id: (slot, title, what it takes the place of, function)
GEAR = {'forged': ('arms', 'Forged gauntlets', ('Bracers', 'Plates', 'HandWraps', 'Wraps'), forged),
        'kote': ('arms', 'Samurai kote', ('Bracers', 'Plates', 'HandWraps', 'Wraps'), bracers),
        'wraps': ('arms', 'Martial wraps', ('Bracers', 'Plates', 'HandWraps', 'Wraps'), wraps),
        'menpo': ('face', 'Menpo war mask', (), menpo),
        'headband': ('head', 'Battle headband', (), headband),
        'pauldrons': ('shoulders', 'Heavy pauldrons', ('ShoulderGuard',), pauldrons),
        'cape': ('back', 'Shoulder cape', (), cape)}
