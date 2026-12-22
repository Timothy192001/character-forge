"""The workshop: cuts, drapes and finishes the clothes of a fighter, and keeps the result in cache/<name>.npz.

    python bending/source/fighters/garments_sew.py stone earth ...

Needs a C compiler (see garments_cloth.py). Everything is made in the design pose, from the skin outward: boots, trousers, tunic, wraps,
coat, belt, hood and mantle, strap, guards. Each layer lies on the ones before it. What is hidden for good under another layer is cut
away, the rest is thinned out, gets folded hems and raised trims. garments.py turns the cache into the fighter's parts.
"""
import json
import os
import sys
import time

import numpy as np

import garments_cut as cut
import garments_gear as gear
from garments_cloth import Fabric, border, daylight, drape, nearest, rays, thin_out
from garments_cut import mix, smooth01, unit
from garments_weights import Field
from glb_pack import whole
from parts import top_four, vertex_normals

HERE = os.path.dirname(os.path.abspath(__file__))
CACHE = os.path.join(HERE, 'cache')
WOOL = Fabric(limp=5e-5, thick=.004, apart=.007)
LINEN = Fabric(limp=1e-4, thick=.0035, apart=.006)
COTTON = Fabric(limp=2e-4, thick=.0035, apart=.0055)
AXIS = np.array([0, 1.08, -.02])                                  # the middle of the waist
WAIST = 1.035, 1.122                                              # the sash lies here and holds everything below it
FABRICS = dict(wool=WOOL, felt=WOOL, linen=LINEN, twill=LINEN, cotton=COTTON, gauze=COTTON)


# ------------------------------------------------------------------------------------------------ finishing

def tagged(c):
    """Triangles of a cut with a tag: panel number * 8 + trim * 2 + (0 for the first half of its columns, 1 for the second)."""
    t, tag = [], []
    for n, a in enumerate(c.panels.values()):
        i = a['ids']
        q = np.stack([i[:-1, :-1], i[:-1, 1:], i[1:, 1:], i[1:, :-1]], -1).reshape(-1, 4)
        q = q[:, ::-1] if a['flip'] else q
        half = np.broadcast_to(np.arange(i.shape[1] - 1) >= (i.shape[1] - 1) // 2, a['trim'].shape)
        k = (n * 8 + a['trim'] * 2 + half).ravel()
        t += [q[:, [0, 1, 2]], q[:, [0, 2, 3]]]
        tag += [k, k]
    t, tag = np.concatenate(t), np.concatenate(tag)
    ok = (t[:, 0] != t[:, 1]) & (t[:, 1] != t[:, 2]) & (t[:, 0] != t[:, 2])
    return t[ok], tag[ok]


def corner_uv(c):
    """Places on the cut (metres), and on the trims, for every (panel half, point): a tube has two for the points of its seam."""
    cloth, trim = np.full((2, 2 * len(c.panels), c.count, 2), np.nan)
    for k, a in enumerate(c.panels.values()):
        i = a['ids']
        for h, order in enumerate((slice(None, None, -1), slice(None))):         # the later one wins: first column, last column
            cloth[2 * k + h][i[:, order].ravel()] = a['uv'][:, order].reshape(-1, 2)
            trim[2 * k + h][i[:, order].ravel()] = a['trim_uv'][:, order].reshape(-1, 2)
    return cloth, trim


def pairs(e, count):
    e = np.sort(e, 1).astype(np.int64)
    return e[:, 0] * count + e[:, 1]


def tailor(c, x, goal, trims=(), keep=None, care=None, thick=.0035, tuck=0., longest=.055, raised=.0022):
    """The finished pieces {trim or 0: mesh}: thinned out, with the soft shading of the fine cloth, places on the cut in metres, folded
    hems along the open edges and raised trims. keep (points,) bool: what stays. tuck: how far a hem is folded back inside."""
    t, tag = tagged(c)
    n = vertex_normals(x, t)
    whole = border(t)
    if keep is not None:
        ok = keep[t].any(1)
        t, tag = t[ok], tag[ok]
    lines = {**c.lines, 'rim': np.unique(border(t))}
    ids, t, tag = thin_out(x, t, tag, lines, goal, care, longest)
    old = ids[t]                                                  # numbers in the cut
    kind = tag // 2 % 4
    kind[~np.isin(kind, trims)] = 0
    cloth, trim = corner_uv(c)
    row = tag // 8 * 2 + tag % 2
    uv = np.where((kind > 0)[:, None, None], trim[row[:, None], old], cloth[row[:, None], old])
    lost = np.isnan(uv[..., 0])                                   # a corner that moved in from the neighbouring panel
    if lost.any():
        uv[lost] = np.broadcast_to(np.nanmean(uv, axis=1)[:, None], uv.shape)[lost]
    edge = np.zeros(c.count, bool)
    edge[np.unique(whole)] = True
    out = {}
    for k in np.unique(kind):
        a, b = old[kind == k], uv[kind == k]
        key = np.concatenate([a.reshape(-1, 1), np.round(b.reshape(-1, 2) * 1e5).astype(np.int64)], 1)
        u, first, inv = np.unique(key, axis=0, return_index=True, return_inverse=True)
        m = dict(p=x[u[:, 0]], t=inv.reshape(-1, 3), uv=b.reshape(-1, 2)[first], n=n[u[:, 0]], id=u[:, 0])
        out[int(k)] = finish_edges(m, edge, thick, tuck, raised if k else 0.)
    return out


def finish_edges(m, edge, thick, tuck, raised):
    """Open edges of the garment (edge: which points of the cut lie on one) are turned in: a rounded lip and a strip behind it. A trim is
    raised, and steps down to the cloth at its other edges."""
    t = m['t']
    e = np.concatenate([t[:, [0, 1]], t[:, [1, 2]], t[:, [2, 0]]])
    _, inv, cnt = np.unique(np.sort(m['id'][e], 1), axis=0, return_inverse=True, return_counts=True)
    e = e[cnt[inv.ravel()] == 1]
    outer = edge[m['id'][e]].all(1)
    m['p'] = m['p'] + m['n'] * raised
    parts = [m]
    for pick, hem in ((outer, True), (~outer, False)):
        if not pick.any() or not (hem or raised):
            continue
        f = e[pick]
        p, n = m['p'], m['n']
        inward = np.zeros((m['id'].max() + 1, 3))
        d = unit(np.cross(n[f].mean(1), p[f[:, 1]] - p[f[:, 0]]))
        for k in (0, 1):
            np.add.at(inward, m['id'][f[:, k]], d)
        inward = unit(inward[m['id']])
        who, inv = np.unique(f, return_inverse=True)
        inv = inv.reshape(-1, 2)
        q, a, b, uv, w = p[who], n[who], inward[who], m['uv'][who], len(who)
        if hem:
            deep = thick + raised
            rows, normals, places = [q - b * deep * .35 - a * deep * .5, q - a * deep + b * tuck], [-b, -a], [uv, uv + [0, tuck]]
            if not tuck:
                rows, normals, places = [q - b * .001 - a * deep], [unit(-b - a * .3)], [uv]
        else:
            rows, normals, places = [q - b * .0006 - a * (raised + .0012)], [unit(a - b * 1.5)], [uv]
        strip = [q] + rows
        base = dict(p=np.concatenate(strip), n=np.concatenate([a if hem else unit(a - b * .5)] + normals), uv=np.concatenate([uv] + places),
                    id=np.tile(m['id'][who], len(strip)))
        base['t'] = np.concatenate([[(r * w + x1, r * w + x0, (r + 1) * w + x0), (r * w + x1, (r + 1) * w + x0, (r + 1) * w + x1)]
                                    for r in range(len(rows)) for x0, x1 in inv]).reshape(-1, 3)
        parts.append(base)
    return weld(parts)


def weld(parts):
    """Several pieces as one; points that agree in everything are shared."""
    k, t = 0, []
    for q in parts:
        t.append(q['t'] + k)
        k += len(q['p'])
    a = {key: np.concatenate([q[key] for q in parts]) for key in ('p', 'n', 'uv', 'id')}
    look = np.concatenate([np.round(a['p'] * 1e6), np.round(a['n'] * 50), np.round(a['uv'] * 1e5)], 1).astype(np.int64)
    _, first, inv = np.unique(look, axis=0, return_index=True, return_inverse=True)
    return {**{key: v[first] for key, v in a.items()}, 't': inv.reshape(-1)[np.concatenate(t)]}


def beneath(x, p, t, gap=.003, reach=.05):
    """Points x, moved in where they lie outside the mesh (p, t) or less than `gap` below it. Points past its edges stay."""
    n = vertex_normals(p, t)
    rim = np.zeros(len(p), bool)
    rim[np.unique(border(t))] = True
    for _ in range(3):
        k, share, _ = nearest(p, t, x, reach)
        q = (p[t[k]] * share[..., None]).sum(1)
        m = unit((n[t[k]] * share[..., None]).sum(1))
        d = ((x - q) * m).sum(1)
        past = (share * ~rim[t[k]]).sum(1) < .02
        x = x - m * np.where((k >= 0) & ~past, np.maximum(d + gap, 0), 0)[:, None]
    return x


def spread_from(start, tris, points, limit):
    """Distance along a mesh from the points marked in `start`, up to about `limit`."""
    e = np.unique(np.sort(np.concatenate([tris[:, [0, 1]], tris[:, [1, 2]], tris[:, [2, 0]]]), 1), axis=0)
    l = np.linalg.norm(points[e[:, 0]] - points[e[:, 1]], axis=1)
    d = np.where(start, 0., 1e3)
    for _ in range(int(limit / max(np.median(l), .002)) + 2):
        q = d.copy()
        np.minimum.at(q, e[:, 0], d[e[:, 1]] + l)
        np.minimum.at(q, e[:, 1], d[e[:, 0]] + l)
        d = q
    return d


# ------------------------------------------------------------------------------------------------ dressing

class Wardrobe:
    """What a fighter wears so far: all layers as they lie on each other, and the finished pieces."""

    def __init__(self, body):
        self.body, self.form = body, cut.Form(body)
        self.space = self.form.space.copy()
        self.field = Field(self.form, WAIST)
        t = body.tris
        self.skin = (body.design, t[~body.regions['head'][t].any(1)])
        self.layers, self.cloth, self.goals, self.pieces = {}, {}, {}, []

    def worn(self, *names, skin=True):
        """All layers (or the named ones), and the skin without the head, as one mesh."""
        mesh = [self.skin] if skin else []
        mesh += [m for n, m in self.layers.items() if not names or n in names]
        k = np.r_[0, np.cumsum([len(p) for p, _ in mesh])]
        return np.concatenate([p for p, _ in mesh]), np.concatenate([t + a for (_, t), a in zip(mesh, k)])

    def layer(self, name, p, t, grow=.0015):
        self.layers[name] = (p, t)
        self.space.add(p, t, grow=grow)

    def piece(self, name, mesh, material, weights, **more):
        """A finished piece. weights: (points, 65)."""
        self.pieces.append(dict(mesh, name=name, material=material, w65=weights, **more))

    def hang(self, name, c, edge, fabric, seconds, hold=(), start=None, space=None, layer=True, **more):
        """Let a cut fall over what is worn. hold: points that stay where they are."""
        t = time.time()
        space = space or self.space
        free = np.ones(c.count)
        for i in hold:
            free[np.asarray(i).ravel()] = 0
        x = space.push(c.points, fabric.thick, 20) if start is None else start
        x = drape(c, space, fabric, seconds, x, free, **more)
        if np.isnan(x).any():
            raise ArithmeticError(f'{name}: the cloth flew apart')
        print(f'  {name}: {c.count} points, {time.time() - t:.1f} s', flush=True)
        self.cloth[name] = (c, x, edge)
        if layer:
            self.layer(name, x, c.tris()[0])
        return x

    def tuck(self, name, above, gap=.003):
        """Put a layer back under the layers above it wherever it came through."""
        c, x, edge = self.cloth[name]
        for other in above:
            if other in self.layers:
                x = beneath(x, *self.layers[other], gap)
        self.cloth[name], self.layers[name] = (c, x, edge), (x, self.layers[name][1])

    def seen(self, name, reach=.045, margin=.07):
        """Which points of a layer can show: not covered by the layers above it, or close to a place that is not."""
        c, x, _ = self.cloth[name]
        names = list(self.layers)
        above = names[names.index(name) + 1:]
        if not above:
            return np.ones(len(x), bool)
        t = c.tris()[0]
        n = vertex_normals(x, t)
        p, q = self.worn(*above, skin=False)
        a = unit(np.cross(n, [0, 0, 1.]) + 1e-6)
        b = np.cross(n, a)
        hit = np.ones(len(x), bool)
        for u, v in ((0, 0), (.6, 0), (-.6, 0), (0, .6), (0, -.6)):
            hit &= ~np.isnan(rays(p, q, x, n + a * u + b * v, reach)[0])
        keep = spread_from(~hit, t, x, margin) < margin
        if name == 'tunic' and 'coat' in above:                   # deep in the armpit only the coat is ever seen
            for s in 'lr':
                keep &= np.linalg.norm(x - self.form.j['upperarm_' + s] * [.80, 1, 1] + [0, .155, 0], axis=1) > .075
        return keep


def boots(w, spec):
    for s in 'lr':
        g, info = gear.boot(w.form, s, **spec)
        closed = np.concatenate([g, g[:, :1]], 1)
        u = np.r_[0, np.cumsum(np.linalg.norm(np.diff(closed[8], axis=0), axis=1))]
        v = np.r_[0, np.cumsum(np.linalg.norm(np.diff(closed.mean(1), axis=0), axis=1))]
        m = gear.grid_mesh(closed, np.stack(np.broadcast_arrays(u[None], -v[:, None]), -1), True, flip=True)
        if ((m['n'] * (closed - closed.mean(1, keepdims=True)).reshape(-1, 3)).sum(1) < 0).mean() > .5:
            m = gear.grid_mesh(closed, m['uv'].reshape(*closed.shape[:2], 2), True)
        w.layer('boot_' + s, m['p'], m['t'])
        rim = np.unique(border(m['t']))
        ids, t, _ = thin_out(m['p'], m['t'], np.zeros(len(m['t'])), dict(rim=rim), 1300)
        m = {**{k: m[k][ids] for k in ('p', 'n', 'uv')}, 't': t}
        w.piece('Boots', m, 'leather', w.field.foot(m['p'], s))
        m = gear.sole(g, info)
        w.piece('Boots', m, 'leather', w.field.foot(m['p'], s), dark=.35)


def trousers(w, spec):
    spec = {'hem': .395, 'fabric': 'linen', 'triangles': 2900, **spec}
    fabric, goal = FABRICS[spec.pop('fabric')], spec.pop('triangles')
    c, e = cut.trousers(w.form, **spec)
    w.hang('trousers', c, e, fabric, 1.3, [e['leg_l'][:2], e['leg_r'][:2], e['hip_l'][-2:], e['hip_r'][-2:]])
    w.goals['trousers'] = dict(name='Trousers', goal=goal, material='under')


def upper(w, layer, spec, **finish):
    """A tunic or the upper half of a coat. tight: how many rows of the sleeve lie close to the arm, under a bracer or a wrap."""
    fabric, tight, finish['goal'] = FABRICS[spec.pop('fabric')], spec.pop('tight'), spec.pop('triangles')
    c, e = cut.top(w.form, **spec)
    hold = [np.where(c.points[:, 1] < WAIST[1])[0]] + [e['back_' + s][-1, 23:] for s in 'lr'] + [e['band_' + s][-9:] for s in 'lr']
    if tight:
        hold += [e['sleeve_' + s][-tight:] for s in 'lr']
    start = w.space.push(c.points, fabric.thick, 20)
    x = w.hang(layer, c, e, fabric, 1.4, hold, start, sewn=[cut.ties(c, e, start, slice(2, 26, 2))], layer=False)
    t, tag = tagged(c)                                            # the right front lies under the left one
    order = list(c.panels)
    over = np.isin(tag // 8, [order.index('front_l'), order.index('band_l')])
    i = np.unique(np.r_[e['front_r'].ravel(), e['band_r'][:-9].ravel()])
    i = i[x[i, 1] < x[e['band_l'][-1, 0], 1] - .10]
    x[i] = beneath(x[i], x, t[over], .004)
    w.layer(layer, x, t)
    w.goals[layer] = finish


def tunic(w, spec):
    upper(w, 'tunic', {'fabric': 'linen', 'tight': 14, 'triangles': 2700, 'gap': .006, 'armhole': .010, 'sleeve_gap': (.011, .013, .009), 'ease': (1., .98), 'sleeve_ease': (1.05, 1.10),
                       'band': (.036, .034), 'stand': .004, **spec}, name='Tunic', material='under', trims=(1,))


def coat(w, spec):
    upper(w, 'coat', {'fabric': 'wool', 'tight': 0, 'triangles': 3700, 'gap': .015, 'neck': (.088, .020), 'sleeve_rows': 26, 'reach': 1.06, 'armhole': .018, 'sleeve_gap': (.018, .018, .020),
                      'sleeve_ease': (1.10, 1.06), 'ease': (1.01, .985), 'cuff': 2, 'band': (.044, .030), 'stand': .012, **spec}, name='Coat', material='coat', trims=(1, 2))


def skirt(w, spec):
    spec = {'fabric': 'wool', 'triangles': 5200, **spec}
    fabric, goal = FABRICS[spec.pop('fabric')], spec.pop('triangles')
    c, e = cut.skirt(w.form, w.space, **spec)
    w.hang('skirt', c, e, fabric, 1.8, [e['skirt_l'][-2:], e['skirt_r'][-2:]])
    w.goals['skirt'] = dict(name='Coat', goal=goal, material='coat', trims=(2, 3))


def hood(w, spec):
    spec = {'fabric': 'wool', 'triangles': 5000, **spec}
    fabric, goal = FABRICS[spec.pop('fabric')], spec.pop('triangles')
    p, t = w.worn()
    c, e = cut.hood(w.form, p, t, **spec)
    level, hr = e['level'], e['head_rows']
    if spec.get('down'):
        w.hang('hood', c, e, fabric, 2.2, start=w.space.push(e['start'], .004, 20))
    else:
        space = w.space.copy()                                    # the head of the hood lies on its lining
        g, rows = e['grid'], np.where(level < hr - 5)[0]
        i = g[rows][:, 4:]
        q = np.stack([i[:-1, :-1], i[:-1, 1:], i[1:, 1:], i[1:, :-1]], -1).reshape(-1, 4)
        q = np.r_[q[:, [0, 1, 2]], q[:, [0, 2, 3]]]
        lining = e['dome'] - vertex_normals(e['dome'], c.tris()[0]) * .006
        space.add(lining, q)
        start = w.space.push(c.points, .004, 20)
        start[level_ids(g, level < hr)] = c.points[level_ids(g, level < hr)]
        w.hang('hood', c, e, fabric, 1.6, [e['face']], start, space=space)
    w.goals['hood'] = dict(name='Hood', goal=goal, material='coat', trims=(2, 3), tuck=.012)


def level_ids(grid, rows):
    return np.unique(grid[rows])


# ------------------------------------------------------------------------------------------------ belts, straps, wraps

def sash(w, spec):
    m = gear.sash(*w.worn(), AXIS, WAIST[0], WAIST[1], **spec)
    w.layer('sash', m['p'], m['t'], grow=0)
    w.piece('Sash', m, 'under', w.field.belted(m['p'], w.field.near(m['p'], 'trunk')))


def belt(w, spec):
    """The belt with its buckle in front, the free end passed through and hanging down."""
    width = spec.get('width', .050)
    y = mix(*WAIST, .48)
    p, t = w.worn()
    m, line, ways = gear.belt(p, t, AXIS, y, width)
    girth = lambda q: np.repeat(w.field.girth[None], len(q['p']), 0)
    w.piece('Belt', m, 'trim', girth(m), strip='belt')
    w.layer('belt', m['p'], m['t'], grow=0)
    p, t = w.worn()
    f, out = line[0], ways[0]
    size = spec.get('buckle', (.058, .066))
    m = gear.place(gear.buckle(*size), f + out * .0052, [1, 0, 0], out)
    w.piece('Belt', m, 'metal', girth(m))
    n = 22                                                        # the end: along the belt to his left, then down
    k = np.linspace(0, 1, n)[:, None]
    knots = [line[1] + ways[1] * .006, line[4] + ways[4] * .010, line[7] + ways[7] * .012 + [0, -.006, 0], line[8] + ways[8] * .014 + [0, -.045, 0],
             line[8] + ways[8] * .020 + [.002, -.11, 0], line[8] + ways[8] * .026 + [.004, -.185, 0]]
    path = cut.curve(knots, n)
    up = unit(mix(ways[1], ways[8], np.clip(k * 2.2, 0, 1)))
    m, _ = gear.strap(p, t, path, up, width * .80, thick=.0036, smooth=6, inside=True)
    w.piece('Belt', m, 'trim', w.field.belted(m['p'], w.field.skirt(m['p'])), strip='strap')


def chest_strap(w, spec):
    """From the left shoulder over the chest to the right hip and back over the shoulder blade."""
    f = w.form
    p, t = w.worn(*[n for n in w.layers if n not in ('belt',)])
    width = spec.get('width', .042)
    top = f.mark['shoulder_top_l'] * [spec.get('shoulder', .80), 1, 1]
    hip = np.array([-.17, mix(*WAIST, .30), 0.])
    n = 64
    a = np.linspace(0, 2 * np.pi, n, endpoint=False)              # a loop in a slanting plane through the shoulder and the hip
    centre = (top + hip) / 2 + [0, 0, -.012]
    along = unit(top - hip)
    d = np.cos(a)[:, None] * along + np.sin(a)[:, None] * np.array([0, 0, 1.])
    r = np.array([rays(p, t, centre + np.cross(along, [0, 0, 1.]) * q, d, .7, last=True)[0] for q in (-width / 2, 0, width / 2)])
    r = np.where(np.isnan(r), 0, r)
    r = cut.bulge((.5 * np.median(r, 0) + .5 * r.max(0))[None], a)[0]
    for _ in range(4):
        r = (np.roll(r, 1) + 2 * r + np.roll(r, -1)) / 4
    line = centre + d * (r + .0012)[:, None]
    ways = unit(np.cross(np.roll(line, -1, 0) - np.roll(line, 1, 0), np.cross(along, [0, 0, 1.])))
    ways *= np.sign((ways * d).sum(1).mean())
    prof, v = gear.strap_profile(width, .0045, inside=False)
    m = gear.orient(gear.sweep(line, ways, prof, v, closed=True), centre)
    own = w.field.belted(line, w.field.mantle(line), .10)         # the same across its width, so that it does not shear
    w.piece('Strap', m, 'trim', np.tile(np.r_[own, own[:1]], (len(prof), 1)), strip='strap')
    w.layer('strap', m['p'], m['t'], grow=0)
    k = int(np.argmin(np.abs(line[:, 1] - spec.get('buckle_height', 1.235)) + 9 * (line[:, 2] < 0)))
    way = line[(k + 1) % n] - line[k - 1]
    m = gear.place(gear.buckle(.040, .056, .0036), line[k] + ways[k] * .005, way, ways[k])
    w.piece('Strap', m, 'metal', np.repeat(own[k][None], len(m['p']), 0))


def wraps(w, spec):
    for s in 'lr':
        m = gear.wraps(w.form, *w.worn(), s, spec.get('start', .47), spec.get('end', .985), spec.get('turns', 7), seed=5)
        w.piece('Wraps', m, 'wrap', w.field.near(m['p'], 'arm_' + s))
        w.layer('wrap_' + s, m['p'], m['t'], grow=0)


WEAR = {f.__name__: f for f in (boots, trousers, tunic, wraps, coat, skirt, sash, belt, hood)} | {'strap': chest_strap}


def sew(body, wear):
    """wear: {garment: its options}, from the skin outward."""
    w = Wardrobe(body)
    for name, spec in wear.items():
        WEAR[name](w, spec)
    finish(w)
    return w


def finish(w):
    """Put the layers in order, give them weights, cut away what is never seen and finish the edges."""
    for name in ('hood', 'coat'):
        w.tuck(name, ('strap', 'belt'), .0062)
    for name, above in (('coat', ('hood',)), ('tunic', ('coat', 'hood')), ('trousers', ('coat',))):
        w.tuck(name, above)
    weigh = {'tunic': w.field.upper, 'coat': w.field.upper, 'trousers': w.field.trousers, 'hood': lambda c, x, e: w.field.hood(x, e), 'skirt': skirt_weights(w)}
    for name, spec in w.goals.items():
        spec = dict(spec)
        c, x, e = w.cloth[name]
        keep = w.seen(name) if name in ('tunic', 'coat', 'trousers') else None
        part, material, goal, strips = spec.pop('name'), spec.pop('material'), spec.pop('goal'), spec.pop('strips', {1: 'collar', 2: 'edge', 3: 'hem'})
        weights = weigh[name](c, x, e)
        for k, m in tailor(c, x, goal, keep=keep, **spec).items():
            w.piece(part, m, 'trim' if k else material, weights[m['id']], **({'strip': strips[k]} if k else {}))


def skirt_weights(w):
    def rule(c, x, e):
        half = np.zeros(len(x))
        half[np.unique(e['skirt_l'])], half[np.unique(e['skirt_r'])] = 1, -1
        half[np.intersect1d(e['skirt_l'], e['skirt_r'])] = 0
        near = np.exp(-(x[:, 0] / .05) ** 2) * (x[:, 2] < AXIS[2]) * smooth01((x[:, 1] - .80) / .12)                # around the closed part of the back
        a, b = w.field.skirt(x, half), w.field.skirt(x)
        return w.field.belted(x, mix(a, b, near[:, None]), .02)
    return rule


def hidden_skin(w, reach=.085, margin=.05):
    """Skin that stays covered in every pose: under the clothes and not close to an opening."""
    b, (p, t) = w.body, w.worn(skin=False)
    x, n = b.design, np.where(b.design_normals.any(1, keepdims=True), b.design_normals, [0, 0, 1.])
    a = unit(np.cross(n, [0, 0, 1.]) + 1e-6)
    c = np.cross(n, a)
    hit = ~b.regions['head']
    for u, v in ((0, 0), (.7, 0), (-.7, 0), (0, .7), (0, -.7)):
        hit &= ~np.isnan(rays(p, t, x - n * .004, n + a * u + c * v, reach)[0])
    return spread_from(~hit, b.tris, x, margin) >= margin


def make(body, recipe, mark):
    """Sew the outfit of one fighter and write its cache."""
    w = sew(body, recipe['outfit']['wear'])
    p, t = w.worn()
    out, info = dict(mark=mark, covered=hidden_skin(w)), []
    for k, m in enumerate(w.pieces):
        light = daylight(p, t, m['p'] + m['n'] * .001, m['n'])    # how open every point is to its surroundings, with everything on
        edge = np.zeros(len(m['p']), bool)
        edge[np.unique(border(m['t']))] = True
        joints, four = top_four(m['w65'])
        low = smooth01((.62 - m['p'][:, 1]) / .50)
        out |= {f'{k}p': m['p'].astype(np.float32), f'{k}t': m['t'].astype(np.uint16), f'{k}uv': m['uv'].astype(np.float32), f'{k}n': np.round(m['n'] * 32767).astype(np.int16),
                f'{k}open': np.round(light * 255).astype(np.uint8), f'{k}low': np.round(low * 255).astype(np.uint8), f'{k}rim': (edge * 255).astype(np.uint8), f'{k}joints': joints,
                f'{k}weights': whole(four)}
        info.append({a: b for a, b in m.items() if not isinstance(b, np.ndarray)})
    os.makedirs(CACHE, exist_ok=True)
    np.savez_compressed(os.path.join(CACHE, body.name + '.npz'), info=json.dumps(info), **out)
    return w


if __name__ == '__main__':
    import garments
    import body as people
    with open(os.path.join(HERE, 'recipes.json')) as f_:
        recipes = json.load(f_)
    for who in sys.argv[1:] or recipes:
        t0 = time.time()
        print(who, flush=True)
        r = {**recipes[who], 'name': who}
        b = people.fit_body(r)
        wardrobe = make(b, r, garments.fingerprint(b, r))
        print(f"  {sum(len(m['t']) for m in wardrobe.pieces)} triangles, {os.path.getsize(os.path.join(CACHE, who + '.npz')) // 1024} kB, {time.time() - t0:.0f} s", flush=True)
