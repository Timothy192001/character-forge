"""The sewing room: layers that lie on each other, and the finishing of every piece (numpy + garments_cloth.c).

A `Wardrobe` collects what a fighter puts on, from the skin outward. At the end each layer is put back under the ones above it, gets its
bones, loses what nobody can ever see, is thinned out and gets its folded hems and raised trims.
"""
import time

import numpy as np

import garments_cut as cut
from garments_cloth import border, drape, nearest, rays, thin_out
from garments_cut import smooth01, unit
from garments_weights import Field, soften
from parts import vertex_normals

WAIST = 1.035, 1.122                                              # the sash lies here and holds everything below it
AXIS = np.array([0, 1.08, -.02])                                  # the middle of the waist
STRIPS = {1: 'collar', 2: 'edge', 3: 'hem'}                       # the kinds of trim and their strips on the trim sheet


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


def tailor(c, x, goal, trims=(), keep=None, thick=.0035, tuck=0., longest=.055, raised=.0022):
    """The finished pieces {trim or 0: mesh}: thinned out, with the soft shading of the fine cloth, places on the cut in metres, folded
    hems along the open edges and raised trims. keep (points,) bool: what stays. tuck: how far a hem is folded back inside."""
    t, tag = tagged(c)
    n, open_edge = vertex_normals(x, t), border(t)
    if keep is not None:
        ok = keep[t].any(1)
        t, tag = t[ok], tag[ok]
    ids, t, tag = thin_out(x, t, tag, {**c.lines, 'rim': np.unique(border(t))}, goal, None, longest)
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
    edge[np.unique(open_edge)] = True
    out = {}
    for k in np.unique(kind):
        a, b = old[kind == k], uv[kind == k]
        key = np.concatenate([a.reshape(-1, 1), np.round(b.reshape(-1, 2) * 1e5).astype(np.int64)], 1)
        u, first, inv = np.unique(key, axis=0, return_index=True, return_inverse=True)
        m = dict(p=x[u[:, 0]], t=inv.reshape(-1, 3), uv=b.reshape(-1, 2)[first], n=n[u[:, 0]], id=u[:, 0])
        out[int(k)] = finish_edges(m, edge, thick, tuck, raised if k else 0.)
    return out


def finish_edges(m, edge=None, thick=.0035, tuck=0., raised=0.):
    """Open edges of a garment (edge: which of its points, by their `id`, lie on one; None = all borders) are turned in: a rounded lip and
    a strip behind it. A trim is raised, and steps down to the cloth at its other edges."""
    t = m['t']
    e = np.concatenate([t[:, [0, 1]], t[:, [1, 2]], t[:, [2, 0]]])
    _, inv, cnt = np.unique(np.sort(m['id'][e], 1), axis=0, return_inverse=True, return_counts=True)
    e = e[cnt[inv.ravel()] == 1]
    outer = np.ones(len(e), bool) if edge is None else edge[m['id'][e]].all(1)
    m = {**m, 'p': m['p'] + m['n'] * raised}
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
        deep = thick + raised
        if hem and tuck:
            rows, normals, places = [q - b * deep * .35 - a * deep * .5, q - a * deep + b * tuck], [-b, -a], [uv, uv + [0, tuck]]
        elif hem:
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


def clip(t, f, *more):
    """The part of a mesh where f (one value per point) is positive, cut cleanly along f = 0. more: values per point, carried along.
    Returns the triangles, and `more` for the old and the new points."""
    on = f > 0
    many, corner = on[t].sum(1), lambda k, c: np.take_along_axis(k, (c[:, None] + np.arange(3)) % 3, 1)
    one, two = t[many == 1], t[many == 2]
    one, two = corner(one, on[one].argmax(1)), corner(two, on[two].argmin(1))
    cuts = np.r_[one[:, [0, 1]], one[:, [0, 2]], two[:, [1, 0]], two[:, [2, 0]]]                                    # (kept, lost) ends of cut edges
    u, inv = np.unique(cuts, axis=0, return_inverse=True)
    new = [len(f) + q for q in np.split(inv.ravel(), np.cumsum([len(one), len(one), len(two)]))]
    k = (f[u[:, 0]] / (f[u[:, 0]] - f[u[:, 1]]))[:, None]
    tris = np.r_[t[many == 3], np.c_[one[:, 0], new[0], new[1]], np.c_[new[2], two[:, 1], two[:, 2]], np.c_[new[2], two[:, 2], new[3]]]
    return tris, [np.r_[v, v[u[:, 0]] * (1 - k) + v[u[:, 1]] * k] for v in more]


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


def rim_of(tris, count):
    on = np.zeros(count, bool)
    on[np.unique(border(tris))] = True
    return on


def beneath(x, p, t, gap, way, high=.03, low=.03, soft=.03):
    """Points x, moved in (against `way`, the direction out of the body) until they lie `gap` below all sheets of the mesh (p, t) between
    `high` above and `low` below them. Toward the edges of the mesh the gap fades (soft: over which length), so that no step shows there."""
    deep = smooth01(spread_from(rim_of(t, len(p)), t, p, soft) / soft) * (gap - .002) + .002
    for _ in range(2):
        h, k = rays(p, t, x + way * high, -way, high + low, last=True)
        need = np.where(k < 0, 0, deep[t[k]].mean(1) - (high - np.nan_to_num(h)))
        x = x - way * np.maximum(need, 0)[:, None]
    return x


def peep(p, t, x, n, reach=1.4, count=72):
    """Which places x (with their normals) can be seen from outside through the meshes (p, t): some way out is free."""
    a = unit(np.cross(n, np.where(np.abs(n[:, :1]) < .8, [1., 0, 0], [0, 1., 0])))
    b = np.cross(n, a)
    r = np.sqrt((np.arange(count) + .5) / count)[:, None]
    f = 2.399963229728653 * np.arange(count)[:, None]
    free = np.zeros(len(x), bool)
    for k in range(0, len(x), 2048):
        s = slice(k, k + 2048)
        way = (r * np.cos(f))[None] * a[s, None] + (r * np.sin(f))[None] * b[s, None] + np.sqrt(1 - r * r)[None] * n[s, None]
        free[s] = np.isnan(rays(p, t, (x[s] + n[s] * .0012)[:, None], way, reach)[0]).any(1)
    return free


# ------------------------------------------------------------------------------------------------ dressing

class Wardrobe:
    """What a fighter wears so far: all layers as they lie on each other, and the finished pieces."""

    def __init__(self, body):
        self.body, self.form = body, cut.Form(body)
        self.space = self.form.space.copy()
        self.field = Field(self.form, WAIST)
        t = body.tris
        self.skin = (body.design, t[~body.regions['head'][t].any(1)])
        self.layers, self.cloth, self.goals, self.weights, self.rules, self.pieces = {}, {}, {}, {}, {}, []
        self.snug = None                                          # sleeves lie close from this share of the forearm on (under bracers, wraps)

    def worn(self, *names, skin=True):
        """All layers (or the named ones), and the skin without the head, as one mesh."""
        mesh = [self.skin] if skin else []
        mesh += [m for n, m in self.layers.items() if not names or n in names]
        k = np.r_[0, np.cumsum([len(p) for p, _ in mesh])]
        return np.concatenate([p for p, _ in mesh]), np.concatenate([t + a for (_, t), a in zip(mesh, k)])

    def worn_weights(self):
        """The bones of all points of `worn()`."""
        out = [self.body.full_weights]
        for name, (p, _) in self.layers.items():
            out.append(self.weights[name] if name in self.weights else self.rules[name](p))
        return np.concatenate(out)

    def layer(self, name, p, t, grow=.0015):
        self.layers[name] = (p, t)
        self.space.add(p, t, grow=grow)

    def piece(self, name, mesh, material, rule, layer=None, **more):
        """A finished piece. rule: points -> their weights (points, 65), asked once everything is on. layer: its name, if others lie on it."""
        self.pieces.append(dict(mesh, name=name, material=material, rule=rule, **more))
        if layer:
            self.rules[layer] = rule
            self.layer(layer, mesh['p'], mesh['t'], grow=.002)

    def hang(self, name, c, edge, fabric, seconds, hold=(), start=None, space=None, layer=True, finish=None, **more):
        """Let a cut fall over what is worn. hold: points that stay where they are. finish: name, material, goal ... of its pieces."""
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
        self.cloth[name], self.goals[name] = (c, x, edge), finish
        if layer:
            self.layer(name, x, c.tris()[0])
        return x

    # ---- the end: order, bones, scissors

    def outward(self, name, rounds=10):
        """The way out of the body at every point of a layer, without its small folds."""
        c, x, _ = self.cloth[name]
        return unit(soften(c, vertex_normals(x, self.layers[name][1]), rounds))

    def tuck(self, name, above, gap, high=.03, soft=.03):
        """Put a layer back under another one wherever it came through, but not into the skin."""
        if name in self.cloth and above in self.layers and (above[:-2] in ('bracer', 'wrap') or list(self.layers).index(above) > list(self.layers).index(name)):
            c, x, edge = self.cloth[name]
            x = beneath(x, *self.layers[above], gap, self.outward(name), high, soft=soft)
            x = np.where(self.form.space.at(x)[0][:, None] < .0035, self.form.space.push(x, .0035, 6), x)
            self.cloth[name], self.layers[name] = (c, x, edge), (x, self.layers[name][1])

    def follow(self, name, above, near=.035, far=.085):
        """Under another layer a garment moves exactly like that layer. This is what keeps it inside in every pose."""
        if name not in self.cloth or above not in self.weights:
            return
        (c, x, e), (p, t) = self.cloth[name], self.layers[above]
        pairs = [(np.arange(len(x)), t)]
        if above == 'hood':                                       # only its mantle, not what goes with the head
            o = self.cloth[above][2]
            level = np.zeros(len(p))
            level[o['grid'].ravel()] = np.repeat(o['level'], o['columns'])
            pairs = [(np.arange(len(x)), t[(level[t] >= o['head_rows'] + o['neck_rows']).all(1)])]
        elif above == 'skirt':                                    # each leg follows the half of its side
            o = self.cloth[above][2]
            pairs = [(np.unique(np.r_[e['leg_' + s].ravel(), e['hip_' + s].ravel()]), t[np.isin(t, o['skirt_' + s]).all(1)]) for s in 'lr']
        w, new = self.weights[above], self.weights[name].copy()
        for i, t in pairs:
            k, share, d = nearest(p, t, x[i], far)
            m = np.where(k < 0, 0, 1 - smooth01((d - near) / (far - near)))[:, None]
            own = self.weights[name][i]
            new[i] = own + ((w[t[k]] * share[..., None]).sum(1) - own) * m
        self.weights[name] = new

    def grip(self, points, names=('hood', 'coat', 'skirt', 'tunic', 'trousers')):
        """Weights of the cloth that lies nearest: what belts, straps and plates are fastened to."""
        names = [n for n in names if n in self.cloth]
        p, t = self.worn(*names, skin=False)
        order = [n for n in self.layers if n in names]
        w = np.concatenate([self.weights[n] for n in order])
        k, share, _ = nearest(p, t, points, 1.)
        return (w[t[k]] * share[..., None]).sum(1)

    def shown(self, name, margin=.06, lifted=.10):
        """Which points of a layer can be seen from outside with everything on, or lie close to one that can (lifted: how close under the
        mantle, whose hem rises with the arms)."""
        x, t = self.layers[name]
        n = vertex_normals(x, t)
        d = spread_from(peep(*self.worn(skin=False), x, n), t, x, lifted)
        if 'hood' not in self.layers or name == 'hood':
            return d < margin
        return d < np.where(np.isnan(rays(*self.layers['hood'], x + n * .001, n, .10)[0]), margin, lifted)

    def finish(self):
        """Put the layers in order, give them their bones, cut away what nobody ever sees, finish the edges."""
        for name in ('hood', 'coat', 'skirt'):
            for above in ('strap', 'belt', 'sash'):
                self.tuck(name, above, .0062, soft=.004)
        for name, above, gap, high in (('coat', 'hood', .006, .07), ('tunic', 'coat', .008, .03), ('tunic', 'hood', .012, .07), ('trousers', 'skirt', .009, .04)):
            self.tuck(name, above, gap, high)
        for name in ('tunic', 'coat'):
            for s in 'lr':
                self.tuck(name, 'bracer_' + s, .004, soft=.006)
                self.tuck(name, 'wrap_' + s, .003, soft=.006)
        for name, (c, x, e) in self.cloth.items():
            if name == 'hood':
                below = 'coat' if 'coat' in self.cloth else 'tunic'
                self.weights[name] = self.field.hood(c, x, e, *self.layers[below], self.weights[below])
            else:
                self.weights[name] = getattr(self.field, {'tunic': 'upper', 'coat': 'upper'}.get(name, name))(c, x, e)
        for name, above in (('coat', 'hood'), ('tunic', 'coat'), ('tunic', 'hood'), ('trousers', 'skirt')):
            self.follow(name, above)
        for name in ('tunic', 'coat'):
            for s in 'lr':
                self.follow(name, 'bracer_' + s, .010, .030)
        for name, (c, x, e) in self.cloth.items():
            spec = dict(self.goals[name])
            part, material, goal = spec.pop('name'), spec.pop('material'), spec.pop('goal')
            keep = self.shown(name) if name in ('tunic', 'coat', 'trousers') else None
            for k, m in tailor(c, x, goal, keep=keep, **spec).items():
                m['w65'] = self.weights[name][m['id']]
                self.pieces.append(dict(m, name=part, material='trim' if k else material, **({'strip': STRIPS[k]} if k else {})))
        for m in self.pieces:
            if 'rule' in m:
                m['w65'] = m.pop('rule')(m['p'])

    def hidden_skin(self, margin=.055):
        """Skin that stays covered in every pose: no way out from there, and not close to a place that has one."""
        b, (p, t) = self.body, self.worn()
        n = np.where(b.design_normals.any(1, keepdims=True), b.design_normals, [0, 0, 1.])
        free = b.regions['head'] | peep(p, t, b.design, n)
        return spread_from(free, b.tris, b.design, margin) >= margin
