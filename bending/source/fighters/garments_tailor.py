"""The sewing room: layers that lie on each other, and the finishing of every piece (numpy + garments_cloth.c).

A `Wardrobe` collects what a fighter puts on, from the skin outward. At the end each layer is put back under the ones above it,
gets its bones, loses what nobody can ever see, is thinned out and gets its folded hems and raised trims.
"""
import time

import numpy as np

import garments_cut as cut
import rig
from garments_cloth import border, drape, nearest, rays, thin_out
from garments_cut import N, smooth01, unit
from garments_weights import LIMB, Field, soften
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


def tailor(c, x, goal, trims=(), keep=None, thick=.0035, tuck=0., longest=.055, raised=.0022, pose=None, lift=None):
    """The finished pieces {trim or 0: mesh}: thinned out, with the soft shading of the fine cloth, places on the cut in metres,
    folded hems along the open edges and raised trims. keep (points,) bool: what stays. tuck: how far a hem is folded back inside.
    lift: {trim: how far that one is raised}.
    pose: another pose in which the cloth must not be folded over either, as (matrices, shifts)."""
    t, tag = tagged(c)
    n, open_edge = vertex_normals(x, t), border(t)
    if keep is not None:
        ok = keep[t].any(1)
        t, tag = t[ok], tag[ok]
    ids, t, tag = thin_out(x, t, tag, {**c.lines, 'rim': np.unique(border(t))}, goal, None, longest)
    old = ids[t]                                                  # numbers in the cut
    x, moved = flattened(x, old, np.unique(open_edge))
    if pose:
        way, shift = pose
        y, more = flattened((way @ x[..., None])[..., 0] + shift, old, np.unique(open_edge), 24)
        x[more], moved = np.linalg.solve(way[more], (y - shift)[more][..., None])[..., 0], moved | more
    n[moved] = vertex_normals(x, old)[moved]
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
        out[int(k)] = finish_edges(m, edge, thick, tuck, (lift or {}).get(int(k), raised) if k else 0.)
    return out


def flattened(x, t, still, rounds=8):
    """Thinning can leave single corners folded back over their neighbours. Those go to the middle of the points around them
    (still: points that never move). Returns the points, and which ones went."""
    e, f = np.concatenate([t[:, [0, 1]], t[:, [1, 2]], t[:, [2, 0]]]), np.tile(np.arange(len(t)), 3)
    _, inv, count = np.unique(np.sort(e, 1), axis=0, return_inverse=True, return_counts=True)
    order, first = np.argsort(inv.ravel(), kind='stable'), (np.cumsum(count) - count)[count == 2]
    a, b = f[order[first]], f[order[first + 1]]                   # triangles that share an edge
    i, j = np.r_[e[:, 0], e[:, 1]], np.r_[e[:, 1], e[:, 0]]
    many, x, moved = np.maximum(np.bincount(i, minlength=len(x)), 1)[:, None], x.copy(), np.zeros(len(x), bool)
    for _ in range(rounds):
        n = unit(np.cross(x[t[:, 1]] - x[t[:, 0]], x[t[:, 2]] - x[t[:, 0]]))
        back = (n[a] * n[b]).sum(1) < -.2
        go = np.setdiff1d(t[np.r_[a[back], b[back]]], still)
        x[go] += .6 * (np.stack([np.bincount(i, x[j, k], len(x)) for k in range(3)], 1) / many - x)[go]
        moved[go] = True
    return x, moved


def finish_edges(m, edge=None, thick=.0035, tuck=0., raised=0.):
    """Open edges of a garment (edge: which of its points, by their `id`, lie on one; None = all borders) are turned in: a rounded
    lip and a strip behind it. A trim is raised, and steps down to the cloth at its other edges."""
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
        base = dict(p=np.concatenate(strip), n=np.concatenate([a if hem else unit(a - b * .5)] + normals),
                    uv=np.concatenate([uv] + places), id=np.tile(m['id'][who], len(strip)))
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
    """The part of a mesh where f (one value per point) is positive, cut cleanly along f = 0. more: values per point, carried
    along. Returns the triangles, and `more` for the old and the new points."""
    on = f > 0
    many, corner = on[t].sum(1), lambda k, c: np.take_along_axis(k, (c[:, None] + np.arange(3)) % 3, 1)
    one, two = t[many == 1], t[many == 2]
    one, two = corner(one, on[one].argmax(1)), corner(two, on[two].argmin(1))
    # (kept, lost) ends of cut edges
    cuts = np.r_[one[:, [0, 1]], one[:, [0, 2]], two[:, [1, 0]], two[:, [2, 0]]]
    u, inv = np.unique(cuts, axis=0, return_inverse=True)
    new = [len(f) + q for q in np.split(inv.ravel(), np.cumsum([len(one), len(one), len(two)]))]
    k = (f[u[:, 0]] / (f[u[:, 0]] - f[u[:, 1]]))[:, None]
    tris = np.r_[t[many == 3], np.c_[one[:, 0], new[0], new[1]], np.c_[new[2], two[:, 1], two[:, 2]],
                 np.c_[new[2], two[:, 2], new[3]]]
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
    """Points x, moved in (against `way`, the direction out of the body) until they lie `gap` below all sheets of the mesh (p, t)
    between `high` above and `low` below them. Toward the edges of the mesh the gap fades (soft: over which length), so that no
    step shows there."""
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
        # sleeves end under something that starts at this share of the forearm
        self.snug = None
        self.fitted = False                                       # without loose folds: the layers below lie a little deeper
        self.collar_turns = False                                 # the tunic's collar turns with a raised hood, not only with the neck
        self.lining = None                                        # the material inside of a raised hood, if it is another one
        self.shins = None                                         # trousers end under something that starts at this height
        self.solid = True                                         # what guards cover is cut away below them
        self.within = {}                                          # the points of each layer that are stuck into something else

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
        """A finished piece. rule: points -> their weights (points, 65), asked once everything is on. layer: its name, if others
        lie on it."""
        self.pieces.append(dict(mesh, name=name, material=material, rule=rule, **more))
        if layer:
            self.rules[layer] = rule
            self.layer(layer, mesh['p'], mesh['t'], grow=.002)

    def hang(self, name, c, edge, fabric, seconds, hold=(), start=None, space=None, layer=True, finish=None, calm=None, rounds=8,
             **more):
        """Let a cut fall over what is worn. hold: points that stay where they are. finish: name, material, goal ... of its
        pieces. calm: where its creases are ironed out (points -> 0 .. 1), rounds: how wide ones."""
        t = time.time()
        space = space or self.space
        free = np.ones(c.count)
        for i in hold:
            free[np.asarray(i).ravel()] = 0
        x = space.push(c.points, fabric.thick, 20) if start is None else start
        x = drape(c, space, fabric, seconds, x, free, **more)
        if np.isnan(x).any():
            raise ArithmeticError(f'{name}: the cloth flew apart')
        if calm:
            x = space.push(x + (soften(c, x, rounds) - x) * calm(x)[:, None], fabric.thick)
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

    def tuck(self, name, above, gap, high=.03, soft=.03, only=None, skin=True):
        """Put a layer (or `only` some of its points) back under another one wherever it came through, but not into the skin
        (where one would see that)."""
        order = list(self.layers)
        if name in self.cloth and above in order and (only is not None or order.index(above) > order.index(name)):
            c, x, edge = self.cloth[name]
            if name == 'hood' and edge['down'] and above.startswith('guard'):
                new = self.press(x, *self.layers[above], gap)
            else:
                new = beneath(x, *self.layers[above], gap, self.outward(name), high, soft=soft)
            if skin:
                new = np.where(self.form.space.at(new)[0][:, None] < .0035, self.form.space.push(new, .0035, 6), new)
            if only is not None:
                new, x = x.copy(), new
                new[only] = x[only]
            self.cloth[name], self.layers[name] = (c, new, edge), (new, self.layers[name][1])

    def press(self, x, p, t, gap, high=.055, squeeze=.12):
        """What a shoulder plate (p, t) does to the folds of a pushed back hood: they lie under it, pressed flat but in the same
        order."""
        way = unit(x - np.where(x[:, :1] > 0, self.form.j['upperarm_l'], self.form.j['upperarm_r']))
        h, k = rays(p, t, x + way * high, -way, high + .03, last=True)
        below = high - np.nan_to_num(h)                           # how far each point lies under the plate already
        return x - way * np.where(k < 0, 0, np.maximum(gap + squeeze * (high + below) - below, 0))[:, None]

    def follow(self, name, above, near=.035, far=.085):
        """Under another layer a garment moves exactly like that layer. This is what keeps it inside in every pose."""
        if name not in self.cloth or above not in self.weights:
            return
        (c, x, e), (p, t) = self.cloth[name], self.layers[above]
        pairs = [(np.arange(len(x)), t)]
        # its mantle, not what goes with the head; a collar inside also goes with its neck
        if above == 'hood':
            o = self.cloth[above][2]
            level = np.zeros(len(p))
            level[o['grid'].ravel()] = np.repeat(o['level'], o['columns'])
            first = o['head_rows'] + (o['neck_rows'] if name == 'coat' or o['down'] else 2)
            if name == 'tunic' and self.collar_turns:             # then nothing slides on it when the head turns far
                first = 0
            pairs = [(np.arange(len(x)), t[(level[t] >= first).all(1)])]
        elif above == 'skirt':                                    # each leg follows the half of its side
            o = self.cloth[above][2]
            pairs = [(np.unique(np.r_[e['leg_' + s].ravel(), e['hip_' + s].ravel()]), t[np.isin(t, o['skirt_' + s]).all(1)])
                     for s in 'lr']
        w, new = self.weights[above], self.weights[name].copy()
        for i, t in pairs:
            k, share, d = nearest(p, t, x[i], far)
            m = np.where(k < 0, 0, 1 - smooth01((d - near) / (far - near)))[:, None]
            own = self.weights[name][i]
            new[i] = own + ((w[t[k]] * share[..., None]).sum(1) - own) * m
        self.weights[name] = new

    def arms_down(self, name, angle=36., back=12., rounds=24):
        """The arms hang most of the time, much lower than in the design pose, and there the cloth of the sleeves would crumple in
        the armpits: iron it in that pose. Returns the way from the design pose to that one for every point: matrices and
        shifts."""
        (c, x, e), w = self.cloth[name], self.weights[name]
        way, shift, near = np.tile(np.eye(3), (len(x), 1, 1)), np.zeros_like(x), np.zeros(len(x))
        for s, side in LIMB.items():
            joint, bones, (a, b) = self.form.j['upperarm_' + s], {'upperarm_' + s}, np.radians([-side * angle, back])
            for bone in rig.BONES:
                if rig.PARENT[bone] in bones:
                    bones.add(bone)
            arm = w[:, [N[k] for k in bones]].sum(1)[:, None]
            turn = np.array([[1, 0, 0], [0, np.cos(b), -np.sin(b)], [0, np.sin(b), np.cos(b)]])
            turn = turn @ [[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1]] - np.eye(3)
            way, shift = way + arm[..., None] * turn, shift - arm * (turn @ joint)
            near = np.maximum(near, 1 - smooth01((np.linalg.norm(x - joint - [side * .02, -.12, -.05], axis=1) - .09) / .06))
        y = (way @ x[..., None])[..., 0] + shift
        y += (soften(c, y, rounds) - y) * near[:, None]
        x = np.linalg.solve(way, (y - shift)[..., None])[..., 0]
        self.cloth[name], self.layers[name] = (c, x, e), (x, self.layers[name][1])
        return way, shift

    def grip(self, points, names=('hood', 'coat', 'skirt', 'tunic', 'trousers')):
        """Weights of the cloth that lies nearest: what belts, straps and plates are fastened to."""
        names = [n for n in names if n in self.cloth]
        p, t = self.worn(*names, skin=False)
        order = [n for n in self.layers if n in names]
        w = np.concatenate([self.weights[n] for n in order])
        k, share, _ = nearest(p, t, points, 1.)
        return (w[t[k]] * share[..., None]).sum(1)

    def in_hood(self, x, n, collar):
        """Places that one could only see by looking down into the hood, beside the neck. They are left out, but for a collar this
        wide (in a raised hood only its front): cloth on still shoulders would come out through the folds of a hood that turns
        with the head."""
        if 'hood' not in self.cloth:
            return np.zeros(len(x), bool)
        neck = self.form.j['neck_01']
        aside, up = np.hypot(x[:, 0], x[:, 2] - neck[2]), not self.cloth['hood'][2]['down']
        under = ~np.isnan(rays(*self.layers['hood'], x + n * .001, n, .12)[0])
        return under & (x[:, 1] > neck[1] - .15) & (aside < .20) & ((aside > collar) | up & (x[:, 2] < neck[2] + .02) &
                                                                    (collar < .09))

    def shown(self, name):
        """Which points of a layer stay. What another layer covers can only come through it, so it goes, but for a strip under
        every edge: 3 cm, and more where one can look under the edge. Trousers stay a hand's breadth further in, because the skirt
        flies."""
        x, t = self.layers[name]
        n, out, order = vertex_normals(x, t), self.outward(name), list(self.layers)
        later = [k for k in order[order.index(name) + 1:] if self.solid or not k.startswith('guard')]
        covered = (~np.isnan(rays(*self.worn(*later, skin=False), x - out * .004, out, .10)[0]) if later
                   else np.zeros(len(x), bool))
        covered[self.within.get(name, [])] = True
        seen = peep(*self.worn(skin=False), x, n) & ~self.in_hood(x, n, (.062 if self.fitted else .080) if name == 'tunic' else 0.)
        seen[self.within.get(name, [])] = False
        neck = self.form.j['neck_01']
        aside, high = np.hypot(x[:, 0], x[:, 2] - neck[2]), x[:, 1] - neck[1]
        if name == 'tunic' and self.fitted and 'coat' in self.cloth:              # below the collar and well inside of the coat's sleeves: never seen
            e, inside = self.cloth[name][2], high < -.12
            for s in 'lr':
                arm = e['sleeve_' + s]
                inside[arm] = (np.linspace(0, e['reach'], len(arm)) < self.cloth['coat'][2]['reach'] - .30)[:, None]
            covered, seen = covered | inside, seen & ~inside
        far, eye = spread_from(~covered, t, x, .14), spread_from(seen, t, x, .08)
        if name == 'trousers':
            return np.minimum(far, eye) < .07
        collar = (aside < .12) & (high > -.10)
        stays = (far < .03) | (eye < .015) & (far < (.12 if name == 'coat' else .06)) | (eye < .03) & collar
        # it lies around the bare neck: a collar
        if 'hood' in self.cloth and self.cloth['hood'][2]['down']:
            stays &= (aside > .13) | (high < -.10)                # inside would only show in scraps between its folds
        return stays

    def line_hood(self, m, deep=.0024):
        """The inside of a raised hood (m: its finished cloth) in a cloth of its own: the same mesh with the same bones, turned over and
        a little further in, so that neither ever comes out through the other."""
        e = self.cloth['hood'][2]
        inner = np.zeros(self.cloth['hood'][0].count, bool)
        inner[e['grid'][e['level'] < e['head_rows'] + e['neck_rows'] // 2]] = True
        t = m['t'][inner[m['id'][m['t']]].all(1)]
        ids, t = np.unique(t, return_inverse=True)
        self.pieces.append(dict(p=m['p'][ids] - m['n'][ids] * deep, t=t.reshape(-1, 3)[:, ::-1], n=-m['n'][ids], uv=m['uv'][ids],
                                w65=m['w65'][ids], name='Hood', material=self.lining))

    def finish(self):
        """Put the layers in order, give them their bones, cut away what nobody ever sees, finish the edges."""
        guards = [k for k in self.layers if k.startswith('guard')]
        for name in ('hood', 'coat', 'skirt'):
            for above in ['strap', 'belt', 'sash'] + guards:
                self.tuck(name, above, .0062, soft=.004)
        for name, above, gap, high in (('coat', 'hood', .008, .07), ('tunic', 'coat', .008, .03), ('tunic', 'hood', .014, .07)):
            self.tuck(name, above, gap + .004 * self.fitted, high)
        self.tuck('trousers', 'skirt', .016, .04, soft=.006)
        # much room where strides and squats
        seat = np.flatnonzero(self.cloth['trousers'][1][:, 2] < -.03)
        # press the legs against the coat
        self.tuck('trousers', 'skirt', .032, .04, only=seat, skin=False)
        for name, inside in self.within.items():
            for above in [k for k in self.layers if k.startswith(('boot', 'shin') if name == 'trousers' else ('bracer', 'wrap'))]:
                self.tuck(name, above, .003, soft=.006, only=inside)
        for name, (c, x, e) in self.cloth.items():
            if name == 'hood':
                below = 'coat' if 'coat' in self.cloth else 'tunic'
                self.weights[name] = self.field.hood(c, x, e, *self.layers[below], self.weights[below])
            else:
                self.weights[name] = getattr(self.field, {'tunic': 'upper', 'coat': 'upper'}.get(name, name))(c, x, e)
        for name in [k for k in self.layers if k.startswith(('boot', 'shin', 'wrap', 'guard', 'cuirass'))]:
            self.weights[name] = self.rules[name](self.layers[name][0])
        for above in guards:
            self.follow('hood', above, .012, .035)
        for name, above in (('coat', 'hood'), ('tunic', 'coat'), ('tunic', 'hood'), ('trousers', 'skirt')):
            self.follow(name, above)
            for k in guards if name == 'coat' or (name, above, self.solid) == ('tunic', 'coat', False) else ():
                self.follow(name, k, .012, .035)
        for s in 'lr':
            for name, above in (('tunic', 'bracer_'), ('tunic', 'wrap_'), ('coat', 'bracer_'), ('coat', 'wrap_'),
                                ('trousers', 'boot_'), ('trousers', 'shin_')):
                self.follow(name, above + s, .012, .035)
        for above in [k for k in self.layers if k.startswith('cuirass') and 'strap' not in k]:
            self.follow('tunic', above, .016, .045)
        poses = {name: self.arms_down(name) for name in ('tunic', 'coat') if name in self.cloth}
        for name, (c, x, e) in self.cloth.items():
            spec = dict(self.goals[name])
            part, material, goal, sewn = spec.pop('name'), spec.pop('material'), spec.pop('goal'), spec.pop('sewn', {})
            strips = {**STRIPS, **spec.pop('strips', {})}
            keep = self.shown(name) if name in ('tunic', 'coat', 'trousers') else None
            for k, m in tailor(c, x, goal, keep=keep, pose=poses.get(name), **spec).items():
                m['w65'] = self.weights[name][m['id']]
                if k in sewn:                                     # a panel of another cloth
                    self.pieces.append(dict(m, name=part + 'Panels', material=sewn[k]))
                    continue
                self.pieces.append(dict(m, name=part, material='trim' if k else material, **({'strip': strips[k]} if k else {})))
                if name == 'hood' and not k and self.lining and not e['down']:
                    self.line_hood(m)
        for m in self.pieces:
            if 'rule' in m:
                m['w65'] = m.pop('rule')(m['p'])


def hidden_skin(body, pieces, raised, margin=.045, tight=.012, snug=None):
    """Skin that stays covered in every pose: no way out from there, and not close to a place that has one. tight: how close,
    under what never moves against the skin (wraps, bracers, boots). Beside the neck in a hood (raised: also behind it), where moving
    shoulders would push it up through the folds, still closer. snug: how close under a closed shirt, whose collar goes with the neck."""
    def worn(*names):
        some = [(m['p'], m['t']) for m in pieces if not names or m['name'] in names] or [(np.zeros((1, 3)), np.zeros((0, 3), int))]
        first = np.cumsum([0] + [len(p) for p, _ in some])
        return np.concatenate([p for p, _ in some]), np.concatenate([t + a for (_, t), a in zip(some, first)])

    x, own, head = body.design, body.tris, body.regions['head']
    n = np.where(body.design_normals.any(1, keepdims=True), body.design_normals, [0, 0, 1.])
    neck = body.design_world[N['neck_01'], :3, 3]
    beside = (x - neck) * [1, 0, 1]
    aside = np.linalg.norm(beside, axis=1)
    under = lambda ways, reach, *names: np.any([~np.isnan(rays(*worn(*names), x - n * .004, way, reach)[0]) for way in ways], 0)
    ring = own.ravel()[(np.abs(x[own.ravel(), 1] - neck[1] - .03) < .01) & (np.abs(beside[own.ravel(), 2]) < .02)]
    inside = under((n, beside + 1e-6, unit(beside) + [0, .7, 0]), .16, 'Hood')
    inside &= ((aside > np.median(aside[ring]) + .006) | raised & (beside[:, 2] < 0)) & (aside < .20) & (x[:, 1] > neck[1] - .15)
    p, t = worn()
    free = head | peep(np.r_[p, x], np.r_[t, own[~head[own].any(1)] + len(p)], x, n) & ~inside
    firm = under((n,), .03, *{m['name'] for m in pieces} & {'HandWraps', 'Wraps', 'Bracers', 'Boots', 'ShinWraps'})
    room = margin
    if snug:                                                      # shoulder blades that touch the shirt from inside are not to be seen either
        shirt = ~np.isnan(rays(*worn('Tunic', 'TunicPanels'), x - n * .015, n, .045)[0])
        free, room = free & ~shirt, np.where(shirt, snug, margin)
    return spread_from(free, own, x, margin) >= np.where(inside, .005, np.where(firm, tight, room))
