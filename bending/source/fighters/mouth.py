"""What an open mouth shows: two rows of teeth in their gums, a tongue, and the dark behind them. It is one mesh that uses the picture of
the eyes (both are wet), so it costs no material.

The teeth stand where MakeHuman's own teeth (CC0) stand in this person's jaws: one tooth after the other is measured there and rebuilt with a
few triangles as part of a band, with the gaps, the gums and the grain of the enamel in the picture. The lower band turns with the jaw as one
piece. The inside of the cheeks is MakeHuman's, the piece of its skin mesh that skin.py leaves out.
"""
import os
from functools import lru_cache

import numpy as np

import body as human
import faces
from body import N, SKIN, base_mesh, step, unit
from parts import Part, vertex_normals
from skin import linear, noise
from thin import thin

TEETH = os.path.join(human.rig.ROOT, 'assets', 'makehuman', 'system', 'teeth', 'teeth_base', 'teeth_base')
COUNT, FINE = 14, 8                                               # teeth in a row; how many of them in front have a rounded shape
# where things lie in the picture that eyes and mouth share: (left, top, right, bottom) in pixels
PICTURE = 1024, 768
UPPER, LOWER, TONGUE, CHEEK = (770, 2, 830, 766), (834, 2, 894, 766), (900, 4, 1020, 250), (900, 260, 1020, 380)


@lru_cache(None)
def _proxy():
    """MakeHuman's teeth: the three points each of their points hangs on with its shares and distance, the measures of that distance, and the
    single teeth as lists of points."""
    size, rows, on = {}, [], False
    with open(TEETH + '.mhclo') as text:
        for p in map(str.split, text):
            if on and len(p) == 9:
                rows.append(p)
            elif p and p[0].endswith('_scale'):
                size['xyz'.index(p[0][0])] = int(p[1]), int(p[2]), float(p[3])
            on = on or p[:1] == ['verts']
    rows = np.array(rows, float)
    root = np.arange(len(rows))
    with open(TEETH + '.obj') as text:
        f = np.array([[int(c.split('/')[0]) - 1 for c in line.split()[1:5]] for line in text if line.startswith('f ')])
    while True:                                                   # points that are joined by faces are one tooth
        low = root[f].min(1)
        new = root.copy()
        for k in range(4):
            np.minimum.at(new, f[:, k], low)
        new = new[new]
        if (new == root).all():
            break
        root = new
    ids, count = np.unique(root, return_counts=True)
    return rows[:, :3].astype(int), rows[:, 3:6], rows[:, 6:], size, [np.flatnonzero(root == i) for i in ids[count < 200]]


def helpers(name):
    v, _, f, _, g = base_mesh()
    return np.unique(f[g == 'helper-' + name])


def band(person, upper):
    """One row of teeth: (points in MakeHuman's space (columns, rows, 3), places in the picture (columns, rows, 2))."""
    refs, share, off, size, teeth = _proxy()
    v = person.human
    scale = np.array([abs(v[a, k] - v[b, k]) / s for k, (a, b, s) in sorted(size.items())])
    p = np.einsum('nk,nkc->nc', share, v[refs]) + off * scale
    mine = np.isin(refs[:, 0], helpers('upper-teeth' if upper else 'lower-teeth'))
    row = sorted((t for t in teeth if mine[t[0]]), key=lambda t: p[t, 0].mean())[1:-1]
    middle = np.array([p[t].mean(0) for t in row])
    along = unit((np.gradient(middle, axis=0)) * [1, 0, 1])
    out = np.cross(along, [0, 1., 0])
    out *= np.sign((out * (middle - [0, 0, middle[:, 2].min()])).sum(1))[:, None]
    points, places, down = [], [], -1 if upper else 1
    left, top, right, bottom = UPPER if upper else LOWER
    for k, t in enumerate(row):
        q = p[t] - middle[k]
        a, o, y = q @ along[k], q @ out[k], q[:, 1] * down        # y grows from the gum to the biting edge
        half, front, back, edge, gum = np.abs(a).max(), o.max(), o.min(), y.max(), y.min()
        fine = abs(k - (COUNT - 1) / 2) < FINE / 2
        for x in ((-1, -.58, .58) if fine else (-1, 0)) + ((1,) if k == COUNT - 1 else ()):
            gap = abs(x) == 1
            f, e = front - (.0008 if gap else 0), edge - (.0006 if gap else 0)
            high = edge - gum
            line = [(f + .0009, gum - .0022), (f - .0002, gum + .18 * high), (f - .0001, gum + .62 * high), (.55 * f + .0002, e),
                    (.35 * back, e - .0002), (back, gum)]
            s = (k + .5 + x / 2) / COUNT
            for j, (depth, level) in enumerate(line):
                points.append(middle[k] + along[k] * a_(x, half) + out[k] * depth + [0, level * down, 0])
                places.append((left + (right - left) * (0, .30, .55, .72, .82, 1.)[j], top + (bottom - top) * s))
    n = len(points) // 6
    return np.array(points).reshape(n, 6, 3), np.array(places).reshape(n, 6, 2)


def a_(x, half):
    return x * half * .985


def with_jaw(person, points, raw):
    """Points that are fixed to the lower jaw, after a move `raw` of MakeHuman's mesh: turned and shifted as one piece."""
    i = helpers('lower-teeth')
    a, b = person.human[i], person.human[i] + raw[i]
    u, _, vt = np.linalg.svd((a - a.mean(0)).T @ (b - b.mean(0)))
    turn = (u @ np.diag([1, 1, np.linalg.det(u @ vt)]) @ vt).T
    return (points - a.mean(0)) @ turn.T + b.mean(0)


@lru_cache(None)
def cheeks():
    """The quads of the mouth's inside."""
    v, _, f, _, g = base_mesh()
    f = f[g == 'body']
    seen = {tuple(sorted(q)) for q in human.skin_faces()[0].tolist()}
    c = v[f].mean(1)
    near = (np.abs(c[:, 0]) < .5) & (c[:, 1] > 6.1) & (c[:, 1] < 7.05) & (c[:, 2] > .4)
    return np.array([q for q in f[near] if tuple(sorted(q.tolist())) not in seen])


def grid(columns, rows):
    k = np.arange(columns * rows).reshape(columns, rows)
    a, b, c, d = (x.ravel() for x in (k[:-1, :-1], k[1:, :-1], k[:-1, 1:], k[1:, 1:]))
    return np.concatenate([np.stack([a, c, b], 1), np.stack([b, c, d], 1)])


def build(person):
    """-> Part 'Mouth' in the rest pose, with the shapes that move it."""
    moves, raws, _ = faces.shapes(person)
    head = lambda p: faces.in_head(person, p)
    points, uv, tris, dark, joints, weights, steps, count = [], [], [], [], [], [], {k: [] for k in raws}, 0

    def add(p, t, place, light, go, j=None, w=None):
        nonlocal count
        points.append(p), uv.append(place / np.array(PICTURE)), tris.append(t + count), dark.append(np.broadcast_to(light, len(p)))
        joints.append(np.tile([N['Head'], 0, 0, 0], (len(p), 1)) if j is None else j)
        weights.append(np.tile([1., 0, 0, 0], (len(p), 1)) if w is None else w)
        for k in raws:
            steps[k].append(go(k) - p)
        count += len(p)

    fixed = lambda k, p: head(with_jaw(person, p, raws[k]))
    for upper in (True, False):
        g, place = band(person, upper)
        keep = slice(0, 5) if upper else slice(0, 6)              # nobody sees the upper teeth from behind
        g, place = g[:, keep], place[:, keep]
        n, m = g.shape[:2]
        p, t = g.reshape(-1, 3), grid(n, m)
        q = head(p)
        out = np.cross(q[t[:, 1]] - q[t[:, 0]], q[t[:, 2]] - q[t[:, 0]])
        front = np.arange(len(t)) % (m - 1) == 1
        if (out[front][:, 2]).sum() < 0:
            t = t[:, ::-1]
        far = np.abs(np.arange(n) / (n - 1) * 2 - 1)
        light = np.repeat((1 - .72 * step((far - .25) / .75))[:, None], m, 1) * [.55, .85, 1, 1, .8, .45][:m] if upper else \
            np.repeat((1 - .72 * step((far - .25) / .75))[:, None], m, 1) * [.45, .75, .92, 1, .9, .5]
        add(q, t, place.reshape(-1, 2), light.ravel(),
            (lambda k, p=p: head(p + raws[k][helpers('upper-teeth')].mean(0))) if upper else (lambda k, p=p: fixed(k, p - [0, .0018 * (k == 'effort_mouth'), 0])))    # a shout shows less of the lower teeth

    v, _, f, _, group = base_mesh()                               # the tongue
    f = f[group == 'helper-tongue']
    ids, f = np.unique(f, return_inverse=True)
    f = f.reshape(-1, 4)
    p = person.human[ids]
    q, t = head(p), np.concatenate([f[:, [0, 1, 2]], f[:, [0, 2, 3]]])
    t = t[[len(set(x)) == 3 for x in t.tolist()]]
    share = lambda k: (q[:, k] - q[:, k].min()) / np.ptp(q[:, k])
    left, top, right, bottom = TONGUE
    place = np.stack([left + (right - left) * share(0), bottom - (bottom - top) * share(2)], 1)
    normals = vertex_normals(q, t)
    t = thin([q], t, np.arange(len(q)), place / np.array(PICTURE), normals, 72, .3 + share(2), uv_size=.02)
    add(q, t, place, (.12 + .80 * step((share(2) - .25) / .6)) * (.55 + .45 * step(normals[:, 1] + .5)), lambda k: fixed(k, p))

    ids, f = np.unique(cheeks(), return_inverse=True)             # the inside of the cheeks
    f = f.reshape(-1, 4)
    q, t = person.design[ids], np.concatenate([f[:, [0, 1, 2]], f[:, [0, 2, 3]]])
    t = t[[len(set(x)) == 3 for x in t.tolist()]]
    left, top, right, bottom = CHEEK
    z = share_ = (q[:, 2] - q[:, 2].min()) / np.ptp(q[:, 2])
    place = np.stack([left + (right - left) * (q[:, 0] - q[:, 0].min()) / np.ptp(q[:, 0]), bottom - (bottom - top) * share_], 1)
    # the bag must never come out through the cheeks: whatever lies less than 3 mm below the skin is pushed in, but for its rim on the lips
    pair, twice = np.unique(np.sort(np.concatenate([t[:, [0, 1]], t[:, [1, 2]], t[:, [2, 0]]]), 1), axis=0, return_counts=True)
    rim = np.isin(np.arange(len(q)), pair[twice == 1])
    deep = .003 * step(np.linalg.norm(q[:, None] - q[None, rim], axis=2).min(1) / .006)
    f = faces.open_tris()
    near = np.unique(f[(np.abs(person.design[f] - q.mean(0)) < .07).all((1, 2))])

    def inside(who, p):
        for _ in range(4):
            k = near[np.linalg.norm(p[:, None] - who.design[None, near], axis=2).argmin(1)]
            high = ((p - who.design[k]) * who.design_normals[k]).sum(1)
            p = p - (np.maximum(high + deep, 0) * ~rim)[:, None] * who.design_normals[k]
        return p
    go = {k: inside(faces.moved(person, moves[k]), q + moves[k][ids]) for k in raws}
    q = inside(person, q)
    normal = vertex_normals(q, t)
    t = thin([q, go['effort_mouth'], go['smirk_mouth']], t, np.arange(len(q)), place / np.array(PICTURE), normal, 190, .3 + z ** 2, uv_size=.01)
    add(q, t, place, .03 + .75 * step((z - .45) / .55), lambda k: go[k], person.joints[ids], person.weights[ids])

    points, uv, tris, dark, joints, weights = (np.concatenate(x) for x in (points, uv, tris, dark, joints, weights))
    n = vertex_normals(points, tris)
    rest, turned = human.unpose(points, joints, weights, person.design_world, n)
    shapes = {}
    for k, d in steps.items():
        d = np.concatenate(d)
        if np.abs(d).max() > 1e-4:
            shapes[k] = faces.rest(person, joints, weights, points, points + d, n, unit(vertex_normals(points + d, tris) + 1e-9))
    return Part('Mouth', rest, tris, joints, weights, 'eyes', uv=uv, normals=turned, color=np.repeat(dark[:, None], 3, 1), kind='mouth', shapes=shapes)


def gloss():
    """A small picture beside the big one: how much of the clear, wet coat a place has (red) and how rough it is below (green)."""
    out = np.zeros((PICTURE[1] // 8, PICTURE[0] // 8, 3), np.uint8)
    out[:] = 255, 128, 0
    for (left, top, right, bottom), coat, rough in ((UPPER, 90, 120), (LOWER, 90, 120), (TONGUE, 60, 150), (CHEEK, 10, 235)):
        out[max(top // 8 - 1, 0):bottom // 8 + 1, left // 8:right // 8 + 1] = coat, rough, 0
    return out


def paint(colour, height):
    """Teeth, gums, tongue and cheeks into the picture. colour: (768, 1024, 3) logarithm of the light, height: (768, 1024) metres."""
    tone = lambda *c: np.log(linear(np.array(c) / 255.))
    ivory, root, gum, wet = tone(150, 134, 108), tone(118, 94, 62), tone(112, 50, 47), tone(80, 28, 28)

    def field(box):
        left, top, right, bottom = box
        s = slice(max(top - 2, 0), bottom + 2), slice(left - 2, right + 2)
        y, x = np.mgrid[s]
        x, y = (x + .5 - left) / (right - left), (y + .5 - top) / (bottom - top)
        spots = np.stack([x * .012, y * .10, x * 0 + left], -1).reshape(-1, 3).astype(np.float32)
        return s, x, y, lambda size, seed, n=1: noise(spots, size, seed, n).reshape(x.shape)

    for box, seed in ((UPPER, 3), (LOWER, 9)):
        s, x, y, grain = field(box)
        k = np.clip(np.floor(y * COUNT), 0, COUNT - 1).astype(int)
        side = (y * COUNT - k) * 2 - 1
        r = np.random.default_rng(seed)
        line = .30 + .10 * side ** 2 * -1 + r.normal(0, .012, COUNT)[k] + .02 * grain(.002, seed)     # scalloped: the gum climbs between two teeth
        line = line + .13 * np.clip(np.abs(side) - .55, 0, 1)
        tooth = step((x - line) / .05 + .5)
        c = ivory + r.normal(0, .05, COUNT)[k][..., None] + (.05 * grain(.0012, seed + 1))[..., None]
        c = c + (np.exp(-np.clip(x - line, 0, 1) / .10) * .75)[..., None] * (root - ivory)
        c = c - (step((x - .63) / .10) * step((.80 - x) / .05) * .10)[..., None] * [1.3, 1., .6]               # the edge is glassy
        c = c - (1.5 * np.exp(-((1 - np.abs(side)) / .085) ** 2) * step((x - line) / .06))[..., None] * [.8, 1., 1.1]
        flesh = gum + (.16 * grain(.004, seed + 2) + .10 * grain(.0015, seed + 3))[..., None] + (.25 * np.exp(-((x - line) / .06) ** 2))[..., None] * [-.1, -.5, -.5]
        colour[s] = c * tooth[..., None] + flesh * (1 - tooth[..., None])
        height[s] = tooth * .00018 * (1 - np.abs(side) ** 4) + .00001 * grain(.001, seed + 4)
    s, x, y, grain = field(TONGUE)
    spots = grain(.0009, 21, 2)
    colour[s] = tone(118, 58, 55) + (.12 * spots + .14 * grain(.006, 22) - .35 * np.exp(-((x - .5) / .035) ** 2) * step(y / .3))[..., None] * [.7, 1, 1]
    height[s] = .00004 * spots - .0002 * np.exp(-((x - .5) / .04) ** 2)
    s, x, y, grain = field(CHEEK)
    colour[s] = wet + (.15 * grain(.004, 23))[..., None]
