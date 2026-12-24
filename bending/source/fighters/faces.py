"""What a face can do: the shapes (morph targets) that every fighter's skin, brows, lashes, eyes and mouth carry.

A shape is a mix of MakeHuman's muscle movements (CC0, made for every kind of face), put on this person's own face before it is carried
onto the bones, so a broad jaw opens as a broad jaw. Three things are worked out here because no table can know them: closed lids meet
without a gap and lie on the ball of this eye; the lower teeth and the tongue go with the jaw; clenched and spread hands show their
knuckles and tendons.

Every expression comes in two halves, `effort` (brows, lids, cheeks, nose) and `effort_mouth` (lips and jaw), so that a game can shut
the mouth behind a mask, or let somebody speak with a frown. For the whole face give both the same weight. bending/game/expressions.ts does that.

    blink                               both lids shut
    breath                              nostrils and lips at the top of a breath
    focus, focus_mouth                  a fight: knitted brows, narrowed eyes, set jaw
    effort, effort_mouth                a blow with everything behind it: the mouth wide open, the nose wrinkled
    pain, pain_mouth                    hit: eyes pressed shut, teeth bared
    smirk, smirk_mouth                  won: one corner of the mouth up, one brow lifted
    look_side, look_up                  the eyes turn (weights -1 .. 1; + is the fighter's left, and up); only on the eyes
    fist_l, fist_r, open_l, open_r      knuckles of a clenched hand, tendons of a spread one; only on the skin
"""
import copy
from functools import lru_cache

import numpy as np

import body as human
from body import N, SKIN, base_mesh, step, target, unit, unpose
from head import balls, lids
from parts import vertex_normals

# MakeHuman's units with their shares; * stands for left and right
SHAPES = {
    'blink': {'eye-*-closure': 1.},
    'breath': {'nose-*-dilatation': .9, 'mouth-parling': .16, 'mouth-part-later': .05},
    'focus': {'eyebrows-*-down': 1.05, 'eye-*-slit': .42, 'nose-*-elevation': .10, 'nose-compression': .8},
    'focus_mouth': {'mouth-compression': .22, 'mouth-depression': .30, 'mouth-elevation': .10},
    'effort': {'eyebrows-*-down': 1.15, 'eye-*-slit': .62, 'nose-*-elevation': .85, 'nose-*-dilatation': 1.2, 'nose-compression': 1.},
    'effort_mouth': {'mouth-open': .72, 'mouth-upward-retraction': .88, 'mouth-retraction': .35, 'mouth-elevation': .30, 'neck-platysma': .8},
    'pain': {'eyebrows-*-down': .75, 'eyebrows-*-inner-up': .45, 'eye-left-closure': .80, 'eye-right-closure': .62, 'nose-*-elevation': .75,
             'nose-compression': 1.},
    'pain_mouth': {'mouth-upward-retraction': .62, 'mouth-retraction': .45, 'mouth-depression-retraction': .55, 'mouth-open': .10, 'neck-platysma': .9},
    'smirk': {'eye-*-slit': .16, 'eyebrows-left-extern-up': .30, 'eyebrows-right-down': .22},
    'smirk_mouth': {'mouth-corner-puller': 1.},
}
HANDS = 'fist_l', 'fist_r', 'open_l', 'open_r'
SIDE, UP = 14., 9.                                                # degrees that the eyes turn at look_side = 1, look_up = 1
NARROW = {'focus': .34, 'effort': .46, 'smirk': .14}               # narrow eyes would shut from what only narrows wide ones: at most so far
#                                                                   (a recipe's `narrow` makes it less still, where the fewer triangles of a face hide more of the eye)
RECEDE = .0010                                                    # metres the eyeball gives way under a shut lid: halfway a lid moves on a
#                                                                   straight line, not on an arc, and the ball must not look through it


def races(person):
    """{people: share} that the units are mixed for."""
    r = person.recipe.get('face', {}).get('race') or person.recipe['macro'].get('race', {'caucasian': 1.})
    return {k: v / sum(r.values()) for k, v in r.items()}


def pushed(person, units):
    """How far a mix of units moves every point of MakeHuman's mesh, helpers too: metres, (19158, 3)."""
    out = np.zeros_like(person.human)
    for name, share in units.items():
        for unit_ in [name.replace('*', s) for s in ('left', 'right')] if '*' in name else [name]:
            for race, part in races(person).items():
                i, d = target(f'expression/units/{race}/{unit_}')
                out[i] += share * part * d * .1
    return out


@lru_cache(None)
def _soft():
    return human.smooth(human.human_weights(), 4)


def carried(person, d):
    """The same for the skin in the design pose, (13380, 3)."""
    v = person.human[:SKIN]
    return person.carry(v + d[:SKIN], _soft()) - person.carry(v, _soft())


def in_head(person, points):
    """Helpers of MakeHuman's mesh that hang on the skull (metres in its space) in the design pose."""
    w = np.zeros((len(points), len(human.rig.BONES)))
    w[:, N['Head']] = 1
    return person.carry(points, w)


def lid_edges(person, s):
    """The points of the upper and the lower lid's edge, both from corner to corner, with their x away from the nose."""
    ring, sg = lids()[s], 1 if s == 'l' else -1
    x, y = person.design[ring, 0] * sg, person.design[ring, 1]
    a, b = x.argmin(), x.argmax()
    above = y > np.interp(x, (x[a], x[b]), (y[a], y[b])) + 1e-5
    line = lambda k: ring[k[np.argsort(x[k])]]
    corners = [a, b]
    return line(np.unique(np.r_[np.flatnonzero(above), corners])), line(np.unique(np.r_[np.flatnonzero(~above), corners])), sg


def on_the_ball(person, d, shut=(), most=1.):
    """Lids slide over the eyeball. shut: the eyes ('l', 'r') whose lids have to meet. -> the corrected move, and the share of each opening
    that is closed (never more than `most`)."""
    d, closed = d.copy(), {}
    for s, (middle, radius) in balls(person).items():
        up, low, sg = lid_edges(person, s)
        p = person.design
        x = lambda i: p[i, 0] * sg
        near = np.flatnonzero((np.linalg.norm(p - middle, axis=1) < radius + .011) & (p[:, 2] > middle[2]))
        if s in shut:
            floor = np.interp(x(up), x(low), p[low, 1] + d[low, 1]) - .0003
            want = np.where(d[up, 1] < -.0008, (floor - p[up, 1]) / np.minimum(d[up, 1], -.0008), 1.)
            k = np.interp(x(near), x(up), np.clip(want, .4, 1.8))
            down = d[near, 1] < 0
            d[near[down]] *= k[down, None]
        q = p[near] + d[near] - middle
        far, was = np.linalg.norm(q, axis=1), np.linalg.norm(p[near] - middle, axis=1)
        least = radius + .0005 + .35 * np.clip(was - radius, 0, .003)
        k = (np.linalg.norm(d[near], axis=1) > .0003) & (far < least)
        d[near[k]] += (q * (least / np.maximum(far, 1e-6) - 1)[:, None])[k]
        gap = lambda e: np.interp(0, x(up) - middle[0] * sg, (p + e)[up, 1]) - np.interp(0, x(low) - middle[0] * sg, (p + e)[low, 1])
        share = 1 - gap(d) / gap(d * 0)
        if share > most:
            edge = np.linalg.norm(p[:, None] - p[None, np.r_[up, low]], axis=2).min(1)
            d *= 1 - (1 - most / share) * step((.012 - edge) / .010)[:, None]
            share = 1 - gap(d) / gap(d * 0)
        closed[s] = float(np.clip(share, 0, 1))
    return d, closed


def set_jaw(person):
    """The chewing muscle in front of each ear, swollen by clenched teeth."""
    p, out = person.design, np.zeros((SKIN, 3))
    for s in 'lr':
        jaw, ear, corner = (person.landmarks[f'{k}_{s}'] for k in ('jaw', 'ear', 'mouth_corner'))
        at = jaw + .22 * (ear - jaw) + .10 * (corner - jaw)
        k = np.exp(-(((p - at) / [.022, .020, .017]) ** 2).sum(1)) * (person.regions['head'])
        out += (.0026 * k)[:, None] * person.design_normals
    return out


def one_sided(person, d, s='l', other=.18):
    """The same move, almost only on one side of the face."""
    x = person.design[:, :1] * (1 if s == 'l' else -1)
    return d * (other + (1 - other) * step(x / .030 + .45))


def hand(person, name):
    """What bones cannot do. A clenched hand: the knuckles stand up under tight skin, with a dip between them. A spread one: the tendons
    stand out, the knuckles sink in, and the balls of the palm grow round."""
    kind, s = name.split('_')
    p, n, at = person.design, person.design_normals, lambda b: person.design_world[N[f'{b}_{s}'], :3, 3]
    mine = person.full_weights[:, [N[b] for b in N if b.endswith('_' + s) and b.split('_')[0] in ('hand', *human.FINGERS)]].sum(1)
    fingers = ('index', 'middle', 'ring', 'pinky')
    side = unit(at('pinky_01') - at('index_01'))
    back = unit(np.cross(at('middle_01') - at('hand'), side))
    back = back if back @ _top(person, s) > 0 else -back
    over = step((n @ back) / .7)                                  # 1 on the back of the hand
    out = np.zeros(SKIN)
    lump = lambda c, r: np.exp(-((p - c) ** 2).sum(1) / (2 * r * r))
    for a, f in enumerate(fingers):
        big = (1., 1.12, .95, .8)[a]
        c = at(f + '_01')
        high = c + back * .009
        if kind == 'fist':
            out += .0026 * big * lump(high, .0062) * over + .0012 * big * lump(at(f + '_02') + back * .007, .0048) * over
            if a < 3:
                out -= .0020 * lump((high + at(fingers[a + 1] + '_01') + back * .009) / 2 - .004 * unit(c - at('hand')), .0052) * over
        else:
            out -= .0007 * big * lump(high, .0055) * over
            u = c - at('hand')                                    # the tendon
            t = np.clip((p - at('hand')) @ u / (u @ u), 0, 1)
            off = p - at('hand') - t[:, None] * u
            across = off - (off @ back)[:, None] * back
            out += .0015 * np.exp(-(across ** 2).sum(1) / (2 * .0026 ** 2)) * over * step((t - .25) / .3) * step((1. - t) / .15)
    if kind == 'open':
        inner = step(-(n @ back) / .7)
        thumb = .55 * at('thumb_02') + .45 * at('hand')
        heel = .5 * at('pinky_01') + .5 * at('hand')
        out += .0010 * inner * (lump(thumb, .014) + .8 * lump(heel, .014))
        out -= .0010 * inner * lump((at('middle_01') + at('hand')) / 2, .011)
    return (out * mine)[:, None] * n


def _top(person, s):
    """Which way the back of a hand looks: where the knuckles of a bent finger point away from."""
    a, b, c = (person.design_world[N[f'middle_0{k}_{s}'], :3, 3] for k in (1, 2, 3))
    return unit(unit(b - a) - unit(c - b))


def shapes(person):
    """-> ({name: (13380, 3) move of the skin in the design pose}, {name: raw move of MakeHuman's mesh}, {name: share of closed lids})."""
    if hasattr(person, '_shapes'):
        return person._shapes
    moves, raws, closed = {}, {}, {}
    for name, units in SHAPES.items():
        raw = pushed(person, units)
        d = carried(person, raw)
        if name == 'focus_mouth':
            d += set_jaw(person)
        if name == 'smirk_mouth':
            d = one_sided(person, d)
        if not name.endswith('_mouth'):
            d, lids = on_the_ball(person, d, 'lr' if name == 'blink' else '', NARROW.get(name, 1.) * (person.recipe.get('narrow', 1.) if name in NARROW else 1.))
            closed[name] = round(float(np.mean(list(lids.values()))), 3)
        moves[name], raws[name] = d, raw
    for name in HANDS:
        moves[name] = hand(person, name)
    person._shapes = moves, raws, closed
    return person._shapes


@lru_cache(None)
def open_tris():
    """The triangles of the whole skin without the ones that close the lips."""
    from skin import SLIT
    f = human.skin_faces()[0][:SLIT]
    return np.concatenate([f[:, [0, 1, 2]], f[:, [0, 2, 3]]])


def moved(person, d):
    """The same person with that face."""
    p = copy.copy(person)
    p.design = person.design + d
    p.design_normals = person.design_normals + vertex_normals(p.design, open_tris()) - vertex_normals(person.design, open_tris())
    p.design_normals = unit(p.design_normals)
    return p


def rest(person, joints, weights, before, after, n_before, n_after):
    """A move in the design pose -> (move, turned normals) in the rest pose, for the file."""
    a, b = (unpose(p, joints, weights, person.design_world, n) for p, n in ((before, n_before), (after, n_after)))
    return b[0] - a[0], b[1] - a[1]


@lru_cache(None)
def lips():
    """The strip that closes the lips belongs to the lower one: (its points on the upper lip, the points of the lower lip's edge)."""
    from skin import SLIT
    f, v = human.skin_faces()[0], base_mesh()[0]
    i = np.unique(f[SLIT:])
    x, y = v[i, 0], v[i, 1]
    a, b = x.argmin(), x.argmax()
    # two chains of points run along the strip; the one that starts at the highest point is the upper
    upper, todo = set(), [i[np.where(np.abs(x) < .05, y, -9).argmax()]]
    strip = f[SLIT:]
    edge = np.sort(np.concatenate([strip[:, [k, (k + 1) % 4]] for k in range(4)]), 1)
    edge, count = np.unique(edge[edge[:, 0] != edge[:, 1]], axis=0, return_counts=True)
    edge = edge[count == 1]                                       # the border of the strip
    ends = {i[a], i[b]}
    while todo:
        k = todo.pop()
        if k in upper:
            continue
        upper.add(k)
        if k not in ends:
            todo += [int(o) for o in edge[(edge == k).any(1)].ravel() if o != k]
    lower = np.array(sorted(set(i.tolist()) - upper | ends))
    return np.array(sorted(upper - ends)), lower[np.argsort(v[lower, 0])]


def of_skin(person, ids, strip=None, still=None):
    """How far every shape moves the skin's points `ids`, as (point after the move, normal after it) in the design pose. still: (13380,) 0..1, how
    much a point stays where it is, because a collar holds it. strip: (n,)
    bool, points of the upper lip's edge that belong to the strip behind the lower lip and go with that."""
    p, n = person.design, person.design_normals
    out, low = {}, lips()[1]
    for name, d in shapes(person)[0].items():
        d = d if still is None or name in HANDS else d * (1 - still[:, None])
        q = moved(person, d)
        a, b = d[ids], (q.design_normals - n)[ids]
        if strip is not None:
            follow = lambda x: np.stack([np.interp(p[ids[strip], 0], p[low, 0], x[low, k]) for k in range(3)], 1)
            a[strip], b[strip] = follow(d), follow(q.design_normals - n)
        out[name] = p[ids] + a, unit(n[ids] + b)
    return out
