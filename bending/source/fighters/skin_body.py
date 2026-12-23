"""The bare trunk and arms of a fighter who wears no shirt: a second set of 2048 px pictures beside those of skin.py.

skin.py paints what is bare in every outfit: head, neck, hands and wrists. An outfit that shows more asks for this one with `bare` in its
recipe. Tone, pores and moles come from the same marks at the same places on the body, and where the two sets meet the colours are pulled
together, so that no seam shows. What only a bare body has is added here: the furrows between the muscles (`MUSCLES`, drawn on the neutral
body and given to the normal map and, faintly, to the colour), veins on the arms, nipples on men. A woman's chest is always covered
by her outfit; there is nothing to paint.
"""
import copy
import hashlib
import json
import os
import tempfile
from functools import lru_cache
from pathlib import Path

import numpy as np

import body as human
import skin
from body import SKIN, base_mesh, step, unit
from parts import Material, Part
from skin import BLOOD, BODY, BROWN, NECK, SIZE, WRIST, Canvas, dots, hidden_from_sky, linear, lines, noise
from thin import bent, thin

SOURCE = Path(__file__).read_bytes() + skin.SOURCE
LOW = .9                                                          # dm on the neutral body: below this everybody wears trousers
SHOULDER, ELBOW, HAND_ = np.array([1.68, 5.25, .15]), np.array([3.13, 3.49, .13]), np.array([4.31, 2.45, 1.76])

# furrows between the muscles, on the neutral body seen from the front or from behind (dm; one side, the other is its mirror):
# lines, half width (mm), depth (mm)
MUSCLES = {
    'front': [([[(0, 5.15), (0, 4.6), (0, 4.0), (0, 3.62)]], 6.5, 1.5),                                               # breastbone
              ([[(0, 3.62), (0, 3.1), (0, 2.6), (0, 2.06)]], 5.0, 1.7),                                                # down the belly
              ([[(0, 1.75), (0, 1.5), (0, 1.1)]], 6.0, .5),
              ([[(.05, 3.27), (.22, 3.30), (.42, 3.24), (.58, 3.12)]], 4.2, 1.15),                                    # across it
              ([[(.05, 2.80), (.22, 2.84), (.40, 2.80), (.57, 2.70)]], 4.2, 1.15),
              ([[(.06, 2.30), (.22, 2.34), (.40, 2.31), (.56, 2.24)]], 4.4, .9),
              ([[(.66, 3.32), (.63, 3.0), (.60, 2.6), (.61, 2.2), (.60, 1.8), (.50, 1.35), (.34, .95)]], 6.5, 1.5),    # its outer edge
              ([[(.07, 3.66), (.30, 3.50), (.62, 3.46), (.92, 3.56), (1.16, 3.82), (1.34, 4.2), (1.46, 4.55)]], 6.5, 1.5),   # under the chest
              ([[(.98, 5.42), (1.22, 5.24), (1.42, 5.0), (1.56, 4.74)]], 6.0, 1.4),                                    # chest / shoulder
              ([[(1.30, 1.95), (1.12, 1.62), (.88, 1.28), (.60, .92)]], 7.0, 1.4),                                     # groin
              ([[(.84, 3.30), (1.0, 3.34), (1.16, 3.52)], [(.82, 3.02), (1.0, 3.05), (1.18, 3.24)],
                [(.80, 2.74), (.98, 2.76), (1.16, 2.92)]], 4.2, 1.0)],                                                # ribs' saw teeth
    'back': [([[(0, 5.3), (0, 4.6), (0, 3.8), (0, 3.0), (0, 2.2)]], 7.0, 2.1),                                         # spine
             ([[(.36, 3.6), (.42, 3.1), (.44, 2.6), (.36, 2.15)]], 8.0, 1.2),                                          # long back muscles
             ([[(.62, 5.05), (.66, 4.75), (.74, 4.4), (.92, 4.12), (1.16, 4.02)]], 7.0, 1.5),                          # shoulder blade
             ([[(.60, 5.10), (.95, 5.20), (1.35, 5.28)]], 7.0, 1.0),                                                   # its ridge
             ([[(.05, 3.55), (.28, 3.95), (.48, 4.30), (.62, 4.6)]], 7.0, 1.0),                                        # trapezius
             ([[(1.18, 3.35), (.98, 2.95), (.74, 2.60), (.50, 2.35)]], 7.5, 1.3),                                      # broad back muscle
             ([[(.36, 2.02), (.38, 1.98)]], 7.0, 1.2)],                                                               # dimples
    # the arm unrolled: share of the way from shoulder to elbow (1..2: elbow to hand) * 2, degrees round it / 60 (0 outside, + front)
    'arm': [([[(.10, 1.35), (.42, 1.05), (.74, .55), (.98, .08)], [(.10, -1.35), (.42, -1.02), (.74, -.50), (.98, -.02)]], 5.5, 1.6),  # deltoid
            ([[(1.0, .10), (1.35, .22), (1.75, .42)]], 5.0, 1.3), ([[(.70, 2.35), (1.2, 2.2), (1.7, 2.05)]], 5.5, 1.1),    # biceps / triceps
            ([[(1.0, -.80), (1.3, -1.0), (1.55, -1.05), (1.75, -.9)]], 5.0, .9),                                          # triceps' horseshoe
            ([[(2.15, .95), (2.5, .70), (3.0, .45), (3.4, .30)]], 4.5, 1.1), ([[(2.2, -.55), (2.7, -.45), (3.3, -.30)]], 4.5, .9)],    # forearm
}
VEINS = [[(.75, 1.30), (1.1, 1.38), (1.5, 1.22), (1.9, 1.30), (2.2, 1.62)], [(2.1, 1.05), (2.4, 1.30), (2.8, 1.22), (3.2, 1.02), (3.6, .72)],
         [(2.4, 1.30), (2.7, 1.62), (3.1, 1.74), (3.5, 1.62)], [(2.75, .20), (3.05, -.05), (3.4, .05), (3.7, -.20)]]


@lru_cache(None)
def layout():
    """As skin.layout: the quads of trunk and arms that those pictures leave out, all one piece, laid as in MakeHuman's picture, but with
    more room for the arms."""
    v, vt = base_mesh()[:2]
    f, ft = human.skin_faces()
    c, isle = v[f].mean(1), skin.islands()
    trunk = isle == isle[np.argmin(np.linalg.norm(c - v[4116], axis=1))]
    use = np.setdiff1d(np.flatnonzero(trunk & (c[:, 1] > LOW)), skin.layout()[0])
    uv = vt[ft[use]]
    lo, hi = uv.reshape(-1, 2).min(0), uv.reshape(-1, 2).max(0)
    x = np.linspace(lo[0], hi[0], 2000)
    away = np.abs(x - (lo[0] + hi[0]) / 2) / (hi[0] - lo[0]) * 2
    y = np.r_[0, np.cumsum(1 + .9 * step((away[1:] - .50) / .15))]
    out = np.stack([6 + np.interp(uv[..., 0], x, y / y[-1]) * (SIZE - 12), 6 + (hi[1] - uv[..., 1]) / (hi[1] - lo[1]) * (SIZE - 12)], -1)
    return use, np.full(len(use), BODY), out


def arm_place(Q):
    """(2 * share of the way down the arm, degrees around it / 60) as in MUSCLES, and how surely a place is on the arm."""
    q = Q * np.float32([1, 1, 1])
    q[:, 0] = np.abs(q[:, 0])
    out, best = np.zeros((len(q), 2), np.float32), np.full(len(q), 9., np.float32)
    for k, (a, b) in enumerate(((SHOULDER, ELBOW), (ELBOW, HAND_))):
        d = b - a
        t = (q - a) @ d / (d @ d)
        w = q - a - np.clip(t, 0, 1)[:, None] * d
        far = np.linalg.norm(w, axis=1)
        side = unit(np.array([.77, .64, 0]) - unit(d) * (np.array([.77, .64, 0]) @ unit(d)))
        ahead = np.cross(unit(d), side)
        ahead = ahead if ahead[2] > 0 else -ahead
        turn = np.degrees(np.arctan2(w @ ahead, w @ side)) / 60
        near = far < best
        best = np.where(near, far, best)
        out[near] = np.stack([2 * (k + np.clip(t, 0, 1)), turn], 1)[near]
    return out, step((q[:, 0] - 1.42 + .25 * (5.0 - q[:, 1]).clip(0, 1)) / .3)


def furrows(c, look, wave):
    """How deep the furrows between the muscles are, in metres."""
    Q, deep = c.Q.copy(), np.zeros(len(c.Q), np.float32)
    Q += wave
    Q[:, 0] = np.abs(Q[:, 0])
    at, arm = arm_place(Q)
    ahead = step(c.N[:, 2] / .5 + .55)
    rough = .85 + .3 * noise(c.P, .045, look['seed'] + 40)                # no two of them alike
    for name, on in (('front', ahead * (1 - arm)), ('back', (1 - ahead) * (1 - arm)), ('arm', arm)):
        for drawn, width, depth in MUSCLES[name]:
            far, along = lines(at if name == 'arm' else Q, drawn)
            end = np.clip(np.sin(np.pi * np.clip(along, .02, .98)), 0, 1) ** .35
            w = width * .01 * (1.7 if name == 'arm' else 1.)
            deep = np.maximum(deep, on * end * depth * .001 * (.62 * np.exp(-(far / (1.25 * w)) ** 2) + .38 * np.exp(-(far / (3.2 * w)) ** 2)) * rough) + .35 * np.minimum(
                deep, on * end * depth * .001 * np.exp(-(far / (2 * w)) ** 2))
    return deep, at, arm


def paint(person, look, hidden, face=None):
    """The three pictures of trunk and arms: (canvas, colour, height, rough). face: what skin.paint made, to meet its edges."""
    look = dict(tone=(190, 145, 120), red=1., brown=1., moles=0., freckles=0., relief=1., seed=1, muscle=.8, veins=.5, nipples=None,
                photo='middleage_caucasian_male', lips=(150, 95, 85)) | look
    c = Canvas(person, hidden, layout())
    Q, P, seed = c.Q, c.P, look['seed']
    soft, mid, small, wide = noise(P, .013, seed), noise(P, .0045, seed + 1), noise(P, .0016, seed + 2), noise(P, .05, seed + 9)
    # the photo's unevenness, as in skin.photo_tone
    raw = np.log(skin.look_up(skin.photo(look['photo']), c.uv) + .004)
    dry = np.exp(-((np.abs(Q[:, 0]) - .80) / .16) ** 2 - ((Q[:, 1] - 3.86) / .16) ** 2) * (Q[:, 2] > .8)      # the photo's own nipples
    navel = np.exp(-(((Q[:, 0]) / .13) ** 2 + ((Q[:, 1] - 1.93) / .15) ** 2)) * (Q[:, 2] > .8)
    keep = 1 - np.clip(1.4 * dry + navel, 0, 1)
    small_ = skin.blur(c.image(np.c_[raw * keep[:, None], keep]), 44)
    low = c.flat(small_[..., :3] / np.maximum(small_[..., 3:], 1e-2))
    fine = np.clip(raw - low, -.35, .2) * keep[:, None]
    big = low - low.mean(0)
    big = np.clip(big - big.mean(1, keepdims=True) * .75, -.12, .12)
    a = np.log(linear(np.array(look['tone'], np.float32) / 255)) + big + fine
    marks = fine.mean(1)

    wave = np.stack([noise(P, .03, seed + 21), noise(P, .03, seed + 22), np.zeros(len(P), np.float32)], 1) * .035
    deep, at, arm = furrows(c, look, wave)
    deep *= look['muscle']

    # blood and pigment: elbows, armpits, and blotches everywhere
    elbow = np.exp(-((at[:, 0] - 2.02) / .16) ** 2) * arm
    outside = step((-at[:, 1] + .1) / .8)
    pit = np.exp(-(((np.abs(Q[:, 0]) - 1.45) / .22) ** 2 + ((Q[:, 1] - 4.6) / .28) ** 2 + ((Q[:, 2]) / .5) ** 2))
    blood = (.30 * elbow * outside + .20 * pit + .08 * soft + .08 * mid + .04 * wide + deep * 30)
    a -= (blood * look['red'])[:, None] * BLOOD
    brown = .20 * elbow * outside + .28 * pit + .05 * wide + .035 * mid + .06 * small + .25 * navel + .12 * arm * outside * step((at[:, 0] - .3) / 1.)
    if look['freckles']:
        d, name = dots(P, .0042, seed + 7)
        sun = step((Q[:, 1] - 4.3) / .9) * (.5 + .5 * step(c.N[:, 1] + .3)) + .35 * arm * outside
        brown += (look['freckles'] * step((name - 1 + .5 * np.clip(sun, 0, 1)) / .12)
                  * step((.0011 * (.45 + name % .1 * 9) - d) / .0006 + .3) * (.3 + name % .037 * 9))
    if look['moles']:
        d, name = dots(P, .021, seed + 8)
        brown += .9 * step((.0011 * (.5 + name % .1 * 9) - d) / .0004 + .4) * (name < .13 * look['moles'])
    a -= (brown * look['brown'])[:, None] * BROWN

    # relief, in metres
    d, name = dots(P, .0013, seed + 3)
    height = -np.exp(-(d / (.00024 + .0002 * name)) ** 2) * (.00003 + .00005 * name)
    height += noise(P, .0009, seed + 4) * .000020 + noise(P, .0021, seed + 5) * .000030 + np.clip(marks, -.35, .2) * .00030
    height += elbow * outside * (.00016 * np.sin(Q[:, 1] * 95 + 5 * soft) + .0002 * mid)
    height *= look['relief']
    height -= deep
    # fibres of the muscles under thin skin
    if look['veins']:
        q = at + np.stack([noise(P, .018, seed + 31), noise(P, .018, seed + 32)], 1) * .06
        far, along = lines(np.c_[q, np.zeros(len(q), np.float32)], VEINS)
        w = .042 * (1 - .4 * along)
        vein = np.exp(-(far / w) ** 2) * arm * look['veins'] * step(along / .1) * step((1 - along) / .15) * (.7 + .3 * soft)
        height += .00075 * vein
        a -= vein[:, None] * np.float32([.10, .04, .01])
    gloss = .10 * deep / .0015
    if look['nipples']:
        q = (Q - np.float32([0, 3.87, 0])) * np.sign(Q)
        off = np.hypot(np.abs(Q[:, 0]) - .80, Q[:, 1] - 3.87) + .012 * mid
        ring = step((.118 - off) / .035) * (Q[:, 2] > .8)
        tip = np.exp(-(off / .034) ** 2) * (Q[:, 2] > .8)
        colour = np.log(linear(np.array(look['nipples'], np.float32) / 255))
        a += (ring * (.62 + .12 * small))[:, None] * (colour - a)
        a -= (tip * .12)[:, None]
        d, name = dots(P, .0026, seed + 12)
        height += ring * .00016 * np.exp(-(d / .0007) ** 2) * (off > .04) + tip * .0009

    # light that has come through the skin
    a -= (np.clip(c.shade, 0, 1) ** 1.3)[:, None] * np.float32([.10, .50, .52])
    a -= np.clip(deep / .0016, 0, 1.5)[:, None] * np.float32([.06, .09, .10])
    if face is not None:
        a = joined(c, a, *face)
    shine = .10 * step((c.N[:, 1] + .2) / .8) * (1 - arm * .4)
    rough = .54 + .05 * mid + .05 * small + .06 * soft - shine + gloss + .05 * elbow * outside
    return c, np.exp(a), height, np.clip(rough, .34, .9)


def joined(c, a, other, colour):
    """Trunk and arms meet neck and wrists in one colour: pulled to theirs at the edge, fading out over six centimetres. colour: that of
    the pixels of `other`, the canvas of the face. Both wrists show the picture of the left one."""
    b, out = np.log(np.maximum(colour, 1e-5)), a.copy()
    for piece in (NECK, WRIST):
        o = np.flatnonzero(other.piece == piece)[::2]
        for side in ((1, -1) if piece == WRIST else (1,)):
            p = other.P[o] * [side, 1, 1]
            cells = {}
            for i, g in zip(o, map(tuple, np.floor(p / .003).astype(int))):
                cells.setdefault(g, []).append(i)
            t = np.arange(0, len(a), 2)
            t = t[((c.P[t] > p.min(0) - .004) & (c.P[t] < p.max(0) + .004)).all(1)]
            mine = {}
            for i, g in zip(t, map(tuple, np.floor(c.P[t] / .003).astype(int))):
                mine.setdefault(g, []).append(i)
            both = [g for g in mine if g in cells]
            if not both:
                continue
            at = np.array([c.P[mine[g]].mean(0) for g in both])
            gap = np.array([b[cells[g]].mean(0) - a[mine[g]].mean(0) for g in both])
            near = np.flatnonzero(((c.P > at.min(0) - .07) & (c.P < at.max(0) + .07)).all(1))
            for s in range(0, len(near), 40000):
                j = near[s:s + 40000]
                d2 = ((c.P[j][:, None] - at[None]) ** 2).sum(2)
                w = 1 / (d2 + 2e-5) ** 1.5
                out[j] += (w @ gap) / w.sum(1, keepdims=True) * (1 - step(np.sqrt(d2.min(1)) / .06))[:, None]
    return out


def shade(person, occluders):
    """How much light body and clothes keep off (0..1). The arms do not count for the trunk nor the trunk for the arms: they are never for
    long where the design pose has them."""
    f, out = human.skin_faces()[0][layout()[0]], np.zeros(SKIN)
    arm = lambda j, w: np.where(np.isin(j, ARMS), w, 0).sum(1) > .5
    mine = arm(person.joints, person.weights)
    for side in (False, True):
        i = np.unique(f)
        i = i[mine[i] == side]
        things = [(p, t[(arm(j, w) == side)[t].all(1)]) for p, t, j, w in
                  [(person.design, person.tris, person.joints, person.weights), *occluders]]
        out[i] = hidden_from_sky(person.design[i], person.design_normals[i], [x for x in things if len(x[1])])
    return human.smooth(out[:, None], 2)[:, 0]


ARMS = skin.ARM + [human.N[f'upperarm_{s}'] for s in 'lr']


def to_the_edge(person, covered, faces, shirt, keep=.010, deep=.006, hollow=.018):
    """The skin that is half below a shirt without sleeves ends right behind the edge of the cloth: a longer flap would come out when an arm
    swings. From there on it moves with the cloth. covered: hidden points; faces: the quads that stay. Only above the ribs, where there are armholes and a neckline."""
    from garments_cloth import border, rays
    q, t, joints, weights = shirt
    edge = np.unique(border(t))
    rim = q[edge]
    # the hollow of the armpit lies deeper: with the arm down it would fold out over the edge below it
    person = copy.copy(person)
    arm = np.where(np.isin(person.joints, ARMS), person.weights, 0).sum(1)
    pit = step((-person.design_normals[:, 1] - .25) / .4) * step((.75 - arm) / .3) * step((person.design[:, 1] - 1.17) / .04)
    pit = human.smooth(pit[:, None], 3)[:, 0] * step((np.abs(person.design[:, 0]) - .12) / .04) * hollow
    person.design = person.design - person.design_normals * pit[:, None]
    person.points = person.points - person.normals * pit[:, None]
    i = np.unique(faces)
    i = i[person.design[i, 1] > 1.17]
    below = ~np.isnan(rays(q, t, person.design[i] - person.design_normals[i] * .004, person.design_normals[i], .05)[0])
    i = i[covered[i] | below]
    gap = person.design[i, None] - rim[None]
    far = np.linalg.norm(gap, axis=2)
    k = far.argmin(1)
    d, way = far.min(1), gap[np.arange(len(i)), k]
    i, k, d, way = (x[(far.min(1) > keep) & (far.min(1) < .13)] for x in (i, k, d, way))
    at = rim[k] + way / d[:, None] * keep - person.design_normals[i] * deep
    person.joints, person.weights = person.joints.copy(), person.weights.copy()
    person.joints[i], person.weights[i] = joints[edge[k]], weights[edge[k]]
    person.points[i] = human.unpose(at, person.joints[i], person.weights[i], person.design_world)
    person.design[i] = at
    return person


def build(person, base, covered=None, occluders=(), triangles=4200, shirt=None):
    """-> ([Part], {name: Material}), like skin.build. base: the recipe's `skin` settings, those under `body` only count here."""
    look = {**base, **base.get('body', {})}
    use, _, place = layout()
    f = human.skin_faces()[0][use]
    key = hashlib.sha1(json.dumps(look, sort_keys=True).encode() + SOURCE)
    for a in (person.design, *(x for o in occluders for x in o[:2])):
        key.update(np.round(a, 5).tobytes())
    file = os.path.join(tempfile.gettempdir(), f'forge_body_{key.hexdigest()[:20]}.npz')
    if not os.path.exists(file):
        face = skin.painted(person, base, occluders)[:2]
        np.savez(file[:-4] + '.new.npz', *skin.pictures(*paint(person, look, shade(person, occluders), face)))
        os.replace(file[:-4] + '.new.npz', file)
    done = np.load(file)
    corner = np.arange(len(use) * 4).reshape(-1, 4)
    bare = np.ones(len(use), bool) if covered is None else ~covered[f].all(1)
    if shirt:
        person = to_the_edge(person, covered, f[bare], shirt)
    tris = np.concatenate([corner[bare][:, [0, 1, 2]], corner[bare][:, [0, 2, 3]]])
    ids, uv = f.ravel(), place.reshape(-1, 2) / SIZE
    _, first, same = np.unique(np.c_[ids, np.round(uv * 1e5)], axis=0, return_index=True, return_inverse=True)
    ids, uv, tris = ids[first], uv[first], same.reshape(-1)[tris]
    tris = thin([person.design[ids], human.pose(person.points[ids], person.joints[ids], person.weights[ids], bent())], tris,
                np.unique(ids, return_inverse=True)[1], uv, person.design_normals[ids], triangles, np.ones(len(ids)))
    soft = {'KHR_materials_sheen': {'sheenColorFactor': look.get('sheen', [.05, .03, .025]), 'sheenRoughnessFactor': .45},
            'KHR_materials_specular': {'specularFactor': .6}}
    return [Part('SkinBody', person.points[ids], tris, person.joints[ids], person.weights[ids], 'skin_body', uv=uv,
                 normals=person.normals[ids], kind='skin')], {
        'skin_body': Material(color=done['arr_0'], normal=done['arr_1'], orm=done['arr_2'], occlusion=True, extensions=soft)}
