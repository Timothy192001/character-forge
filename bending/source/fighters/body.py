"""A realistic human body that sits exactly on the shared 65 bones (numpy only).

The shape comes from MakeHuman (CC0): one base mesh plus weighted "targets" (age, muscle, a broader nose ...). MakeHuman's own
joints are never far from ours, so the flesh is not bent, only moved: every bone's piece of the body is shifted onto our joint
and stretched a few percent along the bone, blended with the skin weights.

This happens in the DESIGN POSE: our skeleton standing the way MakeHuman's people stand (arms hanging in a relaxed A, shoulders
low). There the flesh looks right. The rest pose (T-pose) of the files is then the exact inverse skinning of the design pose, so
putting the fighter back into arms-down poses gives back the untouched shape. Clothes work the same way: model them around
`Body.design`, give them weights (`Body.weights_at`), carry them to the rest pose with `unpose`.

Everything is in the skeleton's own space: x = the character's left, y up, z forward, size 1.
"""
import gzip
import json
import os
import sys
from dataclasses import dataclass, field
from functools import lru_cache

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [p for p in (HERE, os.path.dirname(HERE)) if p not in sys.path]
import rig                                                        # noqa: E402
from parts import top_four, vertex_normals                        # noqa: E402

MPFB = os.path.join(rig.ROOT, 'assets', 'makehuman', 'mpfb', 'data')
SKIN = 13380                                                      # the first points of the base mesh are the skin, the rest helpers
CROWN, CHIN = 881, 732                                            # two of them: top of the skull, underside of the chin
SPINE = ('pelvis', 'spine_01', 'spine_02', 'spine_03')
FINGERS = ('thumb', 'index', 'middle', 'ring', 'pinky')
UPRIGHT = .012                                                    # MakeHuman's people hold the head this much further forward than fighters do
BARE_SOLE = .003                                                  # the bare foot stands this high: 12 mm are left for the boot's sole
SIGNS = (('decr', 'incr'), ('down', 'up'), ('in', 'out'), ('backward', 'forward'), ('concave', 'convex'), ('compress', 'uncompress'))
N = {b: i for i, b in enumerate(rig.BONES)}


# ------------------------------------------------------------------------------------------------ MakeHuman's files

@lru_cache(None)
def base_mesh():
    """MakeHuman's base mesh: points (dm), picture places, quads of points, quads of picture places, and the group of each quad."""
    v, vt, f, ft, g, group = [], [], [], [], [], ''
    with open(os.path.join(MPFB, '3dobjs', 'base.obj')) as text:
        for line in text:
            p = line.split()
            if line.startswith('v '):
                v.append(p[1:4])
            elif line.startswith('vt '):
                vt.append(p[1:3])
            elif line.startswith('g '):
                group = p[1]
            elif line.startswith('f '):
                c = [q.split('/') for q in p[1:5]]
                f.append([int(q[0]) - 1 for q in c])
                ft.append([int(q[1]) - 1 for q in c])
                g.append(group)
    return np.array(v, float), np.array(vt, float), np.array(f), np.array(ft), np.array(g)


@lru_cache(None)
def target(name):
    """One target file: which points it moves, and how far (dm). None if MakeHuman has no such target."""
    path = os.path.join(MPFB, 'targets', name + '.target.gz')
    if not os.path.exists(path):
        return None
    with gzip.open(path, 'rt') as text:
        rows = [line.split() for line in text if line.strip() and line[0] not in '#"']
    a = np.array(rows, float).reshape(-1, 4)
    return a[:, 0].astype(int), a[:, 1:]


@lru_cache(None)
def macro_table():
    with open(os.path.join(MPFB, 'targets', 'macrodetails', 'macro.json')) as f:
        return json.load(f)['macrotargets']


def macro_parts(slider, value):
    """The one or two neighbours a slider value lies between, with their shares (as MakeHuman blends them)."""
    out = []
    for p in macro_table()[slider]['parts']:
        if p['lowest'] < value < p['highest']:
            k = (value - p['lowest']) / (p['highest'] - p['lowest'])
            out += [(n, w) for n, w in ((p['low'], 1 - k), (p['high'], k)) if n]
    return out


def macro_targets(m):
    """The big sliders (gender, age, muscle, weight, height, proportions, race ...) -> [(target, weight)]."""
    use = {**dict(gender=1., age=.5, muscle=.5, weight=.5, proportions=.5, height=.5, cupsize=.5, firmness=.5), **m}
    race = use.pop('race', {'caucasian': 1.})
    c = {k: macro_parts(k, np.clip(v, .0001, .9999)) for k, v in use.items()}
    out = [(f'macrodetails/{r}-{g}-{a}', rw / sum(race.values()) * gw * aw) for r, rw in race.items() for g, gw in c['gender'] for a, aw in c['age']]
    for g, gw in c['gender']:
        for a, aw in c['age']:
            for mu, mw in c['muscle']:
                for we, ww in c['weight']:
                    kind, w = f'{g}-{a}-{mu}-{we}', gw * aw * mw * ww
                    out.append((f'macrodetails/universal-{kind}', w))
                    out += [(f'macrodetails/height/{kind}-{h}', w * hw) for h, hw in c['height']]
                    out += [(f'macrodetails/proportions/{kind}-{p}', w * pw) for p, pw in c['proportions']]
                    if g == 'female':
                        out += [(f'breast/{kind}-{cu}-{fi}', w * cw * fw) for cu, cw in c['cupsize'] for fi, fw in c['firmness']]
    return out


def detail_targets(details):
    """{'nose/nose-hump': .4, 'cheek/cheek-bones': -.2 ...} -> [(target, weight)]. Many targets come in pairs (decr / incr, down / up,
    in / out ...): a negative value takes the first of the pair. Names without l- or r- go to both sides, and so does a *."""
    out = []
    for name, value in details.items():
        folder, part = name.rsplit('/', 1)
        stems = [f'{folder}/{side}{part}' for side in ('', 'l-', 'r-')] if '*' not in name else [name.replace('*', s) for s in ('left', 'right')]
        found = []
        for stem in stems:
            pair = [f'{stem}-{p[value > 0]}' for p in SIGNS if target(f'{stem}-{p[value > 0]}')]
            found += [(stem, value)] if target(stem) else [(n, abs(value)) for n in pair[:1]]
        if not found:
            raise KeyError(f'MakeHuman has no target {name}')
        out += found
    return out


def shaped(recipe):
    """MakeHuman's points (dm, all 19158 of them, helpers too) for a recipe's `macro` and `detail` settings, and the `face` on top: a
    face of its own (other parents, details, a little crookedness) that leaves the skull behind the hairline untouched, so that hoods
    and hair keep fitting."""
    def moved(v, targets):
        for name, w in targets:
            if target(name) and abs(w) > 1e-4:
                i, d = target(name)
                v[i] += w * d
        return v
    first, face, detail = base_mesh()[0], recipe.get('face', {}), detail_targets(recipe.get('detail', {}))
    v = moved(first.copy(), macro_targets(recipe['macro']) + detail)
    new = v.copy()
    if 'race' in face:
        other = moved(first.copy(), macro_targets({**recipe['macro'], 'race': face['race']}) + detail)
        a, b = (x[base_mesh()[2][base_mesh()[4] == 'joint-head']].mean((0, 1)) for x in (v, other))
        size = np.linalg.norm(v[CROWN] - v[CHIN]) / np.linalg.norm(other[CROWN] - other[CHIN])
        neck = step((v[:, 1] - a[1] + 1.1) / .8)[:, None]
        new += neck * (a + size * (other - b) - v)
    new = moved(new, detail_targets(face.get('detail', {})))
    front = step((first[:, 2] + .35) / .7) * (1 - step((first[:, 1] - 7.9) / .5))
    return v + front[:, None] * (new - v)


@lru_cache(None)
def mirror():
    """For every point of the base mesh the matching point of the other side."""
    out = np.arange(len(base_mesh()[0]))
    with open(os.path.join(MPFB, 'mesh_metadata', 'hm08.mirror')) as text:
        for line in text:
            p = line.split()
            if len(p) >= 2:
                a, b = int(p[0]), int(p[1])
                if a < len(out) and b < len(out):
                    out[a], out[b] = b, a
    return out


@lru_cache(None)
def edges():
    """Every edge of the skin once, as pairs of points."""
    f, g = base_mesh()[2], base_mesh()[4]
    q = f[g == 'body']
    e = np.sort(np.concatenate([q[:, [i, (i + 1) % 4]] for i in range(4)]), 1)
    return np.unique(e[e[:, 0] != e[:, 1]], axis=0)


def smooth(values, rounds, amount=.5, where=None):
    """Average a value per skin point with its neighbours along the mesh, `rounds` times."""
    e, x = edges(), np.array(values, float)
    n = np.bincount(e.ravel(), minlength=SKIN)[:, None].clip(1)
    k = amount if where is None else amount * np.asarray(where, float).reshape(-1, 1)
    for _ in range(rounds):
        s = np.zeros_like(x)
        np.add.at(s, e[:, 0], x[e[:, 1]])
        np.add.at(s, e[:, 1], x[e[:, 0]])
        x = x + k * (s / n - x)
    return x


# ------------------------------------------------------------------------------------------------ bones and flesh

def unit(v):
    v = np.asarray(v, float)
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-12)


def frame(along, side):
    """A turned frame whose y axis runs along the bone and whose x axis points towards `side` as well as it can."""
    y = unit(along)
    x = unit(side - (side @ y) * y)
    return np.column_stack([x, y, np.cross(x, y)])


def step(x):
    x = np.clip(x, 0, 1)
    return x * x * (3 - 2 * x)


def human_joints(v):
    """MakeHuman marks each joint with a small cube of helper points: their centres, in metres, with the ground at y = 0."""
    _, _, f, _, g = base_mesh()
    c = {n[6:]: v[np.unique(f[g == n])].mean(0) for n in np.unique(g) if n.startswith('joint-')}
    ground = c['ground'][1]
    return {k: (p - [0, ground, 0]) * .1 for k, p in c.items()}, ground


def design_pose(J, natural, neck_length):
    """Our skeleton in the stance of this MakeHuman person: (65, 4, 4) bone matrices, and how far the head sits above its joint."""
    turn, place, at = {}, {}, {}
    neck = natural * neck_length * (J['head'] - J['neck']) - [0, 0, UPRIGHT]
    lift = neck - (rig.JOINT['Head'] - rig.JOINT['neck_01'])
    drop = natural * (J['neck'] - J['l-shoulder'])[1]             # hanging shoulders are lower than those of the T-pose
    for s, sg in (('l', 1), ('r', -1)):
        a = lambda k: J[f'{s}-{k}']
        c, p = rig.JOINT[f'clavicle_{s}'], rig.JOINT[f'upperarm_{s}']
        want = np.array([0, rig.JOINT['neck_01'][1] - drop, p[2]]) - c
        want[0] = sg * np.sqrt(((p - c) ** 2).sum() - want[1] ** 2 - want[2] ** 2)
        now = p - c
        turn[f'clavicle_{s}'] = frame(want, [0, 0, 1.]) @ frame(now, [0, 0, 1.]).T
        upper, lower = a('elbow') - a('shoulder'), a('hand') - a('elbow')
        hinge = np.cross(upper, lower)                            # the elbow bends about this axis, in the files about the bone's x
        turn[f'upperarm_{s}'] = frame(upper, hinge) @ frame([sg, 0, 0], [0, -sg, 0]).T
        turn[f'lowerarm_{s}'] = frame(lower, hinge) @ frame([sg, 0, 0], [0, -sg, 0]).T
        ours = np.array([rig.JOINT[f'{f}_01_{s}'] - rig.JOINT[f'hand_{s}'] for f in FINGERS])
        theirs = np.array([a(f'finger-{i + 1}-1') - a('hand') for i in range(5)])
        u, _, vt = np.linalg.svd((unit(theirs) * [[.5], [1], [1], [1], [1]]).T @ unit(ours))
        turn[f'hand_{s}'] = u @ np.diag([1, 1, np.linalg.det(u @ vt)]) @ vt
        for i, f in enumerate(FINGERS):
            side = turn[f'hand_{s}'] @ rig.REST[N[f'{f}_01_{s}'], :3, 0]
            for k in (1, 2, 3):
                b = f'{f}_0{k}_{s}'
                turn[b] = frame(a(f'finger-{i + 1}-{k + 1}') - a(f'finger-{i + 1}-{k}'), side) @ rig.REST[N[b], :3, :3].T
        way = a('foot-1') - a('ankle')
        toe_out = np.arctan2(way[0], way[2])
        ahead = np.array([np.cos(toe_out), 0, -np.sin(toe_out)])
        for b, d in ((f'thigh_{s}', a('knee') - a('upper-leg')), (f'calf_{s}', a('ankle') - a('knee'))):
            turn[b] = frame(d, ahead) @ rig.REST[N[b], :3, :3].T
        turn[f'foot_{s}'] = np.array([[np.cos(toe_out), 0, np.sin(toe_out)], [0, 1, 0], [-np.sin(toe_out), 0, np.cos(toe_out)]])
    for b in rig.ORDER:                                           # the turns away from rest, handed on to the bones that have none
        p = rig.PARENT[b]
        turn.setdefault(b, turn[p] if p else np.eye(3))
        at[b] = at[p] + turn[p] @ (rig.JOINT[b] - rig.JOINT[p]) if p else rig.JOINT[b]
    down = rig.JOINT['foot_l'][1] - (at['foot_l'][1] + at['foot_r'][1]) / 2
    world = np.zeros((len(rig.BONES), 4, 4))
    for b in rig.BONES:
        place[b] = at[b] + ([0, down, 0] if b != 'root' else [0, 0, 0])
        world[N[b], :3, :3], world[N[b], :3, 3], world[N[b], 3, 3] = turn[b] @ rig.REST[N[b], :3, :3], place[b], 1
    return world, lift


def human_weights():
    """MakeHuman's own skin weights for its game skeleton, under our bone names, made the same on both sides: (13380, 65)."""
    with open(os.path.join(MPFB, 'rigs', 'standard', 'weights.game_engine.json')) as f:
        table = json.load(f)['weights']
    w = np.zeros((SKIN, len(rig.BONES)))
    for b, rows in table.items():
        b = {'head': 'Head', 'Root': 'root'}.get(b, b)
        if rows:
            a = np.array(rows)
            a = a[a[:, 0] < SKIN]
            w[a[:, 0].astype(int), N[b]] += a[:, 1]
    swap = [N[b[:-2] + {'_l': '_r', '_r': '_l'}[b[-2:]]] if b[-2:] in ('_l', '_r') else N[b] for b in rig.BONES]
    w = (w + w[mirror()[:SKIN]][:, swap]) / 2
    return w / w.sum(1, keepdims=True)


def spine_weights(w, p, world):
    """Our spine joints sit at other heights than MakeHuman's: share the trunk out anew, in wide soft steps, so that it bends like a
    tube and not like a stack of boxes."""
    trunk = w[:, [N[b] for b in SPINE]].sum(1)
    above = [np.ones(len(p))]
    for below, b, half in zip(SPINE, SPINE[1:], (.075, .07, .08)):
        up = unit(world[N[below], :3, 1] + world[N[b], :3, 1])
        above.append(np.minimum(above[-1], step(((p - world[N[b], :3, 3]) @ up + half) / (2 * half))))
    above.append(np.zeros(len(p)))
    w = w.copy()
    for k, b in enumerate(SPINE):
        w[:, N[b]] = trunk * (above[k] - above[k + 1])
    return w


def flesh(v, J, world, natural, lift, girth):
    """Where each bone wants the points of the body: {bone: (points, 3)}. v in metres; every joint of MakeHuman lands on ours."""
    out, at = {}, lambda b: world[N[b], :3, 3]
    # trunk: moved as a whole, with a soft pull that brings the shoulder and hip joints onto ours
    trunk = at('neck_01') + natural * (v - J['neck'])
    for s in 'lr':
        for b, j, reach in ((f'upperarm_{s}', f'{s}-shoulder', .17), (f'thigh_{s}', f'{s}-upper-leg', .16)):
            pull = at(b) - (at('neck_01') + natural * (J[j] - J['neck']))
            trunk = trunk + pull * np.exp(-((v - J[j]) ** 2).sum(1) / (2 * (reach / 2) ** 2) * 1.3)[:, None]
    for b in SPINE + ('root', 'clavicle_l', 'clavicle_r'):
        out[b] = trunk
    out['neck_01'] = at('neck_01') + natural * np.array([girth['neck'], 1, girth['neck']]) * (v - J['neck'])
    top = at('Head') + lift
    out['neck_01'] = out['neck_01'] + step((v[:, 1:2] - J['neck'][1]) / (J['head'] - J['neck'])[1]) * (
        top - at('neck_01') - natural * np.array([girth['neck'], 1, girth['neck']]) * (J['head'] - J['neck']))
    out['Head'] = top + natural * girth['head'] * (v - J['head'])
    for s in 'lr':
        limbs = ((f'upperarm_{s}', 'shoulder', 'elbow', f'lowerarm_{s}', 'upperarm'), (f'lowerarm_{s}', 'elbow', 'hand', f'hand_{s}', 'forearm'),
                 (f'thigh_{s}', 'upper-leg', 'knee', f'calf_{s}', 'thigh'), (f'calf_{s}', 'knee', 'ankle', f'foot_{s}', 'shin'))
        for b, a, e, end, part in limbs:
            y = unit(J[f'{s}-{e}'] - J[f'{s}-{a}'])
            d = v - J[f'{s}-{a}']
            along = (d @ y)[:, None] * y
            stretch = np.linalg.norm(at(end) - at(b)) / np.linalg.norm(J[f'{s}-{e}'] - J[f'{s}-{a}'])
            out[b] = at(b) + stretch * along + natural * girth[part] * (d - along)
        # hand: one size, then each knuckle is pulled onto its joint
        knuckle = [(f'{f}_01_{s}', J[f'{s}-finger-{i + 1}-1']) for i, f in enumerate(FINGERS)]
        size = np.mean([np.linalg.norm(at(b) - at(f'hand_{s}')) / np.linalg.norm(j - J[f'{s}-hand']) for b, j in knuckle[1:]])
        hand = at(f'hand_{s}') + size * (v - J[f'{s}-hand'])
        for b, j in knuckle:
            hand = hand + (at(b) - at(f'hand_{s}') - size * (j - J[f'{s}-hand'])) * np.exp(-((v - j) ** 2).sum(1) / (2 * .014 ** 2))[:, None]
        out[f'hand_{s}'] = hand
        for i, f in enumerate(FINGERS):
            for k in (1, 2, 3):
                b, j, e = f'{f}_0{k}_{s}', J[f'{s}-finger-{i + 1}-{k}'], J[f'{s}-finger-{i + 1}-{k + 1}']
                nxt = f'{f}_0{k + 1}_{s}' if k < 3 else f'{f}_04_leaf_{s}'
                stretch = np.linalg.norm(at(nxt) - at(b)) / np.linalg.norm(e - j) if k < 3 else size
                d, y = v - j, unit(e - j)
                along = (d @ y)[:, None] * y
                out[b] = at(b) + stretch * along + size * girth['finger'] * (d - along)
        # foot: flat on the ground, a finger's breadth of room for the boot's sole
        way = J[f'{s}-foot-1'] - J[f'{s}-ankle']
        ahead = unit(way * [1, 0, 1])
        d = v - J[f'{s}-ankle']
        fwd = (d @ ahead)[:, None] * ahead
        up = d * [0, 1, 0]
        long = np.linalg.norm((at(f'ball_{s}') - at(f'foot_{s}'))[[0, 2]]) / np.linalg.norm(way[[0, 2]])
        sole = J['l-sole'][1]
        high = (at(f'foot_{s}')[1] - BARE_SOLE) / (J[f'{s}-ankle'][1] - sole)
        out[f'foot_{s}'] = out[f'ball_{s}'] = at(f'foot_{s}') + long * fwd + high * up + natural * girth['foot'] * (d - fwd - up)
    return out


# ------------------------------------------------------------------------------------------------ skinning helpers

def blend(joints, weights, world):
    """The blended 4 x 4 matrix of every point: rest pose -> the pose of `world`."""
    return np.einsum('vk,vkij->vij', weights, (np.asarray(world) @ rig.IBM)[joints])


def pose(points, joints, weights, world, normals=None):
    """Rest pose -> the pose of `world`, as a game engine does it. With normals: (points, normals)."""
    m = blend(joints, weights, world)
    p = np.einsum('vij,vj->vi', m[:, :3, :3], points) + m[:, :3, 3]
    return p if normals is None else (p, unit(np.einsum('vij,vj->vi', m[:, :3, :3], normals)))


def unpose(points, joints, weights, world, normals=None):
    """The exact way back: where the points of a posed piece must be in the rest pose, for the FINAL four bones and weights of each
    point. Shading normals too, so that the piece looks untouched again in the pose it was made in."""
    m = np.linalg.inv(blend(joints, weights, world))
    p = np.einsum('vij,vj->vi', m[:, :3, :3], points) + m[:, :3, 3]
    return p if normals is None else (p, unit(np.einsum('vij,vj->vi', m[:, :3, :3], normals)))


@dataclass
class Body:
    """One person. All arrays go by the 13380 skin points of MakeHuman's base mesh, the same ones for every fighter."""
    name: str
    points: np.ndarray                                            # (v, 3) rest pose (T-pose)
    design: np.ndarray                                            # (v, 3) design pose: arms hanging in a relaxed A, feet on the floor
    design_world: np.ndarray                                      # (65, 4, 4) the bones in the design pose, armature space, rig.BONES order
    tris: np.ndarray                                              # (t, 3) counter-clockwise from outside, without mouth and nose caves
    uv: np.ndarray                                                # (t, 3, 2) places in MakeHuman's skin pictures (v up), per corner
    joints: np.ndarray                                            # (v, 4) final bones ...
    weights: np.ndarray                                           # (v, 4) ... and weights
    full_weights: np.ndarray                                      # (v, 65) the smooth weights before they were cut to four
    normals: np.ndarray                                           # (v, 3) rest pose
    design_normals: np.ndarray                                    # (v, 3) design pose
    landmarks: dict                                               # design pose: {name: (3,)}: POINTS, eye_l / eye_r, waist, sole
    rest_landmarks: dict                                          # the same places in the rest pose
    regions: dict                                                 # {head, neck, torso, arm, forearm, hand, thigh, shin, foot: (v,) bool}
    scale: float                                                  # size of the fighter's Armature
    recipe: dict = field(default_factory=dict)
    human: np.ndarray = None                                      # MakeHuman's own points (m, ground at 0), helpers included
    carry: object = None                                          # carry(points, weights65): MakeHuman's space -> design pose

    def weights_at(self, points, regions=None, spread=6):
        """Smooth weights (n, 65) for the points of a garment in the design pose, from the `spread` nearest skin points. `regions` limits
        the choice (a sleeve must not catch the weights of the chest it touches): ('arm', 'forearm')."""
        ok = np.arange(SKIN) if regions is None else np.where(np.any([self.regions[r] for r in regions], 0))[0]
        out = np.empty((len(points), len(rig.BONES)))
        src = self.design[ok]
        for a in range(0, len(points), 1024):
            d = ((points[a:a + 1024, None] - src[None]) ** 2).sum(2)
            k = np.argpartition(d, spread, 1)[:, :spread]
            w = 1 / (np.take_along_axis(d, k, 1) + 1e-6)
            out[a:a + 1024] = np.einsum('nk,nkb->nb', w / w.sum(1, keepdims=True), self.full_weights[ok][k])
        return out


# ------------------------------------------------------------------------------------------------ the finished body

@lru_cache(None)
def skin_faces():
    """The quads of the visible skin: (quads of points, quads of picture places). The mouth bag and the eye sockets are left out (they
    lie in corners of their own in MakeHuman's skin picture); the last ones close the slit between the lips: triangles, so two of their
    corners are the same."""
    v, vt, f, ft, g = base_mesh()
    f, ft = f[g == 'body'], ft[g == 'body']
    a, b = vt[ft].mean(1).T
    caves = (((a > .757) & (a < .93) & (b < .137)) | ((a < .152) & (b > .546) & (b < .634))) & (np.abs(v[f][:, :, 0]).max(1) < .5)
    f, ft = f[~caves], ft[~caves]
    edge = np.sort(np.concatenate([f[:, [i, (i + 1) % 4]] for i in range(4)]), 1)
    pair, count = np.unique(edge, axis=0, return_counts=True)
    rim = np.unique(pair[count == 1])
    rim = rim[np.abs(v[rim, 1] - 6.61) < .1]                      # the edge of the lips
    ends = [rim[v[rim, 0].argmax()], rim[v[rim, 0].argmin()]]
    upper = {i for i in rim if v[np.setdiff1d(f[(f == i).any(1)], rim), 1].mean() < v[i, 1]}   # lips roll inwards: away from the slit
    top, low = ([ends[0]] + sorted((i for i in rim if (i in upper) == side and i not in ends), key=lambda i: -v[i, 0]) + [ends[1]]
                for side in (True, False))
    strip = []
    while len(top) > 1 or len(low) > 1:                           # like a zip, from the left corner of the mouth to the right one
        if len(low) == 1 or (len(top) > 1 and v[top[1], 0] > v[low[1], 0]):
            strip.append((top[0], top[1], low[0], low[0]))
            top = top[1:]
        else:
            strip.append((top[0], low[1], low[0], low[0]))
            low = low[1:]
    strip = np.array(strip)
    strip = strip[np.cross(v[strip[:, 1]] - v[strip[:, 0]], v[strip[:, 2]] - v[strip[:, 0]])[:, 2] > 1e-6]
    place = np.zeros(len(v), int)
    place[f.ravel()] = ft.ravel()
    return np.concatenate([f, strip]), np.concatenate([ft, place[strip]])


# Places on the skin, by point number of the base mesh (left ones; the right side is their mirror)
MIDDLE = {'crown': CROWN, 'brow': 227, 'nose': 297, 'mouth': 540, 'chin': CHIN, 'collar_front': 1526, 'collar_back': 1550, 'navel': 4116, 'crotch': 4372}
LEFT = {'ear': 12038, 'jaw': 7465, 'temple': 11848, 'mouth_corner': 7249, 'shoulder': 8342, 'shoulder_top': 8236}
POINTS = MIDDLE | {f'{k}_l': i for k, i in LEFT.items()} | {f'{k}_r': int(mirror()[i]) for k, i in LEFT.items()}


def fit_body(recipe):
    """A recipe (see recipes.json: name, scale, macro, detail, girth ...) -> the person on our bones."""
    raw = shaped(recipe)
    J, ground = human_joints(raw)
    v = (raw - [0, ground, 0]) * .1
    J['l-sole'] = v[:SKIN][v[:SKIN][:, 1].argmin()]
    girth = {**dict.fromkeys(('neck', 'head', 'upperarm', 'forearm', 'finger', 'thigh', 'shin', 'foot'), 1.), **recipe.get('girth', {})}
    hips = (J['l-upper-leg'] + J['r-upper-leg']) / 2
    natural = (rig.JOINT['neck_01'] - rig.JOINT['thigh_l'])[1] / (J['neck'] - hips)[1]
    world, lift = design_pose(J, natural, recipe.get('neck_length', 1.))
    theirs = human_weights()

    def carry(points, w):
        """Points in MakeHuman's space, with their (n, 65) weights -> the design pose."""
        to = flesh(points, J, world, natural, lift, girth)
        return sum(w[:, [N[b]]] * p for b, p in to.items() if w[:, N[b]].any())

    soft = smooth(theirs, 4)
    design = carry(v[:SKIN], soft)
    w = spine_weights(theirs, design, world)
    crease = np.zeros(SKIN)
    for b, r in (('upperarm', .13), ('thigh', .15), ('lowerarm', .08), ('calf', .09), ('hand', .05), ('foot', .06)):
        for s in 'lr':
            crease = np.maximum(crease, 1 - step(np.linalg.norm(design - world[N[f'{b}_{s}'], :3, 3], axis=1) / r))
    w = smooth(w, 3, .5)
    w = smooth(w, 10, .5, crease)
    w /= w.sum(1, keepdims=True)
    joints, four = top_four(w)
    f, ft = skin_faces()
    tris = np.concatenate([f[:, [0, 1, 2]], f[:, [0, 2, 3]]])
    real = tris[:, 1] != tris[:, 2]
    tris, uv = tris[real], base_mesh()[1][np.concatenate([ft[:, [0, 1, 2]], ft[:, [0, 2, 3]]])][real]
    n = vertex_normals(design, tris)
    points, normals = unpose(design, joints, four, world, n)
    marks = {k: design[i] for k, i in POINTS.items()}
    marks |= {f'eye_{s}': carry(J[f'{s}-eye'][None], np.eye(len(rig.BONES))[[N['Head']]])[0] for s in 'lr'}
    most = np.array(rig.BONES)[w.argmax(1)]
    part = lambda *names: np.array([b.rsplit('_', 1)[0] in names or b in names for b in most])
    regions = {'head': part('Head'), 'neck': part('neck_01', 'neck'), 'torso': part(*SPINE, 'spine', 'clavicle'), 'arm': part('upperarm'),
               'forearm': part('lowerarm'), 'hand': part('hand', *(f'{f}_0{k}' for f in FINGERS for k in (1, 2, 3))),
               'thigh': part('thigh'), 'shin': part('calf'), 'foot': part('foot', 'ball')}
    ring = regions['torso'] & (np.abs(design[:, 0]) < .3)
    levels = np.arange(world[N['pelvis'], 1, 3] + .06, world[N['spine_03'], 1, 3], .01)
    wide = [np.ptp(design[ring & (np.abs(design[:, 1] - y) < .012), 0]) for y in levels]
    marks['waist'] = np.array([0, levels[int(np.argmin(wide))], design[ring, 2].mean()])
    marks['sole'] = np.array([0, design[:, 1].min(), 0])
    whole = lambda p, b: (rig.REST[N[b]] @ np.linalg.inv(world[N[b]]) @ np.r_[p, 1])[:3]
    rest = {k: points[POINTS[k]] if k in POINTS else whole(p, 'Head' if k[:3] == 'eye' else 'pelvis') for k, p in marks.items()}
    return Body(recipe.get('name', 'body'), points, design, world, tris, uv, joints, four, w, normals, n, marks, rest, regions,
                recipe.get('scale', rig.SCALE), recipe, v, carry)
