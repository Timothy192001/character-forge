"""The last touch on a fighter. The clothes are made on a standing figure, so in the deepest moves an inner layer can still come out
through the one above it: trousers through the seat of a coat, a sleeve through a wider one. This plays every move and sets such
places back towards the bone, by as much as they come out and only where another layer covers them anyway. What is in sight stays.

  python3 bending/source/fighters/settle.py [stone earth water fire air] [--every 3] [--rounds 3] [--jobs 4]

Run it after build_fighters.py and `clips.py build`: it needs both, and changes the files in bending/fighters. Only the .glb files are
read, with the eyes of ../qa/check_garments.py. A minute or two for a fighter. FORGE_BENDING=folder: another folder.
"""
import argparse
import json
import os
import struct
import sys
from concurrent.futures import ProcessPoolExecutor

for _v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS'):
    os.environ.setdefault(_v, '1')
import numpy as np                                                # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [os.path.join(os.path.dirname(HERE), 'qa'), os.path.dirname(HERE)]
import rig                                                        # noqa: E402
from check_garments import COVERS, INNER, UNDER_BELT, Dressed, dot, garment, moved, standing, unit           # noqa: E402
from delivered import FIGHTERS, HOME, read_clip                   # noqa: E402
from glb_pack import Glb                                          # noqa: E402

SPARE = .003                                                      # metres an inner layer should lie below the outer one, in every move
ABOVE = .10                                                       # what lies further above a point does not cover it
# how far a layer may be set back, in metres; the seat of the trousers further than their legs, which show when a coat flies open
DEEPEST = dict(Trousers=.012, Tunic=.016, Coat=.010, Hood=.010, Skin=.006)
SEAT = .038


def met_last(c, core, p, own, near=12):
    """From the bone through each point and on: where a garment is met last, as a share of the way to the point (0: nowhere), and by
    which of its triangles. c: the garment, own: its points in this pose."""
    f = c.fans(p, own, near)
    t = own[c.t[f]]
    a, way = t[..., 0, :], (p - core)[:, None]
    ab, ac = t[..., 1, :] - a, t[..., 2, :] - a
    u = np.cross(way, ac)
    det = dot(ab, u)
    det = np.where(np.abs(det) < 1e-12, 1e-12, det)
    v = core[:, None] - a
    w = np.cross(v, ab)
    x, y, far = dot(v, u) / det, dot(way, w) / det, dot(ac, w) / det
    long = np.linalg.norm(way, axis=2)
    far = np.where((x >= -.01) & (y >= -.01) & (x + y <= 1.01) & (far > .2) & ((far - 1) * long < ABOVE), far, 0)
    k = far.argmax(1)
    at = np.arange(len(p))
    return far[at, k], f[at, k]


class Layers:
    """What lies under what on a standing fighter: for every pair the points that are covered, and how far each may be set back."""

    def __init__(self, name):
        self.who = who = Dressed(name)
        M = standing()[None]
        x, core = moved(who.A, M)[0], moved(who.core, M)[0]
        self.pairs, self.room = [], np.zeros(len(who.p))
        for inner, outer, free in {(q['inner'], q['outer'], q['free']) for q in who.pairs}:
            if inner not in DEEPEST or inner == 'Skin' and outer not in ('Hood', 'Tunic', 'Coat'):
                continue
            c = who.covers[outer]
            i = np.flatnonzero((who.of == inner) & ((who.p[:, 1] < UNDER_BELT) | (not free)))
            own = x[c.ids]
            i = i[((x[i] > own.min(0) - .02) & (x[i] < own.max(0) + .02)).all(1)]
            far, f = met_last(c, core[i], x[i], own)
            on = (far - 1) * np.linalg.norm(x[i] - core[i], axis=1) > -.001
            self.room[i[on]] = np.maximum(self.room[i[on]], .5 * c.inward[c.same[c.t[f[on]]]].min(1))
            self.pairs.append((outer, i[on]))
        limit = np.array([DEEPEST.get(n, 0.) for n in who.of])
        high, back = who.p[:, 1], who.p[:, 2] - rig.REST[rig.INDEX['pelvis'], 2, 3]
        seat = np.clip((high - .60) / .12, 0, 1) * np.clip((.03 - back) / .05, 0, 1)
        self.room = np.minimum(self.room, np.where(who.of == 'Trousers', limit + (SEAT - limit) * seat, limit))

    def out(self, P, m):
        """How far every point would have to go back in one pose to lie SPARE below what covers it when the fighter stands."""
        who, need = self.who, np.zeros(len(P))
        for outer, i in self.pairs:
            c = who.covers[outer]
            own, p = P[c.ids], P[i]
            x, n = own[c.first], c.normals(own)
            k = ((x * x).sum(1)[None] - 2 * p @ x.T).argmin(1)    # a quick look first: which could it be at all?
            look = np.flatnonzero(dot(p - x[k], n[k]) > -.006)
            if len(look):
                core, p = moved(who.core[i[look]], m[None])[0], p[look]
                far, _ = met_last(c, core, p, own)
                back = (1 - far) * np.linalg.norm(p - core, axis=1) + SPARE
                back[(far == 0) | (back > .07)] = 0
                need[i[look]] = np.maximum(need[i[look]], back)
        return need


_known = {}


def comes_out(job):
    """One fighter through one pack: the most that every point has to go back. Each round looks at other frames."""
    name, pack, every, k = job
    with open(os.path.join(HOME, 'animation-manifest.json')) as f:
        manifest = json.load(f)
    if job[0::3] not in _known:                                   # this fighter in this round
        _known.clear()
        _known[job[0::3]] = Layers(name)
    layers, g = _known[job[0::3]], Glb(os.path.join(HOME, manifest['packs'][pack]['file']))
    info, most = {**manifest['clips'], **manifest.get('extra_clips', {})}, np.zeros(len(layers.who.p))
    for clip in [a['name'] for a in g.j['animations']]:
        n = info[clip]['frames']
        M = (rig.pose_world(*read_clip(g, clip, n)) @ rig.IBM)[np.unique(np.r_[0, np.arange(k % every, n, every), n - 1])]
        for P, m in zip(moved(layers.who.A, M), M):
            most = np.maximum(most, layers.out(P, m))
    return most


def set_back(layers, need):
    """The way every point goes, smooth over the cloth, and which points are one."""
    who = layers.who
    key = np.c_[np.unique(who.of, return_inverse=True)[1], np.round(who.p * 2e4).astype(int)]
    _, first, same = np.unique(key, axis=0, return_index=True, return_inverse=True)
    same, count = same.ravel(), len(first)
    room, goal = np.full(count, np.inf), np.zeros(count)
    np.minimum.at(room, same, layers.room)
    np.maximum.at(goal, same, need)
    goal = np.minimum(goal, room)
    e = np.unique(np.sort(np.concatenate([same[who.t[:, [a, b]]] for a, b in ((0, 1), (1, 2), (2, 0))]), 1), axis=0)
    e = e[e[:, 0] != e[:, 1]]
    e = np.r_[e, e[:, ::-1]]
    many = np.maximum(np.bincount(e[:, 0], minlength=count), 1)
    beside = lambda v: np.bincount(e[:, 0], v[e[:, 1]], count) / many
    far = goal
    for _ in range(12):                                           # no dents: around such a place the cloth goes back a little too
        far = np.minimum(np.maximum(goal, .3 * far + .7 * beside(far)), room)
    way = unit(moved(who.core, np.eye(4)[None, None].repeat(65, 1))[0] - who.p)[first]
    for _ in range(4):
        way = unit(way + np.stack([beside(way[:, k]) for k in range(3)], 1))
    return (way * far[:, None])[same], same, count


def normals(p, t, same, count):
    n = np.cross(p[t[:, 1]] - p[t[:, 0]], p[t[:, 2]] - p[t[:, 0]])
    s = same[t].T.ravel()
    return unit(np.stack([np.bincount(s, np.tile(n[:, k], 3), count) for k in range(3)], 1))[same]


def save(name, who, d, same, count):
    """The same file with some points moved, and the shading that goes with it."""
    path = os.path.join(HOME, 'fighters', f'{name}.glb')
    g = Glb(path)
    data, at, done = bytearray(g.bin), 0, set()
    turned = normals(who.p + d, who.t, same, count) - normals(who.p, who.t, same, count)
    for m in g.j['meshes']:
        for q in m['primitives']:
            if garment(m['name']) not in INNER + COVERS:
                continue
            a, n = q['attributes'], g.j['accessors'][q['attributes']['POSITION']]['count']
            mine, turn = d[at:at + n], turned[at:at + n]
            at += n
            for key, new in (('POSITION', lambda old: old + mine), ('NORMAL', lambda old: unit(old + turn))):
                acc = g.j['accessors'][a[key]]
                if a[key] in done or not mine.any():
                    continue
                done.add(a[key])
                view, old = g.j['bufferViews'][acc['bufferView']], g.array(a[key]).astype(float)
                assert acc['componentType'] == 5126 and 'byteStride' not in view
                new_ = np.where(np.abs(turn).max(1, keepdims=True) + np.abs(mine).max(1, keepdims=True) > 1e-6, new(old), old).astype('<f4')
                start = view.get('byteOffset', 0) + acc.get('byteOffset', 0)
                data[start:start + new_.nbytes] = new_.tobytes()
                if 'min' in acc:
                    acc.update(min=new_.min(0).tolist(), max=new_.max(0).tolist())
    j = json.dumps(g.j, separators=(',', ':')).encode()
    j += b' ' * (-len(j) % 4)
    data += b'\0' * (-len(data) % 4)
    with open(path, 'wb') as f:
        f.write(struct.pack('<4sIIII', b'glTF', 2, 28 + len(j) + len(data), len(j), 0x4E4F534A) + j)
        f.write(struct.pack('<II', len(data), 0x004E4942) + data)
    table = os.path.join(HOME, 'fighters', 'fighters.json')
    if os.path.exists(table):                                     # it also says how large each file is
        with open(table) as f:
            text = f.read()
        old = json.loads(text)['fighters'][name]
        with open(table, 'w') as f:
            f.write(text.replace(json.dumps(old), json.dumps({**old, 'bytes': os.path.getsize(path)})))


def main():
    p = argparse.ArgumentParser()
    p.add_argument('fighters', nargs='*', default=[])
    p.add_argument('--every', type=int, default=3)
    p.add_argument('--rounds', type=int, default=3)
    p.add_argument('--jobs', type=int, default=os.cpu_count())
    a = p.parse_args()
    with open(os.path.join(HOME, 'animation-manifest.json')) as f:
        packs = list(json.load(f)['packs'])
    names = a.fighters or list(FIGHTERS)
    with ProcessPoolExecutor(a.jobs) as pool:
        for k in range(a.rounds):
            jobs = [(n, pack, a.every, k) for n in names for pack in packs]
            found = list(pool.map(comes_out, jobs))
            for n in names:
                need, layers = np.max([r for r, job in zip(found, jobs) if job[0] == n], 0), Layers(n)
                d, same, count = set_back(layers, need)
                save(n, layers.who, d, same, count)
                far, of = np.linalg.norm(d, axis=1) * layers.who.size * 1000, layers.who.of
                most = {str(kind): round(float(far[of == kind].max()), 1) for kind in np.unique(of) if far[of == kind].max() > .5}
                print(f'{n}, round {k + 1}: {int((need > 0).sum())} points had to go back, by at most (mm) {most}', flush=True)


if __name__ == '__main__':
    main()
