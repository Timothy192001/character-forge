"""Do arms and legs stay clear of the body? Measured on the character's real skin, not on simple shapes.

The body mesh is cut into torso with head, two arms and two legs by its own skin weights. Every opening that a cut leaves
is closed with a lid, so that inside and outside are certain. Gaps are in metres: + = clear, - = that deep inside.
"""
import numpy as np
from mathutils import Vector
from mathutils.bvhtree import BVHTree

REACH = .1                                                        # gaps are measured up to this; more counts as this much
RAYS = [Vector(v).normalized() for v in ((.3, .5, .81), (-.7, .2, -.68), (.1, -.9, .42))]
HAND = ('hand', 'thumb', 'index', 'middle', 'ring', 'pinky')
# check: the zones that move, and what they have to stay clear of
GAPS = {'arm_body_gap_mm': (('forearm', 'hand'), ('torso', 'leg l', 'leg r')),
        'elbow_gap_mm': (('elbow',), ('torso',)),
        'arm_arm_gap_mm': (('forearm', 'hand'), ('other arm',)),
        'leg_gap_mm': (('leg',), ('other leg',))}
WORDS = {'Head': 'head', 'neck': 'neck', 'clavicle': 'shoulder', 'spine_03': 'chest', 'spine_02': 'ribs', 'spine_01': 'belly', 'pelvis': 'hips',
         'thigh': 'thigh', 'calf': 'lower leg', 'foot': 'foot', 'ball': 'foot', 'upperarm': 'elbow', 'lowerarm': 'forearm'}


def words(bone):
    """'calf_l' -> 'left lower leg'"""
    return {'_l': 'left ', '_r': 'right '}.get(bone[-2:], '') + next((w for k, w in WORDS.items() if bone.startswith(k)), 'hand')


def along(p, a, b):
    """0 at joint a, 1 at joint b"""
    return (p - a) @ (b - a) / ((b - a) @ (b - a))


def zones(main, rest, joints):
    """The zone of every vertex, such as 'elbow l'. main: its strongest bone; rest: its place; joints: {bone: place}."""
    out = np.full(len(main), 'torso', '<U12')
    for s in 'lr':
        upper = along(rest, joints[f'upperarm_{s}'], joints[f'lowerarm_{s}'])
        lower = along(rest, joints[f'lowerarm_{s}'], joints[f'hand_{s}'])
        thigh = along(rest, joints[f'thigh_{s}'], joints[f'calf_{s}'])
        of = lambda *names: np.array([b.startswith(names) and b.endswith('_' + s) for b in main])
        out[of('upperarm')] = 'shoulder ' + s                     # rests against the ribs, as everybody's does
        out[of('upperarm') & (upper > .75) | of('lowerarm')] = 'elbow ' + s
        out[of('lowerarm') & (lower >= .15)] = 'forearm ' + s
        out[of(*HAND)] = 'hand ' + s
        out[of('thigh')] = 'hip ' + s
        out[of('thigh') & (thigh > .25) | of('calf', 'foot', 'ball')] = 'leg ' + s
    return out


class Part:
    """One piece of the body surface with a lid on every opening."""

    def __init__(self, faces, same, main, rest):
        """faces: vertex numbers of the whole mesh; same: one number for all vertices at the same place; rest: their places."""
        self.ids = np.unique([i for f in faces for i in f]).astype(int)
        at = {v: i for i, v in enumerate(self.ids)}
        self.faces = [tuple(at[i] for i in f) for f in faces]
        self.bone = [main[f[0]] for f in faces]
        edges = {(same[a], same[b]): (at[a], at[b]) for f in faces for a, b in zip(f, f[1:] + f[:1])}
        rim = [(e, i) for e, i in edges.items() if e[::-1] not in edges]        # an edge with a face on one side only
        group = {}

        def first(x):
            while group.setdefault(x, x) != x:
                x = group[x]
            return x
        for (a, b), _ in rim:
            group[first(a)] = first(b)
        holes = {}
        for (a, _), i in rim:
            holes.setdefault(first(a), []).append(i)
        self.holes = [np.unique(h) for h in holes.values()]
        self.lids = [(b, a, len(self.ids) + k) for k, h in enumerate(holes.values()) for a, b in h]
        self.place(rest)
        p = self.closed()
        tri = np.array([(f[0], f[i], f[i+1]) for f in self.faces + self.lids for i in range(1, len(f) - 1)]).reshape(-1, 3)
        self.out = 1 if (p[tri[:, 0]] * np.cross(p[tri[:, 1]], p[tri[:, 2]])).sum() >= 0 else -1      # which way the faces look

    def place(self, co):
        self.co = co[self.ids]
        self.tree = self.solid = None

    def closed(self):
        """The points, and the middle of every opening."""
        return np.vstack([self.co, *(self.co[h].mean(0) for h in self.holes)])

    def holds(self, p):
        """Is the point really inside? The nearest face alone would be wrong beside an opening. From inside a closed
        surface every ray first meets it from behind; two of three have to agree, because a ray may slip through a seam."""
        if self.solid is None:
            self.solid = BVHTree.FromPolygons(self.closed().tolist(), self.faces + self.lids)
        return sum(n is not None and (n @ ray) * self.out > 0 for ray in RAYS for _, n, _, _ in [self.solid.ray_cast(p, ray)]) >= 2

    def gap(self, points):
        """(smallest gap, row of that point, face of this part); the deepest point counts if any is inside."""
        if not len(self.faces):
            return REACH, None, None
        close = ((points > self.co.min(0) - REACH) & (points < self.co.max(0) + REACH)).all(1)
        if close.any() and self.tree is None:
            self.tree = BVHTree.FromPolygons(self.co.tolist(), self.faces)
        best, behind = (REACH, None, None), []
        for i in np.flatnonzero(close):
            p = Vector(points[i])
            q, n, face, d = self.tree.find_nearest(p, REACH)
            if q is None:
                continue
            if ((p - q) @ n) * self.out < 0:
                behind.append((d, i, face, p))
            if d < best[0]:
                best = d, i, face
        for d, i, face, p in sorted(behind, key=lambda x: -x[0]):
            if self.holds(p):
                return -d, i, face
        return best

    def cover(self, a, b, directions=16):
        """How much of the way round the line from a to b has skin, 0 to 1."""
        axis = (b - a) / np.linalg.norm(b - a)
        u = np.cross(axis, (0, 0, 1) if abs(axis[2]) < .7 else (1, 0, 0))
        u, w = u / np.linalg.norm(u), np.cross(axis, u / np.linalg.norm(u))
        tree = BVHTree.FromPolygons(self.co.tolist(), self.faces)
        rays = [(a + (b - a) * k, np.cos(t) * u + np.sin(t) * w) for k in np.linspace(.1, .9, 7)
                for t in np.linspace(0, 2 * np.pi, directions, endpoint=False)]
        return sum(tree.ray_cast(p, d, .4)[0] is not None for p, d in rays) / len(rays)


class Skin:
    """The body mesh, ready to be compared with itself."""

    def __init__(self, faces, main, rest, joints):
        zone = zones(main, rest, joints)
        same = np.unique(np.round(rest, 5), axis=0, return_inverse=True)[1].reshape(-1)       # texture seams split vertices
        part_of = {'torso': 'torso', **{f'{z} {s}': p for s in 'lr' for z, p in (
            ('elbow', f'arm {s}'), ('forearm', f'arm {s}'), ('hand', f'arm {s}'), ('hip', f'leg {s}'), ('leg', f'leg {s}'))}}
        mine = np.array([part_of.get(z, '') for z in zone])
        self.main = main
        self.parts = {p: Part([f for f in faces if all(mine[i] == p for i in f)], same.tolist(), main, rest) for p in ('torso', 'arm l', 'arm r', 'leg l', 'leg r')}
        self.ids = {z: np.flatnonzero(zone == z) for z in np.unique(zone)}
        self.missing = self.look_for_gaps(joints)

    def look_for_gaps(self, J):
        """{part: what is wrong with it}. Skin under clothes is often deleted; then nothing can be measured there."""
        out = {}
        for p, part in self.parts.items():
            s = p[-1]
            line = {'t': ('pelvis', 'neck_01'), 'a': (f'lowerarm_{s}', f'hand_{s}'), 'l': (f'thigh_{s}', f'foot_{s}')}[p[0]]
            share = part.cover(*(J[b] for b in line)) if part.faces else 0
            if share < .8:
                out[p] = f'the body mesh has no skin on the {words(line[0]) if p != "torso" else "torso"}' if share < .2 else \
                    f'part of the skin of the {"torso" if p == "torso" else words(line[0])} is missing'
        return out

    def targets(self, names, s):
        o = 'r' if s == 'l' else 'l'
        return [t.replace('other ', '') + ' ' + o if t.startswith('other') else t for t in names]

    def not_measured(self):
        """{check: reason}"""
        out = {}
        for k, (movers, names) in GAPS.items():
            needs = {('leg ' if m == 'leg' else 'arm ') + s for m in movers for s in 'lr'} | {t for s in 'lr' for t in self.targets(names, s)}
            why = [self.missing[p] for p in sorted(needs) if p in self.missing]
            if why:
                out[k] = why[0]
        return out

    def gaps(self, co):
        """{check: (smallest gap in mm, which parts)} for one pose of the mesh; co: place of every vertex."""
        for p in self.parts.values():
            p.place(co)
        out, skip = {}, self.not_measured()
        for k, (movers, names) in GAPS.items():
            if k in skip:
                continue
            best = (REACH, '')
            for z, s in ((z, s) for z in movers for s in 'lr'):
                ids = self.ids[f'{z} {s}']
                for t in self.targets(names, s):
                    d, i, face = self.parts[t].gap(co[ids])
                    if d < best[0]:
                        a = {'elbow': words(f'upperarm_{s}'), 'hand': words(f'hand_{s}')}.get(z, words(self.main[ids[i]]))
                        best = d, f"{a} {'inside' if d < 0 else 'close to'} the {words(self.parts[t].bone[face])}"
            out[k] = best[0] * 1000, best[1]
        return out
