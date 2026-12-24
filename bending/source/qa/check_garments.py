"""Do the clothes hold in motion? Every clip on every finished fighter, exactly as a game would play it. A few minutes for all of
them.

  python3 bending/source/qa/check_garments.py [--fighters earth,fire_samurai+forged+cape] [--packs fire,air] [--clips Fire_Jab_Left] [--every 3]
                                              [--jobs 4] [--all]

Only the finished .glb files are read. All lengths are at the fighter's own size.
  through  (goal 10 mm, limit 25 mm) how far skin, hair or an inner layer comes out through what covers it when the fighter just stands there.
           Only what an eye would notice counts: skin or a clearly different colour, and a hole: a patch at least as large as a
           fingertip that someone sees with the covering garment all around it. What lies behind a hood, or shows beside a hem, is
           none; nor are the parts of the legs that lie within 8 cm of the coat's opening or hem: there they are meant to show.
           "plain" is the same number without these conditions, for information.
           With gear on (fire_samurai+cape) only the gear is looked at, over and under everything else.
  face     (limit 0) in how many frames clothes or hair hide an eye or a brow, from the front or from 60 degrees beside it.
           Shoulder guards count from the front only: a raised shoulder comes beside the face anyway.
FORGE_BENDING=folder: another folder with fighters/, packs/ and animation-manifest.json. Exit code 1 if a limit is broken.
"""
import argparse
import io
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor

for _v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS'):
    os.environ.setdefault(_v, '1')
import numpy as np                                                # noqa: E402
from PIL import Image                                             # noqa: E402

sys.path[:0] = [os.path.dirname(os.path.abspath(__file__)), os.path.dirname(os.path.dirname(os.path.abspath(__file__)))]
import rig                                                        # noqa: E402
from delivered import DRESSED, FIGHTERS, HOME, N4, Dress, Fighter, read_clip                  # noqa: E402
from glb_pack import Glb                                          # noqa: E402

LIMIT = dict(through=25., face=0)
GOAL = 10.                                                        # what every clip should keep; those that do not are listed
SMALL = ('Buckles', 'Straps', 'Trim', 'Lining', 'Panels', 'Body')                             # parts of a garment have its name and one of these
COVERS = ('Trousers', 'Tunic', 'Coat', 'Hood', 'Boots', 'Bracers', 'Wraps', 'ShinWraps', 'HandWraps', 'Belt', 'Sash', 'Strap',
          'ShoulderGuard', 'Cuirass', 'Tassets', 'Greaves', 'Mask', 'Headband', 'Cape', 'ChestWrap', 'Vest')
INNER = ('Skin', 'Hair') + COVERS[:9]
NEAR = .040                                                       # layers that lie on each other are closer than this
# square metres; difference of two colours that is clearly seen (CIE Lab)
FINGERTIP, OTHER = 1.2e-4, 10.
# below this height the coat is a skirt, in which the legs move freely
UNDER_BELT = 1.03
INSIDE = .08                                                      # legs closer than this to an open edge of the coat belong to its opening
LEGS = ('Trousers', 'Boots', 'ShinWraps')
unit = lambda v: v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-9)
dot = lambda a, b: np.einsum('...k,...k->...', a, b)


def garment(name):
    for s in SMALL:
        name = name.removesuffix(s)
    return name


def standing():
    """Skin matrices of the pose in which the clothes were made: arms hanging down a little away from the body."""
    M = np.tile(np.eye(4), (len(rig.BONES), 1, 1))
    for s, sg in (('l', 1), ('r', -1)):
        a, at = -sg * np.radians(46), rig.REST[rig.INDEX['upperarm_' + s], :3, 3]
        R = np.array([[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1]])
        for b in rig.BONES:
            q = b
            while q and q != 'upperarm_' + s:
                q = rig.PARENT[q]
            if q:
                M[rig.INDEX[b], :3, :3], M[rig.INDEX[b], :3, 3] = R, at - R @ at
    return M


def lab(rgb):
    """Linear red, green, blue -> CIE Lab."""
    xyz = np.asarray(rgb) @ np.array([[.4124, .2126, .0193], [.3576, .7152, .1192], [.1805, .0722, .9505]]) / [.9505, 1, 1.089]
    f = np.where(xyz > .008856, np.cbrt(xyz), 7.787 * xyz + 16 / 116)
    return np.stack([116 * f[..., 1] - 16, 500 * (f[..., 0] - f[..., 1]), 200 * (f[..., 1] - f[..., 2])], -1)


def colour(g, primitive):
    """The colour of a part in full light: its material, the middle of its picture and its lighter points."""
    m = g.j['materials'][primitive['material']]['pbrMetallicRoughness']
    c = np.array(m.get('baseColorFactor', [1, 1, 1, 1])[:3])
    if 'baseColorTexture' in m:
        view = g.j['bufferViews'][g.j['images'][g.j['textures'][m['baseColorTexture']['index']]['source']]['bufferView']]
        at = view.get('byteOffset', 0)
        v = np.asarray(Image.open(io.BytesIO(g.bin[at:at + view['byteLength']])).convert('RGBA').convert('RGB').resize((64, 64)),
                       float) / 255
        c = c * np.where(v > .04045, ((v + .055) / 1.055) ** 2.4, v / 12.92).reshape(-1, 3).mean(0)
    if 'COLOR_0' in primitive['attributes']:
        v = g.array(primitive['attributes']['COLOR_0']).astype(float)[:, :3]
        v = v / {255: 255., 65535: 65535.}.get(int(v.max() > 255) * 65535 or int(v.max() > 1.5) * 255, 1.)
        c = c * np.percentile(v, 80, axis=0)
    return lab(c)


def on_bones(p, joints):
    """The nearest place on the bones for every point."""
    pairs = np.array([(rig.INDEX[a], rig.INDEX[b]) for b, a in rig.PARENT.items() if a and not b.endswith('leaf')])
    a, b = joints[pairs[:, 0]], joints[pairs[:, 1]]
    out = np.empty_like(p)
    for k in range(0, len(p), 2048):
        q = p[k:k + 2048, None]
        s = np.clip(dot(q - a, b - a) / np.maximum(dot(b - a, b - a), 1e-9), 0, 1)
        at = a + (b - a) * s[..., None]
        out[k:k + 2048] = np.take_along_axis(at, np.linalg.norm(q - at, axis=2).argmin(1)[:, None, None], 1)[:, 0]
    return out


def moved(A, M):
    """Points (n, N4) in the poses M (frames, bones, 4, 4): (frames, n, 3), in the space of the armature."""
    B = np.swapaxes(M[:, :, :3, :], 2, 3).reshape(len(M), N4, 3).astype(np.float32)
    return np.moveaxis((A @ np.moveaxis(B, 0, 1).reshape(N4, -1)).reshape(len(A), len(M), 3), 1, 0)


def on_triangles(p, tri):
    """For points (n, 3) and triangles (n, k, 3, 3): (signed distance to the nearest of them, which one, shares of its
    corners)."""
    a, b, c = tri[..., 0, :], tri[..., 1, :], tri[..., 2, :]
    ab, ac, bc, ap = b - a, c - a, c - b, p[:, None] - a
    n = unit(np.cross(ab, ac))
    h = dot(ap, n)
    d11, d12, d22, e1, e2 = dot(ab, ab), dot(ab, ac), dot(ac, ac), dot(ap, ab), dot(ap, ac)
    det = np.maximum(d11 * d22 - d12 * d12, 1e-14)
    v, w = (d22 * e1 - d12 * e2) / det, (d11 * e2 - d12 * e1) / det
    share = np.stack([1 - v - w, v, w], -1)
    out = (share < 0).any(-1)
    if out.any():                                                 # the nearest place lies on an edge
        t1, t2 = np.clip(e1 / np.maximum(d11, 1e-14), 0, 1), np.clip(e2 / np.maximum(d22, 1e-14), 0, 1)
        t3 = np.clip(dot(p[:, None] - b, bc) / np.maximum(dot(bc, bc), 1e-14), 0, 1)
        z = np.zeros_like(t1)
        edge = np.stack([np.stack([1 - t1, t1, z], -1), np.stack([1 - t2, z, t2], -1), np.stack([z, 1 - t3, t3], -1)], -2)
        way = np.linalg.norm(p[:, None, None] - np.einsum('nkes,nksd->nked', edge, tri), axis=-1)
        best = np.take_along_axis(edge, way.argmin(-1)[..., None, None], -2)[..., 0, :]
        share = np.where(out[..., None], best, share)
        far = np.where(out, way.min(-1), np.abs(h))
    else:
        far = np.abs(h)
    k = (np.round(far, 5) - 1e-3 * np.abs(h)).argmin(1)[:, None]  # of two that share the nearest place, the one that faces it
    take = lambda q: np.take_along_axis(q, k, 1)[:, 0]
    return take(far) * np.where(take(h) > 0, 1, -1), k[:, 0], np.take_along_axis(share, k[..., None], 1)[:, 0]


class Cover:
    """The outside of one garment: its triangles, and the points of the fighter that they use."""

    def __init__(self, points, tris):
        self.ids, t = np.unique(tris, return_inverse=True)
        self.t = t.reshape(-1, 3)
        place = np.round(points[self.ids] * 2e4).astype(int)      # points that share a place are one here
        _, same = np.unique(place, axis=0, return_inverse=True)
        self.same = same.ravel()
        s = self.same[self.t]
        e = np.sort(np.concatenate([s[:, [0, 1]], s[:, [1, 2]], s[:, [2, 0]]]), 1)
        u, count = np.unique(e, axis=0, return_counts=True)
        self.rim = np.zeros(self.same.max() + 1, bool)
        self.rim[u[count == 1].ravel()] = True                    # points on an open edge
        self.first = np.zeros(self.same.max() + 1, int)
        self.first[self.same[::-1]] = np.arange(len(self.same))[::-1]
        k, f = s.ravel(), np.repeat(np.arange(len(s)), 3)
        order = np.argsort(k, kind='stable')
        many = np.bincount(k)
        at = np.r_[0, np.cumsum(many)]
        # 12 triangles around each point
        self.around = f[order][at[:-1, None] + np.arange(12) % np.maximum(many, 1)[:, None]]

    def open_edges(self, x):
        """Points on the open edges of the garment (x: all points, standing). Where another piece of it goes on (a trim on its
        cloth), it is not open; the end of a folded hem lies further behind the cloth than that."""
        own, s = x[self.ids], self.same[self.t]
        e = np.concatenate([s[:, [0, 1]], s[:, [1, 2]], s[:, [2, 0]]])
        _, inv, count = np.unique(np.sort(e, 1), axis=0, return_inverse=True, return_counts=True)
        one = count[inv.ravel()] == 1
        e, f = e[one], np.tile(np.arange(len(s)), 3)[one]
        p, tri = own[self.first], own[self.t[f]]
        middle = (p[e[:, 0]] + p[e[:, 1]]) / 2
        out = unit(np.cross(p[e[:, 1]] - p[e[:, 0]], np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])))
        q = middle + out * np.where(dot(out, tri.mean(1) - middle) > 0, -.006, .006)[:, None]
        free = np.abs(on_triangles(q, own[self.t[self.fans(q, own, 8)]])[0]) > .0025
        return np.concatenate([middle[free], p[e[free, 0]], p[e[free, 1]]])

    def beneath(self, p, own, most=.10):
        """How far points p are from the open edges of the garment, taken at its nearest place; 0 if that is not near."""
        q = own[self.first]
        d = (p ** 2).sum(1)[:, None] + (q * q).sum(1)[None] - 2 * p @ q.T
        near = d.argmin(1)
        return np.where(d[np.arange(len(p)), near] < most ** 2, self.inward[near], 0)

    def depth(self, p, own, near=3):
        """Signed distance of points p to this garment (own: its points in this pose); inf beyond its edges. And the triangle, the
        shares."""
        f = self.fans(p, own, near)
        h, which, share = on_triangles(p, own[self.t[f]])
        f = f[np.arange(len(p)), which]
        s = self.same[self.t[f]]
        edge = ((share < .02) | self.rim[s]).all(1)               # the nearest place is on an open edge
        return np.where(edge, np.inf, h), f, share

    def normals(self, own):
        a, b, c = own[self.t[:, 0]], own[self.t[:, 1]], own[self.t[:, 2]]
        n, s = np.cross(b - a, c - a), self.same[self.t].T.ravel()
        return unit(np.stack([np.bincount(s, np.tile(n[:, k], 3), len(self.first)) for k in range(3)], 1))

    def passed(self, p, own, n):
        """Points that may lie outside of the garment: in front of the place of it that is nearest (n: its normals)."""
        q = own[self.first]
        k = ((q * q).sum(1)[None] - 2 * p @ q.T).argmin(1)
        return dot(p - q[k], n[k]) > .001

    def fans(self, p, own, near):
        """The triangles around the nearest points of the garment, (points, near * 12)."""
        q = own[self.first]
        k = np.argpartition((q * q).sum(1)[None] - 2 * p @ q.T, near, 1)[:, :near]
        return self.around[k].reshape(len(p), -1)

    def between(self, core, p, own):
        """Whether the garment lies between the bone inside a limb and a point of its surface: then the limb really comes through
        it."""
        tri = own[self.t[self.fans(p, own, 10)]]
        a, way = tri[..., 0, :], (p - core)[:, None]
        ab, ac = tri[..., 1, :] - a, tri[..., 2, :] - a
        u = np.cross(way, ac)
        det = dot(ab, u)
        det = np.where(np.abs(det) < 1e-12, 1e-12, det)
        v = core[:, None] - a
        w = np.cross(v, ab)
        x, y, far = dot(v, u) / det, dot(way, w) / det, dot(ac, w) / det
        return ((x >= 0) & (y >= 0) & (x + y <= 1) & (far > 0) & (far < 1)).any(1)


class Dressed:
    """A finished fighter with the pairs of layers that lie on each other."""

    def __init__(self, name):
        dress = Dress(name)
        self.name, self.size, parts, k = name, float(dress.glb.j['nodes'][0]['scale'][0]), [], 0
        gear = set()
        for g, order, part, _, q, new in dress.meshes:
            a, kind = q['attributes'], garment(part)
            if kind in INNER + COVERS:
                if new:
                    gear.add(kind)
                part = dict(name=kind, p=g.array(a['POSITION']).astype(float), j=order[g.array(a['JOINTS_0']).astype(int)],
                            w=g.array(a['WEIGHTS_0']).astype(float), t=g.array(q['indices']).reshape(-1, 3).astype(int) + k,
                            lab=colour(g, q))
                k += len(part['p'])
                parts.append(part)
        self.A = np.concatenate([Fighter.matrix(q, np.ones(len(q['p']), bool)) for q in parts])
        self.of = np.concatenate([np.full(len(q['p']), q['name'], dtype='U16') for q in parts])
        self.p = np.concatenate([q['p'] for q in parts])
        self.strong = np.concatenate([q['j'][np.arange(len(q['p'])), q['w'].argmax(1)] for q in parts])
        self.lab = np.concatenate([np.tile(q['lab'], (len(q['p']), 1)) for q in parts])
        self.t = t = np.concatenate([q['t'] for q in parts])
        used = np.isin(np.arange(len(self.p)), t)                 # a lining shares its points with the rest of the garment
        tris = {}
        for q in parts:
            tris[q['name']] = np.concatenate([tris.get(q['name'], np.zeros((0, 3), int)), q['t']])
        x = moved(self.A, standing()[None])[0]
        self.core = np.concatenate([Fighter.matrix({**q, 'p': on_bones(q['p'], rig.REST[:, :3, 3])},
                                                   np.ones(len(q['p']), bool)) for q in parts])
        self.covers = {n: Cover(self.p, self.outside(x, t)) for n, t in tris.items() if n in COVERS}
        for n, c in self.covers.items():
            rim, own = Cover(self.p, tris[n]).open_edges(x), x[c.ids][c.first]
            c.inward = np.concatenate([np.linalg.norm(own[k:k + 512, None] - rim, axis=2).min(1, initial=1.)
                                       for k in range(0, len(own), 512)])
        self.shade = {n: max((q for q in parts if q['name'] == n), key=lambda q: len(q['p']))['lab'] for n in self.covers}
        self.opening = np.isin(self.of, LEGS)
        if 'Coat' in self.covers:
            c, i = self.covers['Coat'], np.flatnonzero(self.opening)
            self.opening[i] = c.beneath(x[i], x[c.ids]) < INSIDE
        self.pairs = []
        for outer, c in self.covers.items():
            own = x[c.ids]
            for inner in INNER:
                i = np.flatnonzero((self.of == inner) & used & (x > own.min(0) - NEAR).all(1) & (x < own.max(0) + NEAR).all(1))
                i = i[np.unique(np.round(self.p[i] * 2e4).astype(int), axis=0, return_index=True)[1]]
                if inner == outer or not len(i) or gear and not {inner, outer} & gear:      # the outfit alone has its own runs
                    continue
                h, f, share = c.depth(x[i], own)
                free = outer == 'Coat' and inner in LEGS
                on = (h < .003) & (self.p[i][:, 1] < UNDER_BELT if free else h > -NEAR)
                if on.sum() > 4 and (np.median(h[np.abs(h) < NEAR]) < 0 or inner == 'Skin'):               # else it lies on top
                    self.pairs.append(dict(inner=inner, outer=outer, i=i[on], f=f[on], share=share[on], free=free))
        self.face = Face(self, dress.glb, tris)

    @staticmethod
    def outside(x, t):
        """Triangles that look away from the bones: without the folded hems, which look inward."""
        M = standing()
        c, n = x[t].mean(1), np.cross(x[t[:, 1]] - x[t[:, 0]], x[t[:, 2]] - x[t[:, 0]])
        return t[dot(n, c - on_bones(c, np.einsum('bij,bj->bi', M[:, :3, :3], rig.REST[:, :3, 3]) + M[:, :3, 3])) > 0]

    def through(self, P, M):
        """How far every point comes out of what should cover it, in metres (-1: it does not), through which garment, and how far
        that place is from the garment's open edges. P: all points in one pose, M: its skin matrices (bones, 4, 4)."""
        out, by, inward = np.full(len(P), np.inf), np.full(len(P), '', dtype='U16'), np.zeros(len(P))
        poses = {k: P[c.ids] for k, c in self.covers.items()}
        normals = {k: c.normals(poses[k]) for k, c in self.covers.items()}
        for q in self.pairs:
            c, p, own, n_own = self.covers[q['outer']], P[q['i']], poses[q['outer']], normals[q['outer']]
            if q['free']:                                         # quick look first: which points may have left at all?
                look = np.flatnonzero(c.passed(p, own, n_own))
            else:                                                 # is each still below the place that lay above it?
                tri = own[c.t[q['f']]]
                n = unit(np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]))
                off = p - np.einsum('ns,nsd->nd', q['share'], tri)
                h = dot(off, n)
                look = np.flatnonzero((h > .004) | (np.linalg.norm(off - n * h[:, None], axis=1) > .020))
                look = look[c.passed(p[look], own, n_own)]
            deep, far = np.full(len(p), -1.), np.zeros(len(p))
            if len(look):
                deep[look], f, share = c.depth(p[look], own)
                far[look] = (c.inward[c.same[c.t[f]]] * share).sum(1)
                look = look[(deep[look] > .004) & np.isfinite(deep[look])]
            if len(look):
                core = moved(self.core[q['i'][look]], M[None])[0]
                deep[look] = np.where(c.between(core, p[look], own), deep[look], -1)
            better = deep < out[q['i']]
            i = q['i'][better]
            out[i], by[i], inward[i] = deep[better], q['outer'], far[better]
        out[~np.isfinite(out)] = -1
        return out * self.size, by, inward * self.size

    def noticed(self, P, deep, by, inward):
        """How far out the worst patch comes that an eye would see, in metres, and its deepest point. deep, by, inward: from
        `through`."""
        worst, at = 0., 0
        legs = np.isin(self.of, LEGS) & (by == 'Coat')
        deep = np.where(legs, deep, np.minimum(deep, inward))
        i = np.flatnonzero((deep > .002) & ~(self.opening & (by == 'Coat')))
        outer = np.array([self.shade[n] for n in by[i]]).reshape(-1, 3)
        i = i[(self.of[i] == 'Skin') | (np.linalg.norm(self.lab[i] - outer, axis=1) > OTHER)]
        for pair in set(zip(self.of[i], by[i])):
            k = i[(self.of[i] == pair[0]) & (by[i] == pair[1])]
            k = k[np.argsort(-deep[k])]
            k = k[deep[k] * 1000 > GOAL]              # looking takes long: only where it matters
            while len(k) and deep[k[0]] > worst and not self.hole(P, k[0], pair[1]):
                k = k[np.linalg.norm(P[k] - P[k[0]], axis=1) > .03]
            if len(k) and deep[k[0]] > worst:
                worst, at = deep[k[0]], k[0]
        return worst, at

    @staticmethod
    def high(c, at):
        """How near triangles c (k, 3, right / up / near) are at the places `at` (k, 2); minus infinity beside them."""
        e, f, d = c[:, 1] - c[:, 0], c[:, 2] - c[:, 0], at - c[:, 0, :2]
        det = e[:, 0] * f[:, 1] - e[:, 1] * f[:, 0]
        det = np.where(np.abs(det) < 1e-12, 1e-12, det)
        s, r = (d[:, 0] * f[:, 1] - d[:, 1] * f[:, 0]) / det, (e[:, 0] * d[:, 1] - e[:, 1] * d[:, 0]) / det
        return np.where((s >= 0) & (r >= 0) & (s + r <= 1), c[:, 0, 2] + s * e[:, 2] + r * f[:, 2], -np.inf)

    def hole(self, P, i, cover):
        """A small hole, or a large one."""
        return self.ringed(P, i, cover, 16, .005) or self.ringed(P, i, cover, 16, .013)

    def ringed(self, P, i, cover, n, step):
        """Whether someone sees point i with the garment `cover` all around it. Looks at it from five sides, at a square of 2 n steps,
        and spreads from the point over its own garment until that meets the other one, or something else: then it is no hole."""
        cloth = ('Coat', 'Hood') if cover in ('Coat', 'Hood') else (cover,)        # those two are of one cloth
        t = self.t[(self.t == i).any(1)]
        out = unit(np.cross(P[t[:, 1]] - P[t[:, 0]], P[t[:, 2]] - P[t[:, 0]]).sum(0))
        a = unit(np.cross(out, [0, 0, 1.] if abs(out[1]) > .8 else [0, 1., 0]))
        b = np.cross(out, a)
        for way in (out, out + a, out - a, out + b, out - b):
            way = unit(way)
            u = unit(np.cross(way, b if abs(way @ b) < .5 else a))
            # (triangles, corners, right / up / near)
            q, wide = (P - P[i]) @ np.stack([u, np.cross(way, u), way], 1), (n + 1) * step
            over = (q[:, 0] > wide) + 2 * (q[:, 0] < -wide) + 4 * (q[:, 1] > wide) + 8 * (q[:, 1] < -wide)
            tris = self.t[(over[self.t[:, 0]] & over[self.t[:, 1]] & over[self.t[:, 2]]) == 0]         # the others lie wholly beside the square
            c = q[tris]
            if self.high(c, np.zeros((len(c), 2), int)).max(initial=-np.inf) > .004:                 # something is in front of it
                continue
            # which places of the grid each triangle can cover: from, to; then one row for every triangle and place
            lo = np.clip(np.ceil(c[..., :2].min(1) / step), -n, n + 1).astype(int)
            size = np.maximum(np.clip(np.floor(c[..., :2].max(1) / step), -n - 1, n).astype(int) - lo + 1, 0)
            many = size.prod(1)
            k = np.repeat(np.arange(len(c)), many)
            nth = np.arange(len(k)) - np.repeat(np.cumsum(many) - many, many)
            at = lo[k] + np.stack([nth // np.maximum(size[k, 1], 1), nth % np.maximum(size[k, 1], 1)], 1)
            high = self.high(c[k], at * step)
            front = np.argsort(high, kind='stable')               # the nearest is written last
            front = front[np.isfinite(high[front])]
            seen = np.full((2 * n + 3, 2 * n + 3), '', self.of.dtype)
            seen[at[front, 0] + n + 1, at[front, 1] + n + 1] = self.of[tris[k[front], 0]]
            beside = lambda q: np.roll(q, 1, 0) | np.roll(q, -1, 0) | np.roll(q, 1, 1) | np.roll(q, -1, 1)
            mine, spread, count = seen == self.of[i], np.zeros(seen.shape, bool), 0
            spread[n:n + 3, n:n + 3] = mine[n:n + 3, n:n + 3]
            while spread.sum() > count:
                count = spread.sum()
                spread |= beside(spread) & mine
            if count * (step * self.size) ** 2 >= FINGERTIP and np.isin(seen[beside(spread) & ~spread], cloth).mean() > .95:
                return True
        return False


class Face:
    """What must stay in sight, and everything that could get in front of it, in the space of the head."""

    def __init__(self, who, g, tris):
        eyes = np.concatenate([g.array(q['attributes']['POSITION']) for m in g.j['meshes']
                               if m.get('extras', {}).get('kind') == 'eyes'
                               for q in m['primitives']]).astype(float)
        spots, ways, self.what = [], [], []
        side = np.radians(60)
        for s, sg in (('left', 1), ('right', -1)):
            e = eyes[eyes[:, 0] * sg > 0]
            eye = np.r_[e.mean(0)[:2], e[:, 2].max()]
            for what, at in ((f'{s} eye', eye), (f'{s} brow', eye + [sg * .006, .024, 0])):
                for name, d in (('in front', (0, 0, 1.)), ('beside', (sg * np.sin(side), 0, np.cos(side)))):
                    spots.append(at + np.array(d) * .012), ways.append(d), self.what.append(f'{what} from {name}')
        self.at, self.way = np.array(spots), np.array(ways, float)
        t = np.concatenate([tris[n] for n in ('Hood', 'Coat', 'Tunic', 'Hair', 'Mask', 'Headband', 'Cape', 'ShoulderGuard') if n in tris])
        near = (np.linalg.norm(who.p[t] - eye * [0, 1, 1], axis=2) < .34).any(1)
        self.head = rig.INDEX['Head']
        arm = [k for k, b in enumerate(rig.BONES) if b.startswith(('upperarm', 'lowerarm', 'hand'))]
        share = who.A.reshape(-1, len(rig.BONES), 4)[..., 3]                  # an arm in front of the face is no fault of the clothes
        self.t = t[near & (share[t][:, :, arm].sum(2) < .5).all(1)]
        self.of = who.of[self.t[:, 0]]

    def hidden(self, P, M):
        """What is covered in one pose: a text, or None. P: the fighter's points, M: (bones, 4, 4)."""
        back = np.linalg.inv(M[self.head])
        a, b, c = np.moveaxis((P[self.t] @ back[:3, :3].T + back[:3, 3]), 1, 0)
        ab, ac = b - a, c - a
        for at, d, what in zip(self.at, self.way, self.what):
            u = np.cross(d, ac)
            det = dot(ab, u)
            det = np.where(np.abs(det) < 1e-12, 1e-12, det)
            v = at - a
            x = dot(v, u) / det
            w = np.cross(v, ab)
            y, far = dot(w, d) / det, dot(ac, w) / det
            hit = (x >= 0) & (y >= 0) & (x + y <= 1) & (far > 0) & (far < .5)
            if what.endswith('beside'):                           # a raised shoulder is beside the face, with or without a guard on it
                hit &= self.of != 'ShoulderGuard'
            if hit.any():
                return f'{self.of[np.argmax(hit)]} hides the {what}'


def measure(job):
    """One fighter through one pack: [{fighter, clip, through, face, ...}]."""
    name, pack, only, every = job
    with open(os.path.join(HOME, 'animation-manifest.json')) as f:
        manifest = json.load(f)
    f, g, rows = Dressed(name), Glb(os.path.join(HOME, manifest['packs'][pack]['file'])), []
    info = {**manifest['clips'], **manifest.get('extra_clips', {})}
    for clip in [a['name'] for a in g.j['animations']]:
        if only and clip not in only:
            continue
        n = info[clip]['frames']
        t = np.unique(np.r_[np.arange(0, n, every), n - 1])
        rot, loc = read_clip(g, clip, n)
        M = (rig.pose_world(rot, loc) @ rig.IBM)[t]
        r = dict(fighter=name, clip=clip, through=0., at=1, where='', plain=0., face=0, hides='')
        for k, P in zip(t, moved(f.A, M)):
            m = M[np.searchsorted(t, k)]
            out, by, inward = f.through(P, m)
            r['plain'] = max(r['plain'], float(out.max() * 1000))
            deep, i = f.noticed(P, out, by, inward)
            if deep * 1000 > r['through']:
                r |= dict(through=float(deep * 1000), at=int(k + 1),
                          where=f'{f.of[i]} through {by[i]} at {rig.BONES[f.strong[i]]}')
            hides = f.face.hidden(P, m)
            if hides:
                r['face'] += 1
                r['hides'] = r['hides'] or f'{hides} on frame {k + 1}'
        rows.append(r)
    return rows


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--fighters', help='all forty, five fighters in eight outfits, if none are named')
    p.add_argument('--gear', action='store_true', help='every outfit with every set of gauntlets and accessories instead')
    p.add_argument('--packs')
    p.add_argument('--clips')
    p.add_argument('--every', type=int, help='every so many frames; 3, with --gear 6')
    p.add_argument('--jobs', type=int, default=os.cpu_count())
    p.add_argument('--all', action='store_true', help='a line for every run, not only for the bad ones')
    a = p.parse_args()
    a.fighters = a.fighters or ','.join(n for n in FIGHTERS if '+' in n) if a.gear else a.fighters or ','.join(DRESSED)
    a.every = a.every or (6 if a.gear else 3)
    with open(os.path.join(HOME, 'animation-manifest.json')) as f:
        packs = list(json.load(f)['packs'])
    jobs = [(n, k, a.clips and a.clips.split(','), a.every) for n in a.fighters.split(',')
            for k in (a.packs.split(',') if a.packs else packs)]
    with ProcessPoolExecutor(a.jobs) as pool:
        rows = [r for part in pool.map(measure, jobs) for r in part]
    bad = [r for r in rows if r['through'] > LIMIT['through'] or r['face'] > LIMIT['face']]
    for r in sorted(rows if a.all else [r for r in rows if r['through'] > GOAL or r in bad], key=lambda r: -r['through']):
        face = f"; {r['hides']}, {r['face']} frames" if r['face'] else ''
        print(f"{r['fighter'] + ' ':18}{r['clip']:30}{r['through']:5.1f} mm on frame {r['at']:3}  {r['where']}{face}")
    for n in a.fighters.split(','):
        mine = [r for r in rows if r['fighter'] == n]
        w = max(mine, key=lambda r: r['through'])
        over, face = sum(r['through'] > GOAL for r in mine), sum(r['face'] for r in mine)
        print(f"{n}: {len(mine)} clips, worst {w['through']:.1f} mm ({w['clip']}, frame {w['at']}, {w['where']}); "
              f"{over} clips over {GOAL:.0f} mm, face hidden in {face} frames; "
              f"plain {max(r['plain'] for r in mine):.1f} mm")
    for r in bad:                                                 # once more at the end: run_all.py shows the last lines only
        print(f"OVER THE LIMIT {r['fighter']} {r['clip']}: {r['through']:.1f} mm on frame {r['at']}, {r['where']}; {r['hides'] or 'face free'}")
    return 1 if bad else 0


if __name__ == '__main__':
    sys.exit(main())
