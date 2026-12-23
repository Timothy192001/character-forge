"""Cutting, sewing and draping: turns flat panels into clothes that really hang on a body (numpy + a C compiler).

Only needed to CHANGE the clothes. The finished drapes are kept in cache/, and garments.py builds the fighters from those.

A garment is a `Cut`: panels of threads (rows run across, columns along the cloth) that share points where they are sewn together.
Every thread has the length it was cut with; the start shape only says where the cloth is hung up. `drape` then lets it fall:
gravity, stretch, shear, stiffness, friction on the body and on the layers below, and no cloth through cloth.
"""
import ctypes
import hashlib
import os
import subprocess
import sys
import tempfile
from dataclasses import dataclass, field

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [p for p in (HERE, os.path.dirname(HERE)) if p not in sys.path]
from parts import vertex_normals                                  # noqa: E402

D, I, U8, F32 = (np.ctypeslib.ndpointer(t, flags='C') for t in (np.float64, np.int32, np.uint8, np.float32))
f64 = lambda a: np.ascontiguousarray(a, np.float64)
i32 = lambda a: np.ascontiguousarray(a, np.int32)


class Setup(ctypes.Structure):
    _fields_ = [(k, ctypes.c_int) for k in ('n', 'ne', 'nb', 'steps', 'self_every')] + [('gravity', ctypes.c_double * 3)] + [
        (k, ctypes.c_double) for k in ('dt', 'drag', 'thick', 'grip', 'apart', 'speed', 'h')]


def machine(_seen={}):
    """The compiled garments_cloth.c (compiled once per version, into the temporary folder)."""
    if not _seen:
        src = os.path.join(HERE, 'garments_cloth.c')
        with open(src, 'rb') as f:
            key = hashlib.sha1(f.read()).hexdigest()[:12]
        lib = os.path.join(tempfile.gettempdir(), f'garments_cloth_{key}.so')
        if not os.path.exists(lib):
            subprocess.run([os.environ.get('CC', 'cc'), '-O3', '-ffast-math', '-fno-finite-math-only', '-shared', '-fPIC', src,
                            '-o', f'{lib}.{os.getpid()}', '-lm'], check=True)           # several fighters may start at the same time
            os.replace(f'{lib}.{os.getpid()}', lib)
        c, n, r = ctypes.CDLL(lib), ctypes.c_int, ctypes.c_double
        c.near_mesh.argtypes = [D, n, I, n, D, r, I, D, D]
        c.rays.argtypes = [D, n, I, n, D, D, r, n, D, I]
        c.daylight.argtypes = [D, n, I, n, D, D, n, r, D]
        c.sky.argtypes = [n, D, D, n, D, D, D, D, r, D]
        c.field.argtypes = [D, D, ctypes.c_void_p, n, I, D, r, I, r, n, F32]
        c.probe_all.argtypes = [F32, D, r, I, n, D, D, D]
        c.drape.argtypes = [ctypes.POINTER(Setup), D, D, I, D, D, D, I, D, F32, D, I, D, ctypes.c_void_p]
        c.thin_out.argtypes = [n, D, n, I, I, I, D, n, r, I]
        _seen['c'] = c
    return _seen['c']


# ------------------------------------------------------------------------------------------------ measuring

def nearest(points, tris, at, reach=1.):
    """The nearest place on a mesh for every point of `at`: (triangle or -1, corner shares, distance)."""
    at = f64(at)
    t, s, d = np.zeros(len(at), np.int32), np.zeros((len(at), 3)), np.zeros(len(at))
    machine().near_mesh(f64(points), len(tris), i32(tris), len(at), at, reach, t, s, d)
    return t, s, d


def rays(points, tris, start, way, reach=2., last=False):
    """Distance from `start` along `way` to the first (or last) hit, nan where there is none; and the triangle."""
    start, way = np.broadcast_arrays(np.asarray(start, float), np.asarray(way, float))
    way = way / np.linalg.norm(way, axis=-1, keepdims=True)
    s, w = f64(start.reshape(-1, 3)), f64(way.reshape(-1, 3))
    out, tri = np.zeros(len(s)), np.zeros(len(s), np.int32)
    machine().rays(f64(points), len(tris), i32(tris), len(s), s, w, reach, int(last), out, tri)
    out[tri < 0] = np.nan
    return out.reshape(start.shape[:-1]), tri.reshape(start.shape[:-1])


def daylight(points, tris, at, normals, count=96, reach=.35):
    """How open each place is to its surroundings, 0 (deep in a fold) .. 1."""
    out = np.zeros(len(at))
    machine().daylight(f64(points), len(tris), i32(tris), len(at), f64(at), f64(normals), count, reach, out)
    return out


class Space:
    """What the cloth must stay out of: the body, and the clothes already put on it. A distance field on a grid."""

    def __init__(self, lo=(-.95, -.05, -.45), hi=(.95, 1.95, .45), h=.008, band=.04):
        self.org, self.h, self.band = f64(lo), h, band
        self.dim = i32(np.ceil((np.array(hi) - lo) / h).astype(int) + 1)
        self.d = np.full(self.dim, band, np.float32)

    def add(self, points, tris, solid=False, grow=0.):
        """Add a closed body (solid) or one layer of cloth or leather. grow: extra thickness of it."""
        points, tris = f64(points), i32(tris)
        new = np.full(self.dim, self.band, np.float32)
        rim = None if solid else np.zeros(len(points), np.uint8)
        if not solid:
            rim[border(tris).ravel()] = 1
        machine().field(points, f64(vertex_normals(points, tris)), None if solid else rim.ctypes.data, len(tris), tris, self.org,
                        self.h, self.dim, self.band, int(solid), new)
        self.d = np.minimum(self.d, new - np.float32(grow))
        return self

    def copy(self):
        s = object.__new__(Space)
        s.__dict__ = {**self.__dict__, 'd': self.d.copy()}
        return s

    def at(self, points):
        """(distance to what is in the way, direction out of it)"""
        p = f64(points)
        d, g = np.zeros(len(p)), np.zeros((len(p), 3))
        machine().probe_all(np.ascontiguousarray(self.d), self.org, self.h, self.dim, len(p), p, d, g)
        return d, g

    def push(self, points, gap, rounds=6):
        """Move points out until they keep `gap`."""
        p = np.array(points, float)
        for _ in range(rounds):
            d, g = self.at(p)
            p += np.maximum(gap - d, 0)[:, None] * g
        return p


def border(tris):
    """The open edges of a mesh, (n, 2), running as in their triangle."""
    e = np.concatenate([tris[:, [0, 1]], tris[:, [1, 2]], tris[:, [2, 0]]])
    _, inv, cnt = np.unique(np.sort(e, 1), axis=0, return_inverse=True, return_counts=True)
    return e[cnt[inv.ravel()] == 1]


# ------------------------------------------------------------------------------------------------ the cutting table

@dataclass
class Fabric:
    """How a cloth falls. limp: how easily it bends (heavy wool 5e-5, linen 1e-4, light cotton 2e-4). give, soft, shear: how
    easily it is stretched, squeezed together and pulled askew. All are compliances, for threads one centimetre apart."""
    limp: float = 1e-4
    give: float = 1e-9
    soft: float = 1e-8
    shear: float = 4e-7
    thick: float = .004                                           # distance kept from what is below
    apart: float = .0065                                          # distance kept between two folds
    grip: float = .5                                              # friction


@dataclass
class Cut:
    """Panels sewn together. Points are shared between panels where these are sewn."""
    p: list = field(default_factory=list)
    panels: dict = field(default_factory=dict)                    # name -> dict(ids, uv, across, along)
    lines: dict = field(default_factory=dict)                     # name -> point numbers of a seam or an edge
    count: int = 0

    def panel(self, name, points, ids=None, across=1., along=1., uv0=(0., 0.), flip=False, stiff=1.):
        """points (rows, columns, 3): where it is hung up. ids: numbers of points that exist already (sewn on), -1 for new ones.
        across / along: how much longer the threads are cut than the start shape: a number, or an array per row / column.
        stiff: how much stiffer than the rest (collars, hems), a number or one per point."""
        points = np.asarray(points, float)
        nr, nc = points.shape[:2]
        ids = np.full((nr, nc), -1) if ids is None else np.array(ids)
        new = ids < 0
        ids[new] = np.arange(self.count, self.count + new.sum())
        self.count += int(new.sum())
        self.p.append(points[new])
        whole = points.copy()
        old = np.concatenate(self.p)
        whole[~new] = old[ids[~new]]
        lu = np.linalg.norm(np.diff(whole, axis=1), axis=2) * np.broadcast_to(across, (nr, nc - 1))
        lv = np.linalg.norm(np.diff(whole, axis=0), axis=2) * np.broadcast_to(along, (nr - 1, nc))
        mid = nc // 2
        u = np.c_[np.zeros(nr), np.cumsum(lu, 1)]
        u -= u[:, [mid]]
        v = np.r_[0, np.cumsum(lv.mean(1))]
        self.panels[name] = dict(ids=ids, lu=lu, lv=lv, flip=flip,
                                 uv=np.stack([u + uv0[0], np.repeat(v[:, None], nc, 1) + uv0[1]], -1),
                                 stiff=np.broadcast_to(np.asarray(stiff, float), (nr, nc)).copy(),
                                 trim=np.zeros((nr - 1, nc - 1), int), trim_uv=np.zeros((nr, nc, 2)))
        return ids

    def trim(self, name, kind, rows=slice(None), columns=slice(None), edge='first column', start=0., stiff=4.):
        """Part of a panel is a trim (a woven or embroidered band along an edge). kind: its number. Its picture runs along `edge`,
        in metres from `start`, and from 0 at the edge to 1 at the other side. It is stiffer than the cloth. Returns the
        length."""
        a = self.panels[name]
        nr, nc = a['ids'].shape
        r, c = np.arange(nr)[rows], np.arange(nc)[columns]
        a['trim'][np.ix_(r[:-1], c[:-1])] = kind
        a['stiff'][np.ix_(r, c)] *= stiff
        if 'column' in edge:
            along = np.r_[0, np.cumsum(a['lv'][:, c].mean(1))][r]
            u, v = np.repeat((along - along[0])[:, None], len(c), 1), np.repeat(np.linspace(0, 1, len(c))[None], len(r), 0)
        else:
            along = np.r_[0, np.cumsum(a['lu'][r].mean(0))][c]
            u, v = np.repeat((along - along[0])[None], len(r), 0), np.repeat(np.linspace(0, 1, len(r))[:, None], len(c), 1)
        a['trim_uv'][np.ix_(r, c)] = np.stack([u + start, 1 - v if edge.startswith('last') else v], -1)
        return start + u.max()

    def mark(self, name, kind, rows=slice(None), columns=slice(None)):
        """Part of a panel is sewn from another cloth. It keeps its place on the cut: no band along an edge as with `trim`."""
        a = self.panels[name]
        nr, nc = a['ids'].shape
        r, k = np.arange(nr)[rows], np.arange(nc)[columns]
        a['trim'][np.ix_(r[:-1], k[:-1])] = kind
        a['trim_uv'][np.ix_(r, k)] = a['uv'][np.ix_(r, k)]

    def line(self, name, ids):
        self.lines[name] = np.unique(np.asarray(ids).ravel())

    @property
    def points(self):
        return np.concatenate(self.p)

    def quads(self):
        """(quads, panel number of each)"""
        q, k = [], []
        for n, a in enumerate(self.panels.values()):
            i = a['ids']
            f = np.stack([i[:-1, :-1], i[:-1, 1:], i[1:, 1:], i[1:, :-1]], -1).reshape(-1, 4)
            q.append(f[:, ::-1] if a['flip'] else f)
            k.append(np.full(len(f), n))
        return np.concatenate(q), np.concatenate(k)

    def tris(self):
        q, k = self.quads()
        ok = [np.r_[q[:, [0, 1, 2]], q[:, [0, 2, 3]]], np.r_[k, k]]
        good = (ok[0][:, 0] != ok[0][:, 1]) & (ok[0][:, 1] != ok[0][:, 2]) & (ok[0][:, 0] != ok[0][:, 2])
        return ok[0][good], ok[1][good]

    def threads(self):
        """Edges with their lengths and kind (0 thread, 1 slant), and triples that want to stay straight with their spacing (a
        stiffer panel counts as one with closer threads)."""
        e, l, kind, b, bl = [], [], [], [], []
        for a in self.panels.values():
            i, lu, lv = a['ids'], a['lu'], a['lv']
            e += [np.c_[i[:, :-1].ravel(), i[:, 1:].ravel()], np.c_[i[:-1].ravel(), i[1:].ravel()]]
            l += [lu.ravel(), lv.ravel()]
            kind += [np.zeros(lu.size), np.zeros(lv.size)]
            du, dv = (lu[:-1] + lu[1:]) / 2, (lv[:, :-1] + lv[:, 1:]) / 2
            d = np.sqrt(du ** 2 + dv ** 2).ravel()
            e += [np.c_[i[:-1, :-1].ravel(), i[1:, 1:].ravel()], np.c_[i[:-1, 1:].ravel(), i[1:, :-1].ravel()]]
            l += [d, d]
            kind += [np.ones(d.size)] * 2
            b += [np.c_[i[:, :-2].ravel(), i[:, 1:-1].ravel(), i[:, 2:].ravel()],
                  np.c_[i[:-2].ravel(), i[1:-1].ravel(), i[2:].ravel()]]
            hard = a['stiff'] ** .5
            bl += [((lu[:, :-1] + lu[:, 1:]) / 2 / hard[:, 1:-1]).ravel(), ((lv[:-1] + lv[1:]) / 2 / hard[1:-1]).ravel()]
        e, l, kind = np.concatenate(e), np.concatenate(l), np.concatenate(kind)
        ok = e[:, 0] != e[:, 1]
        e, l, kind = e[ok], l[ok], kind[ok]
        _, first = np.unique(np.sort(e, 1), axis=0, return_index=True)
        b, bl = np.concatenate(b), np.concatenate(bl)
        ok = (b[:, 0] != b[:, 1]) & (b[:, 1] != b[:, 2]) & (b[:, 0] != b[:, 2])
        return e[first], l[first], kind[first], b[ok], bl[ok]


def drape(cut, space, fabric, seconds=1.5, start=None, free=None, sewn=(), rate=480, gravity=(0, -9.81, 0), drag=2., extra=None,
          speed=1.2, seed=1, self_every=4):
    """Let a garment fall. free (n,): 0 = held in place, 1 = free. sewn: more (points a, points b, length) ties. Returns the new
    points."""
    x = f64(cut.points if start is None else start).copy()
    e, l, kind, b, bl = cut.threads()
    rng = np.random.default_rng(seed)
    pull = np.where(kind > 0, fabric.shear, fabric.give)
    push = np.where(kind > 0, fabric.shear * 2, fabric.soft)
    for i, j, length in sewn:
        k = np.c_[i, j]
        e, l = np.r_[e, k], np.r_[l, np.broadcast_to(length, len(k))]
        pull, push = np.r_[pull, np.full(len(k), 1e-9)], np.r_[push, np.full(len(k), 1e-9)]
    turn, turn_b = rng.permutation(len(e)), rng.permutation(len(b))
    w = np.ones(len(x)) if free is None else f64(free).copy()
    c = Setup(len(x), len(e), len(b), int(seconds * rate), self_every, (ctypes.c_double * 3)(*gravity), 1 / rate, drag,
              fabric.thick, fabric.grip, fabric.apart, speed, space.h)
    bend = fabric.limp * (bl / .01) ** 2
    rest = x if start is None else f64(cut.points)
    machine().drape(ctypes.byref(c), x, w, i32(e[turn]), f64(l[turn]), f64(pull[turn]), f64(push[turn]), i32(b[turn_b]),
                    f64(bend[turn_b]),
                    np.ascontiguousarray(space.d), space.org, space.dim, rest, None if extra is None else f64(extra).ctypes.data)
    return x


def thin_out(points, tris, tags, lines, goal, care=None, longest=.06):
    """Fewer triangles for the same shape. Returns (numbers of the kept points, triangles, tags). Kept points do not move."""
    v, t, tag = f64(points), i32(tris).copy(), i32(tags).copy()
    mask = np.full(len(v), -1, np.int32)
    for k, ids in enumerate(lines.values()):
        mask[ids] = np.where(mask[ids] < 0, 0, mask[ids]) | (1 << k)
    old = np.zeros(len(v), np.int32)
    n = machine().thin_out(len(v), v, len(t), t, tag, mask, f64(np.ones(len(v)) if care is None else care), goal, longest, old)
    keep, inv = np.unique(t[:n], return_inverse=True)
    return keep, inv.reshape(-1, 3), tag[:n]
