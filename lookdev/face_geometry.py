"""Face measuring and small face geometry for the look-dev kit: eyelids, brow line, beard area, hairs that stick to skin.

Used by skin_shader.py and eyes_hair.py; there is nothing to run here. The Body mesh is only read, never changed.

Why the eyelids need geometry: at film distance a lid is a 1 to 2 mm thick, wet, rounded rim. On the Body mesh its edge
is a line of 2 mm long polygon sides cutting through the eyeball. `eyelids()` measures that opening, fits two smooth curves
to it and returns a thin patch with a real rim that lies over the edge and fades into the skin around it.
"""
import math

import bpy
import numpy as np
from mathutils import Vector
from mathutils.interpolate import poly_3d_calc

import common as C

D = math.radians
unit = lambda v: v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-12)


def ease(x, lo, hi):
    """Same curve as the shader helper Nodes.smooth: 0 at lo, 1 at hi."""
    t = np.clip((np.asarray(x, float) - lo) / (hi - lo), 0, 1)
    return t * t * (3 - 2 * t)


def blob(p, centre, radius):
    """Same mask as the shader helper Nodes.blob: 1 at the centre, 0 at `radius`."""
    return ease(np.linalg.norm((p - np.asarray(centre, float)) / np.asarray(radius, float), axis=-1), 1, .15)


def blur(y, k, closed=False):
    y = np.asarray(y, float).copy()
    for _ in range(k):
        if closed:
            y = (np.roll(y, 1, 0) + 2 * y + np.roll(y, -1, 0)) / 4
        else:
            y[1:-1] = (y[:-2] + 2 * y[1:-1] + y[2:]) / 4
    return y


def tidy(N):
    """Place nodes in columns by distance from the output. Same picture as Nodes.layout, quick on large graphs."""
    into = {}
    for l in N.t.links:
        into.setdefault(l.to_node.name, set()).add(l.from_node.name)
    depth, todo = {}, [(n.name, 0) for n in N.t.nodes if n.bl_idname == 'ShaderNodeOutputMaterial']
    while todo:
        n, d = todo.pop()
        if depth.get(n, -1) < d:
            depth[n] = d
            todo += [(m, d + 1) for m in into.get(n, ())]
    row, xy, small = {}, [], []
    for n in N.t.nodes:
        d = depth.get(n.name, 0)
        small.append(n.bl_idname in ('ShaderNodeMath', 'ShaderNodeVectorMath', 'ShaderNodeMix', 'ShaderNodeMapRange'))
        xy += [-230 * d, -row.get(d, 0)]
        row[d] = row.get(d, 0) + (50 if small[-1] else 330)
    N.t.nodes.foreach_set('location', xy)
    N.t.nodes.foreach_set('hide', small)


# ---------------------------------------------------------------------------------------------- the eyelid opening

def eyes(ch):
    """[(centre, radius)] of the eyes. The radius covers the Body's own eyeballs, which stay underneath, unseen: many have
    a flat front, so the best-fitting ball is a little smaller than their white."""
    L, out = C.landmarks(ch), []
    for i, (c, R) in enumerate(L['eyes']):
        if L['eye_src']:
            o, idx = L['eye_src'][i]
            v = ch.rest(o)[idx] - c
            r = np.linalg.norm(v, axis=1)
            white = r[(-v[:, 1] < .87 * r) & (-v[:, 1] > .1 * r)]
            if len(white):
                R *= float(np.clip(white.max() / R + .001, 1.002, 1.02))
        out.append((c, R))
    return out


def gaze_dir(az, el, s=1):
    """Direction from the eyeball centre. az: toward the outer corner, el: up. s: +1 left eye, -1 right eye."""
    az, el = np.broadcast_arrays(np.asarray(az, float), np.asarray(el, float))
    return np.stack((s * np.sin(az) * np.cos(el), -np.cos(az) * np.cos(el), np.sin(el)), -1)


def _lid_skin(tree, c, R, d):
    """The outside of the lid in direction d, or None where the eye is open."""
    n0 = unit(d + (0, -1, 0))                                       # from the front, so the nose does not get in the way
    p, n, _, _ = tree.ray_cast(Vector(c + d * (R + .001) + n0 * .016), Vector(-n0), .034)
    if p is None or n.dot(Vector(n0)) <= 0 or np.linalg.norm(np.array(p) - c) < R + .0001:
        return None
    return np.array(p)


def _is_bare(tree, c, R, d):
    """Is the eyeball in plain sight for someone looking straight at this spot of it?"""
    return tree.ray_cast(Vector(c + d * (R + .024)), Vector(-d), .024)[0] is None


def _skin_from_inside(tree, c, R, d, n0):
    """The same, seen from behind: where a ray that leaves the eyeball comes out of the face."""
    o = Vector(c + d * (R + .0003))
    for _ in range(4):
        p, n, _, _ = tree.ray_cast(o, Vector(n0), .012)
        if p is None:
            return None
        if n.dot(Vector(n0)) > 0:
            return np.array(p)
        o = p + Vector(n0) * 1e-5
    return None


def _raw_opening(tree, c, R, s):
    """Where the Body's own lids start, for each side angle: arrays (az, lower, upper), inner to outer corner."""
    is_open = lambda az, el: _lid_skin(tree, c, R, gaze_dir(az, el, s)) is None
    start = next((D(e) for e in (-8, 0, -16, 8) if is_open(0, D(e))), None)
    if start is None:
        return None
    rows = {}
    for sg in (1, -1):
        mid, last = start, 9
        for i in range(46):
            az = sg * D(2) * i
            if not is_open(az, mid):
                near = [mid + D(k) for k in (-6, 6, -10, 10) if is_open(az, mid + D(k))]
                if not near:
                    break
                mid = near[0]
            ends = []
            for up in (-1, 1):
                e = mid
                while abs(e - mid) < D(60) and (is_open(az, e) or is_open(az, e + up * D(1.2))):
                    e += up * D(.6)
                ends.append(e)
            h = ends[1] - ends[0]
            if i and h > last + D(4):                               # past the corner: these rays run beside the nose
                break
            rows[az], mid, last = ends, sum(ends) / 2, h
    az = np.array(sorted(rows))
    lo, up = np.array([rows[a] for a in az]).T
    ok = len(az) > 24 and D(12) < (up - lo).max() < D(80)
    return (az, lo, up) if ok else None


def _almond(az, lo, up, n=73):
    """The same opening as two smooth curves that meet at the corners: (az, lower, upper), inner to outer."""
    h = up - lo
    a0 = az[0] - D(.5)
    # a blunt outer corner (common on base meshes) is drawn in to a point; a corner that already tapers is kept
    a1 = az[-1] + D(1) - np.clip(D(25) - (az[-1] - az[h > .45 * h.max()][-1]), 0, D(13))
    x = (az - az.mean()) / np.ptp(az)
    fit = [np.poly1d(np.polyfit(x, y, 6, w=np.where(h > .2 * h.max(), 1, .3))) for y in (lo, up)]
    t = np.linspace(0, 1, n)
    t = .25 * (1 - np.cos(np.pi * t)) + .5 * t                      # samples gather toward the corners
    a = a0 + (a1 - a0) * t
    q = (a - az.mean()) / np.ptp(az)
    L = blur(np.maximum(fit[0](q), np.interp(a, az, lo) + D(.7)), 14)
    U = blur(np.minimum(fit[1](q), np.interp(a, az, up) - D(.7)), 14)
    H = U - L
    outer, inner = np.clip((t - .66) / .34, 0, 1), np.clip(1 - t / .13, 0, 1)
    keep = (1 - outer ** 2.3) * np.sqrt(np.clip(1 - inner ** 2, 0, 1)) * (.62 + .38 * np.clip(t / .26, 0, 1) ** .8)
    share = blur(np.where(t > .5, .60, .42), 30)                    # how much of the closing the lower lid does
    return a, L + H * (1 - keep) * share, U - H * (1 - keep) * (1 - share)


class Lids:
    """One eye's lids. `q`: closed line round the opening as (az, el), starting at the inner corner, along the lower
    lid, back along the upper one. `upper`: 1 on the upper lid. `u`: 0 inner corner .. 1 outer corner."""

    def __init__(self, c, R, s, a, lo, up):
        self.c, self.R, self.s, self.a, self.lo, self.up = c, R, s, a, lo, up
        self.q = np.r_[np.c_[a, lo], np.c_[a, up][-2:0:-1]]
        self.upper = np.r_[np.zeros(len(a)), np.ones(len(a) - 2)]
        self.u = np.clip((self.q[:, 0] - a[0]) / (a[-1] - a[0]), 0, 1)
        k = np.cos(self.q[:, 1])
        tan = np.roll(self.q, -1, 0) - np.roll(self.q, 1, 0)
        tan = unit(np.c_[tan[:, 0] * k, tan[:, 1]])
        nor = np.c_[tan[:, 1], -tan[:, 0]]
        for _ in range(3):
            nor = unit(blur(nor, 1, True))
        tip = ease(self.u, .90, .97)[:, None]                       # the outer corner fans out evenly, so nothing is missed
        for _ in range(12):
            nor = unit(nor * (1 - tip) + blur(nor, 1, True) * tip)
        self._nor = nor / np.c_[k, np.ones_like(k)]
        self.thick = None

    def dirs(self, tau):
        """Directions `tau` metres outward from the opening's edge (negative: onto the eyeball)."""
        t = np.broadcast_to(np.asarray(tau, float), len(self.q))[:, None] / self.R
        return gaze_dir(*(self.q + self._nor * t).T, self.s)

    def at(self, tau, r):
        """Points `tau` metres outward and `r` metres from the eyeball centre."""
        return self.c + self.dirs(tau) * np.broadcast_to(np.asarray(r, float), len(self.q))[:, None]


def _clear_of_skin(tree, c, V, gap=.00010):
    """Raise a patch until none of it dips under the Body's flat polygons, which would show through as facets."""
    def missing(P):
        out = np.zeros(P.shape[:2])
        for j, i in np.ndindex(out.shape):
            n0 = unit(unit(P[j, i] - c) + (0, -1, 0))
            h = tree.ray_cast(Vector(P[j, i] + n0 * .012), Vector(-n0), .012 + gap)
            if h[0] is not None and h[1].dot(Vector(n0)) > 0 and h[3] > .0112:         # more than 0.8 mm under: meant to be
                out[j, i] = .012 + gap - h[3]
        return out
    first, up = 2, unit(unit(V - c) + (0, -1, 0))
    lift = missing(V)
    for _ in range(3):
        soft = np.maximum(lift, .9 * (np.roll(lift, 1, 1) + np.roll(lift, -1, 1)) / 2)  # no lone spikes
        soft[1:-1] = np.maximum(soft[1:-1], .45 * (lift[:-2] + lift[2:]))
        soft[:first], soft[-1] = 0, lift[-1]
        P = V + up * soft[..., None]
        need = missing((P[:-1] + P[1:] + np.roll(P[:-1], -1, 1) + np.roll(P[1:], -1, 1)) / 4)
        if need.max() < 1e-6:
            break
        lift = soft
        for a in (need, np.roll(need, 1, 1)):                       # raise the corners of every quad that is too low
            lift[:-1], lift[1:] = np.maximum(lift[:-1], soft[:-1] + a * 1.05), np.maximum(lift[1:], soft[1:] + a * 1.05)
    lift[:first] = 0
    return V + up * lift[..., None]


def quick_shadows(N, shader, opacity):
    """Shadow rays only ask how solid a surface is, not what colour. Answering them with two plain shaders lets Cycles
    skip the whole graph for them; on see-through parts of a skin this saves most of the render time.
    A part that is fading out casts no shadow at all, or it would darken the skin that shows through it."""
    dense = N.smooth(opacity, .94, 1)
    ray, clear, solid = N.new('ShaderNodeLightPath'), N.new('ShaderNodeBsdfTransparent'), N.new('ShaderNodeBsdfDiffuse')
    out = []
    for a, b, f in ((clear, shader, opacity), (clear, solid, dense)):
        m = N.new('ShaderNodeMixShader')
        for s, v in zip(m.inputs, (f, a.outputs[0], b if isinstance(b, bpy.types.NodeSocket) else b.outputs[0])):
            N.put(s, v)
        out.append(m.outputs[0])
    m = N.new('ShaderNodeMixShader')
    for s, v in zip(m.inputs, (ray.outputs['Is Shadow Ray'], *out)):
        N.put(s, v)
    return m.outputs[0]


# Rim profile: (mm outward from the eyeball contact line, share of the lid thickness). None: just under the eye surface.
RIM = ((-.02, None), (.01, .08), (.09, .30), (.20, .54), (.34, .76), (.53, .92), (.80, 1.))
PATCH = (.07, .16, .27, .39, .53, .68, .84, 1.)                     # from the end of the rim to the end of the patch, on the skin
WITH_EYE = (1, 1, .9, .75, .55, .35, .2)                            # how far each rim row moves with the eyeball, not the skin
LASH_ROW = 5


def eyelids(ch):
    """{'L': Lids, 'R': Lids} with the rim patch on each (`rows` x loop points x 3). Empty if no opening is found."""
    if 'eyelids' in ch._cache:
        return ch._cache['eyelids']
    L = C.landmarks(ch)
    tree, out = L['tree'], {}
    for c, R in eyes(ch):
        s = 1 if c[0] > 0 else -1
        raw = _raw_opening(tree, c, R, s)
        if raw is None:
            C.log('eyelid opening not found on the', 'left' if s > 0 else 'right', 'side')
            continue
        lid = Lids(np.asarray(c, float), R, s, *_almond(*raw))
        M = len(lid.q)
        taus = np.arange(0, 8.6, .2) * 1e-3
        S = np.full((M, len(taus), 3), np.nan)
        for j, t in enumerate(taus):
            for i, d in enumerate(lid.dirs(t)):
                p = _lid_skin(tree, c, R, d)
                if p is not None:
                    S[i, j] = p
        ok = ~np.isnan(S[..., 0])
        for i in np.where(lid.u < .16)[0]:                          # beside the nose, look from the eye socket outward
            for j, t in enumerate(taus):
                d = lid.dirs(t)[i]
                p = _skin_from_inside(tree, c, R, d, unit(d + (0, -float(ease(lid.u[i], .02, .16)), 0)))
                ok[i, j] = p is not None or t > .001
                S[i, j] = p if p is not None else c + d * (R + .0012)
        run = np.stack([ok[:, j:j + 5].all(1) for j in range(len(taus) - 5)], 1)        # where the skin begins for good
        begin = np.where(run.any(1), run.argmax(1), -1)
        good = np.where(begin >= 0)[0]
        if len(good) < M // 2:
            C.log('eyelid skin not found round the opening; lids left as modelled')
            continue
        for i in np.where(begin < 0)[0]:
            j = good[np.argmin(np.minimum(abs(good - i), M - abs(good - i)))]
            begin[i], S[i], ok[i] = begin[j], S[j], ok[j]
        far = np.linalg.norm(S - c, axis=-1) - R
        thick = np.array([np.median(far[i, b:b + 4]) for i, b in enumerate(begin)])
        thick = np.clip(thick, .0008, np.where(lid.upper > 0, .0019, .0012)) * (1 - .45 * ease(lid.u, .78, 1))
        lid.thick = thick = blur(thick, 30, True)                   # thinner at the outer corner, where the two lids meet
        # Where the Body's lid edge sinks into the eyeball, start further out, at skin that is as high as the rim
        for i in range(M):
            high = np.where(ok[i, begin[i]:] & (far[i, begin[i]:] > .9 * thick[i]))[0]
            begin[i] = min(begin[i] + (high[0] if len(high) else 0), 5 if lid.u[i] < .16 else 28)
        for i in np.where(lid.u > .6)[0]:                           # the outer corner is also looked at from the side
            bare = [j for j, t in enumerate(taus[:29]) if _is_bare(tree, c, R, lid.dirs(t)[i])]
            begin[i] = max(begin[i], bare[-1] + 1 if bare else 0)
        begin = np.maximum(begin, np.round(blur(begin.astype(float), 6, True)).astype(int))
        for i, b in enumerate(begin):                               # carry the first skin point inward over the open part
            S[i, :b] = S[i, b]
            for j in range(b, len(taus)):
                if not ok[i, j]:
                    S[i, j] = S[i, j - 1]
        tb = np.maximum(blur(taus[begin], 10, True), taus[begin])
        rows = [lid.at(t * 1e-3, R - .00015 if h is None else R + thick * h) for t, h in RIM]
        # The patch is narrow beside the nose, where the face turns away quickly, and wide enough everywhere to reach
        # the Body's skin: a corner that was drawn in has bare eyeball beside it, which the patch must bridge.
        rim_end = RIM[-1][0] * 1e-3
        corner = ease(lid.u, .26, .02)
        end = np.where(lid.upper > 0, .0042, .0052) * (1 - corner) + .0018 * corner
        end = np.maximum(end, np.minimum(tb + .0024 - .0013 * corner, taus[-2]))
        end = blur(end, 4, True)
        stop = np.minimum(end + .0011 * ease(lid.u, .90, .97), taus[-2])            # seen from the side, the corner needs a little more
        rise = np.linalg.norm(S[np.arange(M), begin] - c, axis=1) - R
        solid, follow = [np.ones(M)] * len(RIM), [np.zeros(M)] * len(RIM)
        for t in PATCH:
            t = rim_end + (stop - rim_end) * t
            d = lid.dirs(t)
            f = t / taus[1]
            k = np.minimum(f.astype(int), len(taus) - 2)
            f, i = (f - k)[:, None], np.arange(M)
            skin = S[i, k] * (1 - f) + S[i, k + 1] * f + unit(d + (0, -1, 0)) * .00003
            over = c + d * (R + thick + (rise - thick) * ease(t, rim_end, np.maximum(tb, rim_end + .0002)))[:, None]
            w = ease(t, np.maximum(rim_end, tb - .0002), rim_end + .8 * (end - rim_end))[:, None]
            rows.append(over * (1 - w) + skin * w)
            edge = np.maximum(rim_end + .45 * (stop - rim_end), np.minimum(tb + .0002, stop - .0014))
            solid.append(1 - ease(t, edge, stop - .0001))
            follow.append(ease(t, edge - .0004, edge * .5 + stop * .5))
        V = np.array(rows)
        n = len(RIM)
        tall = np.linalg.norm(V - c, axis=-1, keepdims=True)        # do not climb the nose: end under the skin instead
        cap = R + np.where(lid.u < .16, thick + .0030 * ease(lid.u, 0, .16) + .0012, 1)[None, :, None]
        V = c + (V - c) * np.minimum(tall, cap) / tall
        for _ in range(5):                                          # soften facets picked up from the Body mesh
            V[n:-1] = (np.roll(V[n:-1], 1, 1) + 2 * V[n:-1] + np.roll(V[n:-1], -1, 1)) / 4
            V[n:-1] = V[n:-1] * .8 + (V[n - 1:-2] + V[n + 1:]) * .1
        lid.rows = _clear_of_skin(tree, c, V)
        # how solid the patch is (the inner corner itself is left to the Body), how far it is shaded and moved like it
        lid.fade, lid.blend = np.array(solid) * ease(lid.u, .015, .075), np.array(follow)
        lid.wet = np.array([1 if h is None else 1 - ease(h, .60, .98) for _, h in RIM] + [0] * len(PATCH))
        out['L' if s > 0 else 'R'] = lid
    ch._cache['eyelids'] = out
    return out


# ---------------------------------------------------------------------------------------------- eyes under moving lids

AZ, EL = np.radians(np.arange(-76, 86, 2.)), np.radians(np.arange(-66, 67, 2.))         # directions the lids are looked at in


def _cover(tree, c, R, s):
    """Height of the outside of the lids above the eyeball centre for every direction AZ x EL. Infinite where open."""
    out, D3 = np.full((len(AZ), len(EL)), np.inf), gaze_dir(AZ[:, None], EL[None], s)
    for i, j in np.ndindex(out.shape):
        d, left = Vector(D3[i, j]), .0135
        o = Vector(c) + d * (R + .012)
        for _ in range(4):
            p, n, _, dist = tree.ray_cast(o, -d, left)
            if p is None:
                break
            if n.dot(d) > 0:                                        # facing out: skin. Facing in: the ray began inside the nose
                out[i, j] = (p - Vector(c)).length
                break
            o, left = p - d * 1e-5, left - dist - 1e-5
    return out


def _around(grid, best):
    """Largest or smallest of each cell and its eight neighbours."""
    q = np.pad(grid, 1, 'edge')
    return best([q[1 + i:q.shape[0] - 1 + i, 1 + j:q.shape[1] - 1 + j] for i in (-1, 0, 1) for j in (-1, 0, 1)], 0)


def _at(grid, c, V, s):
    """Values of an AZ x EL grid in the directions of the points V, and how far V is from c."""
    v = (V - c) * (s, 1, 1)
    r = np.linalg.norm(v, axis=1)
    a, e = np.arctan2(v[:, 0], -v[:, 1]), np.arcsin(np.clip(v[:, 2] / np.maximum(r, 1e-9), -1, 1))
    x = np.clip((a - AZ[0]) / (AZ[1] - AZ[0]), 0, len(AZ) - 1.001)
    y = np.clip((e - EL[0]) / (EL[1] - EL[0]), 0, len(EL) - 1.001)
    i, j = x.astype(int), y.astype(int)
    x, y = x - i, y - j
    return (grid[i, j] * (1 - x) * (1 - y) + grid[i + 1, j] * x * (1 - y) + grid[i, j + 1] * (1 - x) * y + grid[i + 1, j + 1] * x * y) * (v[:, 1] < 0), r


def under_lids(ch, obj, i, height, gap=.00016):
    """Press `obj`, a part of eye number i, in wherever an expression draws the lids over it.

    The cornea stands .8 mm proud of the ball that lids are usually shaped around, and lids that move in a straight line
    cut the corner of the arc they should follow, so it would show through a closing eye. height(directions, gaze axis):
    how far the object's surface is from the eyeball centre."""
    c, R = eyes(ch)[i]
    c, s = np.asarray(c, float), 1 if c[0] > 0 else -1
    P, tree_faces = ch.rest(ch.body), C.landmarks(ch)['tree_faces']
    close = np.linalg.norm(P - c, axis=1) < R + .016
    polys = [list(ch.body.data.polygons[f].vertices) for f in tree_faces]
    polys = [f for f in polys if close[f].any()]
    used = np.unique(np.concatenate(polys))
    new = np.zeros(len(P), int)
    new[used] = np.arange(len(used))
    polys = [new[f].tolist() for f in polys]
    lids = used[(np.linalg.norm(P[used] - c, axis=1) < R + .006) & (P[used][:, 1] < c[1])]
    D3, V = gaze_dir(AZ[:, None], EL[None], s), ch.rest(obj)
    front = (0, -1, 0)

    def press(moved, axis=front):
        """How far to go in, for each direction, with the skin in this shape."""
        cover = _cover(C.BVHTree.FromPolygons(moved.tolist(), polys), c, R, s)
        shut = np.where(np.isfinite(cover), cover, -1)
        shut = _around(_around(shut, np.max), np.min)               # the groove where two lids meet is no reason to go in
        inside = _around(np.isfinite(cover), np.min)                # nor is the rounded edge of a lid
        need = np.where(inside, np.clip(height(D3, np.asarray(axis, float)) - shut + gap, 0, .0025), 0)
        soft = need
        for _ in range(8):                                          # ease off past the edge of the lid, without a step
            q = np.pad(soft, 1, 'edge')
            soft = np.maximum(need, .92 * (4 * soft + 2 * (q[2:, 1:-1] + q[:-2, 1:-1] + q[1:-1, 2:] + q[1:-1, :-2])
                                           + q[2:, 2:] + q[:-2, :-2] + q[2:, :-2] + q[:-2, 2:]) / 16)
        return need, soft

    def pressed(Q, soft):
        d, r = _at(soft, c, Q, s)
        return Q - (Q - c) / r[:, None] * d[:, None]
    open_, made = press(P[used])[0], []
    for kb, d in C.key_deltas(ch, ch.body):
        if not len(lids) or np.abs(d[lids]).max() < .0004:
            continue
        keys = obj.data.shape_keys
        own = keys.key_blocks.get(kb.name) if keys else None         # a key that moves the eye as well: start from there
        Q, axis = V, front
        if own:
            Q = np.array([p.co[:] for p in own.data], float)
            top = np.argmax(np.linalg.norm(V - c, axis=1) * (V[:, 1] < c[1] - .8 * R))
            axis = unit(Q[top] - c)
        need, full = press(P[used] + d[used], axis)
        need2, half = press(P[used] + d[used] / 2, unit(np.asarray(front) + axis))
        if max((need - open_).max(), (need2 - open_).max()) < .00005:
            continue
        end = pressed(Q, full)
        C.driven_key(obj, kb, end)
        middle = pressed((V + Q) / 2, half) - (V + end) / 2         # what the straight blend of open and closed misses
        out = ((unit(V - c) * middle).sum(1) < 0)[:, None]          # only ever inward
        if np.abs(middle * out).max() > .00005:
            C.driven_key(obj, kb, V + middle * out, halfway=True)
        made.append(kb.name)
    if made:
        C.log(f'{obj.name}: goes under the lids in', made)
    return obj


# ---------------------------------------------------------------------------------------------- brow line, beard, scatter

def brow_line(ch):
    """Nine points along the left brow in rig space: (x, z, half width), inner end to tail."""
    L = C.landmarks(ch)
    eye, R = L['eye'], L['eyes'][0][1]
    old = [o for o in ch.extras if C.RE_BROW.search(o.name)]
    t = np.linspace(0, 1, 9)
    if old:                                                         # follow an existing brow mesh
        Q = np.concatenate([ch.rest(o) for o in old])
        Q = Q[Q[:, 0] > 0]
        xs = np.linspace(np.quantile(Q[:, 0], .02), np.quantile(Q[:, 0], .98), 9)
        zc = np.array([Q[np.abs(Q[:, 0] - x) < (xs[1] - xs[0])][:, 2].mean() for x in xs])
    else:                                                           # from the eye: peaks two thirds out, drops at the tail
        xs = eye[0] + np.linspace(-.0205, .0285, 9)
        zc = eye[2] + np.interp(t, (0, .3, .62, .85, 1), (.0185, .0214, .0236, .0214, .0172)) * (R / .0149)
    return xs, zc, np.interp(t, (0, .15, .5, .85, 1), (.0044, .0070, .0062, .0040, .0014))


def beard_zones(L):
    """Ellipsoids (centre, radii, density) that make up the beard area, for |x|: shared by the shader and the hairs."""
    chin, mouth, nose, ear = L['chin'], L['mouth'], L['nose'], L['ear']
    return [((0, chin[1] + .018, chin[2] - .004), (.040, .046, .030), 1.),                               # chin
            ((.052, (chin[1] + ear[1]) / 2 - .002, mouth[2] - .012), (.032, .062, .034), .80),           # jaw line
            ((.030, mouth[1] + .014, mouth[2] - .004), (.014, .022, .022), .55),                         # beside the mouth
            ((0, mouth[1] + .004, mouth[2] * .52 + nose[2] * .48), (.033, .024, .0125), 1.),             # moustache
            ((.030, chin[1] + .050, chin[2] - .022), (.040, .046, .024), .55),                           # under the jaw
            ((ear[0] - .012, ear[1] - .024, ear[2] - .034), (.016, .017, .036), .60)]                    # sideburns


def scatter(ch, density, box, rng):
    """Random points on the outside of the Body. density(points) -> hairs per square metre; box: (low, high) corners."""
    L, P, me = C.landmarks(ch), ch.rest(ch.body), ch.body.data
    skip = L['eye_faces'].get(ch.body.name, ())
    me.calc_loop_triangles()
    T = np.empty(len(me.loop_triangles) * 3, np.int32)
    me.loop_triangles.foreach_get('vertices', T)
    pi = np.empty(len(me.loop_triangles), np.int32)
    me.loop_triangles.foreach_get('polygon_index', pi)
    T = T.reshape(-1, 3)
    mid = P[T].mean(1)
    T = T[((mid > box[0]) & (mid < box[1])).all(1) & ~np.isin(pi, list(skip))]
    q = P[T]
    area = np.linalg.norm(np.cross(q[:, 1] - q[:, 0], q[:, 2] - q[:, 0]), axis=1) / 2
    top = max(1., float(density(q.reshape(-1, 3)).max()), float(density(q.mean(1)).max())) * 1.15
    pick = np.repeat(np.arange(len(T)), rng.poisson(area * top))
    u, v = rng.random((2, len(pick)))
    u, v = np.where(u + v > 1, 1 - u, u)[:, None], np.where(u + v > 1, 1 - v, v)[:, None]
    q = P[T[pick]]
    p = q[:, 0] * (1 - u - v) + q[:, 1] * u + q[:, 2] * v
    VN = np.empty(len(me.vertices) * 3, np.float32)
    me.vertices.foreach_get('normal', VN)
    VN = VN.reshape(-1, 3) @ np.array(ch.to_rig(ch.body))[:3, :3].T
    n = VN[T[pick]]
    n = unit(n[:, 0] * (1 - u - v) + n[:, 1] * u + n[:, 2] * v)
    keep = rng.random(len(p)) * top < density(p)
    p, n = p[keep], n[keep]
    # No hairs inside the mouth or the nostrils: there, the opposite wall is close by.
    free = [L['tree'].ray_cast(Vector(a + b * .0006), Vector(b), .012)[0] is None for a, b in zip(p, n)]
    return p[free], n[free]


def body_normals(ch, points):
    """Smooth Body normals at the skin next to each point."""
    L, me = C.landmarks(ch), ch.body.data
    poly = L['tree_faces']
    M = np.array(ch.to_rig(ch.body))[:3, :3]
    P = ch.rest(ch.body)
    out = np.empty((len(points), 3))
    for i, a in enumerate(points):
        p, _, f, _ = L['tree'].find_nearest(Vector(a))
        ids = me.polygons[poly[f]].vertices
        w = poly_3d_calc([Vector(P[j]) for j in ids], p)
        out[i] = sum(np.array(me.vertices[j].normal) * x for j, x in zip(ids, w)) @ M.T
    return unit(out)


# ---------------------------------------------------------------------------------------------- hairs

def stick(ch, obj, anchors, turn=True):
    """Make a mesh move, and turn, with the exact spot of the face under each anchor (see common.follow)."""
    return C.follow(ch, obj, anchors, skin=True, turn=turn)


def lid_ride(ch, lid):
    """{bone: weight}, the average of the skin round one eye. Lids are often weighted a little to the neck while the
    eyeball is all head, so a turned head slides them a millimetre apart. The eye and its rims all use this instead."""
    tree, poly, me = C.landmarks(ch)['tree'], C.landmarks(ch)['tree_faces'], ch.body.data
    names, acc = [g.name for g in ch.body.vertex_groups], {}
    for a in lid.rows[LASH_ROW]:
        for i in me.polygons[poly[tree.find_nearest(Vector(a))[2]]].vertices:
            for g in me.vertices[i].groups:
                if names[g.group] in ch.arm.data.bones:
                    acc[names[g.group]] = acc.get(names[g.group], 0) + g.weight
    top = sorted(acc.items(), key=lambda t: -t[1])[:4]
    return {n: x / sum(x for _, x in top) for n, x in top}


def ride(obj, target, share=None):
    """Move the bone weights of a kit mesh toward `target`, by `share` (0..1 per vertex; None = completely)."""
    if not target:
        return obj
    n = len(obj.data.vertices)
    if share is None:
        top = dict(sorted(target.items(), key=lambda t: -t[1])[:4])
        obj.vertex_groups.clear()
        for b, x in top.items():
            obj.vertex_groups.new(name=b).add(range(n), x / sum(top.values()), 'REPLACE')
        return obj
    names = [g.name for g in obj.vertex_groups]
    for v, s in zip(obj.data.vertices, share):
        if s > 0:
            w = {names[g.group]: g.weight * (1 - s) for g in v.groups}
            for b, x in target.items():
                w[b] = w.get(b, 0) + x * s
            top = dict(sorted(w.items(), key=lambda t: -t[1])[:4])
            for b in w:
                g = obj.vertex_groups.get(b) or obj.vertex_groups.new(name=b)
                g.add([v.index], top[b] / sum(top.values()), 'REPLACE') if b in top else g.remove([v.index])
    return obj


def tubes(paths, radii, seed=1, tip=.06, sides=3, power=2.2, root=.75):
    """Tapered hairs. paths: H x K x 3, radii: H. Returns verts, faces and per-vertex (around, root to tip, random).
    sides=2 makes flat ribbons, for hairs far thinner than a pixel."""
    H, K, _ = paths.shape
    d = unit(np.gradient(paths, axis=1))
    side = unit(np.cross(d, unit(np.random.default_rng(seed).normal(size=(H, 1, 3)) + 1e-3)))
    up = np.cross(d, side)
    t = np.linspace(0, 1, K)
    taper = (np.minimum(1, root + t * 2) * np.clip(1 - t ** power, tip, 1))[None, :, None]
    V = np.stack([paths + (side * math.cos(a) + up * math.sin(a)) * radii[:, None, None] * taper
                  for a in np.linspace(0, 2 * math.pi, sides, endpoint=False)], 2)
    m = sides if sides > 2 else 1
    h, k, s = np.meshgrid(np.arange(H), np.arange(K - 1), np.arange(m), indexing='ij')
    at = lambda k_, s_: h * K * sides + k_ * sides + s_ % sides
    F = np.stack((at(k, s), at(k, s + 1), at(k + 1, s + 1), at(k + 1, s)), -1).reshape(-1, 4)
    rnd = np.random.default_rng(seed + 1).random(H)
    A = np.stack(np.broadcast_arrays(np.arange(sides) / sides, t[None, :, None], rnd[:, None, None]), -1)
    return V.reshape(-1, 3), F, A.reshape(-1, 3)


def hairs(ch, name, paths, radii, mat, turn=True, **kw):
    """A kit object made of short hairs that move with the skin under their roots. turn: see common.follow."""
    paths = np.asarray(paths, float)
    V, F, A = tubes(paths, np.asarray(radii, float), **kw)
    o = C.new_mesh(ch, C.PREFIX + name, V, F, [mat], None, {C.PREFIX + 'strand': A})
    return stick(ch, o, np.repeat(paths[:, 0], len(V) // len(paths), 0), turn)
