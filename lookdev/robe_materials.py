"""Weathered near-black robe, leather, strap, belt and forearm wraps for Athlete V68 (Blender 4.3.2).

Run in Blender's Text Editor with the V68 file open, or:
    blender -b V68.blend -P lookdev/robe_materials.py -- --dust 1 --wear 1 --save V68_robe.blend

What it does:
* Finds the garment mesh and which parts are cloth or leather (S1Fit material names and the S1Part numbers if present,
  otherwise by name), and measures thread direction, open edges, hem height and creases from its rest shape. Those
  measurements are stored on the garment as extra LDK_ attributes; its shape, UVs and weights are not touched.
* Cloth: real over-under weave at about 1 mm per thread, uneven yarn, soft creases, cloth sheen, frayed pale edges,
  road dust that climbs from the hem.
* Adds LDK_Strap (left shoulder to right hip, with buckle), LDK_Wraps on both forearms, and LDK_Belt only when the
  robe has none. They are fitted to the garment surface and copy the Body's bone weights.
"""
import math
import os
import sys

import bpy
import numpy as np
from mathutils import Vector

_t = getattr(getattr(bpy.context, 'space_data', None), 'text', None)
for _d in (os.path.dirname(os.path.abspath(__file__)), os.path.dirname(bpy.path.abspath(_t.filepath)) if _t else ''):
    if os.path.isfile(os.path.join(_d, 'common.py')) and _d not in sys.path:
        sys.path.insert(0, _d)
import common as C  # noqa: E402

WEAVE, WEAR = C.PREFIX + 'weave', C.PREFIX + 'wear'
unit = lambda v: v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-12)
# base colour (linear), thread spacing in metres, sheen, yarn roughness
CLOTH = {'Robe_Outer': dict(col=(.0105, .0094, .0088), thread=.00115, sheen=.10, twill=1, crease=1.),
         'Robe_Inner': dict(col=(.0065, .0065, .0071), thread=.00080, sheen=.06, twill=0, crease=.7),
         'Wraps': dict(col=(.0235, .0200, .0165), thread=.00130, sheen=.20, twill=0, crease=.5)}
DUST = (.105, .080, .057)
PART = {'torso': 1, 'arm': 2, 'leg': 3, 'boot': 4, 'cape': 5, 'coat': 6, 'belt': 7, 'hood': 8}


# ---------------------------------------------------------------------------------------------- measuring a garment

def slot_kind(name, obj_name=''):
    n = (name or obj_name).lower()
    if any(k in n for k in ('leather', 'boot', 'belt', 'strap', 'buckle', 'glove')):
        return 'Leather'
    if any(k in n for k in ('wrap', 'bandage', 'bracer')):
        return 'Wraps'
    if any(k in n for k in ('tunic', 'inner', 'shirt', 'trouser', 'pants')):
        return 'Robe_Inner'
    return 'Robe_Outer'


def measure(ch, o):
    """Store thread coordinates (corner) and wear masks (point) on a garment mesh."""
    me = o.data
    V = ch.rest(o)
    nv = len(V)
    ls, lt, lv = (np.empty(n, np.int32) for n in (len(me.polygons), len(me.polygons), len(me.loops)))
    me.polygons.foreach_get('loop_start', ls)
    me.polygons.foreach_get('loop_total', lt)
    me.loops.foreach_get('vertex_index', lv)
    face_of = np.repeat(np.arange(len(ls)), lt)
    FN = np.empty(len(ls) * 3, np.float32)
    me.polygons.foreach_get('normal', FN)
    FN = FN.reshape(-1, 3)
    FC = np.zeros((len(ls), 3))
    np.add.at(FC, face_of, V[lv])
    FC /= lt[:, None]
    part = np.zeros(len(ls), np.int32)
    if 'S1Part' in me.attributes and me.attributes['S1Part'].domain == 'FACE':
        me.attributes['S1Part'].data.foreach_get('value', part)
    sh, neck, eye = ch.joint('upperarm_l'), ch.joint('neck_01'), C.landmarks(ch)['eye']
    is_arm = (np.abs(FC[:, 0]) > sh[0] + .02) & (np.abs(FC[:, 2] - sh[2]) < .2)
    is_hood = ((part == PART['hood']) & (FC[:, 2] > neck[2] + .045)) | ((part == 0) & (FC[:, 2] > neck[2] + .06) & (np.abs(FC[:, 0]) < .2))
    P = V[lv]
    a, h, n = is_arm[face_of], is_hood[face_of], np.abs(FN[face_of])
    uv = np.zeros((len(lv), 3))
    # Body, coat, legs: threads run up and around. Sleeves: along the arm and around it.
    # Hood: panels, like a sewn hood: two flat sides and one strip over the top. Flat caps are mapped straight.
    cy = ch.joint('pelvis')[1]

    def around(x, y, r, centre):                                    # angle * radius, continuous inside each face
        ang = np.arctan2(x, y)
        ang = centre + (ang - centre + math.pi) % (2 * math.pi) - math.pi
        return ang * r
    F = FC[face_of]
    leg = np.where(np.isin(part, (PART['leg'], PART['boot']))[face_of], np.sign(F[:, 0]) * ch.joint('thigh_l')[0], 0)
    uv[:, 0] = around(P[:, 0] - leg, -(P[:, 1] - cy), .17, np.arctan2(F[:, 0] - leg, -(F[:, 1] - cy)))
    uv[:, 1] = P[:, 2]
    s = around(P[:, 2] - sh[2], -(P[:, 1] - sh[1]), .065, np.arctan2(F[:, 2] - sh[2], -(F[:, 1] - sh[1])))
    uv[a, 0], uv[a, 1] = s[a], P[a, 0]
    side = h & (n[:, 0] > .72)
    uv[side, 0], uv[side, 1] = P[side, 1], P[side, 2]
    top = h & ~side
    s = around(P[:, 2] - eye[2], -(P[:, 1] - .02), .14, np.arctan2(F[:, 2] - eye[2], -(F[:, 1] - .02)))
    uv[top, 0], uv[top, 1] = P[top, 0], s[top]
    cap = ~h & ~a & (n[:, 2] > .8)
    uv[cap, 0], uv[cap, 1] = P[cap, 0], P[cap, 1]
    uv[:, 2] = part[face_of]
    for name in (WEAVE, WEAR):
        if name in me.attributes:
            me.attributes.remove(me.attributes[name])
    me.attributes.new(WEAVE, 'FLOAT_VECTOR', 'CORNER').data.foreach_set('vector', uv.astype(np.float32).ravel())

    # -- wear. Open edges: borders of the mesh, or sharp folded rims on cloth that has thickness.
    e = np.empty(len(me.edges) * 2, np.int32)
    me.edges.foreach_get('vertices', e)
    e = e.reshape(-1, 2)
    le = np.empty(len(me.loops), np.int32)
    me.loops.foreach_get('edge_index', le)
    count = np.bincount(le, minlength=len(e))
    order = np.argsort(le, kind='stable')
    first = np.searchsorted(le[order], np.arange(len(e)))
    f1 = face_of[order[np.minimum(first, len(order) - 1)]]
    f2 = face_of[order[np.minimum(first + 1, len(order) - 1)]]
    rim = (count == 1) | ((count == 2) & ((FN[f1] * FN[f2]).sum(1) < .45))
    L = np.linalg.norm(V[e[:, 0]] - V[e[:, 1]], axis=1)
    dist = np.full(nv, 1.)
    dist[e[rim].ravel()] = 0
    for _ in range(14):                                             # spread distance from the rims a few centimetres in
        d = dist.copy()
        np.minimum.at(d, e[:, 0], dist[e[:, 1]] + L)
        np.minimum.at(d, e[:, 1], dist[e[:, 0]] + L)
        if np.allclose(d, dist):
            break
        dist = d
    edge = np.clip(1 - dist / .014, 0, 1) ** 1.5
    # Raised folds (+) and creases (-): how far each point stands out from its neighbourhood.
    N = np.empty(nv * 3, np.float32)
    me.vertices.foreach_get('normal', N)
    N = N.reshape(-1, 3)
    deg = np.maximum(np.bincount(e.ravel(), minlength=nv), 1)[:, None]
    S = V.copy()
    for _ in range(6):
        t = np.zeros_like(S)
        np.add.at(t, e[:, 0], S[e[:, 1]])
        np.add.at(t, e[:, 1], S[e[:, 0]])
        S = t / deg
    fold = np.clip(((V - S) * N).sum(1) / .0035, -1, 1)
    fold *= np.clip(dist / .03, 0, 1)                               # rims and thin belts are not "folds"
    # Dust: strongest at the ground, thinning out by mid-thigh; robe hems (low rims) hold more of it.
    knee, ankle = ch.joint('calf_l')[2], ch.joint('foot_l')[2]
    low = np.clip((knee + .20 - V[:, 2]) / (knee + .20 - ankle), 0, 1) ** 1.6
    hem = np.clip(1 - dist / .09, 0, 1) * (V[:, 2] < knee + .12) * .5
    shoulder = np.clip(N[:, 2], 0, 1) ** 2 * (V[:, 2] > sh[2]) * .10
    dust = np.clip(low * .85 + hem + shoulder, 0, 1)
    me.attributes.new(WEAR, 'FLOAT_VECTOR', 'POINT').data.foreach_set(
        'vector', np.c_[dust, edge, fold * .5 + .5].astype(np.float32).ravel())
    me.update()


# ---------------------------------------------------------------------------------------------- materials

def _weave(N, u, v, pitch, twill):
    """Over-under threads. Returns (height 0..1, warp mask, thread id noise)."""
    a, b = N.m('DIVIDE', u, pitch), N.m('DIVIDE', v, pitch)
    ia, ib = N.m('FLOOR', a), N.m('FLOOR', b)
    ca = N.sub(N.mul(N.sub(a, ia), 2), 1)
    cb = N.sub(N.mul(N.sub(b, ib), 2), 1)
    ra, rb = N.m('SQRT', N.sat(N.inv(N.mul(ca, ca)))), N.m('SQRT', N.sat(N.inv(N.mul(cb, cb))))
    period = 4 if twill else 2                                      # 2/2 twill for the heavy outer cloth, plain for linen
    k = N.m('FLOORED_MODULO', N.add(ia, ib), period)
    over = N.m('LESS_THAN', k, period / 2)
    warp = N.mul(ra, N.mixf(over, .55, 1))
    weft = N.mul(rb, N.mixf(over, 1, .55))
    w = N.new('ShaderNodeTexWhiteNoise', noise_dimensions='2D')
    N.put(w.inputs['Vector'], N.mix(over, N.comb(7, ib), N.comb(ia, 3)))
    return N.max(warp, weft), over, w.outputs['Value']


def cloth_material(kind, dust=1., wear=1.):
    k = CLOTH[kind]
    mat, N = C.material(C.PREFIX + kind)
    uv = N.attr(WEAVE)
    u, v, _ = N.sep(uv)
    dm, em, fm = N.sep(N.attr(WEAR))
    flat = N.comb(u, v, 0)
    sway = N.mul(N.sub(N.noise(flat, 55, 2), .5), .0022)            # hand-woven threads wander a little
    h, over, tid = _weave(N, N.add(u, sway), N.add(v, sway), k['thread'], k['twill'])
    fade = C.detail_fade(N, k['thread'] * 2)
    slub = N.noise(N.comb(N.mul(u, .10), v, 0), 900, 2)             # thick and thin yarn, visible from further away
    slub2 = N.noise(N.comb(u, N.mul(v, .10), 5), 900, 2)
    streak = N.mixf(.5, slub, slub2)
    big = N.noise(flat, 7, 4, .6)
    mid = N.noise(flat, 38, 4, .62)
    raised = N.smooth(fm, .52, .85)
    crease = N.smooth(fm, .48, .15)

    # colour: near-black yarns, sun-faded on folds, paler and frayed at open edges
    c = N.mix(1, k['col'], N.mix(streak, (.62, .62, .64), (1.42, 1.40, 1.36)), 'MULTIPLY')
    c = N.mix(N.mul(fade, .55), c, N.mix(1, c, N.mix(tid, (.55, .55, .58), (1.55, 1.52, 1.45)), 'MULTIPLY'))
    c = N.tint(c, N.mul(fade, N.smooth(h, .75, .3), .7), (.35, .35, .35))
    c = N.tint(c, N.smooth(big, .42, .70), (1.35, 1.29, 1.22))
    c = N.tint(c, N.mul(crease, .5), (.60, .60, .62))
    rub = N.sat(N.mul(N.add(N.mul(em, .9), N.mul(raised, .28)), N.smooth(mid, .30, .62), wear))
    c = N.mix(N.mul(rub, .50), c, (.062, .053, .045))
    clouds = N.smooth(N.add(N.mul(mid, .6), N.mul(big, .4)), .36, .66)
    d = N.sat(N.mul(N.sub(N.mul(dm, N.add(.35, N.mul(clouds, 1.1))), .06), dust))
    d = N.mul(d, N.mixf(fade, 1, N.mixf(h, 1.25, .85)))             # dust sits between the threads
    c = N.mix(N.mul(N.sat(d), .62), c, DUST)

    # relief: threads, soft crumple, then small wrinkles
    fray = N.mul(em, N.noise(flat, 700, 3), wear)
    crumple = N.noise(N.comb(N.mul(u, 1.5), N.mul(v, .8), 2), 16, 4, .55, .6)
    nrm = N.bump(crumple, .0075 * k['crease'], .55)
    nrm = N.bump(N.noise(flat, 95, 3, .6), .0009 * k['crease'], .6, nrm)
    nrm = N.bump(N.add(h, N.mul(fray, 1.2), N.mul(streak, .35)), k['thread'] * .34, N.mul(fade, .9), nrm)
    rough = N.add(.80, N.mul(N.sub(streak, .5), .22), N.mul(d, .12), N.mul(rub, -.06))
    b = N.principled(Base_Color=c, Roughness=N.sat(rough), IOR=1.46, Specular_IOR_Level=.16, Normal=nrm,
                     Sheen_Weight=N.add(k['sheen'], N.mul(d, .25), N.mul(rub, .12)), Sheen_Roughness=.42,
                     Sheen_Tint=(.55, .50, .45))
    N.output(b.outputs[0])
    N.layout()
    return mat


def leather_material(name='Leather', dust=1., wear=1., strap=False):
    """strap=True reads LDK_trim (along, across -1..1, half width) for stitching and burnished edges."""
    mat, N = C.material(C.PREFIX + name)
    if strap:
        along, across, half = N.sep(N.attr(C.PREFIX + 'trim'))
        p = N.comb(along, N.mul(across, half), 0)
        dm, em, fm = 0., N.smooth(N.m('ABSOLUTE', across), .86, .99), .5
    else:
        u, v, _ = N.sep(N.attr(WEAVE))
        p = N.comb(u, v, 0)
        dm, em, fm = N.sep(N.attr(WEAR))
    fade = C.detail_fade(N, .0022)
    warp = N.v('ADD', p, N.v('SCALE', N.comb(N.noise(p, 210), N.noise(N.v('ADD', p, (3, 7, 0)), 210), 0), scale=.0016))
    cell = N.voronoi(warp, 620, 'DISTANCE_TO_EDGE')                 # pebbled grain, about 1.6 mm
    grain = N.smooth(cell, .0, .22)
    crack = N.mul(N.smooth(N.voronoi(warp, 95, 'DISTANCE_TO_EDGE'), .045, .0), N.smooth(N.noise(p, 26, 3), .50, .68))
    mid, big = N.noise(p, 34, 4, .6), N.noise(p, 9, 3)
    scuff = N.smooth(N.noise(N.v('MULTIPLY', p, (.35, 1, 1)), 160, 4, .7), .60, .74)
    c = N.mix(big, (.0120, .0074, .0050), (.0300, .0180, .0110))
    c = N.tint(c, N.mul(N.inv(grain), .6), (.40, .38, .36))
    c = N.tint(c, N.mul(crack, .8), (.30, .28, .26))
    rub = N.sat(N.mul(N.add(N.mul(em, .55), N.mul(scuff, .45), N.mul(N.smooth(fm, .55, .9), .35)), N.smooth(mid, .32, .60), wear))
    c = N.mix(N.mul(rub, .50), c, (.110, .066, .038))
    d = N.sat(N.mul(dm, N.add(.25, N.mul(N.smooth(mid, .35, .65), .9)), dust))
    c = N.mix(N.mul(d, .50), c, DUST)
    h = N.add(N.mul(grain, .75), N.mul(crack, -1.1), N.mul(mid, .5))
    rough = N.add(.44, N.mul(mid, .18), N.mul(rub, .10), N.mul(d, .30), N.mul(N.inv(grain), .10))
    coat = N.mul(.16, N.inv(N.sat(N.add(d, rub))))                  # what is left of the wax
    nrm = N.bump(N.noise(p, 22, 3), .0030, .35)
    if strap:
        # two rows of saddle stitch: waxed thread 5 mm long, 1.6 mm gap, in a pressed groove
        edge = N.mul(N.inv(N.m('ABSOLUTE', across)), half)
        off = N.m('ABSOLUTE', N.sub(edge, .0048))
        seg = N.m('FRACT', N.m('DIVIDE', along, .0066))
        dash = N.mul(N.smooth(seg, .0, .10), N.smooth(seg, .78, .68))
        thread = N.mul(N.smooth(off, .00085, .00055), dash)
        groove = N.mul(N.smooth(off, .0019, .0009), N.inv(thread))
        c = N.tint(c, N.mul(groove, .7), (.35, .33, .32))
        c = N.mix(thread, c, (.120, .092, .060))
        rough = N.mixf(thread, rough, .75)
        coat = N.mul(coat, N.inv(thread))
        press = N.add(N.mul(thread, 1.3), N.mul(groove, -.9), N.mul(em, -.8))
        nrm = N.bump(press, .0008, .9, nrm)
    nrm = N.bump(h, .00032, N.mul(fade, .85), nrm)
    b = N.principled(Base_Color=c, Roughness=N.sat(rough), IOR=1.48, Specular_IOR_Level=.45, Normal=nrm,
                     Coat_Weight=coat, Coat_Roughness=.33)
    N.output(b.outputs[0])
    N.layout()
    return mat


def metal_material():
    mat, N = C.material(C.PREFIX + 'Buckle')
    p = N.new('ShaderNodeTexCoord').outputs['Object']
    n = N.noise(p, 130, 5, .65)
    worn = N.smooth(n, .42, .62)
    b = N.principled(Base_Color=N.mix(worn, (.060, .045, .032), (.34, .27, .18)), Metallic=N.mixf(worn, .75, 1),
                     Roughness=N.mixf(worn, .62, .33), Normal=N.bump(n, .0004, .5))
    N.output(b.outputs[0])
    N.layout()
    return mat


# ---------------------------------------------------------------------------------------------- strap, belt, wraps

def _hull(p):
    p = p[np.lexsort((p[:, 1], p[:, 0]))]

    def half(q):
        out = []
        for a in q:
            while len(out) > 1 and np.cross(out[-1] - out[-2], a - out[-2]) <= 0:
                out.pop()
            out.append(a)
        return out[:-1]
    return np.array(half(p) + half(p[::-1]))


def band_loop(ch, tree, centre, n, up, half, thick=.0042, lift=.0025, steps=220, reach=.6, limit=None):
    """A strap pulled tight round the body: in the plane (centre, normal n) take the outline and stretch it straight
    over hollows, then rest every point of the band on the surface. Returns verts, faces, (along, across, half)."""
    n = unit(np.asarray(n, float))
    ex = unit(np.cross(up, n))
    ey = np.cross(n, ex)
    centre = np.asarray(centre, float)

    def outline(off, angles):
        pts = []
        for a in angles:
            d = ex * math.cos(a) + ey * math.sin(a)
            o = centre + n * off
            h = tree.ray_cast(Vector(o + d * reach), Vector(-d), reach)
            r = (Vector(o) - h[0]).length if h[0] is not None else .10
            pts.append(min(r, limit) if limit else r)
        return np.array(pts)
    ang = np.linspace(0, 2 * math.pi, 180, endpoint=False)
    rows = np.linspace(-1, 1, 5)
    r = np.max([outline(x * half * .9, ang) for x in rows], 0)
    hull = _hull(np.c_[r * np.cos(ang), r * np.sin(ang)])
    # walk round the hull at even spacing
    H = np.r_[hull, hull[:1]]
    seg = np.r_[0, np.cumsum(np.linalg.norm(np.diff(H, axis=0), axis=1))]
    s = np.linspace(0, seg[-1], steps, endpoint=False)
    P2 = np.c_[np.interp(s, seg, H[:, 0]), np.interp(s, seg, H[:, 1])]
    for _ in range(6):
        P2 = (np.roll(P2, 1, 0) + 2 * P2 + np.roll(P2, -1, 0)) / 4
    tan = unit(np.roll(P2, -1, 0) - np.roll(P2, 1, 0))
    out2 = np.c_[tan[:, 1], -tan[:, 0]]
    to3 = lambda q: ex * q[..., :1] + ey * q[..., 1:]
    P, O = centre + to3(P2), to3(out2)
    # push the band clear of the cloth where the outline was still inside it
    push = np.zeros((steps, len(rows)))
    for i in range(steps):
        for j, x in enumerate(rows):
            q = P[i] + n * x * half
            h = tree.ray_cast(Vector(q + O[i] * .12), Vector(-O[i]), .16)
            if h[0] is not None:
                push[i, j] = max(0, .12 - h[3])
    push = np.minimum(push.max(1), .05)
    for _ in range(4):
        push = np.maximum(push, (np.roll(push, 1) + push + np.roll(push, -1)) / 3)
    P = P + O * (push + lift)[:, None]
    # cross-section: domed face, rolled edges
    prof = [(-1, 0), (-1, .72), (-.95, .95), (-.6, 1.05), (0, 1.12), (.6, 1.05), (.95, .95), (1, .72), (1, 0)]
    m = len(prof)
    length = np.linalg.norm(np.roll(P, -1, 0) - P, axis=1).sum()
    V, A = [], []
    for i in range(steps + 1):                                      # last ring repeats the first, so stitching can run on
        for a, t in prof:
            k = i % steps
            V.append(P[k] + n * a * half + O[k] * t * thick)
            A.append((length * i / steps, a, half))
    F = [(i * m + j, i * m + j + 1, (i + 1) * m + j + 1, (i + 1) * m + j) for i in range(steps) for j in range(m - 1)]
    return np.array(V), F, np.array(A), P, O, n


def _orient(o, outward):
    me = o.data
    s = sum(Vector(outward[p.vertices[0]]).dot(p.normal) for p in me.polygons)
    if s < 0:
        me.flip_normals()


def _torso_points(ch):
    """Body points that a strap should move with: trunk only, so a raised arm does not drag it."""
    names = {g.index: g.name for g in ch.body.vertex_groups}
    ok = {'pelvis', 'spine_01', 'spine_02', 'spine_03', 'clavicle_l', 'clavicle_r', 'neck_01'}
    return [v.index for v in ch.body.data.vertices
            if v.groups and names[max(v.groups, key=lambda g: g.weight).group] in ok]


def _buckle(P, O, n, at, half, w=.017):
    """A rounded rectangular frame with a prong, lying on the band at ring `at`."""
    c, o = P[at], unit(O[at])
    t = unit(np.cross(o, n))
    W, H, r = w, half + .007, .0026
    corner = [(W * sx + dx, H * sy + dy) for sx, sy, dx, dy in
              ((1, 1, 0, -.005), (1, 1, -.005, 0), (-1, 1, .005, 0), (-1, 1, 0, -.005),
               (-1, -1, 0, .005), (-1, -1, .005, 0), (1, -1, -.005, 0), (1, -1, 0, .005))]
    V, F = [], []

    def tube(pts, closed):
        b, k = len(V), 8
        pts = np.array(pts)
        for i, p in enumerate(pts):
            d = unit((pts[(i + 1) % len(pts)] - pts[i - 1]) if closed else (pts[-1] - pts[0]))
            s = np.cross(d, o)
            for a in np.linspace(0, 2 * math.pi, k, endpoint=False):
                V.append(p + (s * math.cos(a) + o * math.sin(a) * .8) * r)
        m = len(pts)
        for i in range(m if closed else m - 1):
            for j in range(k):
                F.append((b + i * k + j, b + i * k + (j + 1) % k, b + (i + 1) % m * k + (j + 1) % k, b + (i + 1) % m * k + j))
    lift = o * .0068
    tube([c + lift + t * a + n * b for a, b in corner], True)
    tube([c + lift + o * .001 - t * W, c + lift + o * .0022, c + lift + o * .001 + t * (W + .002)], False)
    return np.array(V), F


def build_gear(ch, strap=True, belt='auto', wraps=True, dust=1., wear=1.):
    made = []
    for n in ('Strap', 'Belt', 'Wraps', 'Strap_Buckle', 'Belt_Buckle'):
        C.remove(C.PREFIX + n)
    names = [m.name for g in ch.garments for m in g.data.materials if m] + [g.name for g in ch.garments]
    J = ch.joint
    hip, sh = J('thigh_l'), J('upperarm_l')
    leather = leather_material('StrapLeather', dust, wear, strap=True)
    carrier = dict(k=24, subset=_torso_points(ch))
    parts = set()
    for g in ch.garments:
        if 'S1Part' in g.data.attributes:
            a = np.empty(len(g.data.polygons), np.int32)
            g.data.attributes['S1Part'].data.foreach_get('value', a)
            parts |= set(a.tolist())

    if ch.garments:                                                 # the garment with the most cloth on the trunk
        def on_trunk(o):
            P = ch.rest(o)
            ok = (np.abs(P[:, 0]) < sh[0] + .06) & (P[:, 2] > hip[2] - .15) & (P[:, 2] < sh[2] + .16)
            part = o.data.attributes.get('S1Part')
            if part:                                                # never the hood: it turns with the head
                for p in o.data.polygons:
                    if part.data[p.index].value == PART['hood']:
                        ok[list(p.vertices)] = False
            return np.where(ok)[0]
        g = max(ch.garments, key=lambda o: len(on_trunk(o)))
        if len(on_trunk(g)) > 200 and g.vertex_groups:
            carrier = dict(k=70, src=g, subset=on_trunk(g))

    def surface(keep):
        """Garment + body surface near the trunk or arm, without the hood."""
        V, F, b = [], [], 0
        for o in [ch.body] + ch.garments:
            P = ch.rest(o)
            part = None
            if 'S1Part' in o.data.attributes:
                part = np.empty(len(o.data.polygons), np.int32)
                o.data.attributes['S1Part'].data.foreach_get('value', part)
            ok = keep(P)
            for p in o.data.polygons:
                if part is not None and part[p.index] == PART['hood']:
                    continue
                if all(ok[i] for i in p.vertices):
                    F.append([i + b for i in p.vertices])
            V.append(P)
            b += len(P)
        return C.BVHTree.FromPolygons(np.concatenate(V).tolist(), F)

    def loop(name, *args, **kw):
        V, F, A, P, O, n = band_loop(ch, tree, *args, **kw)
        o = C.new_mesh(ch, C.PREFIX + name, V, F, [leather], None, {C.PREFIX + 'trim': A})
        _orient(o, np.repeat(np.r_[O, O[:1]], len(V) // (len(P) + 1), 0))
        # Move with the cloth it lies on (each cross-section as one, so the leather never shears).
        rows = np.repeat(np.r_[P, P[:1]], len(V) // (len(P) + 1), 0)
        C.follow(ch, o, rows, **carrier)
        made.append(o)
        front = P[:, 1].argmin() if name == 'Belt' else np.argmin(P[:, 1] + .4 * np.abs(P[:, 2] - (sh[2] - .16)))
        BV, BF = _buckle(P, O, n, front, kw['half'])
        b = C.new_mesh(ch, f'{C.PREFIX}{name}_Buckle', BV, BF, [metal_material()])
        C.follow(ch, b, np.repeat(P[front:front + 1], len(BV), 0), **carrier)
        made.append(b)

    if strap and not any('strap' in x.lower() for x in names):
        tree = surface(lambda P: (np.abs(P[:, 0]) < sh[0] + .03) & (P[:, 2] > hip[2] - .10) & (P[:, 2] < sh[2] + .20))
        a = np.array((.118, sh[1] - .01, sh[2] + .06))              # on the left shoulder, between neck and arm
        b = np.array((-.17, hip[1], hip[2] + .035))                 # right hip
        d = unit(b - a)
        n = unit(np.cross(d, (0, 1, 0)))
        loop('Strap', (a + b) / 2, n, d, half=.021)
    has_belt = PART['belt'] in parts or any('belt' in x.lower() for x in names)
    if belt == 'yes' or (belt == 'auto' and not has_belt):
        tree = surface(lambda P: (np.abs(P[:, 0]) < sh[0] + .02) & (P[:, 2] < sh[2]) & (P[:, 2] > hip[2] - .15))
        loop('Belt', (0, J('pelvis')[1], hip[2] + .105), (0, 0, 1), (0, 1, 0), half=.024)

    if wraps and not any('wrap' in x.lower() or 'bandage' in x.lower() for x in names):
        mat = cloth_material('Wraps', dust, wear)
        tree = surface(lambda P: (np.abs(P[:, 0]) > sh[0] + .05) & (np.abs(P[:, 2] - sh[2]) < .25))
        V, F, W, A, anchor = [], [], [], [], []
        for s, tag in ((1, 'l'), (-1, 'r')):
            el, wr = J(f'lowerarm_{tag}'), J(f'hand_{tag}')
            ax = unit(wr - el)
            ln = np.linalg.norm(wr - el)
            e1 = unit(np.cross(ax, (0, 0, 1)))
            e2 = np.cross(ax, e1)
            lo, hi = .30 * ln, ln - .012                            # from mid forearm down to the wrist
            # outline of the sleeve, smoothed: cloth bandage pulls the sleeve in
            zs, an = np.linspace(lo - .02, hi + .02, 26), np.linspace(0, 2 * math.pi, 48, endpoint=False)
            Rr = np.empty((26, 48))
            for i, z in enumerate(zs):
                c = el + ax * z
                for j, a in enumerate(an):
                    d = e1 * math.cos(a) + e2 * math.sin(a)
                    h = tree.ray_cast(Vector(c + d * .2), Vector(-d), .2)
                    Rr[i, j] = .2 - h[3] if h[0] is not None else np.nan
            Rr = np.where(np.isnan(Rr), np.nanmedian(Rr), Rr)
            for _ in range(3):
                Rr = np.maximum(Rr, (np.roll(Rr, 1, 1) + Rr + np.roll(Rr, -1, 1)) / 3)
            width, pitch = .034, .0205
            turns = (hi - lo - width) / pitch
            k = int(turns * 44)
            m = 7
            b = len(V)
            path = 0
            for i in range(k + 1):
                a = 2 * math.pi * turns * i / k
                z0 = lo + pitch * a / (2 * math.pi) + .0022 * math.sin(a * .61 + s) + .0016 * math.sin(a * 1.7)
                for j in range(m):
                    x = j / (m - 1)
                    z = z0 + width * x
                    r = float(np.interp(z, zs, [np.interp(a % (2 * math.pi), np.r_[an, 2 * math.pi], np.r_[q, q[0]]) for q in Rr]))
                    # each turn starts on the sleeve and climbs over the previous one; edges curl slightly
                    r += .0016 + .0034 * (1 - x) + .0009 * (abs(2 * x - 1) ** 4) + .0007 * math.sin(a * 3.1 + 5 * x)
                    p = el + ax * z + (e1 * math.cos(a) + e2 * math.sin(a)) * r
                    V.append(p)
                    anchor.append(p)
                    A.append((path, width * x, 0))
                    W.append((.08, max(0, abs(2 * x - 1) * 6 - 5), .5 + .3 * math.sin(a * 2.3)))
                path += 2 * math.pi * turns / k * .045
            for i in range(k):
                for j in range(m - 1):
                    F.append((b + i * m + j, b + i * m + j + 1, b + (i + 1) * m + j + 1, b + (i + 1) * m + j))
        o = C.new_mesh(ch, C.PREFIX + 'Wraps', V, F, [mat], None, {WEAR: np.array(W)})
        lv = np.empty(len(o.data.loops), np.int32)
        o.data.loops.foreach_get('vertex_index', lv)
        o.data.attributes.new(WEAVE, 'FLOAT_VECTOR', 'CORNER').data.foreach_set(
            'vector', np.array(A)[lv].astype(np.float32).ravel())
        P = np.array(V)
        core = np.c_[P[:, 0], np.full(len(P), J('lowerarm_l')[1]), np.full(len(P), J('lowerarm_l')[2])]
        _orient(o, P - core)
        C.follow(ch, o, anchor, k=12)
        t = o.modifiers.new('Thickness', 'SOLIDIFY')
        t.thickness, t.offset = .0012, -1
        made.append(o)
    C.log('gear built:', [o.name for o in made])
    return made


def apply(ch=None, dust=1., wear=1., strap=True, belt='auto', wraps=True):
    ch = ch or C.find_character()
    if not ch.garments:
        C.log('no robe found on this character: only the strap, belt and wraps are added')
    mats = {}
    for o in ch.garments:
        measure(ch, o)
        for i in range(max(1, len(o.material_slots))):
            s = o.data.materials[i] if len(o.data.materials) > i else None
            kind = slot_kind(s.name if s else '', o.name)
            if kind not in mats:
                mats[kind] = leather_material('Leather', dust, wear) if kind == 'Leather' else cloth_material(kind, dust, wear)
            C.override(o, i, mats[kind])
            C.log(f'{o.name}: {s.name if s else "(empty slot)"} -> {mats[kind].name}')
    return build_gear(ch, strap, belt, wraps, dust, wear)


def add_arguments(p):
    p.add_argument('--dust', type=float, default=1., help='0 clean .. 2 very dusty')
    p.add_argument('--wear', type=float, default=1., help='0 new .. 2 very worn')
    p.add_argument('--belt', choices=('auto', 'yes', 'no'), default='auto')
    p.add_argument('--no-strap', action='store_true')
    p.add_argument('--no-wraps', action='store_true')


def options_from(a):
    return dict(dust=a.dust, wear=a.wear, strap=not a.no_strap, belt=a.belt, wraps=not a.no_wraps)


if __name__ == '__main__':
    import apply_all
    apply_all.main(only='robe')
