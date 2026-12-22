"""Weathered near-black robe and leather gear for Athlete V68 (Blender 4.3.2, Cycles and EEVEE Next).

Run in Blender's Text Editor with the V68 file open, or:
    blender -b V68.blend -P lookdev/robe_materials.py -- --dust 1 --wear 1 --save V68_robe.blend

Works on the S1 fit outfit (slots S1Fit_Tunic / S1Fit_Leather / S1Fit_Outer, face attribute S1Part) and on any other
garment that follows the rig: slots are recognised by name. The garment's shape, UVs and weights are never touched;
the script only measures it and stores what it found in four extra mesh attributes:
    LDK_weave  thread coordinates in metres (across, along) and the distance to the nearest sewn seam
    LDK_wear   dust, frayed edge, fold (0 crease .. 1 ridge)
    LDK_rim    distance to the open edge in metres, rubbing (elbows, seat, under the strap), oil and damp
    LDK_rest   the rest position, so nothing swims when the character moves
(The pieces it adds also carry LDK_trim, LDK_strand and LDK_tone: buckle holes, thread twist, thread colour.)

What it builds:
* Cloth from real yarns: two plies twisted together, uneven thickness, 2/2 twill for the heavy outer cloth, plain weave
  for the tunic, open gauze for the wraps. Shine follows the warp and the weft; every scale of detail fades out before
  it becomes smaller than a pixel, without changing the average brightness.
* Leather with fine grain, pores, creases where it bends, wax, scuffs and burnished edges.
* Real geometry where a close-up needs it: rolled hems with hand stitches, frayed yarn ends, lint, saddle stitching,
  a brass buckle with prong, keeper and strap end, forearm wraps. Everything copies the weights of what it lies on.
"""
import copy
import math
import os
import sys
from types import SimpleNamespace

import bpy
import numpy as np
from mathutils import Vector
from mathutils.interpolate import poly_3d_calc

_t = getattr(getattr(bpy.context, 'space_data', None), 'text', None)
for _d in (os.path.dirname(os.path.abspath(__file__)), os.path.dirname(bpy.path.abspath(_t.filepath)) if _t else ''):
    if os.path.isfile(os.path.join(_d, 'common.py')) and _d not in sys.path:
        sys.path.insert(0, _d)
import common as C  # noqa: E402

WEAVE, WEAR, RIM, REST, TRIM = (C.PREFIX + n for n in ('weave', 'wear', 'rim', 'rest', 'trim'))
unit = lambda v: v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-12)
# base colour (linear), thread spacing in metres, how much of the surface the yarns cover, sheen, size of soft crumples,
# average brightness of the woven pattern (used where it is too fine to see), how much its edges fade, how uneven it is
CLOTH = {
    'Robe_Outer': dict(col=(.0100, .0099, .0103), thread=.00085, twill=1, cover=.98, sheen=.12, crumple=1., mean=1.02,
                       edge=.95, loose=1.),
    'Robe_Inner': dict(col=(.0070, .0073, .0082), thread=.00064, twill=0, cover=.94, sheen=.09, crumple=.9, mean=1.04,
                       edge=.95, loose=1.),
    'Wraps': dict(col=(.0290, .0252, .0208), thread=.00125, twill=0, cover=.68, sheen=.18, crumple=.35, mean=.78,
                  edge=.45, loose=1.9)}
DUST, MUD = (.105, .080, .057), (.165, .126, .088)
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


def mesh_arrays(ch, o):
    """The mesh as arrays in rig space: corners, faces, edges, and which edges are open edges ("rims") of the cloth."""
    me, m = o.data, SimpleNamespace(obj=o, V=ch.rest(o))
    nf, nl = len(me.polygons), len(me.loops)
    m.ls, m.lt, m.lv, m.le, slot = (np.empty(n, np.int32) for n in (nf, nf, nl, nl, nf))
    me.polygons.foreach_get('loop_start', m.ls)
    me.polygons.foreach_get('loop_total', m.lt)
    me.polygons.foreach_get('material_index', slot)
    me.loops.foreach_get('vertex_index', m.lv)
    me.loops.foreach_get('edge_index', m.le)
    m.face_of = np.repeat(np.arange(nf), m.lt)
    m.FN, area = np.empty(nf * 3, np.float32), np.empty(nf, np.float32)
    me.polygons.foreach_get('normal', m.FN)
    me.polygons.foreach_get('area', area)
    turn = np.array(ch.to_rig(o))[:3, :3]
    m.FN, m.area = unit(m.FN.reshape(-1, 3) @ turn.T), area
    m.FC = np.zeros((nf, 3))
    np.add.at(m.FC, m.face_of, m.V[m.lv])
    m.FC /= m.lt[:, None]
    m.part = np.zeros(nf, np.int32)
    if 'S1Part' in me.attributes and me.attributes['S1Part'].domain == 'FACE':
        me.attributes['S1Part'].data.foreach_get('value', m.part)
    kinds = [slot_kind(s.name if s else '', o.name) for s in me.materials] or [slot_kind('', o.name)]
    m.kind = np.array(kinds)[np.minimum(slot, len(kinds) - 1)]
    m.e = np.empty(len(me.edges) * 2, np.int32)
    me.edges.foreach_get('vertices', m.e)
    m.e = m.e.reshape(-1, 2)
    m.L = np.linalg.norm(m.V[m.e[:, 0]] - m.V[m.e[:, 1]], axis=1)
    # A rim is a border of the mesh, or a sharp fold where cloth with thickness turns round its own edge.
    m.count = np.bincount(m.le, minlength=len(m.e))
    order = np.argsort(m.le, kind='stable')
    first = np.searchsorted(m.le[order], np.arange(len(m.e)))
    m.f1 = m.face_of[order[np.minimum(first, nl - 1)]]
    m.f2 = m.face_of[order[np.minimum(first + 1, nl - 1)]]
    m.rim = (m.count == 1) | ((m.count == 2) & ((m.FN[m.f1] * m.FN[m.f2]).sum(1) < .45))
    # the narrow faces that close such an edge
    sides = np.bincount(m.face_of, weights=m.rim[m.le], minlength=nf)
    m.wide = area / np.maximum(np.maximum.reduceat(m.L[m.le], m.ls), 1e-9)
    m.strip = (sides >= 2) & (m.wide < .015)
    solid = [x for x in o.modifiers if x.type == 'SOLIDIFY' and x.show_render]
    m.solid = sum(x.thickness for x in solid)                       # thickness added by modifiers ...
    m.lift = sum(x.thickness * (x.offset + 1) / 2 for x in solid)     # ... and how much of it goes outwards
    return m


def rim_distance(m, reach=.12):
    """Distance from every point to the open edge it belongs to, measured over the cloth and then straightened."""
    n, d = len(m.V), np.full(len(m.V), 9.)
    src, a, b = -np.ones(n, int), np.r_[m.e[:, 0], m.e[:, 1]], np.r_[m.e[:, 1], m.e[:, 0]]
    L, R = np.r_[m.L, m.L], m.e[m.rim]
    if not len(R):
        return d
    d[R.ravel()], src[R.ravel()] = 0, R.ravel()
    for _ in range(40):
        c, new = d[b] + L, d.copy()
        np.minimum.at(new, a, c)
        hit = (c <= new[a] + 1e-9) & (new[a] < d[a] - 1e-9) & (c < reach * 1.5)
        if not hit.any():
            break
        src[a[hit]] = src[b[hit]]
        d = np.where(src >= 0, new, d)
    # exact distance to the edge segments next to the point that was reached
    inc = -np.ones((n, 4), int)
    fill = np.zeros(n, int)
    for i, (p, q) in enumerate(R):
        for v in (p, q):
            if fill[v] < 4:
                inc[v, fill[v]] = i
                fill[v] += 1
    ids = np.where(src >= 0)[0]
    best = d[ids]
    for _ in range(3):
        for k in range(4):
            i = inc[src[ids], k]
            A, B = m.V[R[i, 0]], m.V[R[i, 1]]
            t = np.clip(((m.V[ids] - A) * (B - A)).sum(1) / np.maximum(((B - A) ** 2).sum(1), 1e-12), 0, 1)
            x = np.where(i >= 0, np.linalg.norm(m.V[ids] - A - (B - A) * t[:, None], axis=1), 9)
            src[ids] = np.where(x < best, np.where(t > .5, R[i, 1], R[i, 0]), src[ids])
            best = np.minimum(best, x)
    d[ids] = best
    return d


def weave_coords(ch, P, F, part):
    """Thread coordinates in metres for points P: (across the warp, along the warp, distance to the nearest seam).
    F is the centre of the face each point belongs to, part its S1Part number (0 = unknown, judged by position).

    The robe is laid out like a sewn one, in panels, so yarns keep their real size on a flared skirt or over a
    shoulder: front and back with side seams, set-in sleeves, a coat of six gores, a hood of two halves."""
    J = ch.joint
    sh, el, wr, neck, hip, ank = (J(b) for b in ('upperarm_l', 'lowerarm_l', 'hand_l', 'neck_01', 'thigh_l', 'foot_l'))
    cy, xa = J('pelvis')[1], sh[0] + .02
    part = np.broadcast_to(part, len(P))
    fx = np.abs(F[:, 0])
    hood = (part == PART['hood']) | ((part == 0) & (F[:, 2] > neck[2] + .06) & (fx < .2))
    arm = ~hood & ~np.isin(part, (PART['coat'], PART['belt'])) & (fx > xa) & (np.abs(F[:, 2] - sh[2]) < .22)
    leg = np.isin(part, (PART['leg'], PART['boot']))
    trunk = ~hood & ~arm & ~leg & ~np.isin(part, (PART['coat'], PART['belt']))
    out = np.empty((len(P), 3))

    def around(px, py, qx, qy, wedge):
        """Angle times radius inside the panel that holds q, and how far it is to that panel's edge."""
        k = np.round(np.arctan2(qx, qy) / wedge)
        t = (np.arctan2(px, py) - k * wedge + math.pi) % (2 * math.pi) - math.pi
        r = np.hypot(px, py)
        return t * r + .2137 * (k % round(2 * math.pi / wedge)), (wedge / 2 - np.abs(t)) * r
    cx = np.where(leg, np.sign(F[:, 0]) * hip[0], 0)
    wedge = {'coat': math.pi / 3, 'belt': 2 * math.pi}
    out[:, 0], out[:, 2] = around(P[:, 0] - cx, cy - P[:, 1], F[:, 0] - cx, cy - F[:, 1], math.pi)
    for name, w in wedge.items():
        i = part == PART[name]
        if i.any():
            out[i, 0], out[i, 2] = around(P[i, 0], cy - P[i, 1], F[i, 0], cy - F[i, 1], w)
    out[:, 1] = P[:, 2]
    # over the shoulder the threads run up the chest, across the top and down the back
    z0 = sh[2] - .10
    i = trunk & (F[:, 2] > z0)
    dy, dz = (P[i, 1] - cy) * np.sign(F[i, 1] - cy), P[i, 2] - z0
    out[i, 1] = z0 + np.arctan2(dz, dy) * np.hypot(dy, dz)
    i = (trunk | arm) & (part != PART['hood'])
    out[i, 2] = np.where(np.abs(P[i, 2] - sh[2]) < .24, np.minimum(out[i, 2], np.abs(np.abs(P[i, 0]) - xa)), out[i, 2])
    # sleeves: along the arm and around it, seams on top and underneath
    if arm.any():
        def off_axis(q):
            y, z = (np.interp(np.abs(q[:, 0]), (sh[0], el[0], wr[0]), (sh[k], el[k], wr[k])) for k in (1, 2))
            return q[:, 2] - z, y - q[:, 1]
        x = np.abs(P[arm, 0])
        u, s = around(*off_axis(P[arm]), *off_axis(F[arm]), math.pi)
        out[arm] = np.c_[u + .117, x, np.minimum(s, np.abs(x - xa))]
    # hood: each half is rolled flat from the ear outward (equal-area), with one seam over the crown and down the back.
    # What hangs below the chin is a collar of its own, wrapped round the neck in two halves.
    if hood.any():
        L = C.landmarks(ch)
        e, low = L['skull'], L['chin'][2] - .012
        x, y, z = P[hood, 0] * np.sign(F[hood, 0]), P[hood, 1] - e[1], P[hood, 2] - e[2]
        lat = np.maximum(np.hypot(y, z), 1e-6)
        f = 2 * np.sin(np.arctan2(lat, x) / 2) * np.hypot(lat, x) / lat
        out[hood] = np.c_[y * f + .071 * np.sign(F[hood, 0]), z * f, np.minimum(np.abs(x), np.abs(P[hood, 2] - low))]
        i = hood & (F[:, 2] < low)
        u, s = around(P[i, 1] - neck[1], P[i, 0], F[i, 1] - neck[1], F[i, 0], math.pi)
        out[i] = np.c_[u + .033, P[i, 2], np.minimum(s, np.abs(P[i, 2] - low))]
    # boots crease in a fan round a point in front of the ankle: level lines on the shin, straight across the instep; the
    # third number is the height above the sole
    i = part == PART['boot']
    if i.any():
        x, y, z = P[i, 0] - cx[i], P[i, 1] - (ank[1] - .13), P[i, 2] - (ank[2] + .11)
        out[i] = np.c_[np.arctan2(z, y + 1e-9) * .12, x, P[i, 2] - (P[i, 2].min() + .017)]
    return out


def lay_flat(m, W, rounds=12, steps=40):
    """Flatten every sewn panel the way a tailor would: each face keeps its true size and shape and may only turn
    ("as rigid as possible"), starting from the thread coordinates W. Yarns then keep their real thickness and run
    straight on any shape of garment."""
    # corners that share a vertex and its coordinates belong to one node of a panel; the narrow rims of thick cloth are
    # panels of their own, or they would tie its inner side to its outer side
    key = np.c_[m.lv * 2 + m.strip[m.face_of], np.round(W[:, :2] / 2e-4)].astype(np.int64)
    _, node = np.unique(key @ np.array((1 << 34, 1 << 17, 1)), return_inverse=True)
    node = node.ravel()
    n = node.max() + 1
    p = np.empty((n, 2))
    p[node] = W[:, :2]
    # triangles, each with its true shape in its own plane
    c = np.concatenate([m.ls[m.lt > k + 1][:, None] + (0, k, k + 1) for k in range(1, max(2, m.lt.max() - 1))])
    P, T = m.V[m.lv[c]], node[c]
    e, f = P[:, 1] - P[:, 0], P[:, 2] - P[:, 0]
    area = np.linalg.norm(np.cross(e, f), axis=1)
    ok = (area > 1e-9) & (T[:, 0] != T[:, 1]) & (T[:, 1] != T[:, 2]) & (T[:, 2] != T[:, 0])
    e, f, area, T = e[ok], f[ok], area[ok], T[ok]
    if not len(T):
        return W
    long = np.linalg.norm(e, axis=1)
    x = (e * f).sum(1) / long
    flat = np.stack([np.zeros((len(T), 2)), np.c_[long, 0 * long], np.c_[x, area / long]], 1)
    i, j = T, T[:, (1, 2, 0)]
    side, other = flat[:, (1, 2, 0)] - flat, flat[:, (2, 0, 1)]
    # weight of a side: the cotangent of the angle opposite to it
    va, vb = flat - other, flat[:, (1, 2, 0)] - other
    w = np.clip((va * vb).sum(2) / area[:, None], .05, 4)
    # Some panels are laid out mirrored (the two halves of a hood): each is flattened the way most of it already lies.
    panel = np.arange(n)
    while True:
        low = np.minimum(panel[i], panel[j]).ravel()
        new = panel.copy()
        np.minimum.at(new, i.ravel(), low)
        np.minimum.at(new, j.ravel(), low)
        new = new[new]
        if (new == panel).all():
            break
        panel = new
    d = p[j] - p[i]
    lie = d[:, 0, 0] * d[:, 1, 1] - d[:, 0, 1] * d[:, 1, 0]
    side[..., 1] *= np.where(np.bincount(panel[T[:, 0]], lie, n) < 0, -1, 1)[panel[T[:, 0]]][:, None]
    # one entry per pair of nodes
    lo, hi = np.minimum(i, j).ravel(), np.maximum(i, j).ravel()
    pair, back = np.unique(lo.astype(np.int64) * n + hi, return_inverse=True)
    a, b, s = pair // n, pair % n, np.bincount(back.ravel(), w.ravel())
    total = lambda k, q: np.stack([np.bincount(k.ravel(), q[..., x].ravel(), n) for x in (0, 1)], 1)
    diag = np.maximum(np.bincount(a, s, n) + np.bincount(b, s, n), 1e-9)[:, None]
    for _ in range(rounds):
        d = p[j] - p[i]
        cos = (w * (side * d).sum(2)).sum(1)
        sin = (w * (side[..., 0] * d[..., 1] - side[..., 1] * d[..., 0])).sum(1)
        h = np.maximum(np.hypot(cos, sin), 1e-12)
        cos, sin = (cos / h)[:, None], (sin / h)[:, None]
        miss = w[..., None] * (np.stack([side[..., 0] * cos - side[..., 1] * sin, side[..., 0] * sin + side[..., 1] * cos], 2) - d)
        r = total(j, miss) - total(i, miss)                         # pull on every node; solve for the move that settles it
        z = r / diag
        go, move, rz = z, np.zeros_like(p), (r * z).sum()
        for _ in range(steps):
            t = (go[b] - go[a]) * s[:, None]
            q = total(b, t) - total(a, t)
            size = rz / max((go * q).sum(), 1e-30)
            move += size * go
            r = r - size * q
            z = r / diag
            rz, old = (r * z).sum(), rz
            if rz < 1e-16:
                break
            go = z + rz / old * go
        p = p + move
    return np.c_[p[node], W[:, 2]]


def measure(ch, o):
    """Store thread coordinates and wear masks on a garment (see the top of this file). Returns its arrays."""
    m, me = mesh_arrays(ch, o), o.data
    V, e, nv = m.V, m.e, len(m.V)
    J = ch.joint
    sh, neck, knee, ankle = J('upperarm_l'), J('neck_01'), J('calf_l')[2], J('foot_l')[2]
    m.dist = dist = rim_distance(m)
    vpart = np.zeros(nv, np.int32)
    vpart[m.lv] = m.part[m.face_of]
    m.vpart = vpart
    leather = np.zeros(nv, bool)
    leather[m.lv] = (m.kind == 'Leather')[m.face_of]
    N = np.zeros((nv, 3))
    np.add.at(N, m.lv, (m.FN * m.area[:, None])[m.face_of])
    m.N = N = unit(N)
    # Raised folds (+) and creases (-): how far each point stands out from its neighbourhood.
    deg = np.maximum(np.bincount(e.ravel(), minlength=nv), 1)[:, None]
    S = V.copy()
    for _ in range(6):
        t = np.zeros_like(S)
        np.add.at(t, e[:, 0], S[e[:, 1]])
        np.add.at(t, e[:, 1], S[e[:, 0]])
        S = t / deg
    fold = np.clip(((V - S) * N).sum(1) / .0035, -1, 1) * np.clip(dist / .03, 0, 1)     # rims are not "folds"
    # Dust: strongest at the ground, thinning out by mid-thigh; hems hold more; some settles on what faces the sky.
    low = np.clip((knee + .20 - V[:, 2]) / (knee + .20 - ankle), 0, 1) ** 1.5
    hem = np.clip(1 - dist / .10, 0, 1) * np.clip((knee + .22 - V[:, 2]) / .12, 0, 1) * .5
    sky = np.clip(N[:, 2], 0, 1) ** 2 * (V[:, 2] > sh[2] - .02) * .26
    dust = np.clip(low * .85 + hem + sky + np.clip(-fold, 0, 1) * .10, 0, 1)
    # boots shed it, except along the sole and in the creases
    sole = V[leather, 2].min() if leather.any() else 0
    boot = low * .28 + .58 * np.clip(1 - (V[:, 2] - sole) / .055, 0, 1) + np.clip(-fold, 0, 1) * .20
    dust = np.where(leather, np.clip(boot, 0, 1), dust)
    edge = np.clip(1 - dist / .012, 0, 1) ** 1.5
    # Where cloth rubs: elbows, seat, knees, hood rim. Skin oil: hood rim and cuffs. Leather: where it bends.
    near = lambda c, r: np.exp(-(np.linalg.norm(V - c, axis=1) / r) ** 2)
    rub = sum(near(J(f'lowerarm_{s}') + (0, .03, -.01), .07) + .7 * near(J(f'calf_{s}') + (0, -.05, 0), .08)
              + .8 * near(J(f'thigh_{s}') + (0, .11, .03), .10) for s in 'lr')
    hood = (vpart == PART['hood']) | ((vpart == 0) & (V[:, 2] > neck[2] + .06) & (np.abs(V[:, 0]) < .2))
    rub = rub + hood * np.clip(1 - dist / .03, 0, 1) * .6
    cuff = (np.abs(V[:, 0]) > J('hand_l')[0] - .12) & (np.abs(V[:, 2] - sh[2]) < .22)
    damp = np.clip(1 - dist / .045, 0, 1) * (cuff | (hood & (V[:, 2] > neck[2] + .05)))
    flex = sum(near(J(f'foot_{s}') + (0, -.045, .035), .055) + near(J(f'ball_{s}') + (0, .012, .02), .045) for s in 'lr')
    damp = np.where(leather, np.clip(flex, 0, 1), damp)
    m.dust, F = dust, m.FC[m.face_of]
    for name in (WEAVE, WEAR, RIM, REST):
        if name in me.attributes:
            me.attributes.remove(me.attributes[name])

    def put(name, domain, a):
        me.attributes.new(name, 'FLOAT_VECTOR', domain).data.foreach_set('vector', a.astype(np.float32).ravel())
    boot = (m.part == PART['boot']) | (m.kind == 'Leather') & (m.part == 0) & (m.FC[:, 2] < knee)
    part = np.where(boot, PART['boot'], m.part)[m.face_of]
    W = weave_coords(ch, V[m.lv], F, part)
    put(WEAVE, 'CORNER', np.where((part == PART['boot'])[:, None], W, lay_flat(m, W)))
    put(WEAR, 'POINT', np.c_[dust, edge, fold * .5 + .5])
    put(RIM, 'POINT', np.c_[np.minimum(dist, .5), np.clip(rub, 0, 1), damp])
    put(REST, 'POINT', V)
    me.update()
    return m


# ---------------------------------------------------------------------------------------------- shader building blocks

SHARED = ('Yarns', 'Stray', 'Dirt')


def _shared(N, name, build, *args):
    """Use build(G, *args) like a function: it is made once, as the node group LDK_<name>, and returns its named
    outputs. (Blender slows down badly when hundreds of nodes sit in one tree, and shared parts are easier to follow.)"""
    t = bpy.data.node_groups.get(C.PREFIX + name)
    if not t:
        t = bpy.data.node_groups.new(C.PREFIX + name, 'ShaderNodeTree')
        for a, x in zip(build.__code__.co_varnames[1:], args):
            vector = isinstance(x, bpy.types.NodeSocket) and x.type == 'VECTOR'
            t.interface.new_socket(a, in_out='INPUT', socket_type='NodeSocketVector' if vector else 'NodeSocketFloat')
        G = C.Nodes(t)
        out = build(G, *G.new('NodeGroupInput').outputs[:len(args)])
        for k in out:
            t.interface.new_socket(k, in_out='OUTPUT', socket_type='NodeSocketFloat')
        end = G.new('NodeGroupOutput')
        for k, x in out.items():
            G.put(end.inputs[k], x)
        _arrange(G)
    n = N.new('ShaderNodeGroup')
    n.node_tree = t
    for sock, x in zip(n.inputs, args):
        N.put(sock, x)
    return SimpleNamespace(**{s.name: s for s in n.outputs})


def _arrange(N):
    """Lay the nodes out in columns, like common.layout(), but in one pass: here every node is made after its inputs."""
    nodes = list(N.t.nodes)
    at = {n.name: i for i, n in enumerate(nodes)}
    col, row = [0] * len(nodes), {}
    for to, source in sorted(((at[l.to_node.name], at[l.from_node.name]) for l in N.t.links), reverse=True):
        col[source] = max(col[source], col[to] + 1)
    for n, c in zip(nodes, col):
        n.location = (-230 * c, -row.get(c, 0))
        n.hide = n.bl_idname in ('ShaderNodeMath', 'ShaderNodeVectorMath', 'ShaderNodeMix', 'ShaderNodeMapRange')
        row[c] = row.get(c, 0) + (50 if n.hide else 330)


def _resolved(N):
    """see(size): 1 while a pattern of that size (metres) is bigger than a few pixels, 0 when it is finer than one.
    Counts the squeeze at grazing angles too, so nothing shimmers near the outline."""
    g = N.new('ShaderNodeNewGeometry')
    face = N.m('ABSOLUTE', N.v('DOT_PRODUCT', g.outputs['Normal'], g.outputs['Incoming']))
    squeeze = N.mixf(face, .35, 1)
    return lambda size: C.detail_fade(N, N.mul(size, squeeze))


def _noise3(N, vec, scale, detail=1.):
    """Three independent noises, each -.5 .. .5."""
    n = N.new('ShaderNodeTexNoise')
    for k, v in (('Vector', vec), ('Scale', scale), ('Detail', detail)):
        N.put(n.inputs[k], v)
    return N.sep(N.v('SUBTRACT', n.outputs['Color'], (.5, .5, .5)))


def _rand(N, x, y):
    """Three random numbers that stay the same for one yarn (or stitch)."""
    w = N.new('ShaderNodeTexWhiteNoise', noise_dimensions='2D')
    N.put(w.inputs['Vector'], N.comb(x, y, 0))
    return N.sep(w.outputs['Color'])


def _grows(N, coord):
    """World direction in which a coordinate increases across the surface. A bump node measures exactly that slope, so
    the answer follows the cloth as it is posed (a stored direction would not)."""
    n = N.new('ShaderNodeNewGeometry').outputs['Normal']
    tilt = N.bump(coord, 1.)
    return N.v('NORMALIZE', N.v('SUBTRACT', N.v('SCALE', n, scale=N.v('DOT_PRODUCT', n, tilt)), tilt))


def _blend_ways(N, f, a, b):
    """Mix two directions (a colour mix would do the same sum, but a direction should not travel as a colour)."""
    n = N.new('ShaderNodeMix', data_type='VECTOR')
    for i, v in ((0, f), (4, a), (5, b)):
        N.put(n.inputs[i], v)
    return n.outputs[1]


def _clamp(N, x, lo, hi):
    return N.m('MINIMUM', N.m('MAXIMUM', x, lo), hi)


def _legal(N, colour):
    """Keep a base colour inside what real, non-metallic materials reflect."""
    return N.v('MINIMUM', N.v('MAXIMUM', colour, (.002,) * 3), (.8,) * 3)


def _noise3v(N, vec, scale):
    n = N.new('ShaderNodeTexNoise')
    for k, v in (('Vector', vec), ('Scale', scale), ('Detail', 1)):
        N.put(n.inputs[k], v)
    return N.v('SUBTRACT', n.outputs['Color'], (.5, .5, .5))


def _dirt(N, P, amt):
    """Road dirt at rest position P from a smooth amount: dust film 0..1 and dried mud 0..1. The film climbs in tongues
    and patches, the mud sits in fine spatter and short upward splashes, thickest near the ground."""
    warp = N.v('ADD', P, N.v('SCALE', _noise3v(N, P, 300), scale=.0048))
    tongues = N.noise(N.v('MULTIPLY', P, (1, 1, .33)), 26, 4, .62)
    patches = N.noise(P, 9, 2, .55)
    ragged = N.add(N.mul(N.sub(tongues, .5), 1.0), N.mul(N.sub(patches, .5), .8))
    film = N.add(N.mul(N.smooth(N.add(amt, N.mul(ragged, N.sat(N.mul(amt, 4)))), .34, .86), .88), N.mul(amt, .12))
    film = N.mul(film, N.mixf(N.smooth(N.noise(warp, 150, 3, .68), .32, .66), .42, 1.12))   # caked here, rubbed off there

    def specks(scale, size, dens):
        n = N.new('ShaderNodeTexVoronoi')
        N.put(n.inputs['Vector'], N.v('MULTIPLY', warp, (1, 1, .72)))
        N.put(n.inputs['Scale'], scale)
        r1, r2, r3 = N.sep(n.outputs['Color'])
        r = N.mul(size, N.add(.14, N.mul(r1, r1)))
        there = N.m('LESS_THAN', r2, N.mul(N.smooth(amt, .10, 1.05), dens))
        return N.mul(N.smooth(n.outputs['Distance'], r, N.mul(r, .45)), there, N.mixf(r3, .45, 1))
    splash = N.mul(N.smooth(N.noise(N.v('MULTIPLY', warp, (1, 1, .16)), 88, 3, .66), .58, .72), N.smooth(amt, .50, 1.0))
    return dict(film=film, mud=N.max(specks(75, .32, .62), specks(230, .40, .62), N.mul(splash, .7)))


def dirt(N, P, mask, dust):
    """(film, mud) for a dust mask and the --dust option."""
    d = _shared(N, 'Dirt', _dirt, P, N.mul(mask, min(1.6, .55 + .45 * dust) * min(1., dust * 4)))
    return d.film, d.mud


# ---------------------------------------------------------------------------------------------- cloth

def _yarns(N, u, v, pitch, weave, cover, loose, wander):
    """Warp and weft as real crossing yarns, `pitch` metres apart. Each has its own thickness, position and tone, dives
    under its neighbours and is twisted from two plies. weave = 4: 2/2 twill, 2: plain weave; cover = share of the pitch
    a yarn fills; loose = how unevenly it is woven; wander = how often yarns bend (per metre).
    Returns the top yarn at each point: height 0..1, over (1 = warp on top), and its tone / ply / fibre patterns."""
    wa, wb, wc = _noise3(N, N.comb(u, v, 0), wander)
    stray, turn = N.mul(loose, 1.5), N.m('DIVIDE', 2 * math.pi, weave)
    a, b = N.add(N.m('DIVIDE', u, pitch), N.mul(wa, stray)), N.add(N.m('DIVIDE', v, pitch), N.mul(wb, stray))
    ia, ib = N.m('FLOOR', a), N.m('FLOOR', b)
    ra, rb = _rand(N, ia, 11), _rand(N, ib, 47)

    def yarn(x, i, r, along, key):
        slub = N.smooth(N.noise(N.comb(N.mul(i, 3.71), N.mul(along, pitch, 60), key), 1, 1), .56, .74)
        uneven = N.mul(loose, N.add(N.mul(r[1], .18), N.mul(slub, .26), N.mul(wc, .30), -.16))
        c = N.m('DIVIDE', N.add(N.mul(N.sub(x, i), 2), -1, N.mul(N.sub(r[2], .5), .18, loose)),
                N.mul(cover, N.add(1.02, uneven, N.mul(wc, -.30))))
        return c, N.m('POWER', N.sat(N.inv(N.m('POWER', N.m('ABSOLUTE', c), 2.3))), .72)
    ca, ha = yarn(a, ia, ra, b, 0)
    cb, hb = yarn(b, ib, rb, a, 5)
    wave = lambda x: N.mul(N.m('COSINE', N.sub(N.mul(x, turn), math.pi / 2)), .42)
    drop = lambda h: N.mul(N.m('LESS_THAN', h, .001), -1.1)         # beside a yarn you look down into the gap
    top_a = N.add(ha, wave(N.add(b, ia)), drop(ha))
    top_b = N.add(hb, N.mul(wave(N.add(a, ib)), -1), drop(hb))
    over = N.m('GREATER_THAN', top_a, top_b)
    h = N.sat(N.m('DIVIDE', N.add(N.max(top_a, top_b), .40), 1.82))
    pick = lambda x, y: N.mixf(over, y, x)
    along, across, tone, key = pick(b, a), pick(ca, cb), pick(ra[0], rb[0]), pick(ra[2], rb[2])
    # two plies wound round each other, each a bundle of fibres that follow the winding
    q = N.add(N.mul(along, .80), N.mul(across, .52), N.mul(key, 17))
    saw = N.m('ABSOLUTE', N.sub(N.mul(N.m('FRACT', q), 2), 1))
    fibre = N.noise(N.comb(N.mul(q, 7.5), N.mul(along, .42), N.mul(key, 31)), 1, 2, .66)
    return dict(h=h, over=over, tone=tone, ply=N.inv(N.m('POWER', saw, 3)), fibre=fibre,
                diag=N.m('COSINE', N.mul(N.add(a, b), turn)))       # diag: the slanted rib of twill, seen from further off


def _stray(N, u, v, bend, wobble, c, s, gap, key, wide, some):
    along = N.add(N.mul(u, c), N.mul(v, s))
    x = N.m('DIVIDE', N.add(N.sub(N.mul(v, c), N.mul(u, s)), N.mul(bend, .0052), N.mul(wobble, .0009)), gap)
    i = N.m('FLOOR', x)
    run = N.add(N.m('DIVIDE', along, N.mul(gap, 5.5)), N.mul(i, .37))
    r1, r2, r3 = _rand(N, i, N.add(key, N.m('FLOOR', run)))
    off = N.m('ABSOLUTE', N.add(N.sub(x, i), -.5, N.mul(N.sub(r2, .5), .7)))
    part, begin = N.m('FRACT', run), N.mul(r3, .35)
    ends = N.mul(N.smooth(part, begin, N.add(begin, .06)), N.smooth(part, .98, .90))
    return dict(line=N.mul(N.smooth(off, wide, N.mul(wide, .4)), ends, N.m('LESS_THAN', r1, some)))


def stray(N, u, v, bend, wobble, angle, gap, key, width=.000024, some=.34):
    """Thin wavy lines at one angle, `gap` metres apart, most of them missing, each broken off somewhere: loose fibres
    on cloth, scratches on leather."""
    return _shared(N, 'Stray', _stray, u, v, bend, wobble, math.cos(angle), math.sin(angle), gap, key,
                   width * 1.25 / gap, some).line


def cloth_material(kind, dust=1., wear=1.):
    k = CLOTH[kind]
    p = k['thread']
    mat, N = C.material(C.PREFIX + kind)
    u, v, seam = N.sep(N.attr(WEAVE))
    dm, em, fm = N.sep(N.attr(WEAR))
    rim, rub, damp = N.sep(N.attr(RIM))
    P, flat, see = N.attr(REST), N.comb(u, v, 0), _resolved(N)
    big, mid = N.noise(P, 6.5, 2, .6), N.noise(P, 38, 3, .62)
    y = _shared(N, 'Yarns', _yarns, u, v, p, 4 if k['twill'] else 2, k['cover'], k['loose'], 62 if k['loose'] == 1 else 130)
    f_yarn, f_ply, f_fib = see(p * .85), see(p * .5), see(p * .20)  # below 2 pixels a yarn would beat against the pixel grid
    f_rib = N.mul(see(p * 2.9), N.inv(f_yarn)) if k['twill'] else 0.
    nap = N.noise(P, 1 / p, 2, .72)                                 # raised fibres blur the yarns and bridge the gaps
    ao = N.max(N.smooth(y.h, .06, .74), N.mul(N.smooth(nap, .50, .70), .62))        # little light reaches the gaps
    w1, w2, w3 = _noise3(N, flat, 130, 1)
    f1, f2, _ = _noise3(N, flat, 620)
    loose = N.max(stray(N, u, v, w1, f1, .45, .0021, 3), stray(N, u, v, w2, f2, 1.35, .0017, 5),
                  stray(N, u, v, w3, f1, 2.5, .0026, 9))
    f_stray = see(.00016)
    raised, crease = N.smooth(fm, .52, .85), N.smooth(fm, .48, .15)
    film, mud = dirt(N, P, dm, dust)

    # colour: near-black yarns, each dyed a little differently; warp cooler, weft browner
    near = N.mul(N.mixf(y.tone, .66, 1.36), N.mixf(f_ply, .95, N.mixf(y.ply, .72, 1.03)),
                 N.mixf(f_fib, 1, N.mixf(N.smooth(y.fibre, .24, .76), .46, 1.54)), N.mixf(ao, .30, 1.10),
                 N.mixf(f_yarn, 1, N.mixf(N.smooth(nap, .28, .72), .74, 1.26)))
    hue = N.mix(y.over, (.98, .95, .92), (1.02, 1.03, 1.04))
    c = N.v('SCALE', N.mix(f_yarn, k['col'], N.v('MULTIPLY', hue, k['col'])), scale=N.mixf(f_yarn, k['mean'], near))
    if k['twill']:
        c = N.v('SCALE', c, scale=N.add(1, N.mul(y.diag, f_rib, .16)))
    streak = N.add(N.noise(N.comb(N.mul(u, .05), v, 0), 330, 2), N.noise(N.comb(u, N.mul(v, .05), 5), 330, 2))
    c = N.v('SCALE', c, scale=N.add(1, N.mul(N.sub(streak, 1), see(.004), 1.0)))              # thick and thin yarn
    c = N.tint(c, N.smooth(big, .40, .70), (1.30, 1.26, 1.22))      # uneven dye
    c = N.tint(c, N.mul(raised, N.smooth(mid, .30, .65), .8 * min(1.5, wear)), (1.55, 1.50, 1.44))   # sun on the folds
    c = N.tint(c, N.mul(crease, .5), (.62, .62, .64))
    c = N.tint(c, N.mul(damp, N.smooth(mid, .25, .60), .85 * min(1, wear)), (.56, .55, .55))   # skin oil: hood, cuffs
    c = N.tint(c, N.mul(f_stray, loose), (2.6, 2.5, 2.4))
    # rubbed high spots: abrasion only reaches the crowns of the yarns
    worn = N.sat(N.mul(N.add(N.mul(em, k['edge']), N.mul(rub, .60)), N.smooth(mid, .28, .60), N.mixf(f_yarn, .7, ao), wear))
    c = N.mix(N.mul(worn, .55), c, (.046, .043, .040))
    # pilling: little balls of felted fibre where it rubs
    pn = N.new('ShaderNodeTexVoronoi')
    N.put(pn.inputs['Vector'], P)
    N.put(pn.inputs['Scale'], 235)
    r1, r2, _ = N.sep(pn.outputs['Color'])
    pr = N.add(.10, N.mul(r1, .13))
    some = N.m('LESS_THAN', r2, N.mul(N.add(N.mul(rub, .55), .02), wear))
    pill = N.mul(N.smooth(pn.outputs['Distance'], pr, N.mul(pr, .3)), some, see(.0014))
    c = N.tint(c, pill, (1.9, 1.85, 1.8))
    # road dust sits between the yarns first, mud covers everything
    d = N.sat(N.mul(film, N.mixf(f_yarn, 1, N.mixf(ao, 1.25, .80))))
    c = N.mix(N.mul(d, .62), c, DUST)
    c = N.mix(N.mul(mud, .76), c, N.v('SCALE', MUD, scale=N.mixf(mid, .50, 1.15)))

    # relief, in metres: drape first, then the sewing, then the weave
    crumple = N.noise(N.v('MULTIPLY', P, (1.3, 1.3, .8)), 15, 3, .55, .6)
    folds = N.smooth(N.noise(N.v('MULTIPLY', P, (1, 1, .20)), 19, 1.5, .5, .5), .32, .66)       # it hangs in soft folds
    nrm = N.bump(N.add(crumple, N.mul(folds, .9)), .0068 * k['crumple'], .5)
    pucker = N.noise(P, 170, 1)
    sew = N.add(N.mul(N.noise(P, 105, 3, .66), .0013 * k['crumple']),
                N.mul(N.smooth(seam, .0026, .0004), -.0007), N.mul(N.smooth(seam, .013, .010), .0004),
                N.mul(N.smooth(seam, .016, .003), pucker, .0009))
    if kind != 'Wraps':                                             # a turned hem: doubled cloth, puckered by stitches
        sew = N.add(sew, N.mul(N.smooth(rim, .0216, .0184), .0009),
                    N.mul(N.smooth(N.m('ABSOLUTE', N.sub(rim, .0150)), .0060, .0005), N.sub(pucker, .9), .0011))
    nrm = N.bump(sew, 1., 1., nrm)
    thread = N.add(N.mul(f_yarn, y.h, p * .46), N.mul(f_yarn, nap, p * .22), N.mul(f_ply, y.ply, p * .075),
                   N.mul(f_fib, y.fibre, p * .085), N.mul(pill, .00045))
    if k['twill']:
        thread = N.add(thread, N.mul(f_rib, y.diag, p * .14))
    nrm = N.bump(thread, 1., N.mul(.9, N.inv(N.mul(mud, .65))), nrm)      # mud fills the weave

    # reflection: rough fibres, stretched along the yarn; fuzz catches light at grazing angles
    rough = N.add(.80, N.mul(N.sub(mid, .5), .14), N.mul(N.sub(y.tone, .5), .08, f_yarn), N.mul(d, .12), N.mul(mud, .16),
                  N.mul(worn, .05), N.mul(damp, -.14), N.mul(raised, -.03))
    clean = N.inv(N.sat(N.add(N.mul(d, .7), mud)))
    warp_way, weft_way = _grows(N, u), _grows(N, v)                 # across a warp yarn, across a weft yarn
    b = N.principled(Base_Color=_legal(N, c), Roughness=_clamp(N, rough, .65, .97), IOR=1.46,
                     Specular_IOR_Level=N.mul(clean, N.mixf(f_yarn, .20, N.mixf(ao, .04, .30))), Normal=nrm,
                     Anisotropic=N.mul(f_yarn, clean, .72), Tangent=_blend_ways(N, y.over, weft_way, warp_way),
                     Sheen_Weight=N.mul(N.add(k['sheen'], N.mul(d, .12), N.mul(worn, .14)), N.mixf(damp, 1, .6)),
                     Sheen_Roughness=.38, Sheen_Tint=(.54, .55, .57))
    N.output(b.outputs[0])
    _arrange(N)
    return mat


# ---------------------------------------------------------------------------------------------- leather, thread, metal

def leather_material(name='Leather', dust=1., wear=1., strap=False):
    """Vegetable-tanned hide. LDK_weave is read as (along the piece, across it, height above the sole for boots), LDK_rim
    as (distance to the cut edge, rubbing, how much the leather bends here). strap=True also reads the buckle holes from
    LDK_trim (distance from the first hole along the strap, across it, number of holes)."""
    mat, N = C.material(C.PREFIX + name)
    u, v, seam = N.sep(N.attr(WEAVE))
    dm, em, fm = N.sep(N.attr(WEAR))
    rim, rub, bend = N.sep(N.attr(RIM))
    P, see = N.attr(REST), _resolved(N)
    big, mid = N.noise(P, 8, 2, .6), N.noise(P, 41, 3, .62)
    film, mud = dirt(N, P, dm, dust)

    # grain: soft pebbles of 0.4 to 1 mm that run into each other, their size and depth changing from area to area, with
    # open pores and a few fine wrinkles between them (closed cells with hard cracks would read as reptile skin)
    w = _noise3v(N, P, 300)
    warp = N.v('ADD', P, N.v('SCALE', w, scale=.0016))
    coarse = N.smooth(N.noise(P, 23, 1), .36, .66)
    f_grain, f_fine = see(.0013), see(.0006)
    pebble = N.smooth(N.mixf(coarse, N.noise(warp, 1500, 1.5, .6), N.noise(warp, 830, 2, .6)), .27, .62)
    pores = N.new('ShaderNodeTexVoronoi')
    N.put(pores.inputs['Vector'], warp)
    N.put(pores.inputs['Scale'], 640)
    r1, r2, _ = N.sep(pores.outputs['Color'])
    pr = N.add(.07, N.mul(r2, .10))
    pore = N.mul(N.smooth(pores.outputs['Distance'], pr, N.mul(pr, .25)), N.m('LESS_THAN', r1, N.mixf(coarse, .16, .42)))
    net = N.mul(N.smooth(N.m('ABSOLUTE', N.sub(N.noise(warp, 390, 1.5, .55), .5)), .040, .0), N.smooth(mid, .42, .66))
    # creases run across the piece, bunched where it bends
    bent = N.sat(N.add(N.mul(bend, 1.1), N.mul(N.smooth(N.noise(P, 16, 1), .50, .72), .55)))
    along = lambda f, g: N.v('ADD', N.v('SCALE', P, scale=g), N.comb(N.mul(u, f), 0, 0))
    folds = N.noise(along(95, 20), 1, 2.5, .62, .8)
    crease = N.mul(N.smooth(N.m('ABSOLUTE', N.sub(folds, .5)), .085, .0), bent)
    roll = N.mul(N.noise(along(42, 8), 1, 1), bent)
    # scuffs and scratches
    w1, w2, _ = _noise3(N, N.comb(u, v, 0), 55)
    scratch = N.max(stray(N, u, v, w1, 0, .35, .0062, 3, .000045, .30), stray(N, u, v, w2, 0, -.5, .0085, 7, .00006, .26),
                    stray(N, u, v, w1, 0, 1.25, .0110, 11, .00004, .30))
    scratch = N.mul(scratch, see(.0003), N.smooth(mid, .30, .62), min(1.4, wear))
    scuff = N.mul(N.smooth(N.noise(N.v('MULTIPLY', P, (1, 1, .55)), 92, 3, .68), .57, .70), N.smooth(big, .38, .60))
    sole = N.smooth(seam, .0004, -.0010)
    burnish = N.mul(N.smooth(rim, .0024, .0006), N.inv(sole))
    crest = N.mul(N.smooth(rim, .0012, .0026), N.smooth(rim, .0062, .0034))
    groove = N.smooth(N.m('ABSOLUTE', N.sub(rim, .0048)), .0014, .0005)
    welt = N.smooth(N.m('ABSOLUTE', seam), .0020, .0004)

    # colour: bark-tanned brown, darker in the grain, paler where it has been rubbed, nearly black on burnished edges
    c = N.mix(N.smooth(big, .30, .70), (.0165, .0096, .0060), (.0370, .0215, .0125))
    c = N.v('SCALE', c, scale=N.mixf(mid, .72, 1.28))
    deep = N.mul(f_grain, N.inv(N.smooth(pebble, .05, .70)))
    c = N.tint(c, N.mul(deep, .60), (.50, .46, .42))
    c = N.tint(c, N.mul(f_fine, N.max(pore, N.mul(net, .5)), .8), (.34, .30, .28))
    c = N.tint(c, N.mul(crease, .7), (.40, .37, .34))
    high = N.mixf(f_grain, .75, N.smooth(pebble, .25, .95))
    worn = N.sat(N.mul(N.add(N.mul(scuff, .55), N.mul(rub, .45), N.mul(crest, .40), N.mul(N.smooth(fm, .56, .9), .45),
                             N.mul(bent, roll, .55)), high, wear))
    c = N.mix(N.mul(worn, .52), c, (.120, .070, .040))
    c = N.mix(N.mul(scratch, .34), c, (.120, .076, .047))
    c = N.tint(c, N.max(N.mul(burnish, .9), N.mul(groove, .45), N.mul(welt, .9)), (.32, .29, .27))
    c = N.mix(sole, c, N.v('SCALE', (.0150, .0115, .0090), scale=N.mixf(mid, .6, 1.5)))
    d = N.sat(N.mul(film, N.add(.08, N.mul(film, .80), N.mul(crease, .6), N.mul(deep, .7))))     # thin dust stays low
    c = N.mix(N.mul(d, .54), c, DUST)
    c = N.mix(N.mul(mud, .85), c, N.v('SCALE', MUD, scale=N.mixf(mid, .6, 1.25)))

    # polish: its own patches and brush strokes, unrelated to the relief
    patch = N.noise(N.v('ADD', P, (3.1, 1.7, .4)), 52, 3, .6)
    stroke = N.noise(N.comb(N.mul(u, 11), N.mul(v, 230), 4), 1, 2, .6)
    rough = N.add(.56, N.mul(N.inv(f_grain), .07), N.mul(N.sub(patch, .5), .36), N.mul(N.sub(stroke, .5), .20),
                  N.mul(N.sub(mid, .5), .20), N.mul(worn, .10), N.mul(scratch, .08), N.mul(deep, .07), N.mul(burnish, -.10),
                  N.mul(sole, .20))
    rough = N.mixf(N.sat(N.add(N.mul(d, .85), mud)), _clamp(N, rough, .30, .75), .92)
    wax = N.mul(N.smooth(patch, .62, .38), N.inv(N.sat(N.add(worn, N.mul(d, 1.6), mud, sole, N.mul(crease, .5)))), .17)

    # relief, in metres
    relief = N.add(N.mul(N.noise(P, 21, 2), .0022), N.mul(N.noise(P, 130, 2, .6), .00055), N.mul(groove, -.00050),
                   N.mul(welt, -.0011), N.mul(roll, .0030 if strap else .0062),
                   N.mul(crease, -.00020 if strap else -.00055))
    nrm = N.bump(relief, 1., .85)
    fine = N.add(N.mul(f_grain, pebble, N.mixf(coarse, .000045, .000105)), N.mul(f_fine, pore, -.00009),
                 N.mul(f_grain, net, -.000030), N.mul(scratch, -.00004))
    dry, well = N.sat(N.add(N.mul(d, .75), N.mul(mud, .85))), 0
    if strap:                                                       # punched holes: a black well with a pressed, dark rim
        hx, hy, hn = N.sep(N.attr(TRIM))
        k = N.m('ROUND', N.m('DIVIDE', hx, HOLES))
        far = N.v('LENGTH', N.comb(N.sub(hx, N.mul(k, HOLES)), hy, 0))
        real = N.mul(N.m('GREATER_THAN', k, -.5), N.m('LESS_THAN', k, N.sub(hn, .5)))
        ring, well = N.mul(N.smooth(far, .0050, .0027), real), N.mul(N.smooth(far, .0024, .0020), real)
        # and the pricked holes in which two saddle stitches meet (none where seam is 2)
        x = N.mul(N.sub(N.m('FRACT', N.add(N.m('DIVIDE', u, STITCH), .5)), .5), STITCH)
        prick = N.smooth(N.v('LENGTH', N.comb(x, N.mul(N.sub(rim, .0048), .8), 0)), .00075, .00035)
        prick = N.mul(prick, N.m('LESS_THAN', seam, 1.5))
        c = N.mix(well, N.tint(c, N.max(ring, prick), (.34, .31, .29)), (.002, .002, .002))
        rough = N.mixf(well, rough, .75)
        wax = N.mul(wax, N.inv(N.max(ring, prick)))
        nrm = N.bump(N.add(N.mul(ring, -.0007), N.mul(well, -.0016), N.mul(prick, -.0007)), 1., 1., nrm)
    nrm = N.bump(fine, 1., N.mul(.95, N.inv(N.mul(N.max(mud, N.mul(d, .4)), .8))), nrm)
    b = N.principled(Base_Color=_legal(N, c), Roughness=rough, IOR=1.50, Normal=nrm,
                     Specular_IOR_Level=N.mul(.5, N.inv(N.max(dry, well))),
                     Coat_Weight=N.sat(wax), Coat_Roughness=N.mixf(patch, .24, .40), Coat_IOR=1.45)
    N.output(b.outputs[0])
    _arrange(N)
    return mat


STRAND, TONE = C.PREFIX + 'strand', C.PREFIX + 'tone'
HOLES, STITCH = .0245, .0047                                        # spacing of buckle holes and of saddle stitches


def thread_material(fibre=False):
    """Sewing thread and yarn (two twisted plies, a trace of wax), or fibre=True for single frayed fibres. The colour
    comes from LDK_tone, so one material serves black hem thread, waxed linen and dusty fringe alike."""
    mat, N = C.material(C.PREFIX + ('Fibre' if fibre else 'Thread'))
    s, a, key = N.sep(N.attr(STRAND))                               # turns of the twist, way round, random
    c = N.v('SCALE', N.attr(TONE), scale=N.mixf(key, .62, 1.42))
    if fibre:
        b = N.principled(Base_Color=_legal(N, c), Roughness=.82, IOR=1.50, Specular_IOR_Level=.22,
                         Sheen_Weight=.20, Sheen_Roughness=.35, Sheen_Tint=(.62, .58, .54))
    else:
        see = _resolved(N)
        q = N.add(s, a, N.mul(key, 7))
        saw = N.m('ABSOLUTE', N.sub(N.mul(N.m('FRACT', N.mul(q, 2)), 2), 1))
        ply = N.inv(N.m('POWER', saw, 3))
        hair = N.noise(N.comb(N.mul(q, 13), N.mul(s, .7), N.mul(key, 9)), 1, 2, .6)
        f = see(.0006)
        c = N.v('SCALE', c, scale=N.mixf(f, .92, N.mul(N.mixf(ply, .45, 1.06), N.mixf(hair, .70, 1.30))))
        grime = N.noise(N.attr(REST), 70, 2)
        c = N.tint(c, N.smooth(grime, .45, .68), (.55, .50, .46))
        nrm = N.bump(N.add(N.mul(ply, .00011), N.mul(hair, .00004)), 1., N.mul(f, .9))
        b = N.principled(Base_Color=_legal(N, c), Roughness=N.mixf(grime, .52, .84), IOR=1.50, Specular_IOR_Level=.40,
                         Normal=nrm, Sheen_Weight=.10, Sheen_Roughness=.4, Sheen_Tint=(.65, .60, .55))
    N.output(b.outputs[0])
    _arrange(N)
    return mat


def metal_material():
    """Old brass: bright and smooth where fingers and leather polish it (LDK_trim.x = edges), brown tarnish on the flats,
    black-green dirt in the hollows."""
    mat, N = C.material(C.PREFIX + 'Buckle')
    edge, along, _ = N.sep(N.attr(TRIM))
    P, see = N.attr(REST), _resolved(N)
    big, mid, fine = N.noise(P, 60, 2), N.noise(P, 310, 3, .65), N.noise(P, 1500, 2, .6)
    pits = N.smooth(N.voronoi(P, 900), .22, .06)
    pits = N.mul(pits, N.smooth(mid, .48, .62), see(.0007))
    polish = N.sat(N.add(N.mul(edge, 1.0), N.mul(N.sub(mid, .5), 1.7), N.mul(N.sub(big, .5), 1.2), -.18))
    grime = N.mul(N.smooth(N.add(N.mul(mid, .5), N.mul(big, .5)), .47, .34), N.inv(N.mul(edge, .8)))
    x, _, z = N.sep(P)
    lines = N.noise(N.comb(N.mul(along, 900), N.mul(z, 9000), N.mul(x, 9000)), 1, 1)
    c = N.mix(N.smooth(polish, .15, .75), (.120, .078, .036), (.560, .400, .190))
    c = N.mix(N.mul(N.smooth(fine, .45, .7), .35), c, (.070, .050, .028))
    c = N.mix(N.max(grime, N.mul(pits, .8)), c, (.022, .018, .013))
    rough = N.add(N.mixf(polish, .56, .27), N.mul(N.sub(lines, .5), .14), N.mul(grime, .16), N.mul(pits, .15))
    nrm = N.bump(N.add(N.mul(mid, .00022), N.mul(pits, -.00016), N.mul(lines, see(.0004), .000012)), 1., .8)
    b = N.principled(Base_Color=_legal(N, c), Metallic=N.mixf(grime, 1, .35), Roughness=_clamp(N, rough, .20, .70),
                     IOR=1.50, Normal=nrm)
    N.output(b.outputs[0])
    _arrange(N)
    return mat


# ---------------------------------------------------------------------------------------------- shapes

soft = lambda x: np.clip(x, 0, 1) ** 2 * (3 - 2 * np.clip(x, 0, 1))


def _pack(like, *x):
    """Three values (numbers, columns or whole grids) as one attribute for a grid of vertices."""
    return np.stack([np.broadcast_to(v, like.shape[:2]) for v in x], -1)


class Shape:
    """Collects vertices, faces, materials, attributes and the point of the character each vertex moves with."""

    def __init__(self):
        self.n, self.V, self.Q, self.mq, self.at, self.keys, self.anchor = 0, [], [], [], [], set(), []

    def put(self, V, quads, mat=0, anchor=None, **at):
        V = np.asarray(V, float).reshape(-1, 3)
        self.Q.append(np.asarray(quads, int) + self.n)
        self.mq.append(np.full(len(quads), mat))
        self.V.append(V)
        self.anchor.append(np.broadcast_to(V if anchor is None else np.asarray(anchor, float), V.shape))
        self.at.append((len(V), {k: np.broadcast_to(np.asarray(x, float), V.shape) for k, x in at.items()}))
        self.keys |= set(at)
        self.n += len(V)

    def grid(self, V, out, closed_i=False, closed_j=False, **kw):
        """A sheet of (rows, columns, 3) points; `out` says which way it faces."""
        r, c = V.shape[:2]
        i, j = np.meshgrid(np.arange(r if closed_i else r - 1), np.arange(c if closed_j else c - 1), indexing='ij')
        i, j = i.ravel(), j.ravel()
        i2, j2 = (i + 1) % r, (j + 1) % c
        Q, P = np.c_[i * c + j, i * c + j2, i2 * c + j2, i2 * c + j], V.reshape(-1, 3)
        n = np.cross(P[Q[:, 2]] - P[Q[:, 0]], P[Q[:, 3]] - P[Q[:, 1]])
        if (n * np.broadcast_to(out, V.shape).reshape(-1, 3)[Q[:, 0]]).sum() < 0:
            Q = Q[:, ::-1]
        self.put(V, Q, **{k: np.reshape(x, (-1, 3)) if np.ndim(x) == 3 else x for k, x in kw.items()})

    def build(self, ch, name, mats):
        if not self.n:
            return None
        at = {}
        for k in self.keys:
            at[C.PREFIX + k] = np.concatenate([a.get(k, np.zeros((n, 3))) for n, a in self.at])
        return C.new_mesh(ch, C.PREFIX + name, np.concatenate(self.V), np.concatenate(self.Q).tolist(), mats,
                          np.concatenate(self.mq).tolist(), at)

    def anchors(self):
        return np.concatenate(self.anchor)


def tubes(sh, path, normal, radius, sides=5, twist=0., key=0., flat=1., **kw):
    """Many round threads at once. path (threads, rings, 3), normal (threads, 1 or rings, 3), radius (threads, rings) or
    a number; twist = turns of the yarn per metre (0 = a plain tube)."""
    n, r = path.shape[:2]
    T = unit(np.gradient(path, axis=1))
    A = unit(np.cross(T, normal))
    B = np.cross(A, T)
    a = np.arange(sides) / sides * 2 * math.pi
    R = np.broadcast_to(np.asarray(radius, float), (n, r))[..., None, None]
    V = path[:, :, None] + R * (A[:, :, None] * np.cos(a)[:, None] + B[:, :, None] * (np.sin(a) * flat)[:, None])
    s = np.cumsum(np.r_['1', np.zeros((n, 1)), np.linalg.norm(np.diff(path, axis=1), axis=2)], axis=1)
    key = np.broadcast_to(np.asarray(key, float), n)
    st = np.stack(np.broadcast_arrays((s * twist)[..., None], (np.arange(sides) / sides), key[:, None, None]), -1)
    i, j = np.meshgrid(np.arange(r - 1), np.arange(sides), indexing='ij')
    i, j, k = i.ravel(), j.ravel(), (j.ravel() + 1) % sides
    Q = np.c_[i * sides + j, (i + 1) * sides + j, (i + 1) * sides + k, i * sides + k]
    Q = (Q[None] + np.arange(n)[:, None, None] * r * sides).reshape(-1, 4)
    out = {k: np.repeat(x, r * sides, 0) if np.ndim(x) == 2 else x for k, x in kw.items()}      # one row per thread, or one
    sh.put(V, Q, strand=st.reshape(-1, 3), **out)


def ribbons(sh, root, way, up, length, width, bend, rng, steps=3, **kw):
    """Loose fibres: thin tapering ribbons that leave `root` in direction `way`, curl towards `bend`."""
    n = len(root)
    t = np.linspace(0, 1, steps + 1)[None, :, None]
    L = np.asarray(length, float).reshape(-1, 1, 1)
    kink = rng.normal(size=(n, 1, 3)) * .16
    P = root[:, None] + L * (way[:, None] * (t - .18 * t * t) + bend[:, None] * t * t * .6 + kink * np.sin(t * 5.2) * t)
    side = unit(np.cross(way, up + rng.normal(size=(n, 3)) * .9))[:, None]
    w = np.asarray(width, float).reshape(-1, 1, 1) * (1 - .72 * t)
    V = np.stack([P - side * w / 2, P + side * w / 2], 2)
    i = np.arange(steps)
    Q = np.c_[i * 2, i * 2 + 1, i * 2 + 3, i * 2 + 2]
    m = (steps + 1) * 2
    Q = (Q[None] + np.arange(n)[:, None, None] * m).reshape(-1, 4)
    key = rng.random(n)
    st = np.stack(np.broadcast_arrays((t * L)[..., 0] * 300, 0., key[:, None]), -1)
    out = {k: np.repeat(np.asarray(x, float), m, 0) if np.ndim(x) == 2 else x for k, x in kw.items()}
    sh.put(V, Q, strand=np.repeat(st.reshape(-1, 3), 2, 0), **out)


class Surface:
    """Parts of the character as one ray-casting surface that also knows which bones move each spot on it."""

    def __init__(self, ch, objs, faces=lambda o, P: range(len(o.data.polygons))):
        V, self.F, self.G, self.bones, b = [], [], [], [x.name for x in ch.arm.data.bones], 0
        for o in objs:
            P, me = ch.rest(o), o.data
            self.F += [[i + b for i in me.polygons[f].vertices] for f in faces(o, P)]
            col = [self.bones.index(g.name) if g.name in self.bones else -1 for g in o.vertex_groups]
            self.G += [[(col[g.group], g.weight) for g in v.groups if col[g.group] >= 0 and g.weight > 0]
                       for v in me.vertices]
            V.append(P)
            b += len(P)
        self.V = np.concatenate(V).tolist()
        self.tree = C.BVHTree.FromPolygons(self.V, self.F)

    def weights(self, spot, face):
        """Bone weights (one number per bone) at a point of a face, exactly as Blender will move it."""
        w, ids = np.zeros(len(self.bones)), self.F[face]
        for i, x in zip(ids, poly_3d_calc([Vector(self.V[i]) for i in ids], spot)):
            for g, k in self.G[i]:
                w[g] += k * x
        return w


def bind(ch, obj, src, surface, near, W, which):
    """Attach a kit mesh with given bone weights: row which[v] of W for vertex v. C.follow adds the armature and copies
    any shape keys of the source; the weights are then set exactly, so that a stitch half a millimetre high never sinks
    into cloth that bends."""
    C.follow(ch, obj, near, src=src, k=1)
    if not obj.vertex_groups:                                       # a rigid garment: the piece simply rides on it
        return
    obj.vertex_groups.clear()
    top = np.argsort(-W, axis=1)[:, :4]
    x = np.take_along_axis(W, top, 1)
    x[x < 1e-4] = 0
    x[x.sum(1) == 0, 0] = 1
    x /= x.sum(1, keepdims=True)
    order = np.argsort(which, kind='stable')
    members, groups = np.split(order, np.cumsum(np.bincount(which, minlength=len(W)))[:-1]), {}
    for vs, t, k in zip(members, top.tolist(), x.tolist()):
        for bone, w in zip(t, k):
            if w and len(vs):
                g = groups.get(bone) or groups.setdefault(bone, obj.vertex_groups.new(name=surface.bones[bone]))
                g.add(vs.tolist(), w, 'REPLACE')


def ride(ch, obj, src, surface, anchors):
    """Move like the spots of a garment nearest to the anchors (one per vertex)."""
    uniq, which = np.unique(np.asarray(anchors, float).round(6), axis=0, return_inverse=True)
    hit = [surface.tree.find_nearest(Vector(a)) for a in uniq]
    bind(ch, obj, src, surface, anchors, np.array([surface.weights(h[0], h[2]) for h in hit]), which.ravel())


# ---------------------------------------------------------------------------------------------- hems, hand stitching, fray

class Edge:
    """One open edge of the cloth, resampled at even steps: points, outward normals, direction off the cloth, dust."""

    def __init__(self, P, N, D, dust, closed, step, **info):
        self.__dict__.update(info, closed=closed)
        X = np.c_[P, N, D, dust]
        if closed:
            X = X[:-1]
        for _ in range(3):                                          # directions change gradually, points stay on the mesh
            Y = (np.roll(X, 1, 0) + 2 * X + np.roll(X, -1, 0)) / 4
            if not closed:
                Y[[0, -1]] = X[[0, -1]]
            X[:, 3:] = Y[:, 3:]
        self.X = np.r_[X, X[:1]] if closed else X
        self.S = np.r_[0, np.cumsum(np.linalg.norm(np.diff(self.X[:, :3], axis=0), axis=1))]
        self.length = self.S[-1]
        self.s = np.linspace(0, self.length, max(4, int(self.length / step)), endpoint=not closed)

    def at(self, s):
        """(point, along, outward, off the cloth, dust) at distances s."""
        x = np.stack([np.interp(s, self.S, c) for c in self.X.T], 1)
        n = unit(x[:, 3:6])
        d = unit(x[:, 6:9] - (x[:, 6:9] * n).sum(1, keepdims=True) * n)
        return x[:, :3], np.cross(d, n), n, d, x[:, 9:]

    def hidden(self, tree):
        """True if most of this edge is tucked under something else, such as a belt."""
        P, _, N, _, _ = self.at(self.s[::3])
        return np.mean([tree.ray_cast(Vector(p + n * .004), Vector(n), .03)[0] is not None for p, n in zip(P, N)]) > .6


def cloth_rims(m, body, step, shortest=.10):
    """Every open edge of the cloth (not leather) on its outer side, as ordered lines."""
    wide = np.where(m.strip[m.f1] & (m.count == 2), m.f2, m.f1)     # the face of the cloth next to the edge
    keep = m.rim & np.where(m.count == 1, ~m.strip[m.f1], m.strip[m.f1] ^ m.strip[m.f2]) & (m.kind[wide] != 'Leather')
    nb = {}
    for i in np.where(keep & ~np.isin(m.part[wide], (PART['boot'], PART['belt'])))[0]:
        a, b = m.e[i].tolist()
        nb.setdefault(a, []).append((b, i))
        nb.setdefault(b, []).append((a, i))
    used, out = set(), []
    for start in sorted(nb, key=lambda v: len(nb[v]) == 2):         # loose ends first, closed loops after
        for v, i in nb[start]:
            chain, es = [start], []
            while i not in used:
                used.add(i)
                chain.append(v)
                es.append(i)
                if v == start or len(nb[v]) != 2:
                    break
                v, i = next((x for x in nb[v] if x[1] not in used), (v, i))
            if len(es) < 4 or m.L[es].sum() < shortest:
                continue
            P, w, thin = m.V[chain], wide[es], m.count[es].min() == 1
            N = unit(m.FN[np.r_[w[:1], w]] + m.FN[np.r_[w, w[-1:]]])
            near = np.array([body.find_nearest(Vector(p))[0] or p for p in P[::4].tolist()])
            side = ((P[::4] - near) * N[::4]).sum(1).mean()
            if side < 0 and not thin:                               # the inner side of cloth that has a thickness
                continue
            N = N if side >= 0 else -N
            T = unit(np.gradient(P, axis=0))
            D = unit(np.cross(T, N))
            if (D[1:] * ((P[1:] + P[:-1]) / 2 - m.FC[w])).sum(1).mean() < 0:
                D = -D
            strips = np.where(m.strip[m.f1[es]], m.f1[es], m.f2[es])
            thick = min(.006, float(m.solid if thin else np.median(m.wide[strips])))
            kinds, number = np.unique(m.kind[w], return_counts=True)
            out.append(Edge(P + N * m.lift, N, D, m.dust[chain], chain[0] == chain[-1], step, thick=thick, lift=m.lift,
                            kind=str(kinds[number.argmax()]), part=int(np.bincount(m.part[w]).argmax())))
    return out


def _tone(kind, dust, amount, lighter):
    """Colour of a thread that belongs to a cloth, greyed by the dust around it."""
    d = np.clip(dust * .8 * min(1.3, amount), 0, .85)
    return np.array(CLOTH[kind]['col']) * lighter * (1 - d) + np.array(DUST) * d


def roll_hem(sh, ch, l, mat):
    """The raw edge turned over: a soft, uneven roll that starts just under the cloth and ends on its inside."""
    P, T, N, D, dust = l.at(l.s)
    s, th = l.s[:, None], l.thick
    # section: (off the edge, height, share of the cloth's thickness further in)
    off, high, inner = np.array([(-.0095, -.0006, 0), (-.0070, .0004, 0), (-.0040, .0010, 0), (-.0012, .0011, 0),
                                 (.0007, .0006, 0), (.0014, 0, .5), (.0009, -.0009, 1), (-.0012, -.0014, 1),
                                 (-.0060, .0003, 1)]).T
    wave = lambda f, p: np.sin(s * f + p + 1.7 * np.sin(s * f * .37 + p))
    ends = 0 if l.closed else 1 - soft(np.minimum(s, l.length - s) / .018)      # where an edge stops, the roll sinks away
    x = off + .0007 * wave(95, 2) + .0004 * wave(410, 0) - .0022 * ends
    y = high * (1.25 + .22 * wave(310, 1) + .16 * wave(730, 4)) * (1 - ends) - th * inner + .0008 * ends * (2 * inner - 1)
    V = P[:, None] + D[:, None] * x[..., None] + N[:, None] * y[..., None]
    across = np.r_[0, np.cumsum(np.hypot(np.diff(off), np.diff(high - th * inner)))]
    lip = np.interp(np.arange(9), (2, 4, 6, 7), (0, 1, 1, 0))
    u, v, _ = weave_coords(ch, P[:1], P[:1], np.array([l.part]))[0]
    sh.grid(V, V - (P - D * .004 - N * th / 2)[:, None], l.closed, mat=mat, anchor=np.repeat(P[:, None], 9, 1), rest=V,
            weave=_pack(V, s + u, across + v, .5), wear=_pack(V, dust, lip * .8, .55), rim=_pack(V, .03, lip * .5, 0.))


def sew_hem(sh, l, tree, mat, amount, rng, pitch):
    """A row of hand stitches 15 mm from the edge: short on top, a longer gap underneath, no two alike. The hood, which
    every portrait shows, is sewn with finer ones."""
    neat = .74 if l.part == PART['hood'] else .92
    k = int(l.length / pitch / neat)
    c, T, N, D, dust = l.at((np.arange(k) + .5 + rng.normal(size=k) * .10) * pitch * neat)
    size, tilt = .0054 * neat * (1 + rng.normal(size=(k, 1)) * .13), .13 + rng.normal(size=(k, 1)) * .10
    path = c[:, None] - D[:, None] * (.0150 + rng.normal(size=(k, 1, 1)) * .0005) + \
        (T[:, None] + D[:, None] * tilt[..., None]) * (np.array((-1, -.78, 0, .78, 1)) * size / 2)[..., None]
    hit = [tree.find_nearest(Vector(p), .012) for p in path.reshape(-1, 3)]
    q = np.array([h[0] or (0, 0, 0) for h in hit]).reshape(k, 5, 3)
    qn = np.array([h[1] or (0, 0, 0) for h in hit]).reshape(k, 5, 3)
    ok = ((qn * N[:, None]).sum(2) > .3).all(1)
    if ok.any():
        up = unit(qn[ok].mean(1))[:, None]
        q = q[ok] + up * (l.lift + np.array((-.0010, .0006, .0009, .0006, -.0010)))[None, :, None]
        tubes(sh, q, up, .00042 * neat * (1 + .12 * rng.normal(size=(ok.sum(), 1))), 5, 620, rng.random(ok.sum()), .8, mat=mat,
              anchor=q[:, 2], rest=q[:, 2], tone=_tone(l.kind, dust[ok], amount, 2.6))


def fray_edge(sh, l, dust, wear, rng, per_metre):
    """Worn edge: tufts of short fibres where it is rubbed through, and now and then a whole yarn pulled loose (not
    round the hood, where it would hang in front of the face)."""
    hood = l.part == PART['hood']
    k = int(l.length * per_metre * (.08 + .92 * wear))
    s = rng.random(k * 3) * l.length
    worn = .5 + .5 * np.sin(s * 23 + 2 * np.sin(s * 7.3) + 1.3 * np.sin(s * 61))
    s = s[rng.random(k * 3) < worn ** 2.2 * .95 + .06][:k]
    k = len(s)
    c, T, N, D, d = l.at(s)
    big, R = rng.random(k) < .16, lambda *n: rng.normal(size=n)
    way = unit(D + T * R(k, 1) * .55 + N * R(k, 1) * .35)
    droop = np.c_[R(k, 2) * .25, -np.abs(R(k)) * .55 - .15]
    root = c + N * (.0004 - rng.random((k, 1)) * l.thick)
    long = np.where(big, rng.uniform(.004, .011, k), rng.uniform(.0018, .0062, k)) * (.6 if hood else 1)
    ribbons(sh, root, way, N, long, np.where(big, .00030, .00012), droop, rng, anchor=c, rest=c,
            tone=_tone(l.kind, d, dust, rng.uniform(.9, 2.6, (k, 1))))
    k = 0 if hood else rng.poisson(l.length * wear * (3 if d.max(initial=0) > .3 else 1))
    if k:
        c, T, N, D, d = (x[:, None] for x in l.at(rng.random(k) * l.length))
        t = np.linspace(0, 1, 11)[None, :, None]
        path = c - N * .0008 + rng.uniform(.010, .034, (k, 1, 1)) * (
            D * (t - .45 * t * t) + T * R(k, 1, 1) * .5 * t + N * .25 * t + R(k, 1, 3) * .22 * np.sin(t * 7 + 1) * t
            - np.array((0, 0, .55)) * t * t)
        tubes(sh, path, N, .00034 * (1 - .35 * t[..., 0] ** 3), 5, 700, rng.random(k), mat=1, anchor=c[:, 0],
              rest=c[:, 0], tone=_tone(l.kind, d[:, 0], dust, 1.7))


def lint(sh, m, count, dust, rng):
    """Short fibres standing off the cloth: they soften every outline."""
    area = m.area * ((m.kind != 'Leather') & ~m.strip)
    if not area.sum():
        return
    f = rng.choice(len(area), count, p=area / area.sum())
    a, b = (m.lv[m.ls[f] + (rng.random(count) * m.lt[f]).astype(int)] for _ in range(2))
    x, y = np.sqrt(rng.random((count, 1))), rng.random((count, 1))
    c, n = m.FC[f] * (1 - x) + x * (m.V[a] * y + m.V[b] * (1 - y)), m.FN[f]
    way = unit(n * rng.uniform(.15, 1, (count, 1)) + rng.normal(size=(count, 3)) * .6)
    tone = np.empty((count, 3))
    for k in CLOTH:
        i = m.kind[f] == k
        tone[i] = _tone(k, m.dust[a[i], None], dust, rng.uniform(1.2, 4., (i.sum(), 1)))
    ribbons(sh, c + n * (m.lift - .0002), way, n, rng.uniform(.0014, .0046, count), rng.uniform(.00006, .00012, count),
            rng.normal(size=(count, 3)) * .4, rng, 2, anchor=m.V[a], rest=c, tone=tone)


def cloth_edges(ch, measured, mats, dust, wear):
    """Rolled hems with hand stitches (LDK_Hems), frayed ends, loose yarns and lint (LDK_Fray), moving with the robe."""
    made, body, rng = [], ch.bvh([ch.body]), np.random.default_rng(7)
    for i, m in enumerate(measured):
        cloth = [k for k in CLOTH if k in m.kind]
        if not cloth:
            continue
        skin = Surface(ch, [m.obj])
        hem, fray, lines = Shape(), Shape(), [l for l in cloth_rims(m, body, .0065) if not l.hidden(skin.tree)]
        many = max(1., sum(l.length for l in lines) / 14)           # with very many edges, each one gets fewer pieces
        for l in lines:
            roll_hem(hem, ch, l, cloth.index(l.kind))
            sew_hem(hem, l, skin.tree, len(cloth), dust, rng, .0092 * many)
            fray_edge(fray, l, dust, wear, rng, 420 / many)
        lint(fray, m, int(8000 * min(1.6, .4 + .6 * wear) / len(measured)), dust, rng)
        for sh, name, ms in ((hem, 'Hems', [mats[k] for k in cloth] + [thread_material()]),
                             (fray, 'Fray', [thread_material(True), thread_material()])):
            o = sh.build(ch, name + (f'_{i + 1}' if i else ''), ms)
            if o:
                ride(ch, o, m.obj, skin, sh.anchors())
                made.append(o)
    return made


# ---------------------------------------------------------------------------------------------- strap, belt, buckle, wraps

def _hull(p):
    p = p[np.lexsort((p[:, 1], p[:, 0]))]

    def half(q):
        out = []
        for a in q:
            while len(out) > 1:
                u, v = out[-1] - out[-2], a - out[-2]
                if u[0] * v[1] - u[1] * v[0] > 0:
                    break
                out.pop()
            out.append(a)
        return out[:-1]
    return np.array(half(p) + half(p[::-1]))


class Band:
    """The path of a strap pulled tight round the body: in the plane (centre, normal n) take the outline, stretch it
    straight over hollows, then rest it on the surface. at(s) gives (point, along, outward) at a distance along it."""

    def __init__(self, skin, centre, n, up, half, lift=.0012, steps=260, reach=.6):
        self.start, self.way, self.n = 0., 1, unit(np.asarray(n, float))
        self.skin, n, tree = skin, self.n, skin.tree
        self.half, ex = half, unit(np.cross(up, n))
        ey, centre = np.cross(n, ex), np.asarray(centre, float)
        ang = np.linspace(0, 2 * math.pi, 180, endpoint=False)

        def outline(off):
            for a in ang:
                d, o = ex * math.cos(a) + ey * math.sin(a), centre + n * off
                h = tree.ray_cast(Vector(o + d * reach), Vector(-d), reach)
                yield (Vector(o) - h[0]).length if h[0] is not None else .10
        rows = np.linspace(-1, 1, 5)
        r = np.max([list(outline(x * half * .9)) for x in rows], 0)
        hull = _hull(np.c_[r * np.cos(ang), r * np.sin(ang)])
        H = np.r_[hull, hull[:1]]
        seg = np.r_[0, np.cumsum(np.linalg.norm(np.diff(H, axis=0), axis=1))]
        s = np.linspace(0, seg[-1], steps, endpoint=False)
        P2 = np.c_[np.interp(s, seg, H[:, 0]), np.interp(s, seg, H[:, 1])]
        for _ in range(6):
            P2 = (np.roll(P2, 1, 0) + 2 * P2 + np.roll(P2, -1, 0)) / 4
        tan = unit(np.roll(P2, -1, 0) - np.roll(P2, 1, 0))
        to3 = lambda q: ex * q[..., :1] + ey * q[..., 1:]
        P, O = centre + to3(P2), to3(np.c_[tan[:, 1], -tan[:, 0]])
        push = np.zeros((steps, len(rows)))                         # lift it out where the outline still cuts the cloth
        for i in range(steps):
            for j, x in enumerate(rows):
                h = tree.ray_cast(Vector(P[i] + n * x * half + O[i] * .12), Vector(-O[i]), .16)
                if h[0] is not None:
                    push[i, j] = max(0, .12 - h[3])
        need, slope = np.minimum(push.max(1), .05), .35 * seg[-1] / steps
        push = need.copy()
        for _ in range(60):                                         # leather climbs over an edge gently, never in a step
            push = np.maximum(push, np.maximum(np.roll(push, 1), np.roll(push, -1)) - slope)
        for _ in range(8):
            push = np.maximum(need, (np.roll(push, 1) + 2 * push + np.roll(push, -1)) / 4)
        self.P = P + O * (push + lift)[:, None]
        O = unit(np.cross(unit(np.roll(self.P, -1, 0) - np.roll(self.P, 1, 0)), n))
        O *= np.sign((O * to3(np.c_[tan[:, 1], -tan[:, 0]])).sum(1, keepdims=True))
        X = np.c_[self.P, O]
        self.X = np.r_[X, X[:1]]
        self.S = np.r_[0, np.cumsum(np.linalg.norm(np.diff(self.X[:, :3], axis=0), axis=1))]
        self.length = self.S[-1]
        # it moves with the outermost cloth under it, evened out along its length because leather does not crumple
        W = np.zeros((steps, len(skin.bones)))
        for i in range(steps):
            hits = [tree.ray_cast(Vector(self.P[i] + n * x * half + O[i] * .06), Vector(-O[i]), .16)
                    for x in (-.9, -.45, 0, .45, .9)]
            hits = [h for h in hits if h[0] is not None] or [tree.find_nearest(Vector(self.P[i]))]
            top = min(h[3] for h in hits)                           # mostly the layer that carries it, not the one below
            for h in hits:
                W[i] += skin.weights(h[0], h[2]) * math.exp((top - h[3]) / .003)
        W /= np.maximum(W.sum(1, keepdims=True), 1e-9)
        for _ in range(16):
            W = (np.roll(W, 1, 0) + 2 * W + np.roll(W, -1, 0)) / 4
        self.W = np.r_[W, W[:1]]

    def carry(self, ch, obj, src, anchors):
        """Bind a piece whose anchors are (distance along the band, 0, 0)."""
        s, which = np.unique(anchors[:, 0].round(5), return_inverse=True)
        W = np.stack([np.interp(s % self.length, self.S, c) for c in self.W.T], 1)
        W = np.maximum(W - np.sort(W, axis=1)[:, -5:-4], 0)         # at most four bones; none drops out with a jolt
        near = np.stack([np.interp(s % self.length, self.S, c) for c in self.X[:, :3].T], 1)
        bind(ch, obj, src, self.skin, near[which.ravel()], W, which.ravel())

    def spot(self, s):
        """Anchors for carry()."""
        s = self.start + self.way * np.atleast_1d(np.asarray(s, float))
        return np.c_[s, s * 0, s * 0]

    def view(self, start, way):
        """The same path measured from `start`, forwards (1) or backwards (-1)."""
        b = copy.copy(self)
        b.start, b.way, b.n = start, way, self.n * way
        return b

    def at(self, s):
        s = (self.start + self.way * np.asarray(s, float)) % self.length
        x = np.stack([np.interp(s, self.S, c) for c in self.X.T], -1)
        o = unit(x[..., 3:])
        return x[..., :3], unit(np.cross(self.n, o)), o


def leather_strip(sh, band, s, half, lift, thick, dust, bend, holes, rng, hidden):
    """A strip of leather lying on a band from s[0] to s[-1]. half and lift are per ring. Domed face, bevelled and
    burnished edges, a saddle stitch pressed into a groove near both edges (material 1; none where hidden(distance))."""
    p, t, o = band.at(s)
    half, lift = np.broadcast_to(half, len(s)).copy(), np.broadcast_to(lift, len(s))
    # section: (share of the half width, metres added, share of the thickness)
    prof = np.array([(-1, -.0011, 0), (-1, 0, .30), (-1, 0, .62), (-1, .0007, .88), (-1, .0019, 1.0), (-1, .0040, 1.05),
                     (-1, .0056, 1.05), (-.55, 0, 1.12), (0, 0, 1.15)])
    prof = np.r_[prof, (prof * (-1, -1, 1))[:-1][::-1]]
    wobble = .00035 * np.sin(s * 37) + .0002 * np.sin(s * 113 + 1)
    a = prof[:, 0] * half[:, None] + np.clip(prof[:, 1], -half[:, None] * .8, half[:, None] * .8) + wobble[:, None]
    V = p[:, None] + band.n * a[..., None] + o[:, None] * (lift[:, None] + prof[:, 2] * thick)[..., None]
    edge = np.maximum(half[:, None] - np.abs(a - wobble[:, None]), 0) * (prof[:, 2] > .8)
    sewn = np.where(half > .009, 1., 2.)[:, None]
    sh.grid(V, o[:, None], anchor=np.repeat(band.spot(s)[:, None], len(prof), 1), rest=V,
            weave=_pack(a, s[:, None], a, sewn), rim=_pack(a, edge, .15, bend), wear=_pack(a, dust, 0., .5),
            trim=_pack(a, s[:, None], a, holes))
    for side in (-1, 1):
        c = (np.arange(math.ceil(s[0] / STITCH + 1), s[-1] / STITCH - 1.5) + .5) * STITCH      # holes: multiples of STITCH
        k = len(c)
        c = c + rng.normal(size=k) * .06 * STITCH
        q, tq, oq = (x[:, None] for x in band.at(c))
        h, top, wob = (np.interp(c, s, x)[:, None] for x in (half, lift + thick * 1.04, wobble))
        size, tilt = STITCH * .80 * (1 + rng.normal(size=(k, 1)) * .07), .20 + rng.normal(size=(k, 1)) * .05
        x = np.array((-1, -.80, 0, .80, 1))
        off = side * (h - .0048 + x * size * tilt / 2) + wob + rng.normal(size=(k, 1)) * .00012
        sink = np.array((-.0011, .00012, .00034, .00012, -.0011)) + rng.normal(size=(k, 1)) * .00006
        path = q + tq * (x * size / 2)[..., None] + band.n * off[..., None] + oq * (top + sink)[..., None]
        i = (h[:, 0] > .009) & ~hidden(c)
        n = i.sum()
        tubes(sh, path[i], oq[i], .00046 * (1 + .1 * rng.normal(size=(n, 1))), 5, 560, rng.random(n), .85, mat=1,
              anchor=band.spot(c[i]), rest=q[i, 0], tone=np.array((.098, .074, .047)) * rng.uniform(.62, 1.15, (n, 1)))


def buckle(sh, band, half, top):
    """Cast brass frame with bevelled edges and a centre bar, lying on the strap; the prong comes up through the hole at
    s = 0 and rests on the frame. top(s) is the height of the leather. trim.x marks the edges that wear keeps bright."""
    w, h, r = .0165, half + .0052, .0052
    (p0, _, o0), (p1, _, o1), (c, _, o) = band.at(-w), band.at(w), band.at(0.)
    n = band.n
    p0, p1 = p0 + o0 * (top(-w) + .0001), p1 + o1 * (top(w) + .0001)
    t = unit(p1 - p0)
    o = np.cross(t, n) * np.sign(np.cross(t, n) @ o)
    mid = (p0 + p1) / 2
    arc = np.linspace(0, math.pi / 2, 6)
    pts = np.concatenate([np.c_[sx * (w - r) + r * np.cos(arc + q), sy * (h - r) + r * np.sin(arc + q)]
                          for sx, sy, q in ((1, 1, 0), (-1, 1, math.pi / 2), (-1, -1, math.pi), (1, -1, 1.5 * math.pi))])
    # section: (across the bar, height, polish)
    sec = np.array([(-.0021, -.0004, .1), (-.0023, .0012, .35), (-.0014, .0023, 1.), (0, .0026, .5), (.0014, .0023, 1.),
                    (.0023, .0012, .35), (.0021, -.0004, .1)])
    out = unit(np.roll(pts, 1, 0) - np.roll(pts, -1, 0))
    out = np.c_[-out[:, 1], out[:, 0]]
    k = np.arange(len(pts))
    fat = (1 + .05 * np.sin(k * 1.9) + .04 * np.sin(k * .7 + 2))[:, None]
    fat = fat * (1 + .15 * soft((np.abs(pts[:, :1]) - w + r) / r))
    xy = pts[:, None] + out[:, None] * (sec[:, 0] * fat)[..., None]
    high = sec[:, 1] * fat - .0010 * np.clip(np.abs(xy[..., 1]) / h, 0, 1) ** 4
    V = mid + t * xy[..., :1] + n * xy[..., 1:] + o * high[..., None]
    at = band.spot(0.)[0]
    sh.grid(V, o, True, anchor=at, rest=V, trim=_pack(V, sec[:, 2], (k * .006)[:, None], 0.))
    a = np.arange(10) / 10 * 2 * math.pi

    def rod(path, wide, high):
        side = unit(np.cross(unit(np.gradient(path, axis=0)), o))
        V = path[:, None] + side[:, None] * (np.cos(a) * wide[:, None])[..., None] + \
            np.cross(side, unit(np.gradient(path, axis=0)))[:, None] * (np.sin(a) * high[:, None])[..., None]
        sh.grid(V, V - path[:, None], closed_j=True, anchor=at, rest=V,
                trim=_pack(V, np.abs(np.sin(a)) ** 2 * .85 + .1, (np.arange(len(path)) * .003)[:, None], 0.))
    rod(mid + n * np.linspace(-h, h, 7)[:, None] - o * .0012, np.full(7, .0014), np.full(7, .0014))
    hole = c + band.at(0.)[2] * top(0.)
    x = np.array((0, .06, .14, .26, .42, .60, .78, .92, .98, 1.))[:, None]
    z = np.interp(x, (0, .06, .14, .26, .60, .80, .92, 1.), (-.0022, -.0006, .0008, .0016, .0026, .0040, .0043, .0036))
    tip = p0 - t * .0012
    path = hole * (1 - x) + tip * x + o * z
    rod(path, *(np.interp(x[:, 0], (0, .3, .9, .98, 1), y) for y in ((.0019, .0019, .0014, .0011, .0004),
                                                                     (.0015, .0014, .0011, .0008, .0003))))


def make_band(ch, name, band, at, way, holes, src, mats, dust, rng, thick=.0036):
    """Leather loop, strap end through the buckle and keeper as LDK_<name>, the metal as LDK_<name>_Buckle. `at` is where
    the buckle sits on the band, `way` the direction in which the loose end runs on from it."""
    sh, metal, h, end = Shape(), Shape(), band.half, band.view(at, way)
    # the loose end lies on top: it rises behind the buckle, runs through the keeper and ends in a point
    s = np.r_[np.linspace(-.024, 0, 8)[:-1], np.linspace(0, holes * HOLES + .040, holes * 4 + 9)]
    rise = thick * (1.13 * soft((s + .024) / .013) - .35 * (1 - soft((s + .024) / .006)))
    rise = rise + .0016 * np.clip((s - s[-1] + .035) / .035, 0, 1) ** 2
    # no stitches where the frame or the loose end covers them
    frame = lambda x: np.abs(np.abs(x) - .0165) < .0045
    covered = lambda c: frame((way * (c - at) + .1) % band.length - .1) | ((way * (c - at) + .016) % band.length < s[-1])
    loop, point = np.linspace(0, band.length, int(band.length / .0075)), np.sqrt(np.clip((s[-1] - s) / .021, .012, 1))
    leather_strip(sh, band, loop, h, 0., thick, dust, .12, 0, rng, covered)
    leather_strip(sh, end, s, (h - .0016) * point, rise, thick * .85, dust * .8, .45, holes, rng, frame)
    c, t, o = end.at(.046)
    a = np.linspace(-.12, 1.12, 20) * math.pi
    squarish = lambda v: np.sign(v) * np.abs(v) ** .28
    base = c - end.n * ((h + .0010) * squarish(np.cos(a)))[:, None] + o * (thick * 2.12 * squarish(np.sin(a)))[:, None]
    away = np.cross(t, unit(np.gradient(base, axis=0)))
    away *= np.sign((away[10] * o).sum())
    y, z = np.array([(-52, 0), (-52, 11), (-45, 17), (0, 20), (45, 17), (52, 11), (52, 0)]).T * .0001
    V = base[:, None] + t * y[:, None] + away[:, None] * z[:, None]
    run = np.r_[0, np.cumsum(np.linalg.norm(np.diff(base, axis=0), axis=1))]
    sh.grid(V, away[:, None], anchor=end.spot(.046)[0], rest=V, weave=_pack(V, run[:, None] + 3, y, 2.),
            rim=_pack(V, .0052 - np.abs(y), .3, .1), wear=_pack(V, dust, 0., .5), trim=_pack(V, 9., 0., 0.))
    buckle(metal, end, h, lambda x: np.interp(x, s, rise) + thick * .85 * 1.13)
    made = []
    for shape, tag, ms in ((sh, name, mats[:2]), (metal, name + '_Buckle', mats[2:])):
        made.append(shape.build(ch, tag, ms))
        band.carry(ch, made[-1], src, shape.anchors())
    return made


def wrap_arm(sh, ch, tree, tag, wear, rng, wide=.036, pitch=.0195):
    """A strip of gauze wound from mid forearm to the wrist, each turn lying half over the last one, pulled unevenly, its
    end tucked under, its visible edge fraying."""
    el, wr = ch.joint(f'lowerarm_{tag}'), ch.joint(f'hand_{tag}')
    ln, ax = np.linalg.norm(wr - el), unit(wr - el)
    e1 = unit(np.cross(ax, (0, 0, 1)))
    e2 = np.cross(ax, e1)
    lo, hi = .30 * ln, ln - .010
    # the sleeve as a smooth radius map: a bandage pulls the cloth in and bridges its hollows
    zs, an = np.linspace(lo - .02, hi + .02, 26), np.linspace(0, 2 * math.pi, 48, endpoint=False)
    R = np.full((26, 48), np.nan)
    for i, z in enumerate(zs):
        for j, a in enumerate(an):
            c, d = el + ax * z, e1 * math.cos(a) + e2 * math.sin(a)
            h = tree.ray_cast(Vector(c + d * .2), Vector(-d), .2)
            if h[0] is not None:
                R[i, j] = .2 - h[3]
    R = np.where(np.isnan(R), np.nanmedian(R) if np.isfinite(R).any() else .045, R)
    for _ in range(4):
        R = np.maximum(R, (np.roll(R, 1, 1) + R + np.roll(R, -1, 1)) / 3)
    for _ in range(2):
        R = np.maximum(R, (np.r_[R[:1], R[:-1]] + R + np.r_[R[1:], R[-1:]]) / 3)
    R = np.c_[R, R[:, :1]]

    def radius(z, a):
        i, j = (z - zs[0]) / (zs[1] - zs[0]), (a % (2 * math.pi)) / (2 * math.pi) * 48
        i, j = np.clip(i, 0, 24.999), np.clip(j, 0, 47.999)
        i0, j0 = i.astype(int), j.astype(int)
        u, v = i - i0, j - j0
        return (R[i0, j0] * (1 - u) + R[i0 + 1, j0] * u) * (1 - v) + (R[i0, j0 + 1] * (1 - u) + R[i0 + 1, j0 + 1] * u) * v
    turns = (hi - lo - wide) / pitch
    k = int(turns * 60)
    t = np.linspace(0, turns, k + 1)
    a = (2 * math.pi * t)[:, None] + rng.uniform(0, 6)
    slow = lambda f, amp: np.interp(t * f, np.arange(int(turns * f) + 3), rng.normal(size=int(turns * f) + 3)) * amp
    # both ends are tucked under; the first turn goes round in place and is wound over by the next
    tuck = np.maximum(np.clip((t - turns + .16) / .16, 0, 1), np.clip(1 - t / .22, 0, 1))[:, None]
    climb = np.maximum(t - .8, 0) * turns / (turns - .8)
    x = np.array((-.03, 0, .06, .16, .28, .40, .52, .66, .82, 1.))[None]
    run = t[:, None] * float(np.median(R)) * 2 * math.pi
    width = wide * (1 + slow(2.3, .05))[:, None] * (1 - .60 * tuck)
    lean = slow(.9, .0030) * np.sin(a[:, 0]) + slow(1.1, .0026) * np.cos(a[:, 0]) + slow(1.7, .0024)    # never quite square
    z = np.minimum(lo + pitch * climb + lean, hi - wide)[:, None] + np.maximum(x, 0) * width + .3 * wide * tuck
    # pulled tight, gauze gathers in slanting folds that die out towards the edges
    q = run * 1000
    fold = sum(np.sin(q / w + x * s + p) for w, s, p in ((4.1, 3.5, 0), (6.7, -4.2, 2), (11.3, 5.1, 4)))
    tight = soft(.5 + slow(1.3, .5))[:, None]
    r = radius(z, a) + .0011 + .0032 * (1 - np.clip(x, 0, 1)) + .00060 * fold * (.30 + x * (1 - x) * 2.8) * tight
    r = r + slow(3.1, .0004)[:, None] - .0016 * (x < 0) + .0012 * (soft((t - .8) / .2) - soft((t - 1.7) / .5))[:, None]
    r = r - np.where(t < 1, .0012, .0052)[:, None] * soft(tuck * 1.4)
    V = el + ax * z[..., None] + (e1 * np.cos(a)[..., None] + e2 * np.sin(a)[..., None]) * r[..., None]
    grime = soft((x - .30) / .24) * .42 * (t[:, None] < turns - 1.02)     # dirt gathers where the next turn begins
    worn = np.clip(1 - x / .10, 0, 1) * soft(.35 + slow(6, .5))[:, None] * .8
    oil = np.clip(.25 + slow(2, .25), 0, .6)[:, None]
    sh.grid(V, V - (el + ax * z[..., None]), rest=V, weave=_pack(V, run, np.maximum(x, 0) * width, 9.),
            wear=_pack(V, .07 + .10 * (x < .1), worn, .5 + .07 * fold - grime),
            rim=_pack(V, np.minimum(np.maximum(x, 0), 1 - x) * width + .0005, .25, oil))
    # frayed yarns along the visible edge
    n = int(run[-1, 0] * 480 * (.10 + .90 * wear))
    i = rng.random(n * 3) * (k - 3)
    thin = .5 + .5 * np.sin(i * .21 + 2.1 * np.sin(i * .043))
    i = i[rng.random(n * 3) < thin ** 2 * .9 + .10][:n]
    j, f = i.astype(int), (i % 1)[:, None]
    n, M = len(i), lambda q: V[j, q] * (1 - f) + V[j + 1, q] * f
    c, along = M(1), unit(V[j + 1, 1] - V[j, 1])
    off = unit(c - M(3))
    up = unit(np.cross(along, off))
    up *= np.sign((up * (c - el - ax * ((c - el) @ ax)[:, None])).sum(1, keepdims=True))
    N = lambda *q: rng.normal(size=q)
    way = unit(off + along * N(n, 1) * .7 + up * rng.uniform(-.05, .5, (n, 1)))
    big = rng.random(n) < .22
    long = np.where(big, rng.uniform(.004, .015, n), rng.uniform(.0015, .0055, n))
    ribbons(sh, c - off * .0004, way, up, long, np.where(big, .00034, .00015), N(n, 3) * .3 - np.array((0, 0, .25)), rng,
            mat=1, anchor=c, rest=c, tone=np.array(CLOTH['Wraps']['col']) * rng.uniform(1., 2.6, (n, 1)))


def chafe(ch, band):
    """The cloth beside a strap is rubbed: add that to the garment's LDK_rim mask (measure() starts it afresh)."""
    for o in ch.garments:
        at = o.data.attributes.get(RIM)
        if at is None:
            continue
        V, far, x = ch.rest(o), np.full(len(o.data.vertices), 9.), np.empty(len(o.data.vertices) * 3, np.float32)
        for p in band.P:
            far = np.minimum(far, ((V - p) ** 2).sum(1))
        at.data.foreach_get('vector', x)
        x[1::3] = np.maximum(x[1::3], .75 * np.clip(1.25 - np.abs(np.sqrt(far) - band.half) / .022, 0, 1))
        at.data.foreach_set('vector', x)


def build_gear(ch, strap=True, belt='auto', wraps=True, dust=1., wear=1., mats=None):
    made, rng, mats = [], np.random.default_rng(3), mats or {}
    for n in ('Strap', 'Belt', 'Wraps', 'Strap_Buckle', 'Belt_Buckle'):
        C.remove(C.PREFIX + n)
    names = [m.name.lower() for g in ch.garments for m in g.data.materials if m] + [g.name.lower() for g in ch.garments]
    has = lambda *words: any(w in x for x in names for w in words)
    hip, sh = ch.joint('thigh_l'), ch.joint('upperarm_l')
    part = {}
    for g in ch.garments:
        part[g.name] = a = np.zeros(len(g.data.polygons), np.int32)
        if 'S1Part' in g.data.attributes:
            g.data.attributes['S1Part'].data.foreach_get('value', a)

    group = {g.index: g.name for g in ch.body.vertex_groups}
    trunk = {'pelvis', 'spine_01', 'spine_02', 'spine_03', 'clavicle_l', 'clavicle_r', 'neck_01'}
    limb = np.array([not v.groups or group[max(v.groups, key=lambda g: g.weight).group] not in trunk
                     for v in ch.body.data.vertices])

    def side(P):
        """Points of the trunk, not of a sleeve."""
        x = np.abs(P[:, 0])
        return (x < sh[0] + .03) | (P[:, 2] < sh[2] - .25) & (x < sh[0] + .14)

    def surface(keep, arms=False):
        """Garment and body where keep(points) is true, without the hood (it turns with the head) and the bare limbs (a
        raised arm must not drag a strap)."""
        def faces(o, P):
            ok, no = keep(P), part.get(o.name)
            if o == ch.body and not arms:
                ok = ok & ~limb
            return [p.index for p in o.data.polygons
                    if (no is None or no[p.index] != PART['hood']) and all(ok[i] for i in p.vertices)]
        return Surface(ch, [ch.body] + ch.garments, faces)
    src = max(ch.garments, key=lambda o: len(o.data.vertices), default=ch.body)
    has_belt = has('belt') or any((a == PART['belt']).any() for a in part.values())
    wants_belt = belt == 'yes' or (belt == 'auto' and not has_belt)
    if (strap and not has('strap')) or wants_belt:
        gear = [leather_material('StrapLeather', dust, wear, strap=True), thread_material(), metal_material()]
    if strap and not has('strap'):
        skin = surface(lambda P: side(P) & (P[:, 2] > hip[2] - .10) & (P[:, 2] < sh[2] + .20))
        a = np.array((.118, sh[1] - .01, sh[2] + .06))              # on the left shoulder, between neck and arm
        b = np.array((-.17, hip[1], hip[2] + .035))                 # right hip
        band = Band(skin, (a + b) / 2, np.cross(unit(b - a), (0, 1, 0)), unit(b - a), .021)
        at = np.argmin(band.P[:, 1] + .4 * np.abs(band.P[:, 2] - (sh[2] - .16)))
        down = 1 if band.P[(at + 5) % len(band.P), 2] < band.P[at, 2] else -1
        made += make_band(ch, 'Strap', band, band.S[at], down, 5, src, gear, .10, rng)
        chafe(ch, band)
    if wants_belt:
        skin = surface(lambda P: side(P) & (P[:, 2] < sh[2]) & (P[:, 2] > hip[2] - .15))
        band = Band(skin, (0, ch.joint('pelvis')[1], hip[2] + .105), (0, 0, 1), (0, 1, 0), .022)
        at = band.P[:, 1].argmin()
        left = 1 if band.P[(at + 5) % len(band.P), 0] > band.P[at, 0] else -1
        made += make_band(ch, 'Belt', band, band.S[at], left, 6, src, gear, .12, rng)
        chafe(ch, band)
    if wraps and not has('wrap', 'bandage'):
        tree = surface(lambda P: (np.abs(P[:, 0]) > sh[0] + .05) & (np.abs(P[:, 2] - sh[2]) < .25), True).tree
        shape = Shape()
        for tag in 'lr':
            wrap_arm(shape, ch, tree, tag, wear, rng)
        o = shape.build(ch, 'Wraps', [mats.get('Wraps') or cloth_material('Wraps', dust, wear), thread_material(True)])
        C.follow(ch, o, shape.anchors(), k=12)
        made.append(o)
    C.log('gear built:', [o.name for o in made])
    return made


def apply(ch=None, dust=1., wear=1., strap=True, belt='auto', wraps=True, edges=True):
    ch = ch or C.find_character()
    if not ch.garments:
        C.log('no robe found on this character: only the strap, belt and wraps are added')
    for n in SHARED:                                                # never keep one from an older version of this kit
        if C.PREFIX + n in bpy.data.node_groups:
            bpy.data.node_groups.remove(bpy.data.node_groups[C.PREFIX + n])
    mats, measured = {}, []
    for o in ch.garments:
        measured.append(measure(ch, o))
        for i in range(max(1, len(o.material_slots))):
            s = o.data.materials[i] if len(o.data.materials) > i else None
            kind = slot_kind(s.name if s else '', o.name)
            if kind not in mats:
                mats[kind] = (leather_material if kind == 'Leather' else cloth_material)(kind, dust, wear)
            C.override(o, i, mats[kind])
            C.log(f'{o.name}: {s.name if s else "(empty slot)"} -> {mats[kind].name}')
    for o in [o for o in bpy.data.objects if o.name.startswith((C.PREFIX + 'Hems', C.PREFIX + 'Fray'))]:
        C.remove(o.name)
    made = cloth_edges(ch, measured, mats, dust, wear) if edges else []
    return made + build_gear(ch, strap, belt, wraps, dust, wear, mats)


def add_arguments(p):
    p.add_argument('--dust', type=float, default=1., help='0 clean .. 2 very dusty')
    p.add_argument('--wear', type=float, default=1., help='0 new .. 2 very worn')
    p.add_argument('--belt', choices=('auto', 'yes', 'no'), default='auto')
    p.add_argument('--no-strap', action='store_true')
    p.add_argument('--no-wraps', action='store_true')
    p.add_argument('--no-edges', action='store_true', help='leave out rolled hems, stitches, frayed threads, lint')


def options_from(a):
    return dict(dust=a.dust, wear=a.wear, strap=not a.no_strap, belt=a.belt, wraps=not a.no_wraps, edges=not a.no_edges)


if __name__ == '__main__':
    import apply_all
    apply_all.main(only='robe')
