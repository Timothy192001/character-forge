"""Motion and robe-clearance measurements for the Water & Stone actions (Blender 4.3.2, numpy only).

Everything is measured on Blender's evaluated armature and meshes while the action plays, never on the numbers the
animation was authored with. Distances are world millimetres. On moving platforms (slab, column) the feet are
measured relative to the platform, which is what the soles are standing on.
"""
import numpy as np
from mathutils import Vector
from mathutils.bvhtree import BVHTree

import ws_rig

SUB = 4                                                           # bone samples per frame (4 = 120 Hz)
X, Y, Z = np.eye(3)

# name: (limit, 'max' or 'min', unit, gates the result, what it means)
LIMITS = {
    'foot_slide_mm': (20., 'max', 'mm', True, 'furthest a planted foot moves on its support (120 Hz)'),
    'skid_mm': (20., 'max', 'mm', True, 'travel of a foot that brushes the ground outside its planted frames'),
    'ground_penetration_mm': (5., 'max', 'mm', True, 'deepest any body vertex goes below the support'),
    'foot_hover_mm': (12., 'max', 'mm', True, 'largest gap under a foot that should be planted'),
    'joint_violations': (0, 'max', '', True, 'joint samples outside human range'),
    'pop_deg': (25., 'max', 'deg/f²', True, 'largest frame-to-frame change of any joint speed'),
    'balance_mm': (80., 'max', 'mm', True, 'how far the dynamic balance point leaves the feet'),
    'com_shift_mm': (50., 'min', 'mm', True, 'centre-of-mass travel over the support, all directions'),
    'hip_chest_deg': (8., 'min', 'deg', True, 'largest chest twist against the hips'),
    'eye_angle_deg': (35., 'max', 'deg', True, 'turn left to the eyes after the head has turned to the target'),
    'face_visible_pct': (80., 'min', '%', True, 'least of the face seen by the front cameras (-20, 0 and +20 degrees, averaged)'),
    'silhouette_pct': (25., 'min', '%', True, 'arm area readable outside the body at the key frames'),
    'hood_margin_mm': (30., 'min', 'mm', True, 'hands and forearms to the hood'),
    'hand_below_eyes_mm': (50., 'min', 'mm', True, 'wrists stay this far below the eye line'),
    'skirt_margin_mm': (0., 'min', 'mm', True, 'hands and forearms to the coat over hips and thighs'),
    'torso_margin_mm': (0., 'min', 'mm', True, 'hands and forearms to the tunic'),
    'arms_margin_mm': (0., 'min', 'mm', True, 'forearms and hands to each other'),
    'hem_span_mm': (950., 'max', 'mm', True, 'ankle spread the coat hem has to open to'),
    'knee_flex_deg': (100., 'max', 'deg', True, 'deepest knee bend (cloth-through-knee risk)'),
    'garment_exposure_pct': (.5, 'max', '%', False, 'covered skin that pokes through a real garment mesh'),
}
BODY_R = {'hand': .045, 'fore': .042, 'thigh': .100, 'pelvis': .165, 'torso': .125, 'cloth': .020}
HOOD_C, HOOD_R = np.array([0., .012, .115]), np.array([.150, .170, .190])   # from the Head joint; includes cloth


def _unit(v):
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-12)


def rotvec_deg(m):
    c = np.clip((np.trace(m, axis1=-2, axis2=-1) - 1) / 2, -1, 1)
    a = np.arccos(c)
    v = np.stack([m[..., 2, 1] - m[..., 1, 2], m[..., 0, 2] - m[..., 2, 0], m[..., 1, 0] - m[..., 0, 1]], -1)
    return np.degrees(a)[..., None] * _unit(v)


def seg_dist(a0, a1, b0, b1, n=9):
    """Smallest distance between segments, sampled along the first and exact along the second. Arrays (frames, 3)."""
    best = None
    for t in np.linspace(0, 1, n):
        p = a0 + (a1 - a0) * t
        d = b1 - b0
        k = np.clip(((p - b0) * d).sum(-1) / np.maximum((d * d).sum(-1), 1e-9), 0, 1)
        r = np.linalg.norm(p - b0 - d * k[:, None], axis=-1)
        best = r if best is None else np.minimum(best, r)
    return best


def hull_gap(pt, pts):
    """Distance from a 2D point to the convex hull of pts (0 inside)."""
    q = sorted(map(tuple, np.round(pts, 5)))
    if len(q) < 3:
        return 0.
    cross = lambda o, a, b: (a[0]-o[0])*(b[1]-o[1]) - (a[1]-o[1])*(b[0]-o[0])
    h = []
    for seq in (q, q[::-1]):
        part = []
        for p in seq:
            while len(part) > 1 and cross(part[-2], part[-1], p) <= 0:
                part.pop()
            part.append(p)
        h += part[:-1]
    h = np.array(h)
    a, b = h, np.roll(h, -1, 0)
    e = b - a
    side = e[:, 0] * (pt[1] - a[:, 1]) - e[:, 1] * (pt[0] - a[:, 0])
    if (side >= 0).all():
        return 0.
    k = np.clip(((pt - a) * e).sum(1) / np.maximum((e * e).sum(1), 1e-12), 0, 1)
    return float(np.linalg.norm(pt - a - e * k[:, None], axis=1).min())


class Meshes:
    """The body (largest skinned mesh) and garments, with vertex classes taken from their existing weights."""

    def __init__(self, arm, garments=None):
        objs = [o for o in ws_rig.deform_meshes(arm) if not o.hide_render]
        words = ('robe', 'coat', 'cloak', 'hood', 'tunic', 'sash', 'garment', 'skirt', 'cape', 'mantle')
        is_g = lambda o: (o.name in garments) if garments else any(w in o.name.lower() for w in words)
        self.garments = [o for o in objs if is_g(o)]
        rest = [o for o in objs if not is_g(o)]
        if not rest:
            raise ws_rig.RigError('No body mesh is skinned to this armature.')
        self.arm, self.body = arm, rest[0]
        me = self.body.data
        names = {g.index: g.name for g in self.body.vertex_groups}
        main = []
        for v in me.vertices:
            g = [(x.weight, names.get(x.group, '')) for x in v.groups if names.get(x.group) in ws_rig.PARENT]
            main.append(max(g)[1] if g else '')
        main = np.array(main)
        self.main = main
        self.foot = {s: np.isin(main, [f'foot_{s}', f'ball_{s}', f'ball_leaf_{s}']) for s in 'lr'}
        self.fore = {s: np.isin(main, [f'ball_{s}', f'ball_leaf_{s}']) for s in 'lr'}
        self.arms = np.array([n.startswith(('upperarm', 'lowerarm', 'hand', 'thumb', 'index', 'middle', 'ring', 'pinky'))
                              for n in main])
        self.head = main == 'Head'
        self.polys = [tuple(p.vertices) for p in me.polygons if not all(self.head[i] for i in p.vertices)]
        self.gpolys = {}
        self.face = self.covered = None

    def verts(self, o, deps, normals=False):
        e = o.evaluated_get(deps)
        me = e.to_mesh()
        n = len(me.vertices)
        co = np.empty(n * 3, np.float32)
        me.vertices.foreach_get('co', co)
        M = np.array(e.matrix_world)
        co = co.reshape(-1, 3) @ M[:3, :3].T + M[:3, 3]
        out = co
        if normals:
            no = np.empty(n * 3, np.float32)
            me.vertex_normals.foreach_get('vector', no)
            out = co, _unit(no.reshape(-1, 3) @ np.linalg.inv(M[:3, :3]))
        if o not in self.gpolys and o is not self.body:
            self.gpolys[o] = [tuple(p.vertices) for p in me.polygons]
        e.to_mesh_clear()
        return out

    def read_rest(self, deps, head_joint):
        """Pick face points, and body points the garments cover, in the rest pose."""
        co, no = self.verts(self.body, deps, True)
        rel = co - head_joint
        # Around the eyes, nose and mouth on the front of the head. V68: eyes sit 10 cm above the Head joint.
        self.face = np.flatnonzero(self.head & (rel[:, 2] > .035) & (rel[:, 2] < .150) & (np.abs(rel[:, 0]) < .055)
                                   & (rel[:, 1] < -.065) & (no[:, 1] < -.45))
        if len(self.face) > 220:
            self.face = self.face[np.linspace(0, len(self.face) - 1, 220).astype(int)]
        if len(self.face) < 12:
            raise ws_rig.RigError('Could not find the face on the body mesh; check the Head vertex group.')
        if self.garments:
            trees = [BVHTree.FromPolygons(self.verts(g, deps).tolist(), self.gpolys[g]) for g in self.garments]
            pick = np.arange(0, len(co), max(1, len(co) // 5000))
            self.covered = np.array([i for i in pick if not self.head[i] and
                                     any(t.ray_cast(Vector(co[i]), Vector(no[i]), .10)[0] for t in trees)])


def capture(arm, meshes, play, meta):
    """Play the action once on bones at 120 Hz and once with meshes at 30 Hz."""
    N = meta['frames'][1]
    names = ws_rig.BONES
    rest = {b: np.array((arm.matrix_world @ arm.data.bones[b].matrix_local).to_3x3().normalized()) for b in names}
    t = np.arange((N - 1) * SUB + 1) / SUB + 1
    P = {b: np.empty((len(t), 3)) for b in names}
    D = {b: np.empty((len(t), 3, 3)) for b in names}
    objs = [meshes.body] + meshes.garments
    hidden = [(o, o.hide_viewport) for o in ws_rig.deform_meshes(arm)]
    for o, _ in hidden:
        o.hide_viewport = True
    try:
        for i, f in enumerate(t):
            deps = play.frame(f)
            e = arm.evaluated_get(deps)
            for b in names:
                m = e.matrix_world @ e.pose.bones[b].matrix
                P[b][i] = m.translation
                D[b][i] = np.array(m.to_3x3().normalized()) @ rest[b].T
    finally:
        for o, h in hidden:
            o.hide_viewport = h
    cap = {'t': t, 'P': P, 'D': D, 'N': N, 'body': [], 'normal': [], 'garment': []}
    for f in range(1, N + 1):
        deps = play.frame(f)
        co, no = meshes.verts(objs[0], deps, True)
        cap['body'].append(co)
        cap['normal'].append(no)
        cap['garment'].append([meshes.verts(o, deps) for o in objs[1:]])
    return cap


def measure(cap, meta, meshes, rest_P, threat=True):
    P, D, t, N = cap['P'], cap['D'], cap['t'], cap['N']
    whole = np.arange(0, len(t), SUB)
    res, per, notes = {}, {}, []
    frame = lambda i: float(t[i])

    # ---- support space: subtract the platform's motion
    if meta['platform']:
        R0 = D['root']
        T0 = P['root'] - R0 @ rest_P['root']
    else:
        R0, T0 = np.tile(np.eye(3), (len(t), 1, 1)), np.zeros((len(t), 3))
    sup = lambda p: np.einsum('tji,tj->ti', R0, p - T0)
    body = [(co - T0[i]) @ R0[i] for co, i in zip(cap['body'], whole)]

    # ---- feet
    slide_t, pen_t = np.zeros(N), np.zeros(N)
    slide = hover = skid = 0.
    planted_at = {}
    for s in 'lr':
        ball, ank = sup(P[f'ball_{s}']), sup(P[f'foot_{s}'])
        Df = np.einsum('tji,tjk->tik', R0, D[f'foot_{s}'])
        tilt = np.degrees(np.arccos(np.clip(Df[:, 2, 2], -1, 1)))
        low = np.array([b[meshes.foot[s], 2].min() for b in body])
        on = np.zeros(len(t), bool)
        piv = np.zeros(len(t), bool)
        for a, b in meta['contacts'][s]['pivot']:
            piv |= (t >= a) & (t <= b)
        for a, b in meta['contacts'][s]['planted']:
            k = (t >= a) & (t <= b)
            on |= k
            i = np.flatnonzero(k)
            d = np.linalg.norm(ball[i, :2] - ball[i[0], :2], axis=1)
            # the sole under the toes must stay put too, not just the bone
            w = [f for f in range(a, b + 1)]
            patch = np.array([body[f-1][meshes.fore[s]][:, :2].mean(0) for f in w])
            dm = np.linalg.norm(patch - patch[0], axis=1) if not piv[i].any() else np.zeros(len(w))
            flat = i[(tilt[i] < 1.5)]
            groups = np.split(flat, np.flatnonzero(np.diff(flat) > 1) + 1) if len(flat) else []
            for g in groups:                                      # while flat, the heel may not slip either
                if len(g) and not piv[g].any():
                    slide = max(slide, np.linalg.norm(ank[g, :2] - ank[g[0], :2], axis=1).max())
            slide = max(slide, d.max(), dm.max())
            for f, x in zip(w, dm):
                j = (f - 1) * SUB
                slide_t[f-1] = max(slide_t[f-1], x, np.linalg.norm(ball[j, :2] - ball[i[0], :2]))
            hover = max(hover, max(low[f-1] for f in w))
        planted_at[s] = on
        step = np.linalg.norm(np.diff(ball[whole][:, :2], axis=0), axis=1)
        off = ~on[whole]
        run = 0.
        for f in range(1, N):
            brushing = off[f] and off[f-1] and low[f] < .004 and low[f-1] < .004
            run = run + step[f-1] if brushing else 0.
            skid = max(skid, run)
    for f in range(N):
        pen_t[f] = max(-body[f][:, 2].min(), 0)
    res['foot_slide_mm'], res['skid_mm'] = slide * 1000, skid * 1000
    res['ground_penetration_mm'], res['foot_hover_mm'] = pen_t.max() * 1000, hover * 1000
    per['foot_slide_mm'], per['ground_penetration_mm'] = slide_t * 1000, pen_t * 1000

    # ---- joints
    rel = lambda a, b: np.einsum('tji,tjk->tik', D[a], D[b])
    bend = lambda a, b, c: np.degrees(np.arccos(np.clip((_unit(P[b] - P[a]) * _unit(P[c] - P[b])).sum(-1), -1, 1)))
    checks, kneemax = {}, 0
    for s, sg in (('l', 1), ('r', -1)):
        knee, v = bend(f'thigh_{s}', f'calf_{s}', f'foot_{s}'), rotvec_deg(rel(f'thigh_{s}', f'calf_{s}'))
        kneemax = max(kneemax, knee.max())
        checks[f'knee_{s} bend'] = (np.where(v[:, 0] < -8, -knee, knee), 0, 145)
        checks[f'knee_{s} sideways'] = (np.linalg.norm(v[:, 1:], axis=1), 0, 8)
        elb, v = bend(f'upperarm_{s}', f'lowerarm_{s}', f'hand_{s}'), rotvec_deg(rel(f'upperarm_{s}', f'lowerarm_{s}'))
        checks[f'elbow_{s} bend'] = (elb, 0, 150)
        fa = _unit(rest_P[f'hand_{s}'] - rest_P[f'lowerarm_{s}'])
        fd = np.einsum('tij,j->ti', rel(f'upperarm_{s}', f'lowerarm_{s}'), fa)
        checks[f'elbow_{s} backwards'] = (np.degrees(np.arcsin(np.clip(fd[:, 1], -1, 1))), -91, 12)
        w = np.einsum('tij,j->ti', rel(f'lowerarm_{s}', f'hand_{s}'), fa)
        checks[f'wrist_{s} bend'] = (np.degrees(np.arccos(np.clip(w @ fa, -1, 1))), 0, 75)
        th = np.einsum('tij,j->ti', rel('pelvis', f'thigh_{s}'), _unit(rest_P[f'calf_{s}'] - rest_P[f'thigh_{s}']))
        checks[f'hip_{s} flexion'] = (np.degrees(np.arctan2(-th[:, 1], -th[:, 2])), -35, 120)
        checks[f'hip_{s} spread'] = (np.degrees(np.arcsin(np.clip(sg * th[:, 0], -1, 1))), -30, 55)
        an = np.einsum('tij,j->ti', rel(f'calf_{s}', f'foot_{s}'), -Y)
        checks[f'ankle_{s} flexion'] = (np.degrees(np.arctan2(an[:, 2], -an[:, 1])), -55, 42)
        ua = np.einsum('tij,j->ti', rel('spine_03', f'upperarm_{s}'), sg * X)
        checks[f'shoulder_{s} raise'] = (np.degrees(np.arcsin(np.clip(ua[:, 2], -1, 1))), -90, 45)
        checks[f'shoulder_{s} behind'] = (np.degrees(np.arcsin(np.clip(ua[:, 1], -1, 1))), -91, 50)
    v = rotvec_deg(rel('pelvis', 'spine_03'))
    checks['spine twist'], checks['spine bend'] = (np.abs(v[:, 2]), 0, 50), (np.linalg.norm(v[:, :2], axis=1), 0, 40)
    v = rotvec_deg(rel('spine_03', 'Head'))
    checks['neck turn'], checks['neck bend'] = (np.abs(v[:, 2]), 0, 82), (np.linalg.norm(v[:, :2], axis=1), 0, 50)
    bad = 0
    for n, (a, lo, hi) in checks.items():
        out = (a < lo - .01) | (a > hi + .01)
        if out.any():
            i = int(np.argmax(np.maximum(lo - a, a - hi)))
            bad += int(out.sum())
            notes.append(f'{n} reaches {a[i]:.0f}° at frame {frame(i):.1f} (allowed {lo} to {hi}°)')
    res['joint_violations'], res['knee_flex_deg'] = bad, kneemax
    joints = {n: [round(float(a.min()), 1), round(float(a.max()), 1)] for n, (a, _, _) in checks.items()}

    # ---- pops: jump in angular speed from one frame to the next
    worst = (0., '', 0)
    for b, p in ws_rig.PARENT.items():
        if not p or 'leaf' in b:
            continue
        q = rel(p, b)[whole]
        w = rotvec_deg(np.einsum('tij,tkj->tik', q[1:], q[:-1]))
        if len(w) > 1:
            j = np.linalg.norm(np.diff(w, axis=0), axis=1)
            k = int(j.argmax())
            worst = max(worst, (float(j[k]), b, k + 2))
    res['pop_deg'] = worst[0]
    notes.append(f'sharpest change of speed: {worst[1]} at frame {worst[2]}')

    # ---- balance: zero-moment point against the planted soles
    from ws_solver import SEGMENTS
    com = sum(m * (P[a] + (P[b] - P[a]) * k) for a, b, m, k in SEGMENTS) / sum(m for *_, m, _ in SEGMENTS)
    com = com[whole]
    pad = np.concatenate([np.repeat(com[:1], 3, 0), com, np.repeat(com[-1:], 3, 0)])
    k5 = np.array([1, 2, 3, 2, 1]) / 9.
    sm = np.stack([np.convolve(np.pad(pad[:, i], 2, 'edge'), k5, 'valid') for i in range(3)], 1)
    acc = (sm[2:] - 2 * sm[1:-1] + sm[:-2])[2:-2] * 900
    gap = np.zeros(N)
    for f in range(N):
        i = whole[f]
        g = R0[i].T @ (acc[f] + np.array([0, 0, 9.81]))
        c = R0[i].T @ (com[f] - T0[i])
        z = c[:2] - g[:2] / max(g[2], 2.) * c[2]
        feet = [body[f][meshes.foot[s] & (body[f][:, 2] < .022)][:, :2] for s in 'lr' if planted_at[s][i]]
        gap[f] = hull_gap(z, np.concatenate(feet)) if feet else 0
    res['balance_mm'], per['balance_mm'] = gap.max() * 1000, gap * 1000
    c2 = np.einsum('tji,tj->ti', R0[whole], com - T0[whole])
    res['com_shift_mm'] = float(np.linalg.norm(c2[:, None] - c2[None], axis=-1).max() * 1000)

    # ---- twist between hips and chest, and which one leads
    yaw = lambda b: np.unwrap(np.arctan2(D[b][:, 1, 0] - D[b][:, 0, 1], D[b][:, 0, 0] + D[b][:, 1, 1]))[whole]
    yp, yc = np.degrees(yaw('pelvis')), np.degrees(yaw('spine_03'))
    res['hip_chest_deg'] = float(np.abs(yc - yp).max())
    info = {'com_side_forward_mm': [round(float(x) * 1000, 1) for x in np.ptp(c2, axis=0)[:2]],
            'pelvis_turn_deg': round(float(np.ptp(yp)), 1), 'chest_turn_deg': round(float(np.ptp(yc)), 1),
            'com_drop_mm': round(float((com[0, 2] - T0[0, 2] - (com[:, 2] - T0[whole][:, 2]).min()) * 1000), 1)}

    # ---- head and eyes
    gz = np.array(meta['gaze_target'])
    H, hp = D['Head'][whole], P['Head'][whole]
    eye = hp + np.einsum('tij,j->ti', H, np.array([0, -.094, .105]))
    d = np.einsum('tji,tj->ti', H, _unit(gz - eye))
    ea = np.degrees(np.arccos(np.clip(-d[:, 1], -1, 1)))
    res['eye_angle_deg'], per['eye_angle_deg'] = float(ea.max()), ea

    # ---- robe envelope, from the bones, so it also works before the real robe is fitted
    q = {b: v[whole] for b, v in P.items()}
    r = BODY_R
    hood = skirt = torso = np.full(N, 9.)
    for s in 'lr':
        tip = q[f'middle_01_{s}'] + (q[f'middle_01_{s}'] - q[f'hand_{s}']) * .75
        for a, b, rad in ((q[f'lowerarm_{s}'], q[f'hand_{s}'], r['fore']), (q[f'hand_{s}'], tip, r['hand'])):
            for k in np.linspace(.15, 1, 8):
                p = np.einsum('tji,tj->ti', H, a + (b - a) * k - hp) - HOOD_C
                n = np.linalg.norm(p / HOOD_R, axis=1)
                hood = np.minimum(hood, np.linalg.norm(p, axis=1) * (1 - 1 / np.maximum(n, 1e-6)) - rad)
            for o in 'lr':
                skirt = np.minimum(skirt, seg_dist(a, b, q[f'thigh_{o}'], q[f'calf_{o}'])
                                   - rad - r['thigh'] - r['cloth'])
            skirt = np.minimum(skirt, seg_dist(a, b, q['pelvis'], q['spine_01']) - rad - r['pelvis'] - r['cloth'])
            torso = np.minimum(torso, seg_dist(a, b, q['spine_02'], q['neck_01']) - rad - r['torso'] - r['cloth'])
    pair = lambda s: [(q[f'lowerarm_{s}'], q[f'hand_{s}'], r['fore']),
                      (q[f'hand_{s}'], q[f'middle_02_{s}'], r['hand'] - .008)]
    arms = np.min([seg_dist(a, b, c, e) - x - y for a, b, x in pair('l') for c, e, y in pair('r')], axis=0)
    for n, a in (('hood_margin_mm', hood), ('skirt_margin_mm', skirt), ('torso_margin_mm', torso),
                 ('arms_margin_mm', arms)):
        res[n], per[n] = float(a.min() * 1000), a * 1000
        notes.append(f'{n[:-3].replace("_", " ")} is smallest at frame {int(a.argmin()) + 1}')
    res['hand_below_eyes_mm'] = float(min((eye[:, 2] - q[f'hand_{s}'][:, 2]).min() for s in 'lr') * 1000)
    res['hem_span_mm'] = float(np.linalg.norm(q['foot_l'] - q['foot_r'], axis=1).max() * 1000)

    # ---- face and silhouette
    face = np.zeros((N, len(FACE_CAMS)))
    expo = np.zeros(N)
    for f in range(N):
        co, no, gs = cap['body'][f], cap['normal'][f], cap['garment'][f]
        trees = [BVHTree.FromPolygons(co.tolist(), meshes.polys)]
        gt = [BVHTree.FromPolygons(g.tolist(), meshes.gpolys[o]) for g, o in zip(gs, meshes.garments)]
        c = co[meshes.face].mean(0)
        for j, az in enumerate(FACE_CAMS):
            a = np.radians(az)
            cam = c + np.array([np.sin(a), -np.cos(a), .02]) * 4.5
            to = _unit(cam - co[meshes.face])
            facing = (to * no[meshes.face]).sum(1) > .12
            seen = 0
            for p, u in zip(co[meshes.face][facing], to[facing]):
                o, u = Vector(p + u * .012), Vector(u)
                seen += not any(tr.ray_cast(o, u, 4.3)[0] for tr in trees + gt)
            face[f, j] = 100 * seen / len(meshes.face)
        if gt:
            hit = sum(any(tr.ray_cast(Vector(co[i] - no[i] * .002), Vector(no[i]), .60)[0] for tr in gt)
                      for i in meshes.covered)
            expo[f] = 100 * (1 - hit / max(len(meshes.covered), 1))
    best = face[:, [abs(a) <= 20 for a in FACE_CAMS]].mean(1)
    res['face_visible_pct'], per['face_visible_pct'] = float(best.min()), best
    info['face_visible_by_camera_pct'] = {f'{a:+d}°': [round(float(face[:, j].min()), 1), round(float(face[:, j].mean()), 1)]
                                          for j, a in enumerate(FACE_CAMS)}
    if meshes.garments:
        res['garment_exposure_pct'], per['garment_exposure_pct'] = float(expo.max()), expo
        info['garments'] = [o.name for o in meshes.garments]
    sil = [silhouette(cap['body'][f - 1], cap['garment'][f - 1], meshes.arms) for f in meta['hero_frames']]
    res['silhouette_pct'] = float(min(max(s.values()) for s in sil))
    info['silhouette_by_camera_pct'] = {str(f): s for f, s in zip(meta['hero_frames'], sil)}

    # ---- the dodge has to actually clear a chest-high shot down the middle
    ev = {e['name']: e['frame'] for e in meta['events']}
    if 'DODGE_APEX' in ev:
        i = ev['DODGE_APEX'] - 1
        z = rest_P['spine_03'][2] - .05
        co = cap['body'][i]
        band = co[(np.abs(co[:, 2] - z) < THREAT_R) & ~meshes.arms]
        info['dodge_clearance_mm'] = round(float((np.abs(band[:, 0]).min() - THREAT_R) * 1000), 1)
        info['dodge_lane'] = f'{THREAT_R * 2000:.0f} mm wide shot, straight at the guard, {z:.2f} m high'

    rows = {}
    for k, (lim, kind, unit, gate, _) in LIMITS.items():
        if k in res:
            v = float(res[k])
            rows[k] = {'value': round(v, 2), 'limit': lim, 'rule': kind, 'unit': unit, 'gate': gate,
                       'pass': bool(v <= lim if kind == 'max' else v >= lim)}
    if 'dodge_clearance_mm' in info:
        v = info['dodge_clearance_mm']
        rows['dodge_clearance_mm'] = {'value': v, 'limit': 0., 'rule': 'min', 'unit': 'mm', 'gate': True, 'pass': v >= 0}
    return {'action': meta['action'], 'title': meta['title'], 'frames': N,
            'pass': all(r['pass'] for r in rows.values() if r['gate']), 'metrics': rows, 'info': info, 'notes': notes,
            'joint_ranges_deg': joints, 'per_frame': {k: [round(float(x), 2) for x in v] for k, v in per.items()}}


FACE_CAMS = (-45, -20, 0, 20, 45)
SIL_CAMS = (-90, -45, 0, 45, 90)
THREAT_R = .06


def silhouette(body, garments, arms, cell=.02):
    """Percent of the arm outline that falls outside the rest of the body, per camera angle."""
    out = {}
    for az in SIL_CAMS:
        a = np.radians(az)
        side = np.array([np.cos(a), np.sin(a), 0])
        grid = lambda v: {tuple(c) for c in np.floor(np.column_stack([v @ side, v[:, 2]]) / cell).astype(int)}
        trunk = grid(np.concatenate([body[~arms]]))
        fill = set()                                              # close gaps between vertices, row by row
        rows = {}
        for x, z in trunk:
            rows.setdefault(z, []).append(x)
        for z, xs in rows.items():
            xs.sort()
            for p, q in zip(xs, xs[1:]):
                fill.update((x, z) for x in range(p, q + 1) if q - p < 8)
        arm = grid(body[arms])
        out[f'{az:+d}°'] = round(100 * len(arm - fill - trunk) / max(len(arm), 1), 1)
    return out
