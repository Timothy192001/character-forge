"""Automatic checks on the BAKED actions, read back from Blender's evaluated bones and mesh (not from the solver)."""
import json
import os
import time
import bpy
import numpy as np
from . import contract as C
from . import moves
from .bake import Preview, solver_for, world_pose, root_state
from .solver import unit, centre_of_mass, swing_twist, angle, MASS

LIMITS = dict(
    foot_slide_mm=20., foot_lift_mm=5., penetration_mm=5., seam_deg=.5, seam_mm=2., arc_mm=10.,
    knee=(0., 95.), elbow=(3., 150.), wrist=78., forearm_twist=100., neck_head=82., spine_each=32., ankle=52., toe=62., hip=100.,
    clavicle=35., finger=(-15., 118.), speed_trunk=700., speed_limb=2000., jump_trunk=9., jump_limb=26.,
    hood_mm=15., torso_mm=0., skirt_mm=-15., hands_mm=0., knee_cloth=78., silhouette_iou=.90, balance_share=.90)

# frames and poses the brief asks for: id -> {event: frame}
BRIEF_EVENTS = {
    'E01_Splitstone': (46, dict(LOAD=7, STEP_L_PLANT=12, EJECT_WEDGE=20, BRAKE=24)),
    'E02_StoneWall': (49, dict(HEELS_DOWN=14, WALL_RISE=22, BRACE=30, WALL_RELEASE=38)),
    'E04_RockGauntlets': (58, dict(GAUNTLET_ON=13, STRIKE_R=25, RECOIL=27, STRIKE_L=41, GAUNTLET_OFF=49)),
    'E04_RockGauntlets_Uppercut': (58, dict(GAUNTLET_ON=13, STRIKE_R=25, GAUNTLET_OFF=49)),
    'E04_RockGauntlets_Hammer': (58, dict(GAUNTLET_ON=13, STRIKE_R=25, GAUNTLET_OFF=49)),
    'W01_WaterJet': (43, dict(JET_ON=21, JET_OFF=29)),
    'W04_TidalRush': (61, dict(LUNGE_L_PLANT=17, TIDE_ON=27, TIDE_OFF=40, STEP_R_PLANT=48)),
    'E03_SlabShot': (37, {}), 'S01_EarthBlock': (43, {}), 'S02_MountainSpikes': (50, {}), 'S03_StoneRide': (73, {}),
    'S04_Dodge': (31, {}), 'W02_IceWall': (49, {}), 'W03_IceSpikes': (46, {})}

TRUNK = {'root', 'pelvis', 'spine_01', 'spine_02', 'spine_03', 'neck_01', 'Head'}


def sample(arm, action, sub):
    """Evaluated bones at sub steps per frame: positions (T, 65, 3) and rotation deltas from rest (T, 65, 3, 3)."""
    sc = bpy.context.scene
    n = int(action.frame_end)
    W = np.array(arm.matrix_world)
    s = np.cbrt(np.linalg.det(W[:3, :3]))
    rest = np.array([np.array(arm.data.bones[b].matrix_local.to_3x3()) for b in C.BONES])
    T = [(f, k / sub) for f in range(1, n) for k in range(sub)] + [(n, 0.)]
    P, D = np.empty((len(T), 65, 3)), np.empty((len(T), 65, 3, 3))
    bones = [arm.pose.bones[b] for b in C.BONES]
    for i, (f, u) in enumerate(T):
        sc.frame_set(f, subframe=u)
        M = np.array([b.matrix for b in bones])
        P[i] = M[:, :3, 3] @ W[:3, :3].T + W[:3, 3]
        D[i] = (M[:, :3, :3] @ rest.transpose(0, 2, 1))
    return np.array([f + u for f, u in T]), P, D


IX = {b: i for i, b in enumerate(C.BONES)}


def segdist(p1, q1, p2, q2):
    """Smallest distance between two segments (coarse, 12 samples each, plenty for clearances)."""
    t = np.linspace(0, 1, 12)[:, None]
    a, b = p1 + (q1 - p1) * t, p2 + (q2 - p2) * t
    return float(np.sqrt(((a[:, None] - b[None]) ** 2).sum(-1)).min())


def rotvec(R):
    a = np.degrees(np.arccos(np.clip((np.trace(R, axis1=-2, axis2=-1) - 1) / 2, -1, 1)))
    v = np.stack([R[..., 2, 1] - R[..., 1, 2], R[..., 0, 2] - R[..., 2, 0], R[..., 1, 0] - R[..., 0, 1]], -1)
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-12) * a[..., None]


def silhouette(P, az, res=110):
    """Low-resolution body outline from capsules, seen from azimuth az. Returns (mask, visible share of the hands)."""
    a = np.radians(az)
    c = (P[IX['pelvis']] * [1, 1, 0]) + [0, 0, .95]
    R = np.array([[np.cos(a), np.sin(a), 0], [0, 0, 1]])                   # screen x, y
    dep = np.array([np.sin(a), -np.cos(a), 0])
    caps = [('pelvis', 'spine_03', .165), ('spine_03', 'neck_01', .15), ('neck_01', 'Head', .10)]
    for s in 'lr':
        caps += [(f'upperarm_{s}', f'lowerarm_{s}', .065), (f'lowerarm_{s}', f'hand_{s}', .050), (f'hand_{s}', f'middle_03_{s}', .045),
                 (f'thigh_{s}', f'calf_{s}', .095), (f'calf_{s}', f'foot_{s}', .065), (f'foot_{s}', f'ball_leaf_{s}', .05)]
    segs = [(P[IX[p]], P[IX[q]], r) for p, q, r in caps]
    h = P[IX['Head']] + [0, 0, .09]
    segs.append((h, h + [0, 0, .02], .15))
    g = np.linspace(-1.1, 1.1, res)
    X, Y = np.meshgrid(g, g)
    pts = np.stack([X, Y], -1)
    zb, own = np.full(X.shape, -9.), np.full(X.shape, -1)
    total = np.zeros(len(segs))
    for i, (p, q, r) in enumerate(segs):
        p2, q2 = R @ (p - c), R @ (q - c)
        d = q2 - p2
        t = np.clip(((pts - p2) @ d) / max(d @ d, 1e-9), 0, 1)
        m = np.linalg.norm(pts - p2 - t[..., None] * d, axis=-1) < r
        z = (p - c) @ dep + t * ((q - p) @ dep) + r
        total[i] = m.sum()
        w = m & (z > zb)
        zb[w], own[w] = z[w], i
    hands = [5, 11]
    return own >= 0, [float((own == i).sum() / max(total[i], 1)) for i in hands]


def hull_distance(p, pts):
    """Signed distance of point p outside the convex hull of 2D pts (negative = inside)."""
    pts = pts[np.lexsort((pts[:, 1], pts[:, 0]))]

    def half(q):
        h = []
        for x in q:
            while len(h) > 1 and (h[-1][0]-h[-2][0])*(x[1]-h[-1][1]) - (h[-1][1]-h[-2][1])*(x[0]-h[-1][0]) <= 0:
                h.pop()
            h.append(x)
        return h[:-1]
    h = np.array(half(pts) + half(pts[::-1]))
    best, inside = 9., True
    for a, b in zip(h, np.roll(h, -1, 0)):
        e = b - a
        if e[0] * (p[1] - a[1]) - e[1] * (p[0] - a[0]) < 0:
            inside = False
        t = np.clip((p - a) @ e / max(e @ e, 1e-12), 0, 1)
        best = min(best, np.linalg.norm(p - a - t * e))
    return -best if inside else best


def check_action(arm, solver, act, md, guard, sub=4, move=None):
    lim, out, fails, warns = LIMITS, {}, [], []

    def test(name, value, ok, limit, hard=True, where=None):
        out[name] = dict(value=value, limit=limit, ok=bool(ok), **({'where': where} if where else {}))
        if not ok:
            (fails if hard else warns).append(f'{name}: {value} (limit {limit})' + (f' {where}' if where else ''))
    t, P, D = sample(arm, act, sub)
    n = md['frame_end']
    whole = np.arange(0, len(t), sub)
    carry = md['root_motion']['mode'] == 'carry'
    # platform moves are judged relative to the root bone they stand on
    if carry:
        R, o = D[:, IX['root']], P[:, IX['root']]
        base = solver.P0['root']
        PL = np.einsum('tji,tbj->tbi', R, P - o[:, None]) + base
        DL = np.einsum('tji,tbjk->tbik', R, D)
    else:
        PL, DL = P, D
    at = lambda b, A=PL: A[:, IX[b]]
    # 1 feet
    slide = lift = 0.
    lw = None
    for c in md['contacts']:
        m = (t >= c['start']) & (t <= c['end'])
        b = at(c['bone'])[m]
        slide = max(slide, float(np.linalg.norm((b - b[0])[:, :2], axis=1).max() * 1000))
        dz = np.abs(b[:, 2] - solver.P0[c['bone']][2]) * 1000
        if dz.max() > lift:
            lift, lw = float(dz.max()), f"{c['foot']} @ frame {t[m][int(dz.argmax())]:.1f}"
    test('foot_slide_mm', round(slide, 2), slide <= lim['foot_slide_mm'], lim['foot_slide_mm'])
    test('planted_foot_lift_mm', round(lift, 2), lift <= lim['foot_lift_mm'], lim['foot_lift_mm'], where=lw)
    # 2 start and end in the shared guard
    seam = 0.
    seam_mm = 0.
    end = np.array(md['root_motion']['end_offset'])
    for i, off in ((0, np.zeros(3)), (-1, end)):
        if md['id'] == 'R01_BreakFree' and i == 0:
            continue
        g = guard
        if md.get('mirror_of'):
            continue
        rel = np.einsum('bji,bjk->bik', g[1], D[i])
        seam = max(seam, float(np.linalg.norm(rotvec(rel), axis=-1).max()))
        seam_mm = max(seam_mm, float(np.linalg.norm(P[i] - off - g[0], axis=-1)[1:].max() * 1000))
    test('guard_seam_deg', round(seam, 3), seam <= lim['seam_deg'], lim['seam_deg'])
    test('guard_seam_mm', round(seam_mm, 3), seam_mm <= lim['seam_mm'], lim['seam_mm'])
    # 3 joints: hinge directions and ranges
    dirv = lambda a, b: (at(b) - at(a)) / np.linalg.norm(at(b) - at(a), axis=1, keepdims=True)
    hinge = {}
    for s, sg in (('l', 1), ('r', -1)):
        for nm, a, b, c, h0 in (('knee', 'thigh', 'calf', 'foot', [1., 0, 0]), ('elbow', 'upperarm', 'lowerarm', 'hand', [0, 0, -sg])):
            u, v = dirv(f'{a}_{s}', f'{b}_{s}'), dirv(f'{b}_{s}', f'{c}_{s}')
            hx = DL[:, IX[f'{a}_{s}']] @ np.array(h0, float)
            sgn = np.sign((np.cross(u, v) * hx).sum(1))
            hinge[f'{nm}_{s}'] = sgn * np.degrees(np.arccos(np.clip((u * v).sum(1), -1, 1)))
    for k in ('knee', 'elbow'):
        lo = min(hinge[k + '_l'].min(), hinge[k + '_r'].min())
        hi = max(hinge[k + '_l'].max(), hinge[k + '_r'].max())
        test(f'{k}_range_deg', [round(float(lo), 1), round(float(hi), 1)], lo >= lim[k][0] and hi <= lim[k][1], lim[k])
    rel = lambda b, p: np.einsum('tji,tjk->tik', DL[:, IX[p]], DL[:, IX[b]])
    big = lambda M: float(np.linalg.norm(rotvec(M), axis=-1).max())
    tw, sw = 0., 0.
    for s in 'lr':
        ax = unit(solver.P0[f'hand_{s}'] - solver.P0[f'lowerarm_{s}'])
        for M in rel(f'hand_{s}', f'lowerarm_{s}')[whole]:
            S, a = swing_twist(M, ax)
            sw, tw = max(sw, angle(S)), max(tw, abs(a))
    test('wrist_bend_deg', round(sw, 1), sw <= lim['wrist'], lim['wrist'])
    test('wrist_twist_deg', round(tw, 1), tw <= lim['forearm_twist'], lim['forearm_twist'])
    for nm, pairs, key in (('neck_head_deg', [('Head', 'spine_03')], 'neck_head'),
                           ('spine_joint_deg', [('spine_01', 'pelvis'), ('spine_02', 'spine_01'), ('spine_03', 'spine_02')], 'spine_each'),
                           ('ankle_deg', [('foot_l', 'calf_l'), ('foot_r', 'calf_r')], 'ankle'),
                           ('toe_deg', [('ball_l', 'foot_l'), ('ball_r', 'foot_r')], 'toe'),
                           ('hip_deg', [('thigh_l', 'pelvis'), ('thigh_r', 'pelvis')], 'hip'),
                           ('clavicle_deg', [('clavicle_l', 'spine_03'), ('clavicle_r', 'spine_03')], 'clavicle')):
        v = max(big(rel(*p)) for p in pairs)
        test(nm, round(v, 1), v <= lim[key], lim[key])
    lo, hi = 999., -999.
    for s, sg in (('l', 1), ('r', -1)):
        for f in C.FINGERS[1:]:
            for a, b in ((f'hand_{s}', f'{f}_01_{s}'), (f'{f}_01_{s}', f'{f}_02_{s}'), (f'{f}_02_{s}', f'{f}_03_{s}')):
                d = unit(solver.P0[f'{f}_02_{s}'] - solver.P0[f'{f}_01_{s}'])
                ax = unit(np.cross(d, [0, 0, -1.]))
                v = rotvec(rel(b, a)[whole]) @ ax
                lo, hi = min(lo, v.min()), max(hi, v.max())
    test('finger_curl_deg', [round(float(lo), 1), round(float(hi), 1)], lo >= lim['finger'][0] and hi <= lim['finger'][1], lim['finger'])
    # 4 speed and pops, per joint (local rotation)
    par = [IX[C.PARENT[b]] if C.PARENT[b] else -1 for b in C.BONES]
    L = np.stack([D[:, i] if p < 0 else np.einsum('tji,tjk->tik', D[:, p], D[:, i]) for i, p in enumerate(par)], 1)
    w120 = np.linalg.norm(rotvec(np.einsum('tbji,tbjk->tbik', L[:-1], L[1:])), axis=-1) * 30 * sub
    w30 = rotvec(np.einsum('tbji,tbjk->tbik', L[whole][:-1], L[whole][1:]))
    jump = np.linalg.norm(np.diff(w30, axis=0), axis=-1)
    tr = np.array([b in TRUNK for b in C.BONES])
    for nm, A, k, unit_ in (('speed', w120, 'speed', 'deg_s'), ('pop', jump, 'jump', 'deg_frame2')):
        for part, m in (('trunk', tr), ('limb', ~tr)):
            i, j = np.unravel_index(np.argmax(np.where(m, A, -1)), A.shape)
            v, l = float(A[i, j]), lim[f'{k}_{part}']
            w = f'{C.BONES[j]} @ frame {(i / sub if nm == "speed" else i + 1) + 1:.1f}'
            test(f'{nm}_{part}_{unit_}', round(v, 1), v <= l, l, where=w)
    # 5 arcs between the baked frames (120 Hz). A curve through the 30 Hz points is the quick reference; where they
    # differ, the move is solved again at exactly that moment and the baked curve must follow it.
    dev, todo, aw = 0., [], None
    for b in ('hand_l', 'hand_r', 'Head', 'pelvis', 'foot_l', 'foot_r'):
        A = at(b, P)
        W30 = A[whole]
        for i in range(1, len(W30) - 2):
            for k in range(1, sub):
                u = k / sub
                q = .5 * (2*W30[i] + (W30[i+1] - W30[i-1]) * u + (2*W30[i-1] - 5*W30[i] + 4*W30[i+1] - W30[i+2]) * u*u +
                          (3*W30[i] - W30[i-1] - 3*W30[i+1] + W30[i+2]) * u**3)
                e = float(np.linalg.norm(A[i * sub + k] - q) * 1000)
                if e > lim['arc_mm'] * .6 and move is not None:
                    todo.append((i * sub + k, b))
                else:
                    dev = max(dev, e)
    if todo:
        fr = sorted({i for i, _ in todo})
        true = {}
        for i, (f, c, Ds, Ps) in zip(fr, solver.solve_move(move, [t[i] for i in fr])):
            true[i] = world_pose(Ds, Ps, root_state(c, move.root_mode))
        e, aw = max((float(np.linalg.norm(P[i, IX[b]] - true[i][b]) * 1000), f'{b} @ frame {t[i]:.2f}') for i, b in todo)
        dev = max(dev, e)
    test('arc_deviation_120hz_mm', round(dev, 2), dev <= lim['arc_mm'], lim['arc_mm'], where=aw)
    # 6 robe clearance (capsule stand-ins sized to the V68 body plus cloth)
    mn = dict(hood=9., torso=9., skirt=9., hands=9.)
    worst = dict(mn)
    top = -9.
    for i in whole:
        p = lambda b: PL[i, IX[b]]
        Hd = DL[i, IX['Head']]
        hood = p('Head') + Hd @ np.array([0, .02, .075])
        dn = DL[i, IX['pelvis']] @ np.array([0, 0, -1.])
        for s in 'lr':
            tip = p(f'middle_03_{s}')
            fa = (p(f'lowerarm_{s}') * .55 + p(f'hand_{s}') * .45, p(f'hand_{s}'))
            hd = (p(f'hand_{s}'), tip)
            vals = dict(hood=min(segdist(*fa, hood, hood) - .048, segdist(*hd, hood, hood) - .035) - .145,
                        torso=min(segdist(*fa, p('spine_01'), p('spine_03')) - .048, segdist(*hd, p('spine_01'), p('spine_03')) - .030) - .135,
                        skirt=segdist(*hd, p('pelvis') + dn * .05, p('pelvis') + dn * .42) - .028 - .175)
            if s == 'l':
                vals['hands'] = segdist(*hd, p('hand_r'), p('middle_03_r')) - .05
            for k, v in vals.items():
                if v < mn[k]:
                    mn[k], worst[k] = v, int(t[i])
            top = max(top, float(p(f'hand_{s}')[2] - (p('Head')[2] + .11)))
    for k in mn:
        test(f'clearance_{k}_mm', round(mn[k] * 1000, 1), mn[k] * 1000 >= lim[f'{k}_mm'], lim[f'{k}_mm'])
        out[f'clearance_{k}_mm']['where'] = f'frame {worst[k]}'
    test('hands_below_hood_opening_mm', round(-top * 1000, 1), top <= 0, 0)
    kmax = max(float(hinge['knee_l'].max()), float(hinge['knee_r'].max()))
    test('knee_through_cloth_deg', round(kmax, 1), kmax <= lim['knee_cloth'], lim['knee_cloth'])
    # 7 readable outline at the effect frame
    i = (md['effect_frame'] - 1) * sub
    ious, vis = [], []
    for az in (35, 80):
        a, _ = silhouette(guard[0], az)
        b, v = silhouette(PL[i], az)
        ious.append(float((a & b).sum() / (a | b).sum()))
        vis.append(max(v))
    test('silhouette_change', round(min(ious), 3), min(ious) <= lim['silhouette_iou'], f"<= {lim['silhouette_iou']} overlap with guard")
    test('lead_hand_visible', round(max(vis), 2), max(vis) >= .5, '>= 0.5')
    # 8 balance: is the point the body pushes on between the planted feet?
    com = np.array([centre_of_mass({b: PL[k, IX[b]] for b in C.BONES}) for k in whole])
    acc = np.gradient(np.gradient(com[:, :2], axis=0), axis=0) * 900
    k = np.ones(5) / 5
    acc = np.column_stack([np.convolve(np.pad(acc[:, j], 2, mode='edge'), k, 'valid') for j in (0, 1)])
    zmp = com[:, :2] - acc * com[:, 2:3] / 9.81
    good = tot = 0
    for f in range(len(com)):
        pts = []
        for s in 'lr':
            if any(c['foot'] == f'foot_{s}' and c['start'] <= f + 1 <= c['end'] for c in md['contacts']):
                a, b = PL[f * sub, IX[f'foot_{s}']], PL[f * sub, IX[f'ball_leaf_{s}']]
                sd = np.array([-(b - a)[1], (b - a)[0], 0])
                sd = sd / max(np.linalg.norm(sd), 1e-9) * .05
                pts += [q[:2] for q in (a + sd - (b - a) * .25, a - sd - (b - a) * .25, b + sd, b - sd)]
        if pts:
            tot += 1
            good += hull_distance(zmp[f], np.array(pts)) <= .05
    share = good / max(tot, 1)
    test('balanced_share_of_frames', round(share, 2), share >= lim['balance_share'], lim['balance_share'], hard=False)
    # 9 brief
    if md['id'] in BRIEF_EVENTS:
        fr, evs = BRIEF_EVENTS[md['id']]
        got = {e['name']: e['frame'] for e in md['events']}
        bad = [f'{k}@{got.get(k)} not {v}' for k, v in evs.items() if got.get(k) != v] + ([f'{n} frames not {fr}'] if fr != n else [])
        test('brief_timing', bad or 'all match', not bad, 'frames in the brief')
        z = at('pelvis')[:, 2]
        at_f = lambda f: (f - 1) * sub
        yaw = np.unwrap(np.arctan2(D[:, IX['pelvis'], 1, 0], D[:, IX['pelvis'], 0, 0])) * 57.29578
        if md['id'] == 'E01_Splitstone':
            v = (z[0] - z[at_f(7)]) * 100
            test('brief_hip_sink_cm', round(v, 1), 6 <= v <= 9, '6-9')
            v = yaw[at_f(17)] - yaw[at_f(12)]
            test('brief_pelvis_turn_12_17_deg', round(v, 1), 15 <= v <= 25, '15-25')
        if md['id'] == 'E02_StoneWall':
            v = (z[0] - z[at_f(8)]) * 100
            test('brief_lower_cm', round(v, 1), 6 <= v <= 8, '7 +/- 1')
        if md['id'] == 'S02_MountainSpikes':
            v = [float(hinge[f'knee_{s}'][at_f(18)]) for s in 'lr']
            test('brief_knee_flex_deg', [round(x, 1) for x in v], all(35 <= x <= 50 for x in v), '35-50')
    return dict(checks=out, failures=fails, warnings=warns, passed=not fails)


def check_mesh(arm, body, act, md, solver, every=2):
    """Lowest skin point against the ground (or the platform top)."""
    sc = bpy.context.scene
    W = np.array(arm.matrix_world)
    lowest, where = 9., 0
    n = len(body.data.vertices)
    co = np.empty(n * 3, np.float32)
    for f in range(1, md['frame_end'] + 1, every):
        sc.frame_set(f)
        dg = bpy.context.evaluated_depsgraph_get()
        ev = body.evaluated_get(dg)
        me = ev.to_mesh()
        co = np.empty(len(me.vertices) * 3, np.float32)
        me.vertices.foreach_get('co', co)
        M = np.array(ev.matrix_world)
        p = co.reshape(-1, 3) @ M[:3, :3].T + M[:3, 3]
        ev.to_mesh_clear()
        if md['root_motion']['mode'] == 'carry':
            r = arm.pose.bones['root']
            R = np.array(r.matrix.to_3x3()) @ np.array(arm.data.bones['root'].matrix_local.to_3x3()).T
            o = W[:3, :3] @ np.array(r.matrix.translation) + W[:3, 3]
            p = (p - o) @ R + solver.P0['root']
        if p[:, 2].min() < lowest:
            lowest, where = float(p[:, 2].min()), f
    return round(max(0., -lowest) * 1000, 2), where


def run(arm, meta_dir, out_dir, mesh=True):
    """Check every Bend_ action. Writes qa_report.json and qa_report.md; returns the report."""
    t0 = time.time()
    solver, _ = solver_for(arm)
    bodies = body_only(arm)
    lib = {m.id: m for m in moves.library()}
    acts = sorted((a for a in bpy.data.actions if a.name.startswith('Bend_') and
                   os.path.exists(os.path.join(meta_dir, a.name + '.json'))), key=lambda a: a.name)
    rep = dict(blender=bpy.app.version_string, rig=dict(armature=arm.name, contract_problems=C.check(arm)), limits=LIMITS, actions={})
    hidden = [(o, o.hide_viewport) for o in bpy.data.objects if o.type == 'MESH']
    with Preview(arm) as p:
        for o, _ in hidden:
            o.hide_viewport = True
        first = next(a for a in acts if 'E01' in a.name) if any('E01' in a.name for a in acts) else acts[0]
        p.play(first)
        _, P, D = sample(arm, first, 1)
        guard = (P[0], D[0])
        kn, el = [], []
        at = lambda b: P[0][IX[b]]
        ang = lambda a, b, c: float(np.degrees(np.arccos(np.clip(unit(at(b) - at(a)) @ unit(at(c) - at(b)), -1, 1))))
        for s in 'lr':
            kn.append(round(ang(f'thigh_{s}', f'calf_{s}', f'foot_{s}'), 1))
            el.append(round(ang(f'upperarm_{s}', f'lowerarm_{s}', f'hand_{s}'), 1))
        st = float(at('ball_r')[1] - at('ball_l')[1])
        rep['guard'] = dict(knees_deg=kn, elbows_deg=el, left_foot_forward_m=round(st, 3),
                            ok=all(12 <= k <= 20.5 for k in kn) and all(65 <= e <= 100 for e in el) and .25 <= st <= .35)
        for a in acts:
            md = json.load(open(os.path.join(meta_dir, a.name + '.json')))
            p.play(a)
            for o, _ in hidden:
                o.hide_viewport = True
            r = check_action(arm, solver, a, md, guard, move=lib.get(md['id']))
            if mesh and bodies:
                bodies[0].hide_viewport = False
                pen, f = check_mesh(arm, bodies[0], a, md, solver)
                ok = pen <= LIMITS['penetration_mm']
                r['checks']['ground_penetration_mm'] = dict(value=pen, limit=LIMITS['penetration_mm'], ok=ok, where=f'frame {f}')
                if not ok:
                    r['failures'].append(f'ground_penetration_mm: {pen} at frame {f}')
                    r['passed'] = False
            rep['actions'][a.name] = r
            print(f"  {'PASS' if r['passed'] else 'FAIL'} {a.name}  " + '; '.join(r['failures'] + ['(warn) ' + w for w in r['warnings']]), flush=True)
        for o, h in hidden:
            o.hide_viewport = h
    mirror_test(arm, rep, acts)
    rep['passed'] = all(r['passed'] for r in rep['actions'].values()) and rep['guard']['ok'] and rep.get('mirror', {}).get('ok', True)
    rep['seconds'] = round(time.time() - t0, 1)
    return rep


def body_only(arm):
    return [o for o in C.body_meshes(arm) if not o.name.startswith(('PROXY_', 'LD_'))]


def mirror_test(arm, rep, acts):
    """The mirrored dodge must be the exact left / right reflection of the original."""
    n = {a.name: a for a in acts}
    a, b = n.get('Bend_S04_Dodge_v01'), n.get('Bend_S04_Dodge_Mirror_v01')
    if not (a and b):
        return
    with Preview(arm) as p:
        p.play(a)
        _, A, _ = sample(arm, a, 1)
        p.play(b)
        _, B, _ = sample(arm, b, 1)
    sw = [IX[x[:-1] + {'l': 'r', 'r': 'l'}[x[-1]]] if x[-2:] in ('_l', '_r') else IX[x] for x in C.BONES]
    e = float(np.linalg.norm(A * [-1, 1, 1] - B[:, sw], axis=-1).max() * 1000)
    rep['mirror'] = dict(max_error_mm=round(e, 3), limit_mm=3, ok=e <= 3)


def write(rep, out_dir):
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, 'qa_report.json'), 'w') as f:
        json.dump(rep, f, indent=1)
    L = ['# V68 bending moves: QA report', '',
         f"**{'PASS' if rep['passed'] else 'FAIL'}** in Blender {rep['blender']}, {len(rep['actions'])} actions, {rep['seconds']} s.", '']
    c = rep['rig']['contract_problems']
    L += ['Rig contract: ' + ('matches' if not c else '; '.join(c)) + '.', '']
    if 'untouched' in rep:
        u = rep['untouched']
        L += [f"Existing data (actions, NLA, bind pose, weights, shape keys, UVs): {'unchanged' if u['ok'] else 'CHANGED: ' + ', '.join(u['changed'])}"
              f" ({u['items']} items compared).", '']
    g = rep['guard']
    L += [f"Shared guard: knees {g['knees_deg']} deg, elbows {g['elbows_deg']} deg, left foot {g['left_foot_forward_m']} m ahead: {'ok' if g['ok'] else 'OUT OF RANGE'}.", '']
    if 'mirror' in rep:
        L += [f"Dodge mirror test: largest difference {rep['mirror']['max_error_mm']} mm: {'ok' if rep['mirror']['ok'] else 'FAIL'}.", '']
    cols = [('foot_slide_mm', 'Foot slide mm'), ('ground_penetration_mm', 'Below ground mm'), ('knee_range_deg', 'Knee deg'),
            ('elbow_range_deg', 'Elbow deg'), ('wrist_bend_deg', 'Wrist deg'), ('pop_limb_deg_frame2', 'Limb pop'),
            ('pop_trunk_deg_frame2', 'Trunk pop'), ('clearance_hood_mm', 'Hood gap mm'), ('clearance_torso_mm', 'Torso gap mm'),
            ('silhouette_change', 'Outline overlap'), ('balanced_share_of_frames', 'Balanced')]
    L += ['| Action | Result | ' + ' | '.join(c[1] for c in cols) + ' |', '|---|---|' + '---|' * len(cols)]
    for n, r in rep['actions'].items():
        v = lambda k: (lambda x: f'{x[0]:.0f} to {x[1]:.0f}' if isinstance(x, list) else x)(r['checks'].get(k, {}).get('value', '-'))
        L.append(f"| {n[5:]} | {'pass' if r['passed'] else '**FAIL**'} | " + ' | '.join(str(v(k)) for k, _ in cols) + ' |')
    L += ['', '## Failures and warnings', '']
    items = [f"- **{n}** {x}" for n, r in rep['actions'].items() for x in r['failures']] + \
            [f"- {n} (warning) {x}" for n, r in rep['actions'].items() for x in r['warnings']]
    L += items or ['None.']
    L += ['', 'Robe clearances use capsule stand-ins sized to the V68 body plus cloth. They are not a simulation of the Fit 1.4 robe, '
          'so re-check on the real robe after the merge.', '']
    with open(os.path.join(out_dir, 'qa_report.md'), 'w') as f:
        f.write('\n'.join(L))
