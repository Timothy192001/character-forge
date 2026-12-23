"""Turns a captured action into numbers and verdicts (numpy only; qa_capture.py does the recording in Blender).

Everything is measured on Blender's evaluated armature and meshes while the action plays, never on the numbers the
animation was authored with. On moving platforms (slab, column) the feet, the balance and the timing are measured
relative to the platform, which is what the soles are standing on ("support space").
"""
import numpy as np

import motion_quality as mq
from qa_limits import IDLE, base_name, limits_for, show, verdict
from ws_solver import SEGMENTS

X, Y, Z = np.eye(3)
BODY_R = {'hand': .045, 'fore': .042, 'thigh': .100, 'pelvis': .165, 'torso': .125, 'cloth': .020}
HOOD_C, HOOD_R = np.array([0., .012, .115]), np.array([.150, .170, .190])   # from the Head joint; includes cloth
FACE_CAMS = (-45, -20, 0, 20, 45)
SIL_CAMS = (-90, -45, 0, 45, 90)
THREAT_R = .06                                                    # radius of the shot a dodge has to clear


# ---------------------------------------------------------------- small maths

def unit(v):
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-12)


def rotvec_deg(m):
    c = np.clip((np.trace(m, axis1=-2, axis2=-1) - 1) / 2, -1, 1)
    a = np.arccos(c)
    v = np.stack([m[..., 2, 1] - m[..., 1, 2], m[..., 0, 2] - m[..., 2, 0], m[..., 1, 0] - m[..., 0, 1]], -1)
    return np.degrees(a)[..., None] * unit(v)


def seg_dist(a0, a1, b0, b1, n=9):
    """Smallest distance between segments, sampled along the first and exact along the second. Arrays (frames, 3)."""
    d = b1 - b0
    best = np.full(len(a0), np.inf)
    for t in np.linspace(0, 1, n):
        p = a0 + (a1 - a0) * t
        k = np.clip(((p - b0) * d).sum(-1) / np.maximum((d * d).sum(-1), 1e-9), 0, 1)
        best = np.minimum(best, np.linalg.norm(p - b0 - d * k[:, None], axis=-1))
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


def mass_centre(P):
    return sum(m * (P[a] + (P[b] - P[a]) * k) for a, b, m, k in SEGMENTS) / sum(m for *_, m, _ in SEGMENTS)


# ---------------------------------------------------------------- the clip and the result

class Clip:
    """A captured action with the views of it that the checks share."""

    def __init__(self, cap, meta, meshes, rest_P):
        self.meta, self.mesh, self.rest, self.cap = meta, meshes, rest_P, cap
        self.t, self.N = cap['t'], cap['N']
        sub = (len(self.t) - 1) // max(self.N - 1, 1)
        self.whole = np.arange(self.N) * sub                      # rows of the 120 Hz samples that are whole frames
        self.near = np.floor(self.t - .5).astype(int)             # whole frame (from 0) that each sample belongs to
        P, D = cap['P'], cap['D']
        R0 = D['root'] if meta['platform'] else np.tile(np.eye(3), (len(self.t), 1, 1))
        T0 = P['root'] - R0 @ rest_P['root'] if meta['platform'] else np.zeros((len(self.t), 3))
        self.R0, self.T0 = R0, T0
        self.P = {b: np.einsum('tji,tj->ti', R0, v - T0) for b, v in P.items()}       # support space, 120 Hz
        self.D = {b: np.einsum('tji,tjk->tik', R0, v) for b, v in D.items()}
        self.fP, self.fD = ({b: v[self.whole] for b, v in q.items()} for q in (self.P, self.D))     # whole frames
        self.wP, self.wD = ({b: v[self.whole] for b, v in q.items()} for q in (P, D))               # in the world
        self.body = [(co - T0[i]) @ R0[i] for co, i in zip(cap['body'], self.whole)]
        self.toward = ~mq.away(self.wD)                           # a spin may hide the face while the back is turned

    def rel(self, a, b):
        return np.einsum('tji,tjk->tik', self.D[a], self.D[b])

    def bend(self, a, b, c):
        P = self.P
        return np.degrees(np.arccos(np.clip((unit(P[b] - P[a]) * unit(P[c] - P[b])).sum(-1), -1, 1)))

    def per_frame(self, v, how=np.maximum, start=0.):
        """Collect 120 Hz values into the nearest whole frame."""
        out = np.full(self.N, float(start))
        how.at(out, self.near, v)
        return out


class Result:
    def __init__(self):
        self.value, self.at, self.why, self.per, self.info, self.notes = {}, {}, {}, {}, {}, []

    def put(self, name, value, frame=None, why=''):
        """The result of a check: worst value, its frame, and a few words on what exactly caused it."""
        self.value[name], self.at[name], self.why[name] = float(value), None if frame is None else int(frame), why

    def track(self, name, per, least=False, where=None, why=None):
        """Keep a per-frame curve; its largest (or smallest) entry, among the frames in where, is the result.

        why: the words for the cause, one entry per frame.
        """
        per = np.asarray(per, float)
        k = np.flatnonzero(where) if where is not None and where.any() else np.arange(len(per))
        i = k[int((np.argmin if least else np.argmax)(per[k]))]
        self.per[name] = per
        self.put(name, per[i], i + 1, why[i] if why is not None else '')


# ---------------------------------------------------------------- the checks

def feet(c, r):
    c.planted = {}
    hover, slides, skids = np.zeros(c.N), [], []
    for s in 'lr':
        ball, ank = c.P[f'ball_{s}'], c.P[f'foot_{s}']
        flat = np.degrees(np.arccos(np.clip(c.D[f'foot_{s}'][:, 2, 2], -1, 1))) < 1.5
        sole = np.einsum('tki,tij->tkj', c.cap['feet'][s] - c.T0[:, None], c.R0)
        low = sole[c.whole][..., 2].min(1)
        piv = np.zeros(len(c.t), bool)
        for a, b in c.meta['contacts'][s]['pivot']:
            piv |= (c.t >= a) & (c.t <= b)
        on, drift = np.zeros(len(c.t), bool), np.zeros(len(c.t))
        for a, b in c.meta['contacts'][s]['planted']:
            i = np.flatnonzero((c.t >= a) & (c.t <= b))
            on[i] = True
            drift[i] = np.linalg.norm(ball[i, :2] - ball[i[0], :2], axis=1)
            if not piv[i].any():                                  # the sole under the toes must stay put too
                patch = np.array([c.body[f-1][c.mesh.fore[s]][:, :2].mean(0) for f in range(a, b + 1)])
                w = c.whole[a-1:b]
                drift[w] = np.maximum(drift[w], np.linalg.norm(patch - patch[0], axis=1))
            g = i[flat[i]]
            for g in np.split(g, np.flatnonzero(np.diff(g) > 1) + 1):
                if len(g) and not piv[g].any():                   # and while flat, the heel may not slip either
                    drift[g] = np.maximum(drift[g], np.linalg.norm(ank[g, :2] - ank[g[0], :2], axis=1))
            hover[a-1:b] = np.maximum(hover[a-1:b], low[a-1:b])
        c.planted[s] = on[c.whole]
        r.per[f'planted_{s}'] = c.planted[s].astype(float)
        r.per[f'foot_slide_{s}_mm'] = c.per_frame(drift) * 1000
        slides.append(r.per[f'foot_slide_{s}_mm'])
        skids.append(c.per_frame(mq.skim(sole, on)) * 1000)
    for k, v in (('foot_slide_mm', slides), ('skid_mm', skids)):
        r.track(k, np.maximum(*v), why=np.where(v[0] >= v[1], 'left foot', 'right foot'))
    # the world floor counts on moving platforms too: a slab that tilts near the ground takes a foot through it
    support, floor = (c.per_frame(np.maximum(-v, 0)) * 1000 for v in c.cap['low'].T)
    r.track('ground_penetration_mm', np.maximum(support, floor),
            why=np.where(floor > support, 'through the world floor', 'through the platform') if c.meta['platform'] else None)
    r.track('foot_hover_mm', hover * 1000)


def joints(c, r):
    """Degrees. Every row: (values at 120 Hz, lowest and highest allowed)."""
    checks = {}
    for s, sg in (('l', 1), ('r', -1)):
        knee, v = c.bend(f'thigh_{s}', f'calf_{s}', f'foot_{s}'), rotvec_deg(c.rel(f'thigh_{s}', f'calf_{s}'))
        checks[f'knee_{s} bend'] = (np.where(v[:, 0] < -8, -knee, knee), 0, 145)
        checks[f'knee_{s} sideways'] = (np.linalg.norm(v[:, 1:], axis=1), 0, 8)
        checks[f'elbow_{s} bend'] = (c.bend(f'upperarm_{s}', f'lowerarm_{s}', f'hand_{s}'), 0, 150)
        along = unit(c.rest[f'hand_{s}'] - c.rest[f'lowerarm_{s}'])
        fd = np.einsum('tij,j->ti', c.rel(f'upperarm_{s}', f'lowerarm_{s}'), along)
        checks[f'elbow_{s} backwards'] = (np.degrees(np.arcsin(np.clip(fd[:, 1], -1, 1))), -91, 12)
        w = np.einsum('tij,j->ti', c.rel(f'lowerarm_{s}', f'hand_{s}'), along)
        checks[f'wrist_{s} bend'] = (np.degrees(np.arccos(np.clip(w @ along, -1, 1))), 0, 75)
        th = np.einsum('tij,j->ti', c.rel('pelvis', f'thigh_{s}'), unit(c.rest[f'calf_{s}'] - c.rest[f'thigh_{s}']))
        checks[f'hip_{s} flexion'] = (np.degrees(np.arctan2(-th[:, 1], -th[:, 2])), -35, 120)
        checks[f'hip_{s} spread'] = (np.degrees(np.arcsin(np.clip(sg * th[:, 0], -1, 1))), -30, 55)
        an = np.einsum('tij,j->ti', c.rel(f'calf_{s}', f'foot_{s}'), -Y)
        checks[f'ankle_{s} flexion'] = (np.degrees(np.arctan2(an[:, 2], -an[:, 1])), -55, 42)
        ua = np.einsum('tij,j->ti', c.rel('spine_03', f'upperarm_{s}'), sg * X)
        checks[f'shoulder_{s} raise'] = (np.degrees(np.arcsin(np.clip(ua[:, 2], -1, 1))), -90, 45)
        checks[f'shoulder_{s} behind'] = (np.degrees(np.arcsin(np.clip(ua[:, 1], -1, 1))), -91, 50)
    v = rotvec_deg(c.rel('pelvis', 'spine_03'))
    checks['spine twist'], checks['spine bend'] = (np.abs(v[:, 2]), 0, 50), (np.linalg.norm(v[:, :2], axis=1), 0, 40)
    v = rotvec_deg(c.rel('spine_03', 'Head'))
    checks['neck turn'], checks['neck bend'] = (np.abs(v[:, 2]), 0, 82), (np.linalg.norm(v[:, :2], axis=1), 0, 50)
    count, names, worst = np.zeros(c.N), {}, (0., None, '')
    for n, (a, lo, hi) in checks.items():
        out = (a < lo - .01) | (a > hi + .01)
        if out.any():
            count += c.per_frame(out.astype(float), np.add)
            for f in sorted({int(x) for x in c.near[out]}):
                names.setdefault(str(f + 1), []).append(n)
            over = np.maximum(lo - a, a - hi)
            i = int(np.argmax(over))
            r.notes.append(f'{n} reaches {a[i]:.0f}° at frame {c.t[i]:.1f} (allowed {lo} to {hi}°)')
            worst = max(worst, (float(over[i]), int(c.near[i]) + 1, r.notes[-1].split(' at frame')[0]))
    r.per['joint_violations'] = count
    r.put('joint_violations', count.sum(), *worst[1:])
    r.info['joints_over_limit_by_frame'] = names
    r.info['joint_ranges_deg'] = {n: [round(float(a.min()), 1), round(float(a.max()), 1)] for n, (a, _, _) in checks.items()}
    r.track('knee_flex_deg', c.per_frame(np.maximum(np.abs(checks['knee_l bend'][0]), np.abs(checks['knee_r bend'][0]))))


def pops(c, r):
    """Jump in angular speed from one frame to the next, over all joints."""
    per, who = np.zeros(c.N), [''] * c.N
    for b, p in c.cap['parents'].items():
        if not p or 'leaf' in b:
            continue
        q = c.rel(p, b)[c.whole]
        w = rotvec_deg(np.einsum('tij,tkj->tik', q[1:], q[:-1]))
        j = np.pad(np.linalg.norm(np.diff(w, axis=0), axis=1), 1) if c.N > 2 else np.zeros(c.N)
        who = [b if x > y else w for x, y, w in zip(j, per, who)]
        per = np.maximum(per, j)
    r.track('pop_deg', per, why=who)


def balance(c, r):
    """Zero-moment point (where the body really pushes on the floor) against the planted soles."""
    com = mass_centre(c.wP)
    pad = np.concatenate([np.repeat(com[:1], 5, 0), com, np.repeat(com[-1:], 5, 0)])
    k = np.array([1, 2, 3, 2, 1]) / 9.
    sm = np.stack([np.convolve(pad[:, i], k, 'valid') for i in range(3)], 1)
    acc = (sm[2:] - 2 * sm[1:-1] + sm[:-2])[2:-2] * 900
    gap = np.zeros(c.N)
    local = mass_centre(c.fP)
    for f, i in enumerate(c.whole):
        g = c.R0[i].T @ (acc[f] + np.array([0, 0, 9.81]))
        z = local[f, :2] - g[:2] / max(g[2], 2.) * local[f, 2]
        soles = [c.body[f][c.mesh.foot[s] & (c.body[f][:, 2] < .022)][:, :2] for s in 'lr' if c.planted[s][f]]
        gap[f] = hull_gap(z, np.concatenate(soles)) if soles else 0
    r.track('balance_mm', gap * 1000)
    apart = np.linalg.norm(local[:, None] - local[None], axis=-1)
    r.put('com_shift_mm', apart.max() * 1000, np.unravel_index(apart.argmax(), apart.shape)[1] + 1)
    height = 100 * local[:, 2] / mass_centre(c.rest)[2]
    r.track('com_low_pct', height, least=True)
    r.info['com_side_forward_mm'] = [round(float(x) * 1000, 1) for x in np.ptp(local, axis=0)[:2]]
    r.info['com_low_pct'] = round(r.value['com_low_pct'], 1)


def torso(c, r):
    hips, chest = mq.yaw(c.wD, 'pelvis'), mq.yaw(c.wD, 'spine_03')
    r.track('hip_chest_deg', np.abs(chest - hips))
    r.per['chest_yaw_deg'], r.per['hips_yaw_deg'] = chest, hips
    r.put('chest_turn_deg', np.ptp(chest), int(np.argmax(np.abs(chest - chest[0]))) + 1)
    r.info['hips_turn_deg'], r.info['chest_turn_deg'] = round(float(np.ptp(hips)), 1), round(float(np.ptp(chest)), 1)
    first, n = mq.run_of(~c.toward)
    r.put('turned_away_frames', n, first + 1 if n else None)


def robe(c, r):
    """Gaps to the robe as simple shapes on the bones, so that it also works before the real robe is fitted."""
    q, H, R, N = c.wP, c.wD['Head'], BODY_R, c.N
    hood = skirt = body = np.full(N, 9.)
    for s in 'lr':
        elbow, wrist = q[f'lowerarm_{s}'], q[f'hand_{s}']
        tip = q[f'middle_01_{s}'] + (q[f'middle_01_{s}'] - wrist) * .75
        for a, b, rad in ((elbow, wrist, R['fore']), (wrist, tip, R['hand'])):
            for k in np.linspace(.15, 1, 8):
                p = np.einsum('tji,tj->ti', H, a + (b - a) * k - q['Head']) - HOOD_C
                n = np.linalg.norm(p / HOOD_R, axis=1)
                hood = np.minimum(hood, np.linalg.norm(p, axis=1) * (1 - 1 / np.maximum(n, 1e-6)) - rad)
            for o in 'lr':
                skirt = np.minimum(skirt, seg_dist(a, b, q[f'thigh_{o}'], q[f'calf_{o}']) - rad - R['thigh'] - R['cloth'])
            skirt = np.minimum(skirt, seg_dist(a, b, q['pelvis'], q['spine_01']) - rad - R['pelvis'] - R['cloth'])
            body = np.minimum(body, seg_dist(a, b, q['spine_02'], q['neck_01']) - rad - R['torso'] - R['cloth'])
    pair = lambda s: [(q[f'lowerarm_{s}'], q[f'hand_{s}'], R['fore']), (q[f'hand_{s}'], q[f'middle_02_{s}'], R['hand'] - .008)]
    arms = np.min([seg_dist(a, b, d, e) - x - y for a, b, x in pair('l') for d, e, y in pair('r')], axis=0)
    for n, v in (('hood_margin_mm', hood), ('skirt_margin_mm', skirt), ('torso_margin_mm', body), ('arms_margin_mm', arms)):
        r.track(n, v * 1000, least=True)
    eye = q['Head'] + np.einsum('tij,j->ti', H, np.array([0, -.094, .105]))
    r.track('hand_below_eyes_mm', 1000 * np.min([eye[:, 2] - q[f'hand_{s}'][:, 2] for s in 'lr'], axis=0), least=True)
    r.track('hem_span_mm', 1000 * np.linalg.norm(q['foot_l'] - q['foot_r'], axis=1))
    if c.meta['gaze_target'] is not None:
        d = np.einsum('tji,tj->ti', H, unit(np.array(c.meta['gaze_target']) - eye))
        r.track('eye_angle_deg', np.degrees(np.arccos(np.clip(-d[:, 1], -1, 1))), where=c.toward)


def skin(c, r):
    """Arms and legs against the rest of the body, on the real skin (see qa_skin.py)."""
    r.info['meshes'] = c.mesh.names
    r.info['not_measured'] = c.mesh.skin.not_measured()
    for k in c.cap['gaps'][0]:
        per, who = np.full(c.N, np.inf), [''] * c.N
        for f, pose in zip(c.near[::2], c.cap['gaps']):           # half frames
            if pose[k][0] < per[f]:
                per[f], who[f] = pose[k]
        r.track(k, per, least=True, why=who)


def outline(c, r):
    if 'face' in c.cap:
        face = c.cap['face']
        front = face[:, [abs(a) <= 20 for a in FACE_CAMS]].mean(1)
        r.track('face_visible_pct', front, least=True, where=c.toward)
        r.info['face_visible_by_camera_pct'] = {f'{a:+d}°': [round(float(face[:, j].min()), 1), round(float(face[:, j].mean()), 1)]
                                                for j, a in enumerate(FACE_CAMS)}
        if c.mesh.garments:
            if all(o.name.startswith('STANDIN_') for o in c.mesh.garments):
                r.info['not_measured']['garment_exposure_pct'] = 'not judged (preview robe)'
            else:
                r.track('garment_exposure_pct', c.cap['exposed'])
    sil = {f: silhouette(c.cap['body'][f-1], c.mesh.arms) for f in c.meta['hero_frames']}
    if sil:
        best = {f: max(v.values()) for f, v in sil.items()}
        f = min(best, key=best.get)
        r.put('silhouette_pct', best[f], f)
        r.info['silhouette_by_camera_pct'] = {str(f): v for f, v in sil.items()}


def silhouette(body, arms, cell=.02):
    """Percent of the arm outline that falls outside the rest of the body, per camera angle."""
    out = {}
    for az in SIL_CAMS:
        a = np.radians(az)
        side = np.array([np.cos(a), np.sin(a), 0])
        grid = lambda v: {tuple(q) for q in np.floor(np.column_stack([v @ side, v[:, 2]]) / cell).astype(int)}
        trunk, rows, fill = grid(body[~arms]), {}, set()
        for x, z in trunk:
            rows.setdefault(z, []).append(x)
        for z, xs in rows.items():                                # close gaps between vertices, row by row
            xs.sort()
            for p, q in zip(xs, xs[1:]):
                fill.update((x, z) for x in range(p, q + 1) if q - p < 8)
        arm = grid(body[arms])
        out[f'{az:+d}°'] = round(100 * len(arm - fill - trunk) / max(len(arm), 1), 1)
    return out


def dodge(c, r):
    """How far the body is past the edge of a chest-high shot straight at the guard; negative = still in its way."""
    ev = c.meta['events']
    at = {e['name']: e['frame'] for e in ev}
    if not base_name(c.meta).startswith('Dodge') and not any(e.get('cue') in ('apex', 'clear') for e in ev):
        return None
    z = c.rest['spine_03'][2] - .05
    lane = np.full(c.N, 1000.)
    for f, co in enumerate(c.cap['body']):
        band = co[(np.abs(co[:, 2] - z) < THREAT_R) & ~c.mesh.arms, 0]
        if len(band):
            lane[f] = 1000 * (max(band.min(), -band.max()) - THREAT_R)
    r.per['dodge_clearance_mm'] = lane
    r.info['dodge_lane'] = f'{THREAT_R * 2000:.0f} mm wide shot, straight at the guard, {z:.2f} m high'
    clear = [e['frame'] for e in ev if e.get('cue') == 'apex' or e['name'] == 'DODGE_APEX']
    if {'EVADE_ON', 'EVADE_OFF'} <= at.keys():
        clear += range(at['EVADE_ON'] + 1, at['EVADE_OFF'] + 1)
    f = min(clear or [int(np.argmax(lane)) + 1], key=lambda f: lane[f-1])    # says nothing about it: take its best frame
    r.put('dodge_clearance_mm', lane[f-1], f)
    return lane


def timing(c, r, lane):
    """Effect cues, whip order, standstills and the way home."""
    ev, track = c.meta['events'], c.wP['root']
    cues, whips = [], []
    for e in ev:
        if 'cue' in e:
            m = mq.cue_time(c.fP, c.fD, e, track, lane)
            cues.append({'event': e['name'], 'cue': e['cue'], 'frame': e['frame'], 'measured': None if m is None else round(m, 2),
                         'error': 99. if m is None else round(abs(m - e['frame']), 2)})
        if 'strike' in e:
            whips.append(mq.whip(c.fP, c.fD, e))
    r.info['cues'], r.info['whip'] = cues, whips
    r.put('cues', len(cues))
    r.put('strikes', len(whips))
    if cues:
        w = max(cues, key=lambda x: x['error'])
        r.put('cue_error_frames', w['error'], w['frame'], w['event'] + (' never happens' if w['measured'] is None else
                                                                       f" really happens at frame {w['measured']:.1f}"))
    if whips:
        w = max(whips, key=lambda x: len(x['faults']))
        at = {e['name']: e['frame'] for e in ev}
        r.put('whip_faults', sum(len(x['faults']) for x in whips), at[w['event']] if w['faults'] else None,
              '; '.join(f"{x['event']}: {fault}" for x in whips for fault in x['faults']))
    if ev:
        first, n = mq.run_of(mq.still(c.fD)[ev[0]['frame'] - 1:ev[-1]['frame'] - 1])
        r.put('stall_frames', n, first + ev[0]['frame'] if n else None)
    mm, deg, speed = mq.recovery(c.wP, c.wD, track[-1] - track[0])
    for n, v in (('recovery_mm', mm), ('recovery_deg', deg), ('end_speed_mm', speed)):
        r.put(n, v, c.N)
    if c.meta['code'] == IDLE:
        r.put('loop_jump_mm', 1000 * max(np.linalg.norm((v[1] - v[0]) - (v[-1] - v[-2])) for v in c.wP.values()), c.N)


def detect_contacts(cap, meshes):
    """Planted and pivoting ranges for an action that says nothing about its feet."""
    whole, out = np.arange(cap['N']) * ((len(cap['t']) - 1) // max(cap['N'] - 1, 1)), {}
    for s in 'lr':
        low = np.array([b[meshes.fore[s], 2].min() for b in cap['body']])
        planted = mq.contacts_from_motion(low, cap['P'][f'ball_{s}'][whole])
        turning = np.abs(np.diff(mq.yaw({'foot': cap['D'][f'foot_{s}'][whole]}, 'foot'))) > .8      # degrees per frame
        out[s] = {'planted': planted, 'pivot': [[i + 1, j + 1] for i, j in mq.runs_of(turning)]}
    return out


def measure(cap, meta, meshes, rest_P, gate_garment=False):
    """Run every check. Returns the action's part of report.json (see qa_report.py)."""
    if meta['contacts'] is None:
        meta['contacts'] = detect_contacts(cap, meshes)
    c, r = Clip(cap, meta, meshes, rest_P), Result()
    for check in (feet, joints, pops, balance, torso, robe, skin, outline):
        check(c, r)
    timing(c, r, dodge(c, r))
    rows = {}
    for k, q in limits_for(meta, gate_garment).items():
        if k in r.value:
            v = r.value[k]
            rows[k] = {'value': round(v, 2), 'limit': q.limit, 'rule': q.rule, 'unit': q.unit, 'gate': q.gate,
                       'pass': verdict(q, v), 'frame': r.at[k], 'label': q.label, 'why': r.why[k]}
    problems = [f"{x['label']}: {show(x['value'], x['unit'])}" + (f" at frame {x['frame']}" if x['frame'] else '')
                + (f", {x['why']}" if x['why'] else '')
                + f" (limit: {'at most' if x['rule'] == 'max' else 'at least'} {show(x['limit'], x['unit'])})"
                for x in rows.values() if x['gate'] and not x['pass']]
    return {'action': meta['action'], 'code': meta['code'], 'title': meta['title'], 'frames': c.N, 'fps': 30,
            'contacts': 'detected from the motion' if meta.get('detected') else 'declared by the action',
            'pass': not problems, 'problems': problems, 'metrics': rows, 'info': r.info, 'notes': r.notes,
            'events': [{'name': e['name'], 'frame': e['frame']} for e in meta['events']],
            'per_frame': {k: [round(float(x), 2) for x in v] for k, v in r.per.items()}}
