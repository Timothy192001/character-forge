"""Whole-body pose solver (numpy only).

A move is described with physical controls: where each foot is planted, how much weight is on it, how far the
hips sink, how pelvis / chest are turned, and where the hands are relative to the chest. This turns those into
65 bone rotations:

  * `weight` and `lean` say where the feet press on the ground. The centre of mass then follows the path physics
    allows for that pressure (balance_path), and the pelvis is placed so the whole body has that centre of mass:
    weight shifts move everything, reaching arms make the hips counter-shift, riders lean into acceleration;
  * planted feet are locked at the ball of the foot; heels roll around it; knees are true hinges;
  * elbows are true hinges, the forearm takes half of the hand's twist, and wrists are clamped to human range.

Stage axes for authoring: (lat, fwd, up) = (character's left, forward, up) = world (+X, -Y, +Z), metres.
Angles in degrees: yaw + turns left, pitch + leans forward, roll + leans to the character's left.
"""
import numpy as np

from ws_channels import FPS

X, Y, Z = np.eye(3)
G = 9.81
FINGERS = ('thumb', 'index', 'middle', 'ring', 'pinky')
SIDES = (('l', 1.), ('r', -1.))

# (proximal joint, distal joint, share of body mass, centre along the segment) - de Leva 1996, male
SEGMENTS = [('pelvis', 'spine_01', .112, .3), ('spine_01', 'spine_03', .163, .5), ('spine_03', 'neck_01', .160, .5),
            ('neck_01', 'Head', .069, 1.7)]
for _s in 'lr':
    SEGMENTS += [(f'upperarm_{_s}', f'lowerarm_{_s}', .0271, .577), (f'lowerarm_{_s}', f'hand_{_s}', .0162, .457),
                 (f'hand_{_s}', f'middle_01_{_s}', .0061, .8), (f'thigh_{_s}', f'calf_{_s}', .1416, .41),
                 (f'calf_{_s}', f'foot_{_s}', .0433, .446), (f'foot_{_s}', f'ball_{_s}', .0137, .5)]


def unit(v):
    v = np.asarray(v, float)
    return v / max(float(np.linalg.norm(v)), 1e-12)


def rot(axis, deg):
    x, y, z = unit(axis)
    a = np.radians(deg)
    c, s, t = np.cos(a), np.sin(a), 1 - np.cos(a)
    return np.array([[t*x*x + c, t*x*y - s*z, t*x*z + s*y], [t*x*y + s*z, t*y*y + c, t*y*z - s*x],
                     [t*x*z - s*y, t*y*z + s*x, t*z*z + c]])


def rotvec(m):
    """Rotation matrix -> axis * angle (radians), safe up to 180 degrees."""
    c = np.clip((np.trace(m) - 1) / 2, -1, 1)
    a = np.arccos(c)
    v = np.array([m[2, 1] - m[1, 2], m[0, 2] - m[2, 0], m[1, 0] - m[0, 1]])
    if a < 1e-8:
        return v / 2
    if a > np.pi - 1e-4:
        w, e = np.linalg.eigh((m + m.T) / 2)
        ax = e[:, -1]
        return ax * a * (1 if ax @ v >= 0 else -1)
    return v / (2 * np.sin(a)) * a


def part(m, f):
    """Fraction f of a rotation."""
    v = rotvec(m)
    a = np.linalg.norm(v)
    return np.eye(3) if a < 1e-9 else rot(v, np.degrees(a) * f)


def mix(a, b, f):
    return a @ part(a.T @ b, f)


def ypr(v):
    return rot(Z, v[0]) @ rot(X, v[1]) @ rot(Y, v[2])


def swing_twist(m, axis):
    """m = swing @ twist, with the twist about axis. Returns (swing, twist in degrees)."""
    v = rotvec(m)
    a = np.linalg.norm(v)
    q0, qv = np.cos(a / 2), np.sin(a / 2) * (v / a if a > 1e-9 else v)
    t = (np.degrees(2 * np.arctan2(qv @ axis, q0)) + 180) % 360 - 180
    return m @ rot(axis, t).T, t


def stage(v):
    return np.array([v[0], -v[1], v[2]], float)


def hinge_frame(d, h):
    d = unit(d)
    h = unit(h - d * (h @ d))
    return np.column_stack([d, h, np.cross(d, h)])


def two_bone(a, target, l1, l2, pole, min_bend, max_bend):
    """Middle joint and reachable end of a two-bone limb bending towards pole."""
    d = target - a
    r = np.linalg.norm(d)
    u = d / max(r, 1e-9)
    reach = lambda deg: np.sqrt(l1*l1 + l2*l2 + 2*l1*l2*np.cos(np.radians(deg)))
    r = float(np.clip(r, reach(max_bend), reach(min_bend)))
    p = pole - u * (pole @ u)
    if np.linalg.norm(p) < 1e-6:
        p = np.cross(u, X)
    p = unit(p)
    k = (l1*l1 - l2*l2 + r*r) / (2 * r)
    return a + u * k + p * np.sqrt(max(l1*l1 - k*k, 0.)), a + u * r


class Solver:
    def __init__(self, P0, parent):
        self.P0 = {b: np.asarray(v, float) for b, v in P0.items()}
        self.parent = parent
        self.off = {b: self.P0[b] - (self.P0[p] if p else 0) for b, p in parent.items()}
        P = self.P0
        n = lambda a, b: float(np.linalg.norm(P[a] - P[b]))
        self.thigh, self.calf = n('thigh_l', 'calf_l'), n('calf_l', 'foot_l')
        self.upper, self.fore = n('upperarm_l', 'lowerarm_l'), n('lowerarm_l', 'hand_l')
        self.mid_sh = (P['upperarm_l'] + P['upperarm_r']) / 2
        self.stand = P['pelvis'][2]
        self.fing = {}
        for s, sg in SIDES:
            for f in FINGERS:
                d = unit(P[f'{f}_03_{s}'] - P[f'{f}_01_{s}'])
                ax = np.cross(d, -Z)                              # rest palm faces down
                if f == 'thumb':                                  # the thumb folds across the palm
                    ax = np.cross(d, unit(P[f'ring_01_{s}'] + np.array([0, 0, -.045]) - P[f'thumb_01_{s}']))
                self.fing[f, s] = unit(ax)
        self._twist = {}

    # ---- forward kinematics
    def fk(self, D, pelvis):
        P = {'root': self.P0['root'], 'pelvis': pelvis}
        for b, p in self.parent.items():
            if b not in P:
                P[b] = P[p] + D[p] @ self.off[b]
        return P

    @staticmethod
    def com(P):
        t = sum(m for *_, m, _ in SEGMENTS)
        return sum(m * (P[a] + (P[b] - P[a]) * k) for a, b, m, k in SEGMENTS) / t

    # ---- limbs
    def leg(self, D, P, c, s, sg):
        x, y, lift, yaw, pitch, toe = c['foot' + s.upper()]
        P0 = self.P0
        Ry = rot(Z, yaw)
        F = Ry @ rot(X, pitch)                                    # pitch + = heel up, toes down
        ball = np.array([x, -y, P0[f'ball_{s}'][2] + lift])
        ankle = ball - F @ self.off[f'ball_{s}']
        hip = P[f'thigh_{s}']
        fwd = Ry @ -Y
        pf = D['pelvis'] @ -Y
        pole = unit(unit([fwd[0], fwd[1], 0]) * .75 + unit([pf[0], pf[1], 0]) * .25 + sg * X * .06)
        knee, end = two_bone(hip, ankle, self.thigh, self.calf, pole, 3., 140.)
        u, w = unit(knee - hip), unit(end - knee)
        h = np.cross(u, w)                                        # knee hinge, kept on the character's left
        h = h if np.linalg.norm(h) > 1e-6 else np.cross(pole, u)
        side = D['pelvis'] @ X
        h = unit(h) if h @ side >= 0 else -unit(h)
        rest = lambda a, b: unit(P0[f'{b}_{s}'] - P0[f'{a}_{s}'])
        D[f'thigh_{s}'] = hinge_frame(u, h) @ hinge_frame(rest('thigh', 'calf'), X).T
        D[f'calf_{s}'] = hinge_frame(w, h) @ hinge_frame(rest('calf', 'foot'), X).T
        D[f'foot_{s}'] = F
        D[f'ball_{s}'] = D[f'ball_leaf_{s}'] = Ry @ rot(X, toe)   # toes stay flat while the heel rolls
        return np.linalg.norm(ankle - end)

    def arm(self, D, P, c, s, sg):
        P0, S = self.P0, s.upper()
        C = D['spine_03']
        tgt = P['_sh'] + C @ stage(c['hand' + S])
        # collarbone follows the hand a little: up, forward or back
        cl = P['spine_03'] + C @ self.off[f'clavicle_{s}']
        sh = cl + C @ self.off[f'upperarm_{s}']
        want = C.T @ unit(tgt - sh)
        up = np.clip(want[2] + .15, -.12, 1) * 17
        fw = np.clip(-want[1] - .35, -.8, .8) * 16
        D[f'clavicle_{s}'] = C @ rot(Z, -sg * fw) @ rot(Y, -sg * up)
        sh = cl + D[f'clavicle_{s}'] @ self.off[f'upperarm_{s}']
        e = np.radians(c['elbow' + S][0])                         # 0 = elbow hangs down, 90 = straight out
        back = .30 + .8 * max(-want[2], 0) ** 2                  # a hanging arm bends backwards, never ambiguously
        pole = C @ np.array([sg * np.sin(e), back, -np.cos(e)])
        elb, wr = two_bone(sh, tgt, self.upper, self.fore, pole, 12., 142.)
        u, w = unit(elb - sh), unit(wr - elb)
        h = unit(np.cross(u, w))
        h0 = -sg * Z
        rest = lambda a, b: unit(P0[f'{b}_{s}'] - P0[f'{a}_{s}'])
        D[f'upperarm_{s}'] = hinge_frame(u, h) @ hinge_frame(rest('upperarm', 'lowerarm'), h0).T
        f0 = rest('lowerarm', 'hand')
        fore = hinge_frame(w, h) @ hinge_frame(f0, h0).T
        # hand from "fingers point this way, palm faces that way", both in chest space
        fd, pn = C @ stage(c['point' + S]), C @ stage(c['palm' + S])
        H = hinge_frame(fd, pn) @ hinge_frame(sg * X, -Z).T
        sw, tw = swing_twist(fore.T @ H, f0)
        last = self._twist.get(s, 0.)                             # stay on the same side of the 180 degree seam
        tw += 360 * round((last - tw) / 360)
        self._twist[s] = tw
        v = rotvec(sw)
        a = np.degrees(np.linalg.norm(v))
        lim = 62.
        if a > lim * .6:                                          # soft wrist limit
            k = lim * .6
            sw = rot(v, k + (lim - k) * np.tanh((a - k) / (lim - k)))
        tw = 95 * np.tanh(tw / 95)
        D[f'lowerarm_{s}'] = fore @ rot(f0, tw * .5)
        D[f'hand_{s}'] = fore @ sw @ rot(f0, tw)
        curl, spread = c['curl' + S][0], c['spread' + S][0]
        for i, f in enumerate(FINGERS):
            ax = self.fing[f, s]
            sp = 0 if f == 'thumb' else sg * (i - 2.5) * -5. * spread
            B = D[f'hand_{s}'] @ rot(-Z, sp)
            seg = (22, 40, 48) if f == 'thumb' else (68 + 3 * i, 92, 58)
            t, k = 0., (.8 * curl if f == 'thumb' else np.clip(curl + .035 * (i - 2), 0, 1.0))
            for j, b in enumerate(('01', '02', '03')):
                t += seg[j] * k
                D[f'{f}_{b}_{s}'] = B @ rot(ax, t)
            D[f'{f}_04_leaf_{s}'] = D[f'{f}_03_{s}']
        return np.linalg.norm(tgt - wr)

    # ---- one pose
    def pose(self, c, pel):
        D = {'root': np.eye(3), 'pelvis': ypr(c['pelvis'])}
        Cst = ypr(c['chest'])
        D['spine_01'] = mix(D['pelvis'], Cst, .28)
        D['spine_02'] = mix(D['pelvis'], Cst, .64)
        D['spine_03'] = Cst
        P = {'pelvis': pel}
        for b in ('spine_01', 'spine_02', 'spine_03', 'thigh_l', 'thigh_r'):
            p = self.parent[b]
            P[b] = P[p] + D[p] @ self.off[b]
        P['_sh'] = P['spine_03'] + Cst @ (self.mid_sh - self.P0['spine_03'])
        # head and eyes: the head covers most of the turn to the target, the eyes the rest
        head0 = P['spine_03'] + Cst @ (self.P0['Head'] - self.P0['spine_03'])
        to = stage(c['look']) - head0
        yaw = np.degrees(np.arctan2(to[0], -to[1]))
        pit = -np.degrees(np.arctan2(to[2] - .11, np.hypot(to[0], to[1])))
        rel = (yaw - c['chest'][0] + 180) % 360 - 180
        rel = 74 * np.tanh(rel * .92 / 74)
        H = ypr((c['chest'][0] + rel, pit * .85 + c['nod'][0], c['chest'][2] * .30))
        D['neck_01'], D['Head'] = mix(Cst, H, .45), H
        self.head_target = to
        short = max(self.leg(D, P, c, s, sg) for s, sg in SIDES)
        for s, sg in SIDES:
            self.arm(D, P, c, s, sg)
        return D, self.fk(D, pel), short

    def solve(self, c, goal, pel_z):
        """goal: wanted centre-of-mass XY. Returns (D, P) in platform space."""
        pel = getattr(self, '_pel', None)
        pel = np.array([goal[0], goal[1], pel_z]) if pel is None else np.array([pel[0], pel[1], pel_z])
        for _ in range(12):
            D, P, short = self.pose(c, pel)
            err = goal - self.com(P)[:2]
            if np.abs(err).max() < 1e-5:
                break
            pel = pel + np.array([err[0], err[1], 0]) * .95
        self._pel = pel
        return D, P, short

    def hip_height(self, c, pel_xy, want, min_knee=9.):
        """Highest pelvis that keeps both knees softly bent, never above the authored height."""
        lim = [want]
        D = ypr(c['pelvis'])
        L = np.sqrt(self.thigh**2 + self.calf**2 + 2*self.thigh*self.calf*np.cos(np.radians(min_knee)))
        for s, sg in SIDES:
            x, y, lift, yaw, pitch, _ = c['foot' + s.upper()]
            F = rot(Z, yaw) @ rot(X, pitch)
            ank = np.array([x, -y, self.P0[f'ball_{s}'][2] + lift]) - F @ self.off[f'ball_{s}']
            hip = D @ self.off[f'thigh_{s}'] + np.array([*pel_xy, 0])
            h2 = L*L - (hip[0] - ank[0])**2 - (hip[1] - ank[1])**2
            lim.append(ank[2] + np.sqrt(max(h2, .01)) - hip[2])
        k = .008
        return -k * float(np.logaddexp.reduce(-np.array(lim) / k))


def smooth(a, sigma):
    a = np.asarray(a, float)
    n = int(4 * sigma) + 1
    d = np.arange(-n, n + 1)
    k = np.exp(-.5 * (d / sigma) ** 2)
    k /= k.sum()
    pad = np.concatenate([np.repeat(a[:1], n, 0), a, np.repeat(a[-1:], n, 0)])
    return np.apply_along_axis(lambda q: np.convolve(q, k, 'valid'), 0, pad)


def balance_path(cop, ends, acc, h, az=0.):
    """Centre-of-mass path that a body can really follow when it pushes on the ground at cop.

    Inverted pendulum: com - h / (g + az) * (com'' + platform acceleration) = pressure point. Solving the whole clip
    at once gives the anticipation for free: the body starts to fall towards a step before the foot gets there.
    h and az are the height of the centre of mass over the support and its vertical acceleration.
    The clip starts and ends at rest, exactly on `ends` (the guard's own balance points), so clips chain cleanly.
    """
    n = len(cop)
    A, B = np.zeros((n + 6, n)), np.zeros((n + 6, 2))
    k = h / np.maximum(G + acc[:, 2] + az, 4.)
    for i in range(n):
        A[i, i] = 1
        if 0 < i < n - 1:
            A[i, i-1:i+2] += -k[i] * FPS ** 2 * np.array([1, -2, 1])
        B[i] = cop[i] + k[i] * acc[i, :2]
    for j, (i, c) in enumerate(((0, 0), (1, 0), (2, 0), (n - 3, -1), (n - 2, -1), (n - 1, -1))):
        A[n + j, i], B[n + j] = 200, 200 * ends[c]
    return np.linalg.lstsq(A, B, rcond=None)[0]


def solve_move(move, P0, parent):
    """Solve every frame. Returns a list of dicts: D, P (world), root, gaze target and centre of mass."""
    S = Solver(P0, parent)
    N = move.frames
    cs = [move.sample(f) for f in range(1, N + 1)]
    # platform track; its acceleration (in platform axes) is what the rider has to lean against
    rp = np.array([stage(c['root'][:3]) for c in cs])
    rr = [ypr(c['root'][3:]) for c in cs]
    top = np.array([p + R @ np.array([0, 0, S.stand]) for p, R in zip(rp, rr)])     # banking moves the body too
    acc = np.gradient(np.gradient(smooth(top, 1.0), axis=0), axis=0) * FPS ** 2 + np.array([0, 0, G])
    acc = np.einsum('tji,tj->ti', np.array(rr), acc) - np.array([0, 0, G])
    cop = []
    for i, c in enumerate(cs):
        w = c['weight'][0]
        ctr = {}
        for s, _ in SIDES:                                        # centre of pressure: just ahead of the arch
            x, y, _, yaw, pitch, _ = c['foot' + s.upper()]
            back = .055 * (1 - np.clip(pitch / 40, 0, 1))
            ctr[s] = np.array([x, -y, 0]) - rot(Z, yaw) @ -Y * back
        p = ctr['r'] * (1 - w) + ctr['l'] * w + stage([*c['lean'], 0])
        cop.append(p[:2])
    ends = []
    for c in (cs[0], cs[-1]):                                     # both ends stand still in the shared guard
        w = move.guard_pressure()
        ctr = [np.array([c['foot' + s][0], -c['foot' + s][1]]) - (rot(Z, c['foot' + s][3]) @ -Y)[:2] * .055 for s in 'LR']
        ends.append(ctr[0] * w + ctr[1] * (1 - w) + stage([*c['lean'], 0])[:2])
    cop = smooth(cop, .8)
    if not move.platform:
        acc = acc * 0
    want = np.array([S.stand - c['sink'][0] for c in cs])
    zs, h, az = want, S.stand + .08, 0.
    for _ in range(3):                                            # body path and hip height depend on each other
        goal = balance_path(cop, ends, acc, h, az)
        S._pel, S._twist = None, {}
        low, com_z = [], []
        for c, g, z, w in zip(cs, goal, zs, want):
            P = S.solve(c, g, z)[1]
            low.append(S.hip_height(c, P['pelvis'][:2], w))
            com_z.append(S.com(P)[2])
        low = np.array(low)
        zs = smooth(low, 1.6)
        zs = zs - max((zs - low).max() - .012, 0) * np.sin(np.linspace(0, np.pi, N)) ** .5
        fade = np.array([1 - np.clip(np.arange(N) / 7., 0, 1), 1 - np.clip(np.arange(N)[::-1] / 7., 0, 1)])
        fade = fade ** 2 * (3 - 2 * fade)
        zs = zs + (low[0] - zs[0]) * fade[0] + (low[-1] - zs[-1]) * fade[1]
        h = smooth(np.array(com_z)[:, None], 1.)[:, 0]
        az = np.gradient(np.gradient(h)) * FPS ** 2
    S._pel, S._twist = None, {}
    out = []
    for i, c in enumerate(cs):                                    # pass 2: final pose
        D, P, short = S.solve(c, goal[i], zs[i])
        R, T = rr[i], rp[i]
        if not move.platform:                                     # root only carries the travel; body is in world
            P['root'], R, T = P0['root'] + rp[i], np.eye(3), np.zeros(3)
        out.append({'D': {b: R @ m for b, m in D.items()}, 'P': {b: R @ v + T for b, v in P.items()},
                    'short': short, 'com': R @ S.com(P) + T, 'gaze': R @ stage(c['look']) + T,
                    'platform': (rp[i], rr[i] if move.platform else np.eye(3))})
    return out
