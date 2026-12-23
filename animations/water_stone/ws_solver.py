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

from ws_channels import FPS, fan, fingers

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
        self.yaw0 = None                                          # moves that turn far round: the hips' yaw at the start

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
        out = X if self.yaw0 is None else rot(Z, c['pelvis'][0] - self.yaw0) @ X          # turns with the hips
        pole = unit(unit([fwd[0], fwd[1], 0]) * .75 + unit([pf[0], pf[1], 0]) * .25 + sg * out * .06)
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
        curl, spread = fingers(c['curl' + S]), fan(c['spread' + S])
        for i, f in enumerate(FINGERS):
            ax = self.fing[f, s]
            B = D[f'hand_{s}'] @ rot(-Z, sg * spread[i])
            if f == 'thumb':
                flex = np.array([22, 40, 48]) * np.clip(curl[0], -.25, 1)
            else:                                                 # the knuckle may bend back a little, the rest may not
                base, mid = np.clip(curl[2*i-1], -.22, 1), np.clip(curl[2*i], 0, 1)
                flex = np.array([(68 + 3 * i) * base, 92 * mid, 58 * mid])
            t = 0.
            for j, b in enumerate(('01', '02', '03')):
                t += flex[j]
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
        nod = pit * .85 + c['nod'][0]
        H = ypr((c['chest'][0] + 74 * np.tanh(rel * .92 / 74), nod, c['chest'][2] * .30))
        if 'spot' in c:                                           # full turn: hold the target, whip round, find it again
            whip, own = c['spot']
            gone = -c['chest'][0] - c['root'][3]                  # how far the chest has left the target, over the whole turn
            rel = gone + (rel - gone + 180) % 360 - 180 + whip
            rel = rel / (1 + (abs(rel) / 80) ** 6) ** (1 / 6)     # free up to 60 degrees, never past 80
            tip = part(Cst @ rot(Z, -c['chest'][0]), .33)         # and it tips along with a third of the body's lean
            H = mix(H, tip @ ypr((c['chest'][0] + rel, nod, 0)), own)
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


def smooth(a, sigma, loop=False):
    a = np.asarray(a, float)
    n = int(4 * sigma) + 1
    d = np.arange(-n, n + 1)
    k = np.exp(-.5 * (d / sigma) ** 2)
    k /= k.sum()
    ends = (a[-n-1:-1], a[1:n+1]) if loop else (np.repeat(a[:1], n, 0), np.repeat(a[-1:], n, 0))
    pad = np.concatenate([ends[0], a, ends[1]])
    return np.apply_along_axis(lambda q: np.convolve(q, k, 'valid'), 0, pad)


def outline(pts, n=8):
    """Convex outline of 2D points, counter-clockwise, padded to n corners."""
    q = sorted(map(tuple, np.round(pts, 6)))
    h = []
    for seq in (q, q[::-1]):
        run = []
        for p in seq:
            while len(run) > 1 and ((run[-1][0] - run[-2][0]) * (p[1] - run[-2][1])
                                    - (run[-1][1] - run[-2][1]) * (p[0] - run[-2][0])) <= 0:
                run.pop()
            run.append(p)
        h += run[:-1]
    return np.array(h + h[-1:] * (n - len(h)))


def pull_in(p, area):
    """Move each point (n, 2) to the nearest place inside its own outline (n, 8, 2)."""
    e = np.roll(area, -1, 1) - area
    d = p[:, None] - area
    inside = (e[..., 0] * d[..., 1] - e[..., 1] * d[..., 0] >= 0).all(1)
    k = np.clip((d * e).sum(-1) / np.maximum((e * e).sum(-1), 1e-12), 0, 1)
    near = area + e * k[..., None]
    best = near[np.arange(len(p)), np.linalg.norm(p[:, None] - near, axis=-1).argmin(1)]
    return np.where(inside[:, None], p, best)


def soles(move, cs):
    """Outline of the ground the soles can push on, per frame (a little inside their real edge), XY.

    A foot takes weight a frame after it lands and is unloaded two frames before it lifts.
    """
    on, out = move.contacts(), []
    N = move.frames
    for f, c in enumerate(cs, 1):
        pts = []
        for s, sg in SIDES:
            if any(a + (a > 1) <= f <= b - 2 * (b < N) for a, b in on[s]['planted']):
                x, y, _, yaw, pitch, _ = c['foot' + s.upper()]
                back = .15 if pitch < 4 else .015                 # on the ball of the foot only the front carries
                pts += [np.array([x, -y]) + (rot(Z, yaw) @ [sg * w, -l, 0])[:2] for w in (-.03, .045) for l in (-back, .05)]
        out.append(outline(pts))
    return np.array(out)


def balance_path(cop, ends, R, T, z, loop=False, area=None, aim=None):
    """Centre-of-mass path that a body can really follow when it pushes on its support at cop.

    R, T: rotation and position of the support per frame; cop, ends and the result are XY in support axes, z is the
    height of the centre of mass over the support. The balance point is com - z * (sideways force / upward force),
    with the force taken from the body's real acceleration in the world. So on a slab that speeds up, banks and spins
    the centripetal, Coriolis and turning terms are all in it, and the rider leans exactly as much as physics asks.
    Solving the whole clip at once gives the anticipation for free: the body starts to fall towards a step before the
    foot gets there. The clip starts and ends at rest, exactly on `ends` (the guard's own balance points), so clips
    chain cleanly. A loop runs on into its first frame instead of coming to rest. With `area` the balance point also
    has to stay on the soles, so the body only goes where the feet can really push it; `cop` is then a wish. `aim`
    (x, y, pull) is where the body wants to be: it goes there as fast as its feet allow.
    """
    n = len(cop)
    m = n - 1 if loop else n                                      # a loop's last frame is its first one
    up = np.array([0, 0, G])
    w = (1, -2, 1)
    near = [[(i + d) % m for d in (-1, 0, 1)] if loop else [i - 1, i, i + 1] for i in range(m)]
    com = np.column_stack([cop, z])
    moving = bool(np.ptp(R, 0).any() or np.ptp(T, 0).any())
    lift = np.gradient(np.gradient(z)) * FPS ** 2 + G             # all there is to know about it on solid ground
    for _ in range(4 if moving else 1):                           # on a platform it depends on the path a little
        A, B = np.zeros((2 * m, 2 * m)), np.zeros(2 * m)
        for i in range(m):
            row = slice(2 * i, 2 * i + 2)
            A[row, row] = np.eye(2)
            B[row] = cop[i]
            if not loop and i in (0, n - 1):
                continue
            if moving:
                lift[i] = (R[i].T @ (sum(k * (R[j] @ com[j] + T[j]) for k, j in zip(w, near[i])) * FPS ** 2 + up))[2]
            k = z[i] / max(lift[i], 4.)
            B[row] += k * (R[i].T @ up)[:2]
            for q, j in zip(w, near[i]):
                M = R[i].T @ R[j] * q * FPS ** 2
                A[row, 2*j:2*j+2] -= k * M[:2, :2]
                B[row] += k * (M[:2, 2] * z[j] + (R[i].T @ T[j])[:2] * q * FPS ** 2)
        E, F = np.zeros((0, 2 * m)), np.zeros(0)
        if not loop:
            E, F = np.zeros((12, 2 * m)), np.zeros(12)
            pin = 200 if area is None else 1e4
            for e, (i, c) in enumerate(((0, 0), (1, 0), (2 if area is None else 1, 0), (n - 3, 1), (n - 2, 1), (n - 1, 1))):
                E[2*e, 2*i] = E[2*e+1, 2*i+1] = pin
                F[2*e:2*e+2] = pin * ends[c]
            A, B = np.vstack([A, E]), np.concatenate([B, F])
        if area is None:
            xy = np.linalg.lstsq(A, B, rcond=None)[0].reshape(-1, 2)
        else:                                                     # ADMM: settle between the wish, the soles and the ends
            cop, area = cop[:m], area[:m]
            A, known, rho = A[:2*m], B[:2*m] - np.ravel(cop), 4.
            flow = .5 * (np.eye(2 * m, k=2) - np.eye(2 * m))[:-2]        # pressure rolls from foot to foot, no jumps
            if loop:
                flow = .5 * (np.roll(np.eye(2 * m), 2, 1) - np.eye(2 * m))
            pull = np.sqrt(np.repeat(aim[:m, 2], 2))
            M = np.linalg.pinv(np.vstack([A * (1 + rho) ** .5, flow @ A, np.diag(pull), E]))
            rest = np.concatenate([flow @ known, pull * np.ravel(aim[:m, :2]), F])
            q, u = pull_in(cop, area), np.zeros((m, 2))
            for _ in range(800):
                goal = (np.ravel(cop + rho * (q - u)) + (1 + rho) * known) / (1 + rho) ** .5
                xy = (M @ np.concatenate([goal, rest])).reshape(-1, 2)
                push = (A @ np.ravel(xy) - known).reshape(-1, 2)
                q = pull_in(push + u, area)
                u = u + push - q
        if loop:
            xy = np.vstack([xy, xy[:1]])
            if area is None:
                xy = xy + ends[0] - xy[0]
        com = np.column_stack([xy, z])
    return xy


def solve_move(move, P0, parent):
    """Solve every frame. Returns a list of dicts: D, P (world), root, gaze target and centre of mass."""
    S = Solver(P0, parent)
    N = move.frames
    cs = [move.sample(f) for f in range(1, N + 1)]
    if move.spot or max(abs(c['pelvis'][0]) for c in cs) > 60:
        S.yaw0 = cs[0]['pelvis'][0]
    rp = np.array([stage(c['root'][:3]) for c in cs])
    rr = np.array([ypr(c['root'][3:]) for c in cs])
    for i, c in enumerate(cs):
        if move.world_look:                                       # a fixed target, seen from the moving platform
            c['look'] = stage(rr[i].T @ (stage(c['look']) - rp[i]))
    still = np.tile(np.eye(3), (N, 1, 1)), np.zeros((N, 3))       # off a platform the feet push on the ground itself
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
    cop = smooth(cop, .8, move.loop)
    area = soles(move, cs) if move.grounded else None
    aim = np.array([c.get('aim', np.zeros(3)) for c in cs]) * (1, -1, 1)
    want = np.array([S.stand - c['sink'][0] for c in cs])
    zs, h = want, np.full(N, S.stand + .08)
    for _ in range(3):                                            # body path and hip height depend on each other
        goal = balance_path(cop, ends, *((rr, rp) if move.platform else still), h, move.loop, area, aim)
        S._pel, S._twist = None, {}
        low, com_z = [], []
        for c, g, z, w in zip(cs, goal, zs, want):
            P = S.solve(c, g, z)[1]
            low.append(S.hip_height(c, P['pelvis'][:2], w))
            com_z.append(S.com(P)[2])
        low = np.array(low)
        zs = smooth(low, 1.6, move.loop)
        if move.loop:
            zs, h = zs + low[0] - zs[0], smooth(com_z, 1., True)
            continue
        zs = zs - max((zs - low).max() - .012, 0) * np.sin(np.linspace(0, np.pi, N)) ** .5
        fade = np.array([1 - np.clip(np.arange(N) / 7., 0, 1), 1 - np.clip(np.arange(N)[::-1] / 7., 0, 1)])
        fade = fade ** 2 * (3 - 2 * fade)
        zs = zs + (low[0] - zs[0]) * fade[0] + (low[-1] - zs[-1]) * fade[1]
        h = smooth(np.array(com_z)[:, None], 1.)[:, 0]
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
