"""Whole-body pose solver (pure numpy, no Blender needed).

A pose is described by a few physical controls (where the feet are, which foot carries the weight, how the
pelvis and chest are turned, where the hands are relative to the chest). The solver finds the 65 bone
rotations from them:

  * pelvis X/Y comes from a real centre-of-mass solve, so shifting weight moves the whole body, and
    reaching out with the arms makes the hips counter-shift;
  * feet are pinned to the ground through the ball of the foot (two-bone leg IK, heel roll, toes flat);
  * hands use two-bone arm IK with a moving collarbone, forearm twist and soft wrist limits;
  * all rotations are world-space "deltas" from the rest pose, so bone roll never matters;
  * moves that ask for it (natural() in moves.py) also get hips that tilt with the real load on each foot, and hands
    that trail and whip like the loose ends they are.

Stage axes used for authoring: (lat, fwd, up) = (+X character's left, -Y, +Z). Angles in degrees:
yaw + = turn left, pitch + = lean forward, roll + = lean to the character's left.
"""
import numpy as np
from .contract import PARENT, BONES, FINGERS

X, Y, Z = np.eye(3)


def unit(v):
    v = np.asarray(v, float)
    return v / max(np.linalg.norm(v), 1e-12)


def axis_rot(axis, deg):
    x, y, z = unit(axis)
    a = np.radians(deg)
    c, s, t = np.cos(a), np.sin(a), 1 - np.cos(a)
    return np.array([[t*x*x+c, t*x*y-s*z, t*x*z+s*y], [t*x*y+s*z, t*y*y+c, t*y*z-s*x], [t*x*z-s*y, t*y*z+s*x, t*z*z+c]])


def mat_quat(m):
    """3x3 -> quaternion (w, x, y, z)."""
    t = np.trace(m)
    if t > 0:
        s = 2 * np.sqrt(t + 1)
        q = [s / 4, (m[2, 1] - m[1, 2]) / s, (m[0, 2] - m[2, 0]) / s, (m[1, 0] - m[0, 1]) / s]
    else:
        i = int(np.argmax(np.diag(m)))
        j, k = (i + 1) % 3, (i + 2) % 3
        s = 2 * np.sqrt(max(1 + m[i, i] - m[j, j] - m[k, k], 1e-12))
        q = [0.] * 4
        q[0] = (m[k, j] - m[j, k]) / s
        q[1 + i], q[1 + j], q[1 + k] = s / 4, (m[j, i] + m[i, j]) / s, (m[k, i] + m[i, k]) / s
    return unit(q)


def quat_mat(q):
    w, x, y, z = unit(q)
    return np.array([[1-2*(y*y+z*z), 2*(x*y-z*w), 2*(x*z+y*w)], [2*(x*y+z*w), 1-2*(x*x+z*z), 2*(y*z-x*w)],
                     [2*(x*z-y*w), 2*(y*z+x*w), 1-2*(x*x+y*y)]])


def rot_part(m, f):
    """Fraction f of a rotation."""
    q = mat_quat(m)
    q = -q if q[0] < 0 else q
    a = 2 * np.degrees(np.arctan2(np.linalg.norm(q[1:]), q[0]))
    return np.eye(3) if a < 1e-7 else axis_rot(q[1:], a * f)


def angle(m):
    return float(np.degrees(np.arccos(np.clip((np.trace(m) - 1) / 2, -1, 1))))


def ypr(yaw, pitch, roll):
    # +X rotation tips the top of the body towards -Y (forward); -Y rotation... roll + = towards +X (left)
    return axis_rot(Z, yaw) @ axis_rot(X, pitch) @ axis_rot(Y, roll)


def swing_twist(m, axis):
    """m = swing @ twist, twist about axis. Returns (swing, twist degrees)."""
    q = mat_quat(m)
    d = float(np.dot(q[1:], axis))
    a = np.degrees(2 * np.arctan2(d, q[0]))
    a = (a + 180) % 360 - 180
    return m @ axis_rot(axis, a).T, a


def soft_limit(x, lim, knee=.8):
    """Identity up to knee*lim, then eases towards lim."""
    a, k = abs(x), knee * lim
    return x if a <= k else np.sign(x) * (k + (lim - k) * np.tanh((a - k) / (lim - k)))


def frame_from(a, b):
    """Orthonormal frame with first axis a, second axis b made perpendicular to a."""
    a = unit(a)
    b = unit(np.asarray(b, float) - a * np.dot(a, b))
    return np.column_stack([a, b, np.cross(a, b)])


# Segment masses (fraction of body weight, after de Leva) as (mass, bone, bone-or-None, fraction along).
MASS = [(.081, 'Head', None, 0), (.160, 'spine_03', 'neck_01', .45), (.150, 'spine_02', 'spine_03', .4),
        (.130, 'pelvis', 'spine_01', .2)]
for _s in 'lr':
    MASS += [(.027, f'upperarm_{_s}', f'lowerarm_{_s}', .57), (.016, f'lowerarm_{_s}', f'hand_{_s}', .46),
             (.006, f'hand_{_s}', f'middle_01_{_s}', .8), (.1416, f'thigh_{_s}', f'calf_{_s}', .41),
             (.0433, f'calf_{_s}', f'foot_{_s}', .45), (.0137, f'foot_{_s}', f'ball_{_s}', .44)]
MASS_SUM = sum(m[0] for m in MASS)


def centre_of_mass(P, head_up=np.array([0, 0, .09])):
    c = np.zeros(3)
    for m, a, b, f in MASS:
        c += m * (P[a] + head_up if b is None else P[a] + (P[b] - P[a]) * f)
    return c / MASS_SUM


ELBOW_MIN, KNEE_MIN = 6., 7.          # never fully lock a joint
TWIST_MID, TWIST_HALF = 78., 92.      # forearm: 0 = palm-down T-pose, + = towards palm up
WRIST_MAX = 68.
HEEL_BACK = .035                      # the heel turns on the floor this far behind the ankle joint (m)
HIP_DROP = 4.5                        # pelvis tilt with all the weight on one leg (deg)
SWING_MAX, SWING_GAIN = 15., .30      # loose hand: largest swing (deg), and deg per m/s2 of wrist acceleration


def spring(want, freq, damping, sub=8):
    """Follow a (frames x values) signal like a damped spring: a little late, with a small overshoot."""
    w, dt = 2 * np.pi * freq, 1 / (30 * sub)
    x, v, out = np.zeros(want.shape[1]), np.zeros(want.shape[1]), [np.zeros(want.shape[1])]
    for i in range(1, len(want)):
        for k in range(sub):
            aim = want[i-1] + (want[i] - want[i-1]) * (k + .5) / sub
            v = v + dt * (w * w * (aim - x) - 2 * damping * w * v)
            x = x + dt * v
        out.append(x)
    return np.array(out)


def between(vals, f):
    """Smooth value at fractional frame f of a list that starts at frame 1."""
    i = int(np.clip(np.floor(f) - 1, 0, len(vals) - 2))
    u = f - 1 - i
    a, b = vals[i], vals[i+1]
    ma, mb = (b - vals[max(i-1, 0)]) / 2, (vals[min(i+2, len(vals)-1)] - a) / 2
    return (1 + 2*u) * (1-u)**2 * a + u * (1-u)**2 * ma + u*u * (3 - 2*u) * b + u*u * (u-1) * mb


class Solver:
    """rest: {bone: (head position in world metres, 3x3 world rest rotation)}"""

    def __init__(self, rest):
        self.P0 = {b: np.array(rest[b][0], float) for b in BONES}
        self.R0 = {b: np.array(rest[b][1], float) for b in BONES}
        P = self.P0
        self.arm = {s: (np.linalg.norm(P[f'lowerarm_{s}'] - P[f'upperarm_{s}']),
                        np.linalg.norm(P[f'hand_{s}'] - P[f'lowerarm_{s}'])) for s in 'lr'}
        self.leg = {s: (np.linalg.norm(P[f'calf_{s}'] - P[f'thigh_{s}']),
                        np.linalg.norm(P[f'foot_{s}'] - P[f'calf_{s}'])) for s in 'lr'}
        self._pel = self._hip_z = self._swing = self._ride = None
        self._wrist = {}

    # -- two-bone IK ----------------------------------------------------------------------------------
    @staticmethod
    def two_bone(a, target, pole, l1, l2, min_flex, ease=.96):
        """Joint position between a and target, bending towards pole. Eases in before full extension."""
        v = target - a
        d = np.linalg.norm(v)
        mx = np.sqrt(l1*l1 + l2*l2 + 2*l1*l2*np.cos(np.radians(min_flex)))
        k = ease * mx
        r = d if d <= k else k + (mx - k) * np.tanh((d - k) / (mx - k))
        r = max(r, abs(l1 - l2) + .06)
        u = v / max(d, 1e-9)
        c = np.clip((l1*l1 + r*r - l2*l2) / (2*l1*r), -1, 1)
        p = unit(pole - u * np.dot(pole, u))
        return a + u * l1 * c + p * l1 * np.sqrt(1 - c*c), a + u * r

    def limb(self, D, P, top, mid, end, target, pole, min_flex, hinge0, ease=.96):
        """Solve one limb. hinge0 = rest-pose hinge axis (rotation about it bends the limb)."""
        P0 = self.P0
        l1, l2 = np.linalg.norm(P0[mid] - P0[top]), np.linalg.norm(P0[end] - P0[mid])
        m, e = self.two_bone(P[top], target, pole, l1, l2, min_flex, ease)
        n = np.cross(m - P[top], e - m)
        for b, p, q, r0, r1 in ((top, P[top], m, P0[top], P0[mid]), (mid, m, e, P0[mid], P0[end])):
            D[b] = frame_from(q - p, n) @ frame_from(r1 - r0, hinge0).T
        P[mid], P[end] = m, e

    # -- the pose -------------------------------------------------------------------------------------
    def solve(self, c, goal=None):
        """c: dict of control values (see moves.CHANNELS); goal: wanted centre-of-mass X/Y (default: straight
        over the authored weight point). Returns (D rotation deltas, P joint positions)."""
        feet = {s: self.foot(c['foot' + s.upper()], self.P0, s) for s in 'lr'}
        if goal is None:
            goal = self.pressure_point(c, c['wt'][0])
        pel = self._pel if self._pel is not None else np.array([goal[0], goal[1], 0.])
        stage = lambda v: np.array([v[0], -v[1], v[2]])
        for it in range(14):
            D, P = self._body(c, pel, feet, stage)
            err = goal - centre_of_mass(P)[:2]
            pel = pel + np.array([err[0], err[1], 0])
            if np.abs(err).max() < 1e-6:
                break
        D, P = self._body(c, pel, feet, stage)
        self._pel = pel
        self.fingers(c, D, P)
        return D, P

    def pressure_point(self, c, w):
        """Ground point the body pushes on: between the feet by weight share, plus the authored offset."""
        mid = {}
        for s in 'lr':
            f = self.foot(c['foot' + s.upper()], self.P0, s)
            mid[s] = (f['ankle'] * .45 + f['ball'] * .55)[:2]
        return mid['l'] * w + mid['r'] * (1 - w) + np.array([c['com'][0], -c['com'][1]])

    def balance(self, move, sub=4):
        """Centre-of-mass path for a whole move, from inverted-pendulum physics.

        The feet can only push the body from where they stand, so the body follows the pressure point through
        com = com'' * height / g + pressure point. Its smooth solution is a two-sided exponential filter with
        time constant sqrt(height / g) (~0.32 s): the body starts to move BEFORE a step and settles after it.
        A foot in the air carries no weight, whatever was authored.
        """
        dt = 1 / (30 * sub)
        fs = np.arange(0, (move.frames - 1) * sub + 1) / sub + 1
        spans = [(k['foot'], k['start'], k['end']) for k in move.contacts] + list(move.touch)
        up = lambda s, f: any(n == 'foot_' + s and a <= f <= b for n, a, b in spans)
        z, share = [], []
        for f in fs:
            c = move.sample(f, ('footL', 'footR', 'com', 'wt'))
            l, r = up('l', f), up('r', f)
            share.append(c['wt'][0] if l == r else float(l))
            z.append(self.pressure_point(c, share[-1]))
        z = np.array(z)
        # the same load, softened over about 0.1 s, for the tilt of the hips
        d = np.arange(-4 * sub, 4 * sub + 1)
        kern = np.exp(-.5 * (d / (1.3 * sub)) ** 2)
        soft = np.convolve(np.pad(share, 4 * sub, mode='edge'), kern / kern.sum(), 'valid')
        self._load = lambda f: float(np.interp(f, fs, soft))
        tau = np.sqrt(1.02 / 9.81)
        n = int(6 * tau / dt)
        k = np.exp(-np.abs(np.arange(-n, n + 1)) * dt / tau)
        k /= k.sum()
        pad = np.vstack([np.repeat(z[:1], n, 0), z, np.repeat(z[-1:], n, 0)])
        com = np.column_stack([np.convolve(pad[:, i], k, 'valid') for i in (0, 1)])
        air = np.array([not (up('l', f) or up('r', f)) for f in fs])
        self._push = fs, z, air
        # start and end exactly in the guard: fade out the small leftover offset over the first / last frames
        for i0, i1, sg in ((0, 1, 1), (len(fs) - 1, 0, -1)):
            off = z[i0] - com[i0]
            m = min(12 * sub, len(fs) - 1)
            u = np.clip(np.abs(np.arange(len(fs)) - i0) / m, 0, 1)
            com += (1 - u * u * u * (10 - 15 * u + 6 * u * u))[:, None] * off
        return lambda f: np.array([np.interp(f, fs, com[:, i]) for i in (0, 1)])

    def settle(self, heights):
        """Centre-of-mass path once the rise and fall of the body is known (heights: centre of mass, one per frame).

        While the body drops, the feet press less and can hardly push it sideways; while it is driven up, they can push
        harder: com'' = (com - pressure point) * (g + height'') / height, and a straight line while both feet are in the
        air. Solved for the whole move at once (least squares, as walking robots plan their steps): it starts and ends at
        rest in the guard and keeps the real pressure point as close as possible to the authored one."""
        fs, want, air = self._push
        n, dt = len(fs), (fs[1] - fs[0]) / 30
        d = np.arange(-6, 7)
        k = np.exp(-.5 * (d / 1.5) ** 2)
        h = np.convolve(np.pad(heights, 6, mode='edge'), k / k.sum(), 'valid')
        acc = np.gradient(np.gradient(h)) * 900
        t = np.arange(1, len(h) + 1)
        g, h = np.maximum(9.81 + np.interp(fs, t, acc), 1.5), np.interp(fs, t, h)
        A2 = (np.eye(n, k=1) - 2 * np.eye(n) + np.eye(n, k=-1)) / dt ** 2           # acceleration
        A2[0] = A2[-1] = 0
        press = np.eye(n) - (h / g)[:, None] * A2
        jerk = np.diff(A2, axis=0) * 1.5e-4
        rows = np.vstack([press * (~air)[:, None], A2 * (.2 * air)[:, None], jerk])
        ends = np.zeros((6, n))
        for r, i in enumerate((0, 1, 2, n - 3, n - 2, n - 1)):
            ends[r, i] = 300.
        M = np.vstack([rows, ends])
        com = np.zeros((n, 2))
        for i in (0, 1):
            y = np.concatenate([want[:, i] * ~air, np.zeros(n + n - 1), [300 * want[0, i]] * 3, [300 * want[-1, i]] * 3])
            com[:, i] = np.linalg.lstsq(M, y, rcond=None)[0]
        return lambda f: np.array([np.interp(f, fs, com[:, i]) for i in (0, 1)])

    def rough(self, cs, goal):
        """First pass over a whole move: every pose, and the wrist angle that each hand was given."""
        self._pel, first, wrists = None, [], {'L': [], 'R': []}
        for i, c in enumerate(cs):
            first.append(self.solve(c, goal(i + 1)))
            for S in 'LR':
                wrists[S].append(self._wrist[S])
        return first, wrists

    def solve_move(self, move, frames=None):
        """Solve every frame of a move. Yields (frame, controls, D, P)."""
        goal = self.balance(move)
        self._pel = self._hip_z = self._swing = self._ride = None
        fs = np.arange(1, move.frames + 1)
        cs = [self.enliven(move.sample(f), f) for f in fs]
        first, wrists = self.rough(cs, goal)
        if any(c['auto'].any() for c in cs):                                # now with the real rise and fall of the body
            goal = self.settle(np.array([centre_of_mass(P)[2] for D, P in first]))
            first, wrists = self.rough(cs, goal)
        z = np.array([P['pelvis'][2] for D, P in first])
        d = np.arange(-6, 7)
        k = np.exp(-.5 * (d / 1.7) ** 2)
        zs = np.convolve(np.pad(z, 6, mode='edge'), k / k.sum(), 'valid')
        e = np.clip(np.minimum(fs - 1, move.frames - fs) / 5, 0, 1)         # exact guard height at both ends
        zs = z + (zs - z) * e
        self._pel = None
        if any(c['auto'][1] for c in cs):
            self._swing = self.hand_swing(first, zs - z)
        if any(c['rideL'][0] or c['rideR'][0] for c in cs):
            self._ride = {S: self.late_wrist(w) for S, w in wrists.items()}
        for f in (frames if frames is not None else fs):
            c = self.enliven(move.sample(f), f)
            self._hip_z = float(np.interp(f, fs, zs))
            D, P = self.solve(c, goal(f))
            yield f, c, D, P
        self._hip_z = self._swing = self._ride = None

    # -- automatic life (only for moves that call natural()) ---------------------------------------------
    def enliven(self, c, f):
        """Add what follows from the physics of the move to the controls of frame f."""
        hips, wrist = c['auto']
        if hips:                     # the side without weight drops, the ribs lean a little back over the standing leg
            u = 1 - 2 * self._load(f)
            r = hips * HIP_DROP * u * abs(u) ** .5
            c['pelvis'], c['chest'] = c['pelvis'] + [0, 0, r], c['chest'] + [0, 0, -.25 * r]
        if wrist and self._swing:
            for S in 'LR':
                turn, flex = (between(v, f) for v in self._swing[S])
                loose = wrist * (1 - .6 * np.clip(c['curl' + S][1:].mean(), 0, 1))       # a fist keeps the wrist firm
                c['swing' + S] = loose * turn
                c['curl' + S] = c['curl' + S] + loose * flex * np.array([[.3], [1], [1.05], [1.1], [1.15]])
        for S in 'LR':
            if self._ride and c['ride' + S][0]:
                c['late' + S] = between(self._ride[S], f)
        return c

    @staticmethod
    def late_wrist(q):
        """Wrist angles that lag about 4 frames behind the authored ones: what a passive wrist does while the arm swings."""
        q = np.array(q)
        for i in range(1, len(q)):
            if np.dot(q[i], q[i-1]) < 0:
                q[i] = -q[i]
        return q[0] + spring(q - q[0], 2.6, 1.)

    def hand_swing(self, first, lift):
        """How far each hand swings behind (or ahead of) its forearm: a loose mass on a springy wrist."""
        out = {}
        for s, sg in (('l', 1), ('r', -1)):
            p = np.array([P[f'hand_{s}'] for D, P in first])
            p[:, 2] += lift
            along = np.array([D[f'hand_{s}'] @ [sg, 0, 0] for D, P in first])
            palm = np.array([D[f'hand_{s}'] @ [0, 0, -1.] for D, P in first])
            q = np.pad(p, ((1, 1), (0, 0)), mode='edge')
            acc = (q[2:] - 2 * q[1:-1] + q[:-2]) * 900
            q = np.pad(acc, ((1, 1), (0, 0)), mode='edge')
            acc = q[:-2] * .25 + q[1:-1] * .5 + q[2:] * .25
            turn = spring(-SWING_GAIN * np.cross(along, acc), 4.2, .6)      # degrees about each world axis
            n = np.linalg.norm(turn, axis=1, keepdims=True)
            turn = turn * SWING_MAX * np.tanh(n / SWING_MAX) / np.maximum(n, 1e-9)
            flex = spring(-.0022 * (acc * palm).sum(1, keepdims=True), 3.4, .6)      # fingers swing a moment later
            out[s.upper()] = turn, .09 * np.tanh(flex / .09)
        return out

    def foot(self, f, P0, s):
        lat, fwd, lift, yaw, heel = f
        R = axis_rot(Z, yaw)
        # heel > 0: roll up onto the ball (toes stay flat). heel < 0: toes up, pivot on the heel.
        F = R @ axis_rot(X, heel)
        ball0, ank0 = P0[f'ball_{s}'], P0[f'foot_{s}']
        ball = np.array([lat, -fwd, ball0[2] + lift])
        if heel < 0:
            hp0 = np.array([ank0[0], ank0[1] + HEEL_BACK, 0.])
            hp = ball + R @ (hp0 - ball0)
            ball = hp + F @ (ball0 - hp0)
        return {'ankle': ball + F @ (ank0 - ball0), 'ball': ball, 'D': F, 'toe': R if heel >= 0 else F, 'yaw': yaw}

    def _body(self, c, pel, feet, stage):
        P0, D, P = self.P0, {}, {}
        D['root'], P['root'] = np.eye(3), P0['root']
        Dp, Dc = ypr(*c['pelvis']), ypr(*c['chest'])
        D['pelvis'] = Dp
        # hip height: the straighter of the two legs gets the authored knee bend (soft minimum of both)
        zs, top = [], []
        for s in 'lr':
            off = Dp @ (P0[f'thigh_{s}'] - P0['pelvis'])
            l1, l2 = self.leg[s]
            h2 = np.sum((pel[:2] + off[:2] - feet[s]['ankle'][:2]) ** 2)
            for out, flex in ((zs, max(c['bend'][0], KNEE_MIN + 2)), (top, KNEE_MIN + 1)):
                d2 = l1*l1 + l2*l2 + 2*l1*l2*np.cos(np.radians(flex))
                out.append(feet[s]['ankle'][2] + np.sqrt(max(d2 - h2, .04)) - off[2])
        z = -.012 * np.logaddexp(-zs[0] / .012, -zs[1] / .012) + .012 * np.log(2)
        if self._hip_z is not None:                                         # second pass: time-smoothed height
            z = min(self._hip_z, min(zs) + .015)
            if c['auto'][0]:                                                # never so high that a foot is pulled off the floor
                z += min(c['auto'][0], 1) * (-.002 * np.logaddexp(-z / .002, -min(top) / .002) - z)
        P['pelvis'] = np.array([pel[0], pel[1], z])
        fk = lambda b: P[PARENT[b]] + D[PARENT[b]] @ (P0[b] - P0[PARENT[b]])
        rel = Dp.T @ Dc
        for b, f in (('spine_01', .28), ('spine_02', .64), ('spine_03', 1.)):
            P[b] = fk(b)
            D[b] = Dp @ rot_part(rel, f)
        # head: look at the gaze target, neck shares the turn
        P['neck_01'] = fk('neck_01')
        eye = P['neck_01'] + np.array([0, -.10, .17])
        g = unit(stage(c['gaze']) - eye)
        yaw, pit = np.degrees(np.arctan2(g[0], -g[1])), np.degrees(np.arcsin(-g[2]))
        cy = c['chest'][0]
        yaw = cy + soft_limit((yaw - cy + 180) % 360 - 180, 72)
        Dh = ypr(yaw + c['head'][0], soft_limit(pit, 38) + c['head'][1], c['head'][2])
        D['neck_01'] = Dc @ rot_part(Dc.T @ Dh, .42)
        P['Head'] = fk('Head')
        D['Head'] = Dh
        for s, sg in (('l', 1), ('r', -1)):
            S = s.upper()
            side = lambda v: Dc @ np.array([sg * v[0], -v[1], v[2]])       # (out, fwd, up) in the chest frame
            h = c['hand' + S]
            # collarbone: lifts with the arm, comes forward with a reach, plus an optional shrug
            sh0 = P['spine_03'] + Dc @ (P0[f'upperarm_{s}'] - P0['spine_03'])
            el = 9 * np.tanh(max(h[2] + .22, 0) / .3) + c['shrug'][0] + c['clav' + S][0]
            pr = 13 * np.tanh((h[1] - .12) / .4) + c['clav' + S][1]
            b = f'clavicle_{s}'
            P[b] = fk(b)
            D[b] = Dc @ axis_rot(Z, -sg * pr) @ axis_rot(Y, -sg * el)
            b = f'upperarm_{s}'
            P[b] = fk(b)
            hinge = np.array([0, 0, 1.]) * -sg                              # rest hinge: bends the forearm forward
            aim, (flex, k) = sh0 + side(h), c['flex' + S]
            if k:                                                           # elbow angle given directly
                (l1, l2), v = self.arm[s], aim - P[b]
                d = np.sqrt(l1*l1 + l2*l2 + 2*l1*l2*np.cos(np.radians(max(flex, ELBOW_MIN + 2))))
                aim = P[b] + v * (1 - k + k * d / np.linalg.norm(v))
            self.limb(D, P, b, f'lowerarm_{s}', f'hand_{s}', aim, side(c['pole' + S]), ELBOW_MIN, hinge)
            self.hand(c, D, s, sg, Dc)
            k = feet[s]
            toe = axis_rot(Z, k['yaw']) @ np.array([0, -1., 0])
            b = f'thigh_{s}'
            P[b] = fk(b)
            kp = toe + .15 * sg * c['knee'][0] * (Dp @ X)
            self.limb(D, P, b, f'calf_{s}', f'foot_{s}', k['ankle'], kp, KNEE_MIN, np.array([1., 0, 0]), .997)
            D[f'foot_{s}'], D[f'ball_{s}'] = k['D'], k['toe']
            P[f'ball_{s}'] = fk(f'ball_{s}')
            D[f'ball_leaf_{s}'] = D[f'ball_{s}']
            P[f'ball_leaf_{s}'] = fk(f'ball_leaf_{s}')
            P[f'middle_01_{s}'] = fk(f'middle_01_{s}')
        return D, P

    def hand(self, c, D, s, sg, Dc):
        """Turn the hand to the wanted finger / palm directions within what a forearm and wrist can do."""
        q = c['ori' + s.upper()]
        M = quat_mat(q)                                                     # columns: fingers, palm (out,fwd,up)
        flip = np.array([sg, -1, 1.])
        want = Dc @ frame_from(M[:, 0] * flip, M[:, 1] * flip) @ frame_from([sg, 0, 0], [0, 0, -1]).T
        fore, S = D[f'lowerarm_{s}'], s.upper()
        self._wrist[S] = mat_quat(fore.T @ want)
        if c.get('late' + S) is not None:
            want = want @ rot_part(want.T @ fore @ quat_mat(c['late' + S]), min(c['ride' + S][0], 1))
        v = c.get('swing' + S)
        if v is not None and np.linalg.norm(v) > 1e-9:
            want = axis_rot(v, np.linalg.norm(v)) @ want
        ax = sg * unit(self.P0[f'hand_{s}'] - self.P0[f'lowerarm_{s}'])       # rest forearm axis, pointing to +X
        swing, tw = swing_twist(fore.T @ want, ax)
        t = -tw                                                             # + = supination on both sides
        t = (t * 1. - TWIST_MID + 180) % 360 - 180
        t = TWIST_MID + soft_limit(t, TWIST_HALF, .85)
        a = angle(swing)
        if a > 1e-6:
            swing = rot_part(swing, soft_limit(a, WRIST_MAX) / a)
        D[f'lowerarm_{s}'] = fore @ axis_rot(ax, -t * .62)
        D[f'hand_{s}'] = fore @ swing @ axis_rot(ax, -t)

    def fingers(self, c, D, P):
        P0 = self.P0
        for s, sg in (('l', 1), ('r', -1)):
            spread = c['grip' + s.upper()][1]
            curls = np.clip(c['curl' + s.upper()], (-.16, -.06, -.06), 1.06)          # finger joints barely bend backwards
            H, palm, base = D[f'hand_{s}'], np.array([0, 0, -1.]), P[f'hand_{s}']
            for i, f in enumerate(FINGERS):
                n = [f'{f}_01_{s}', f'{f}_02_{s}', f'{f}_03_{s}', f'{f}_04_leaf_{s}']
                P[n[0]] = base + H @ (P0[n[0]] - P0[f'hand_{s}'])
                d = unit(P0[n[1]] - P0[n[0]])
                if f == 'thumb':
                    ax = unit(np.cross(d, unit([-.25 * sg, .9, -.35])))
                    t0, t1, t2 = np.maximum(curls[0], 0)
                    bend = [t0 * 24 - 8 * (1 - t0), t1 * 34, t2 * 46]
                    R = H @ axis_rot([sg, 0, 0], sg * t0 * 14)
                else:
                    ax = unit(np.cross(d, palm))
                    more = 1 + .07 * (i - 2)                                # little finger closes a bit more
                    c0, c1, c2 = curls[i]
                    bend = [c0 * 78 * more, c1 * 96 * more, c2 * 62 * more]
                    R = H @ axis_rot(palm, sg * (i - 2.2) * -7 * spread * (1 - np.clip(c0, 0, 1)))
                for j, b in enumerate(n):
                    if j < 3:
                        R = R @ axis_rot(ax, bend[j])
                    D[b] = R
                    if j:
                        P[b] = P[n[j-1]] + D[n[j-1]] @ (P0[b] - P0[n[j-1]])

    # -- to bone channels ------------------------------------------------------------------------------
    def basis(self, D, P, root=None):
        """Local pose channels: ({bone: quaternion wxyz}, {pelvis/root: world-metre offset in bone axes}).

        root = (3x3, position, mode). 'extract': the pose stays put in the world and the root bone moves under
        it. 'carry': the root bone carries the whole pose (platforms, lifts).
        """
        RR, RP, mode = root if root else (np.eye(3), np.zeros(3), 'extract')
        D = dict(D)
        pel = P['pelvis']
        if mode == 'extract':
            up = {b: RR.T @ m for b, m in D.items()}
            pel = RR.T @ (pel - RP - self.P0['root']) + self.P0['root']
        else:
            up = D
        up['root'] = RR
        q = {}
        for b in BONES:
            R0 = self.R0[b]
            m = up[b]
            if b == 'root':
                q[b] = mat_quat(R0.T @ m @ R0)
            else:
                par = np.eye(3) if PARENT[b] == 'root' else up[PARENT[b]]
                q[b] = mat_quat(R0.T @ par.T @ m @ R0)
        return q, {'root': self.R0['root'].T @ RP, 'pelvis': self.R0['pelvis'].T @ (pel - self.P0['pelvis'])}
