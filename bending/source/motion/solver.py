"""Whole-body solver: from the controls of a clip to the rotations of all bones on every frame (numpy only, all frames at once).

It grew out of the Water & Stone solver (animations/water_stone/ws_solver.py) and keeps its rules:
  * the centre of mass follows the path that physics allows for the pressure under the soles, and the pelvis is placed so that the
    whole body has that centre of mass; leaning, stepping and reaching out all cost balance, and the body pays for it in time;
  * planted feet are locked at the ball (or the heel); knees and elbows are true hinges; wrists stay in human range.
New: flight on a parabola, bodies that are carried, lie or roll, turning the whole body over (tumble), legs that swing freely from
the hip, hands that rest on something, heels that lift by themselves when a leg gets too short, and arms that keep clear of the body.
Axes: motion axes of rig.py. Stage values are (lat, fwd, up) = (+X, -Y, +Z).
"""
import numpy as np

import envelope
import rig
from motion.vec import X, Y, Z, back, between, dot, frame, mix, part, rot, rotvec, smooth, swing_twist, turn, two_bone, unit, ypr
from ws_channels import FPS, ease, fan, fingers
from ws_solver import FINGERS, SEGMENTS, SIDES, balance_path, outline, pull_in

G = 9.81
STAGE = np.array([1., -1, 1])
P0 = rig.motion_joints()
OFF = {b: P0[b] - (P0[p] if p else 0) for b, p in rig.PARENT.items()}
_len = lambda a, b: float(np.linalg.norm(P0[a] - P0[b]))
THIGH, CALF = _len('thigh_l', 'calf_l'), _len('calf_l', 'foot_l')
UPPER, FORE = _len('upperarm_l', 'lowerarm_l'), _len('lowerarm_l', 'hand_l')
MID_SHOULDER = (P0['upperarm_l'] + P0['upperarm_r']) / 2
STAND = P0['pelvis'][2]
HEEL = np.array([0, P0['foot_l'][1] + .078 - P0['ball_l'][1], -P0['ball_l'][2]])        # the back edge of a boot's heel, seen from the ball
MASS = sum(m for *_, m, _ in SEGMENTS)
# Degrees that a collarbone lifts for a hand straight below (-1), level with (0) or straight above (1) the shoulder. The rest pose is a
# T, whose shoulders are raised, so a hanging arm lets them down by about 4 cm.
COLLAR = np.polyfit((-1, -.75, -.5, -.2, 0, .15, .35, .7, 1), (-10, -9.7, -8.6, -5.4, -1.2, 2.5, 8.5, 22, 33.5), 5)
_rest = lambda a, b, s: unit(P0[f'{b}_{s}'] - P0[f'{a}_{s}'])


def _finger_axes():
    out = {}
    for s, _ in SIDES:
        for f in FINGERS:
            d = unit(P0[f'{f}_03_{s}'] - P0[f'{f}_01_{s}'])
            ax = np.cross(d, -Z)                                  # rest palm faces down
            if f == 'thumb':                                      # the thumb folds across the palm
                ax = np.cross(d, unit(P0[f'ring_01_{s}'] + np.array([0, 0, -.045]) - P0[f'thumb_01_{s}']))
            out[f, s] = unit(ax)
    return out


FINGER_AXIS = _finger_axes()
# A hand that is shut becomes a clenched fist: the knuckles go on to a right angle, the fingers roll in and close up side by side, and the
# thumb lies down over the first two. In degrees on top of the curl: knuckles, how far each finger leans to its neighbours and its tip
# turns to the middle of the palm, middle and end joints; then the turn of the thumb's first bone (left hand, an axis times radians) and
# the bend of its other two.
FIST_KNUCKLES, FIST_LEAN, FIST_TURN, FIST_ROLL = (22., 19., 16., 15.), (10., 1., -9., -17.), (15., 5., -4., -12.), (13., -6.)
FIST_THUMB = np.array([-.232, .026, .017]), 52., 50.


def centre(P):
    """Centre of mass of the body, (frames, 3)."""
    return sum(m * (P[a] + (P[b] - P[a]) * k) for a, b, m, k in SEGMENTS) / MASS


def ankle_goal(foot, s, pitch=None):
    """Where a standing or stepping foot wants the ankle, and the turn of the foot. Pitch below 0 rolls over the heel."""
    x, y, lift, yaw, own, _ = foot.T
    pitch = own if pitch is None else pitch
    Ry = rot(Z, yaw)
    F = Ry @ rot(X, pitch)
    ball = np.stack([x, -y, P0[f'ball_{s}'][2] + lift], -1)
    on_heel = ball + turn(Ry, HEEL) - turn(F, HEEL)
    ball = np.where((pitch < 0)[:, None], on_heel, ball)
    return ball - turn(F, OFF[f'ball_{s}']), F, Ry


def reach(bend):
    return np.sqrt(THIGH ** 2 + CALF ** 2 + 2 * THIGH * CALF * np.cos(np.radians(bend)))


class Body:
    """All frames of one clip as arrays. c: {control: (frames, size)}."""

    def __init__(self, clip):
        self.clip, self.c = clip, clip.sheet()
        self.n = clip.frames
        c = self.c
        far = clip.spot or np.abs(c['pelvis'][:, 0]).max() > 60
        self.yaw0 = c['pelvis'][0, 0] if far else None            # a move that turns far round: knees turn with the hips
        self.push = {s: np.zeros((self.n, 3)) for s in 'lr'}      # keeps the hands clear of the body, chest axes
        self.swing = {s: np.zeros(self.n) for s in 'lr'}          # so does the elbow, in radians round the line from shoulder to hand
        self.raise_foot = {s: np.zeros(self.n) for s in 'lr'}     # keeps swinging feet off the floor
        on = clip.contacts()
        t = np.arange(1, self.n + 1)
        self.planted = {s: np.any([(t >= a) & (t <= b) for a, b in on[s]['planted']] or [np.zeros(self.n, bool)], 0) for s in 'lr'}
        self.auto_heel = np.zeros(self.n)                         # degrees that a heel may lift by itself
        for f0, _, _, _ in clip.airs:
            if f0 is not None:
                self.auto_heel = np.maximum(self.auto_heel, np.where((t <= f0) & (t > f0 - 7), 62., 0))
        self.auto_heel = np.maximum(self.auto_heel, getattr(clip, 'free_heels', 0))

    # ------------------------------------------------------------------------------------ legs
    def leg(self, D, P, s, sg, turned):
        c, S = self.c, s.upper()
        foot, w = c['foot' + S], c['free' + S][:, 0]
        hip, Dp = P[f'thigh_{s}'], D['pelvis']
        ankle, F, Ry = ankle_goal(foot, s)
        long = reach(3.)
        need = self.planted[s] & (self.auto_heel > 0) & (foot[:, 4] >= 0) & (np.linalg.norm(ankle - hip, axis=1) > long)
        if need.any():                                            # the leg is too short: the heel lifts, as little as it must
            lo, hi = np.maximum(foot[:, 4], 0), np.maximum(foot[:, 4], self.auto_heel)
            for _ in range(12):
                mid = (lo + hi) / 2
                ok = np.linalg.norm(ankle_goal(foot, s, mid)[0] - hip, axis=1) <= long
                lo, hi = np.where(ok, lo, mid), np.where(ok, mid, hi)
            a2, F2, _ = ankle_goal(foot, s, hi)
            ankle, F = np.where(need[:, None], a2, ankle), np.where(need[:, None, None], F2, F)
        ankle = ankle + self.raise_foot[s][:, None] * Z
        fwd, pf = turn(Ry, -Y), turn(Dp, -Y)
        out = np.broadcast_to(X, hip.shape) if self.yaw0 is None else turn(rot(Z, turned - self.yaw0), X)
        flat = lambda v: unit(v * (1, 1, 0))
        pole = unit(flat(fwd) * .75 + flat(pf) * .25 + sg * out * .06)
        side = turn(Dp, X)
        if w.any():                                               # the free leg, seen from the hip
            v = c['leg' + S] * (sg, 1, 1) * STAGE
            space = Dp if self.clip.legspace[S] == 'pelvis' else rot(Z, turned) if self.clip.legspace[S] == 'heading' else None
            v = turn(space, v) if space is not None else v
            goal = hip + v
            local = turn(back(Dp), unit(v))
            knee = turn(Dp, turn(between(-Z, local), turn(rot(Z, sg * c['knee' + S][:, 0]), -Y)))
            k = w[:, None]
            lead = np.hstack([k ** 1.7, k ** 1.7, k])             # straight up off the floor, and down on it from above: no skimming
            ankle = ankle * (1 - lead) + (goal + self.raise_foot[s][:, None] * Z) * lead
            pole = unit(pole * (1 - k) + knee * k)
        if self.clip.soft_knees and w.any():                      # from the swing to the floor the leg opens steadily, and never all the way
            d, most = ankle - hip, reach(self.clip.soft_knees)
            size = lambda v: np.linalg.norm(v, axis=1)
            far = size(ankle_goal(foot, s)[0] - hip)
            far = np.where(far > .93 * most, most * (.93 + .07 * np.tanh((far / most - .93) / .07)), far)
            far = far * (1 - w) + size(goal - hip) * w
            ankle = np.where(self.planted[s][:, None], ankle, hip + d * (far / np.maximum(size(d), 1e-9))[:, None] + self.raise_foot[s][:, None] * Z)
        knee_at, end = two_bone(hip, ankle, THIGH, CALF, pole, 3., 150.)
        u, v = unit(knee_at - hip), unit(end - knee_at)
        h = np.cross(u, v)                                        # the knee's hinge, kept on the character's left
        h = np.where(np.linalg.norm(h, axis=1)[:, None] > 1e-5, h, np.cross(pole, u))
        keep = np.where(dot(h, side) >= 0, 1., -1.)
        h = unit(h) * np.where(w > .5, 1., keep)[:, None]
        D[f'thigh_{s}'] = frame(u, h) @ frame(_rest('thigh', 'calf', s), X).T
        D[f'calf_{s}'] = frame(v, h) @ frame(_rest('calf', 'foot', s), X).T
        toe = Ry @ rot(X, foot[:, 5])                             # toes stay flat while the heel rolls
        toe = np.where((foot[:, 4] < 0)[:, None, None], F, toe)
        if w.any():
            loose = D[f'calf_{s}'] @ rot(X, c['flex' + S][:, 0])
            F, toe = mix(F, loose, w), mix(toe, loose @ rot(X, c['toe' + S][:, 0]), w)
        D[f'foot_{s}'] = F
        D[f'ball_{s}'] = D[f'ball_leaf_{s}'] = toe
        return np.where(self.planted[s] & (w == 0), np.linalg.norm(ankle - end, axis=1), 0)

    # ------------------------------------------------------------------------------------ arms
    def arm(self, D, P, s, sg):
        c, S = self.c, s.upper()
        C = D['spine_03']
        tgt = P['_sh'] + turn(C, c['hand' + S] * STAGE + self.push[s])
        held = c['held' + S]
        w = held[:, 0]
        if w.any():
            tgt = tgt + (held[:, 1:4] * STAGE - tgt) * w[:, None]
        cl = P['spine_03'] + turn(C, OFF[f'clavicle_{s}'])
        sh = cl + turn(C, OFF[f'upperarm_{s}'])
        want = turn(back(C), unit(tgt - sh))
        up = np.polyval(COLLAR, want[:, 2]) + c['shrug' + S][:, 0]
        fw = np.clip(-want[:, 1] - .35, -.8, .8) * 16
        D[f'clavicle_{s}'] = C @ rot(Z, -sg * fw) @ rot(Y, -sg * up)          # the collarbone goes with the hand
        sh = cl + turn(D[f'clavicle_{s}'], OFF[f'upperarm_{s}'])
        e = np.radians(c['elbow' + S][:, 0])                                  # 0 = elbow hangs down, 90 = straight out
        behind = .30 + .8 * np.maximum(-want[:, 2], 0) ** 2                   # a hanging arm bends backwards
        pole = turn(C, np.stack([sg * np.sin(e), behind, -np.cos(e)], -1))
        if self.swing[s].any():
            line = unit(tgt - sh)
            pole = pole - line * dot(pole, line)[..., None]
            a = -sg * self.swing[s][:, None]                                  # forward and up is positive for both arms
            pole = pole * np.cos(a) + np.cross(line, pole) * np.sin(a)
        elb, wr = two_bone(sh, tgt, UPPER, FORE, pole, 12., 142.)
        u, v = unit(elb - sh), unit(wr - elb)
        h = unit(np.cross(u, v))
        h0 = -sg * Z
        D[f'upperarm_{s}'] = frame(u, h) @ frame(_rest('upperarm', 'lowerarm', s), h0).T
        f0 = _rest('lowerarm', 'hand', s)
        fore = frame(v, h) @ frame(f0, h0).T
        rest_hand = frame(sg * X, -Z).T
        H = frame(turn(C, c['point' + S] * STAGE), turn(C, c['palm' + S] * STAGE)) @ rest_hand
        if (w * held[:, 4]).any():
            H = mix(H, frame(held[:, 5:8] * STAGE, held[:, 8:11] * STAGE) @ rest_hand, w * held[:, 4])
        sw, tw = swing_twist(back(fore) @ H, f0)
        v = rotvec(sw)
        a = np.degrees(np.linalg.norm(v, axis=1))
        lim = np.where(w * held[:, 4] > .5, 85., 62.)                         # soft wrist limit; a leaning hand bends further
        k = lim * .6
        sw = np.where((a > k)[:, None, None], rot(np.where(a[:, None] > 1e-6, v, X), k + (lim - k) * np.tanh((a - k) / (lim - k))), sw)
        sane = np.flatnonzero(a < 105)                                        # beyond that the wish points back into the forearm
        if len(sane) in (0, len(a)):
            sane = np.arange(len(a))
        tw[sane] = np.unwrap(tw[sane], period=360)                            # no jump at the 180 degree seam
        tw = tw - 360 * np.round(tw[sane[0]] / 360)
        if len(sane) < len(a):                                                # the wrist swings from the last good frame to the next
            t = np.arange(len(a))
            i = np.clip(np.searchsorted(sane, t, 'right') - 1, 0, None)
            j = np.clip(np.searchsorted(sane, t), None, len(sane) - 1)
            i, j = sane[i], sane[j]
            u = np.where(j > i, (t - i) / np.maximum(j - i, 1), 0.)
            sw, tw = mix(sw[i], sw[j], ease(u)), tw[i] + (tw[j] - tw[i]) * ease(u)
        tw = 95 * np.tanh(tw / 95)
        D[f'lowerarm_{s}'] = fore @ rot(f0, tw * .5)
        D[f'hand_{s}'] = fore @ sw @ rot(f0, tw)
        curl, spread = many(c['curl' + S], 9), many(c['spread' + S], 5)
        shut = ease(np.clip((curl[:, 1:].mean(1) - .70) / .16, 0, 1))
        for i, f in enumerate(FINGERS):
            ax = FINGER_AXIS[f, s]
            B = D[f'hand_{s}'] @ rot(-Z, sg * spread[:, i])
            if f == 'thumb':
                flex = np.array([22, 40, 48]) * np.clip(curl[:, :1], -.25, 1)
                v, *bend = FIST_THUMB
                over = rot(unit(v * (1, sg, sg)), np.full(self.n, np.degrees(np.linalg.norm(v))))
                B = D[f'hand_{s}'] @ mix(back(D[f'hand_{s}']) @ B @ rot(ax, flex[:, 0]), over, shut)
                flex = np.stack([0 * shut, *(flex[:, j] + (b - flex[:, j]) * shut for j, b in ((1, bend[0]), (2, bend[1])))], -1)
            else:                                                             # the knuckle may bend back a little, the rest may not
                base, mid = np.clip(curl[:, 2*i-1], -.22, 1), np.clip(curl[:, 2*i], 0, 1)
                flex = np.stack([(68 + 3 * i) * base, 92 * mid, 58 * mid], -1) + np.array([FIST_KNUCKLES[i-1], *FIST_ROLL]) * shut[:, None]
                B = D[f'hand_{s}'] @ rot(X, FIST_LEAN[i-1] * shut) @ rot(-Z, sg * (spread[:, i] + FIST_TURN[i-1] * shut))
            t = np.cumsum(flex, 1)
            for j, b in enumerate(('01', '02', '03')):
                D[f'{f}_{b}_{s}'] = B @ rot(ax, t[:, j])
            D[f'{f}_04_leaf_{s}'] = D[f'{f}_03_{s}']

    # ------------------------------------------------------------------------------------ head
    def head(self, D, P, B):
        """The head covers most of the way to the target, the eyes the rest; upside down it follows the chest."""
        c = self.c
        Cst = D['spine_03']
        head0 = P['spine_03'] + turn(Cst, P0['Head'] - P0['spine_03'])
        look = c['look'] * STAGE
        if self.clip.world_look:                                  # a fixed place in the world, seen from the moving platform
            look = turn(back(self.R), look - self.T)
        to = turn(back(B), look - head0)
        chest, nodding = c['chest'], c['nod'][:, 0]
        yaw = np.degrees(np.arctan2(to[:, 0], -to[:, 1]))
        pit = -np.degrees(np.arctan2(to[:, 2] - .11, np.hypot(to[:, 0], to[:, 1])))
        rel = (yaw - chest[:, 0] + 180) % 360 - 180
        nod = pit * .85 + nodding
        nod = chest[:, 1] + soft(nod - chest[:, 1], 58.)          # a neck only bends so far
        H = B @ ypr(np.stack([chest[:, 0] + 74 * np.tanh(rel * .92 / 74), nod, chest[:, 2] * .30], -1))
        if 'spot' in c:                                           # full turn: hold the target, whip round, find it again
            whip, own = c['spot'].T
            gone = -chest[:, 0] - (c['root'][:, 3] if self.clip.platform else 0)
            rel = gone + (rel - gone + 180) % 360 - 180 + whip
            rel = rel / (1 + (np.abs(rel) / 80) ** 6) ** (1 / 6)
            tip = part(ypr(chest) @ rot(Z, -chest[:, 0]), .33)
            H = mix(H, B @ tip @ ypr(np.stack([chest[:, 0] + rel, nod, 0 * nod], -1)), own)
        over = ease((np.degrees(np.arccos(np.clip(B[:, 2, 2], -1, 1))) - 15) / 40)
        if over.any():                                            # tumbling: look where the neck can reach, else straight ahead
            local = unit(turn(back(Cst), look - head0))
            ang = np.degrees(np.arccos(np.clip(-local[:, 1], -1, 1)))
            go = 62 * np.tanh(ang / 62) * ease((165 - ang) / 60)
            H = mix(H, Cst @ rot(np.cross(-Y, local) + 1e-9 * X, go) @ rot(X, nodding), over)
        if c['headown'].any():
            H = mix(H, Cst @ ypr(c['head']), c['headown'][:, 0])
        D['neck_01'], D['Head'] = mix(Cst, H, .45), H
        self.gaze = look

    # ------------------------------------------------------------------------------------ one pass over all frames
    def pose(self, pelvis, arms=True):
        c, n = self.c, self.n
        B = ypr(c['tumble'])
        D = {'root': np.broadcast_to(np.eye(3), (n, 3, 3)), 'pelvis': B @ ypr(c['pelvis'])}
        Cst = B @ ypr(c['chest'])
        rel = back(D['pelvis']) @ Cst
        D['spine_01'], D['spine_02'], D['spine_03'] = D['pelvis'] @ part(rel, .28), D['pelvis'] @ part(rel, .64), Cst
        P = {'root': np.zeros((n, 3)), 'pelvis': pelvis}
        for b in ('spine_01', 'spine_02', 'spine_03', 'thigh_l', 'thigh_r'):
            p = rig.PARENT[b]
            P[b] = P[p] + turn(D[p], OFF[b])
        self.seat(D, P)
        self.head(D, P, B)
        turned = c['pelvis'][:, 0] + c['tumble'][:, 0]
        self.short = np.maximum(*(self.leg(D, P, s, sg, turned) for s, sg in SIDES))
        for s, sg in SIDES:
            self.arm(D, P, s, sg)
        for b in rig.DRAPE:                                       # the cloth keeps still here; drape.py moves it when the clip is finished
            D[b] = D[rig.PARENT[b]]
        for b in rig.ORDER:
            if b not in P:
                p = rig.PARENT[b]
                P[b] = P[p] + turn(D[p], OFF[b])
        del P['_sh']
        return D, P

    @staticmethod
    def seat(D, P):
        """The middle between the shoulders, from which the hands are placed."""
        P['_sh'] = P['spine_03'] + turn(D['spine_03'], MID_SHOULDER - P0['spine_03'])

    def balance(self, goal, pz):
        """The pose whose centre of mass stands on goal (frames, 2) with the pelvis at height pz."""
        pel = getattr(self, '_pel', None)
        pel = np.column_stack([goal if pel is None else pel[:, :2], pz])
        for _ in range(8):
            D, P = self.pose(pel)
            err = goal - centre(P)[:, :2]
            pel = pel + np.column_stack([err * .97, 0 * pz])
            if np.abs(err).max() < 2e-5:
                break
        self._pel = pel
        return D, P

    def highest(self, pel, knee=9.):
        """The highest pelvis that lets every standing foot be reached with a softly bent knee."""
        D = ypr(self.c['tumble']) @ ypr(self.c['pelvis'])
        lim = np.full(self.n, 9.)
        for s, _ in SIDES:
            foot = self.c['foot' + s.upper()]
            hip = turn(D, OFF[f'thigh_{s}']) + np.column_stack([pel[:, :2], 0 * pel[:, 0]])
            for heel in (None, np.where(foot[:, 4] < 0, foot[:, 4], np.maximum(foot[:, 4], self.auto_heel))):      # a landing heel stays down
                a = ankle_goal(foot, s, heel)[0]
                L = reach(np.where(self.auto_heel > 0, 4., knee))
                top = a[:, 2] + np.sqrt(np.maximum(L ** 2 - (hip[:, 0] - a[:, 0]) ** 2 - (hip[:, 1] - a[:, 1]) ** 2, .01)) - hip[:, 2]
                best = top if heel is None else np.maximum(best, top)
            stands = self.c['free' + s.upper()][:, 0] < .02
            lim = np.where(stands, np.minimum(lim, best), lim)
        return lim


def soft(a, lim):
    """a, but never past +-lim, and unchanged up to 60 % of it."""
    k = lim * .6
    return np.where(np.abs(a) > k, np.sign(a) * (k + (lim - k) * np.tanh((np.abs(a) - k) / (lim - k))), a)


def many(v, size):
    """One number per hand -> the nine curl or five spread values it has always meant."""
    if v.shape[1] == size:
        return v
    return np.array([(fingers if size == 9 else fan)(r) for r in v])


# ------------------------------------------------------------------------------------------ the path of the body

def differences(m, order, loop):
    """Rows that take the second or third difference over frames; a loop runs on into its first frame."""
    k = {2: (1, -2, 1), 3: (-1, 3, -3, 1)}[order]
    rows = range(m) if loop else range(m - order)
    A = np.zeros((len(rows), m))
    for r, i in enumerate(rows):
        for d, v in enumerate(k):
            A[r, (i + d) % m] += v
    return A, (np.arange(len(rows)) + 1) % m if order == 2 else None


class Track:
    """What carries the body on each frame, and the two paths that follow from it: sideways (where) and up (how high)."""

    def __init__(self, clip, body):
        self.clip, self.body, n = clip, body, clip.frames
        self.n, self.loop = n, clip.loop
        self.m = n - 1 if clip.loop else n                        # a loop's last frame is its first one
        t = np.arange(1, n + 1)
        self.air, self.gravity = np.zeros(n, bool), np.ones(n)
        for f0, f1, g, _ in clip.airs:
            inside = (t > (-9 if f0 is None else f0)) & (t < (1e4 if f1 is None else f1))
            self.air |= inside
            self.gravity[inside] = g
        share = lambda spans: np.max([ease((t - f0 + into) / into) * ease((f1 + out - t) / out) for f0, f1, into, out, *_ in spans]
                                     or [np.zeros(n)], 0)
        self.carried, self.lying = share(clip.floats), share(clip.lying)
        self.D2, self.mid = differences(self.m, 2, self.loop)
        self.D3 = differences(self.m, 3, self.loop)[0]

    def ground(self):
        """Outline of the soles that can push, per frame, and whether there are any."""
        c, n, body = self.body.c, self.n, self.body
        area, any_ = np.zeros((n, 8, 2)), np.zeros(n, bool)
        for i in range(n):
            pts = []
            for s, sg in SIDES:
                on = body.planted[s]
                if not on[i] or (not self.loop and i > 0 and not on[i-1]) or (i + 2 < n and not on[i:i+3].all()):
                    continue                                      # it takes weight a frame after it lands and gives it back early
                x, y, _, yaw, pitch, _ = c['foot' + s.upper()][i]
                rear = .15 if pitch < 4 else .015                 # on the ball of the foot only the front carries
                front = .05 if pitch > -4 else -.13               # on the heel only the back does
                pts += [np.array([x, -y]) + (rot(Z, yaw) @ [sg * w, -l, 0])[:2] for w in (-.03, .045) for l in (-rear, front)]
            if pts:
                area[i], any_[i] = outline(pts), True
        return area, any_

    def wish(self, resting=False):
        """Where the author wants the pressure under the feet: `weight` on the left foot plus `lean`, (frames, 2). resting: without the
        shift towards the standing foot that a step brings with it; that is where a body at rest on the first or last frame is."""
        c = self.body.c
        w = c['weight']
        if resting and not self.clip.loads:
            w = np.array([float(self.clip._val('weight', f)[0]) for f in range(1, self.n + 1)])[:, None]
        at = {}
        for s, _ in SIDES:                                        # centre of pressure: just ahead of the arch
            x, y, _, yaw, pitch, _ = c['foot' + s.upper()].T
            rear = .055 * (1 - np.clip(pitch / 40, 0, 1))
            at[s] = np.stack([x, -y], -1) - turn(rot(Z, yaw), -Y)[:, :2] * rear[:, None]
        return at['r'] * (1 - w) + at['l'] * w + c['lean'] * (1, -1)

    def where(self, height, offset):
        """Path of the centre of mass over the ground, (frames, 2). height: of the centre of mass; offset: from the pelvis to it."""
        clip, m = self.clip, self.m
        cop = smooth(self.wish(), .8, self.loop)
        if clip.platform:
            R, T = self.body.R, self.body.T
            area = self.ground()[0] if clip.grounded else None
            aim = self.body.c['aim'] * (1, -1, 1) if 'aim' in self.body.c else np.zeros((self.n, 3))
            return balance_path(cop, [self.wish()[0], self.wish()[-1]], R, T, height, self.loop, area, aim)
        cop, rows = cop[:m], []
        lift = np.gradient(np.gradient(height)) * FPS ** 2 + G
        push = np.zeros((m, m))
        k = height[self.mid] / np.maximum(lift[self.mid], 4.)
        push[self.mid] = -self.D2 * (k * FPS ** 2)[:, None]
        push += np.eye(m)                                         # com - k * acceleration = centre of pressure
        air, held = self.air[:m], np.maximum(self.carried, self.lying)[:m]
        stands = ~air & (held < .98)
        stands[[] if self.loop else [0, -1]] = False
        flying = np.isin(self.mid, np.flatnonzero(air))
        rows.append((10 * self.D2[flying] * .1 * FPS ** 2, np.zeros((flying.sum(), 2))))
        if held.any():
            i = np.flatnonzero(held > 0)
            goal = self.body.c['hips'][:m, :2] * (1, -1) if self.body.rolled is None else self.body.rolled[:m]
            rows.append((np.eye(m)[i] * 6 * held[i][:, None], (goal + offset[:m, :2])[i] * 6 * held[i][:, None]))
        if 'aim' in self.body.c:
            aim = self.body.c['aim'][:m] * (1, -1, 1)
            pull = np.sqrt(aim[:, 2:])
            rows.append((np.eye(m) * pull, aim[:, :2] * pull))
        rows.append((self.D3 * 3., np.zeros((len(self.D3), 2))))
        if not self.loop:
            rows += self.ends(self.wish(True), 1e3, offset)
        A, b = np.vstack([r[0] for r in rows]), np.vstack([r[1] for r in rows])
        w, share = 1 - held[stands], push[stands]
        w = w[:, None]
        area, any_ = self.ground()
        fit = clip.grounded and (stands & any_[:m]).any()
        if not fit:
            x = np.linalg.lstsq(np.vstack([share * w, A]), np.vstack([cop[stands] * w, b]), rcond=None)[0]
        else:                                                     # settle between the wish, the soles and everything else (ADMM)
            on = any_[:m][stands] & (held[stands] < .3)
            rho = np.where(on, 4., 0.)[:, None]
            flow = .5 * np.diff(np.eye(len(share)), axis=0) * (np.diff(np.flatnonzero(stands)) == 1)[:, None]
            M = np.linalg.pinv(np.vstack([share * np.sqrt(w ** 2 + rho), flow @ share, A]))
            want, foot = cop[stands], area[:m][stands]
            rest = np.vstack([np.zeros((len(flow), 2)), b])
            q, u = np.where(on[:, None], pull_in(want, foot), want), np.zeros_like(want)
            root = np.maximum(np.sqrt(w ** 2 + rho), 1e-6)
            for _ in range(500):
                x = M @ np.vstack([(w ** 2 * want + rho * (q - u)) / root, rest])
                p = share @ x
                q = np.where(on[:, None], pull_in(p + u, foot), p)
                u = np.where(on[:, None], u + p - q, 0)
        return np.vstack([x, x[:1]]) if self.loop else x

    def ends(self, wish, pin, offset):
        """Rows for the first and last frames: at rest over the feet, or passing through a pose with a given speed."""
        clip, m, out = self.clip, self.m, []
        E = np.eye(m)
        for side, i, j, speed in ((0, 0, 1, clip.enter), (1, m - 1, m - 2, clip.leave)):
            if clip.still[side] and max(self.lying[i], self.carried[i]) > .5:       # lies or hangs still: only the speed is known
                out.append((pin * (E[[j]] - E[[i]]), np.zeros((1, 2))))
            elif clip.still[side]:
                out.append((pin * E[[i, j] + ([m - 3] if side else [])], np.repeat(wish[[-1 if side else 0]], 2 + side, 0) * pin))
            else:
                v = np.array(speed) * (1, -1) / FPS
                out.append((pin * (E[[j]] - E[[i]]) * (-1 if side else 1), v[None] * pin))
                seat = clip.root_seat[side]
                if seat is not None:                              # the hips have to be over the root as in the clip next door
                    a = np.radians(clip.turned if side else 0.)
                    seat = (seat[0] * np.cos(a) + seat[1] * np.sin(a), seat[1] * np.cos(a) - seat[0] * np.sin(a))
                    at = (np.array(clip.travel if side else clip.begin_at) + seat) * (1, -1) + offset[i, :2]
                    out.append((pin * E[[i]], at[None] * pin))
                elif side == 0:
                    out.append((pin * E[[0]], wish[:1] * pin))
        return out

    def height(self, offset, limit, floor):
        """Height of the pelvis on every frame. offset: centre of mass above the pelvis; limit: what the legs can reach;
        floor: the height at which the lowest point of the body just touches the ground."""
        clip, m, c = self.clip, self.m, self.body.c
        E, k = np.eye(m), .1 * FPS ** 2
        air, held, lying = self.air[:m], self.carried[:m], self.lying[:m]
        want = STAND - c['sink'][:m, 0]
        w = np.where(air, 0., 1.) * (1 - np.maximum(held, lying))
        t = np.arange(1, m + 1)
        for f0, f1, _, _ in clip.airs:                            # around a jump the body needs room to swing through
            for f, sg in ((f0, -1), (f1, 1)):
                if f is not None:
                    near = (t - f) * sg
                    w = np.where((near > 0) & (near < 5), np.minimum(w, .08), w)
        rows = [(E * w[:, None], want * w), (self.D3 * 1.6, np.zeros(len(self.D3)))]
        for part_, goal in ((held, c['hips'][:m, 2]), (lying, floor[:m])):
            if part_.any():
                rows.append((E * 6 * part_[:, None], goal * 6 * part_))
        com = self.D2 @ offset[:m] * k
        fly = np.isin(self.mid, np.flatnonzero(air)) & (np.maximum(held, lying)[self.mid] < .5)
        if fly.any():
            rows.append((10 * self.D2[fly] * k, 10 * (-G * self.gravity[self.mid[fly]] * .1 - com[fly])))
        for f0, f1, _, v in clip.airs:
            if v is not None:
                i = (f1 - 2) if f0 is None else (f0 - 1)
                rows.append((50 * (E[[i + 1]] - E[[i]]) * FPS * .1,
                             50 * np.array([(-v if f0 is None else v) / FPS - (offset[i + 1] - offset[i])]) * FPS * .1))
        if not self.loop:
            for side, i in ((0, [0, 1]), (1, [m - 1, m - 2])):
                if clip.still[side]:
                    j = i[0]
                    level = floor[j] if lying[j] > .5 else c['hips'][j, 2] if held[j] > .5 else min(want[j], limit[j])
                    rows.append((300 * E[i], np.full(2, 300 * level)))
        A, b = np.vstack([r[0] for r in rows]), np.concatenate([r[1] for r in rows])
        extra, fall = np.zeros(m, bool), np.zeros(len(self.D2), bool)
        drop = -.85 * G * .1 - com                                # nobody sinks faster than he falls
        down, may = np.zeros(m, bool), (lying > 0) | (air & bool(clip.lying))
        for _ in range(14):
            z = np.linalg.lstsq(np.vstack([A, 40 * E[extra], 60 * E[down], 8 * self.D2[fall] * k]),
                                np.concatenate([b, 40 * (limit[:m] - .0005)[extra], 60 * floor[:m][down], 8 * drop[fall]]), rcond=None)[0]
            low = (z < floor[:m] - .001) & may & ~down            # no part of a lying body goes into the ground
            over = (z > limit[:m]) & ~extra
            fast = (self.D2 @ z * k < drop - .02) & ~fall & ~fly & (np.maximum(held, lying)[self.mid] < .3)
            if not over.any() and not fast.any() and not low.any():
                break
            extra, fall, down = extra | over, fall | fast, down | low
        return np.r_[z, z[:1]] if self.loop else z
