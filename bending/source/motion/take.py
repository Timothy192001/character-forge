"""Read one of the CC0 clips in assets/animations.glb as controls, so that a new clip can start from natural, recorded-looking motion.

    t = Take('Roll', 3, 40, frames=30)                    # source frames 3 to 40, squeezed into 30 frames
    m.follow(t, 5, 34, into=5, out=6)                     # the take leads from frame 5 to 34, the keys before and after it

What comes over: pelvis, chest, tumble, head, hands (place, turn, fingers), elbows, sink, hips and the path of the centre of mass
(`aim`). The solver then plants the feet, keeps the balance and clears the arms as for any other clip. Feet only come over when asked
for: `t.feet(m)` for a loop or a whole clip. `python3 bending/source/motion/take.py` lists the clips with their lengths.
"""
import os
import sys

import numpy as np

if __name__ == '__main__':
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    import motion                                                 # noqa: F401
import rig
from glb_pack import Glb
from motion.solver import FINGER_AXIS, FORE, MID_SHOULDER, P0, STAGE, STAND, UPPER, centre
from motion.vec import X, Y, Z, back, dot, frame, rot, smooth, swing_twist, turn, two_bone, unit
from ws_channels import FPS, ease
from ws_solver import FINGERS, SIDES

FILE = os.path.join(rig.ROOT, 'assets', 'animations.glb')
_file = None


def source():
    global _file
    _file = _file or Glb(FILE)
    return _file


def tracks(name):
    """A clip of the file as (rot (f, 65, 4), loc {bone: (f, 3)}) at 30 frames a second."""
    g = source()
    an = next(a for a in g.j['animations'] if a['name'] == name)
    n = int(round(max(g.j['accessors'][s['input']]['max'][0] for s in an['samplers']) * FPS)) + 1
    rot_, loc = np.tile(rig.REST_Q, (n, 1, 1)), {}
    grid = np.arange(n) / FPS
    for c in an['channels']:
        bone, path = g.j['nodes'][c['target']['node']].get('name'), c['target']['path']
        if bone not in rig.INDEX or path == 'scale':
            continue
        t, v = (g.array(an['samplers'][c['sampler']][k]).astype(float) for k in ('input', 'output'))
        t = t[:, 0]
        if path == 'rotation':
            v = v / np.linalg.norm(v, axis=1, keepdims=True)
            v = v * np.cumprod(np.r_[1, np.where((v[1:] * v[:-1]).sum(1) < 0, -1, 1)])[:, None]
        out = np.stack([np.interp(grid, t, v[:, k]) for k in range(v.shape[1])], 1)
        if path == 'rotation':
            rot_[:, rig.INDEX[bone]] = out / np.linalg.norm(out, axis=1, keepdims=True)
        elif bone in ('root', 'pelvis'):
            loc[bone] = out
    for b in ('root', 'pelvis'):
        loc.setdefault(b, np.tile(rig.REST_T[rig.INDEX[b]], (n, 1)))
    return rot_, loc


def angles(M):
    """Matrices -> yaw, pitch, roll in degrees, without jumps over time."""
    p = np.arcsin(np.clip(M[:, 2, 1], -1, 1))
    y, r = np.arctan2(-M[:, 0, 1], M[:, 1, 1]), np.arctan2(-M[:, 2, 0], M[:, 2, 2])
    return np.degrees(np.stack([np.unwrap(y), p, np.unwrap(r)], 1))


class Take:
    def __init__(self, name, f0=1, f1=None, frames=None, turned=0., at=(0., 0.), over=False):
        """turned, at: turn the recording left by so many degrees and move it by (lat, fwd). over: the body goes head over heels, so
        its pitch is read as `tumble`."""
        P, D = rig.tracks_to_motion(*tracks(name))
        n = len(P['pelvis'])
        i = np.linspace(f0 - 1, (f1 or n) - 1, frames or (f1 or n) - f0 + 1)
        self.name, self.n = name, len(i)
        W = rot(Z, turned)
        P = {b: turn(W, self._at(v, i)) + np.array([at[0], -at[1], 0]) for b, v in P.items()}
        D = {b: W @ self._turns(m, i) for b, m in D.items()}
        self.P, self.D, self.com = P, D, centre(P)
        c = self.c = {}
        B = np.broadcast_to(np.eye(3), (self.n, 3, 3))
        if over:
            up = turn(D['pelvis'], Z)
            head = np.degrees(np.unwrap(np.arctan2(-up[:, 1], up[:, 2])))
            c['tumble'] = np.stack([0 * head, head, 0 * head], 1)
            B = rot(X, head)
        c['pelvis'], c['chest'] = angles(back(B) @ D['pelvis']), angles(back(B) @ D['spine_03'])
        C = D['spine_03']
        c['head'], c['headown'] = angles(back(C) @ D['Head']), np.ones((self.n, 1))
        c['hips'] = P['pelvis'] * STAGE
        c['sink'] = STAND - P['pelvis'][:, 2:]
        c['aim'] = np.column_stack([self.com[:, :2] * STAGE[:2], np.full(self.n, 1.5)])
        middle = P['spine_03'] + turn(C, MID_SHOULDER - P0['spine_03'])
        for s, sg in SIDES:
            S = s.upper()
            c['hand' + S] = turn(back(C), P[f'hand_{s}'] - middle) * STAGE
            H = back(C) @ D[f'hand_{s}'] @ frame(sg * X, -Z)
            c['point' + S], c['palm' + S] = H[:, :, 0] * STAGE, H[:, :, 1] * STAGE
            c['elbow' + S] = self._elbow(P, C, s, sg)[:, None]
            c['curl' + S], c['spread' + S] = self._fingers(D, s, sg)
            c['shrug' + S] = np.zeros((self.n, 1))

    @staticmethod
    def _at(v, i):
        a = np.minimum(i.astype(int), len(v) - 2)
        return v[a] + (v[a + 1] - v[a]) * (i - a)[:, None]

    @staticmethod
    def _turns(m, i):
        from motion.vec import mix
        a = np.minimum(i.astype(int), len(m) - 2)
        return mix(m[a], m[a + 1], i - a)

    def _elbow(self, P, C, s, sg):
        """The angle of the solver's elbow control that comes nearest to the recorded elbow."""
        sh, hand, elbow = (turn(back(C), P[f'{b}_{s}']) for b in ('upperarm', 'hand', 'lowerarm'))
        want = unit(hand - sh)
        best, out = np.full(self.n, 9.), np.zeros(self.n)
        for e in np.arange(-60, 161, 4.):
            behind = .30 + .8 * np.maximum(-want[:, 2], 0) ** 2
            pole = np.stack([np.full(self.n, sg * np.sin(np.radians(e))), behind, np.full(self.n, -np.cos(np.radians(e)))], -1)
            d = np.linalg.norm(two_bone(sh, hand, UPPER, FORE, pole, 3., 150.)[0] - elbow, axis=1)
            out, best = np.where(d < best, e, out), np.minimum(d, best)
        return smooth(out, 1.2)

    def _fingers(self, D, s, sg):
        curl, spread, H = np.zeros((self.n, 9)), np.zeros((self.n, 5)), D[f'hand_{s}']
        for i, f in enumerate(FINGERS):
            ax = FINGER_AXIS[f, s]
            bend = [swing_twist(back(a) @ b, ax)[1] for a, b in ((H, D[f'{f}_01_{s}']), (D[f'{f}_01_{s}'], D[f'{f}_02_{s}']))]
            if f == 'thumb':
                curl[:, 0] = np.clip(bend[1] / 40, -.2, 1)
            else:
                curl[:, 2*i-1], curl[:, 2*i] = np.clip(bend[0] / (68 + 3 * i), -.22, 1), np.clip(bend[1] / 92, 0, 1)
        return curl, spread

    def lay(self, c, f0, f1, into, out, only, but, clip):
        n = clip.frames
        t = np.arange(1, n + 1)
        into, out = min(into, f0 - 1), min(out, n - f1)           # the first and last frame belong to the keys
        w = (ease((t - f0 + into) / into) if into else (t >= f0) * 1.) * (ease((f1 + out - t) / out) if out else (t <= f1) * 1.)
        i = np.clip(t - f0, 0, self.n - 1)
        for name, v in self.c.items():
            base = name.rstrip('LR') if name[-1] in 'LR' else name
            if (only and not {name, base} & set(only)) or {name, base} & set(but):
                continue
            have = c.get(name)
            if have is None:
                have = np.zeros((n, v.shape[1]))
                if name == 'aim':
                    have[:, :2] = v[i][:, :2]
            c[name] = have + (v[i] - have) * w[:, None]

    # ------------------------------------------------------------------------------------ feet
    def paths(self, belt=None, low=.035, slow=.45):
        """The recorded feet with every standing phase nailed to the ground: {'L': Path, 'R': Path}. belt: for a loop that stays in
        place, the speed (lat, fwd) in m/s at which the ground runs backwards; None measures it, (0, 0) for clips that travel."""
        speed, out, raw = {}, {}, {}
        for s, _ in SIDES:
            F, ball = self.D[f'foot_{s}'], self.P[f'ball_{s}'] * STAGE
            y, p, _ = angles(F).T
            toe = angles(self.D[f'ball_{s}'])[:, 1]
            raw[s] = np.column_stack([ball[:, :2], ball[:, 2] - P0[f'ball_{s}'][2], y, p, toe])
            speed[s] = np.gradient(ball[:, :2], axis=0) * FPS
        if belt is None:
            on = np.concatenate([speed[s][raw[s][:, 2] < low * .6] for s in 'lr'])
            belt = -np.median(on, 0)
        belt = np.array(belt, float)
        loop = bool(np.abs(belt).max() > .05)
        for s, _ in SIDES:
            v = raw[s][:-1].copy() if loop else raw[s].copy()
            m = len(v)
            on = ((v[:, 2] < low) & (np.linalg.norm(speed[s] + belt, axis=1) < slow)[:m] & (v[:, 5] < 16))      # then only the toe tips touch
            for i in range(0 if loop else 1, m if loop else m - 1):                 # no gaps or contacts of a single frame
                if on[i-1] == on[(i+1) % m] != on[i]:
                    on[i] = on[i-1]
            first = int(np.argmin(on)) if loop else 0             # a loop is read from a frame in which this foot is in the air
            v, on, t = np.roll(v, -first, 0), np.roll(on, -first), np.arange(m)
            spans = [(r[0], r[-1]) for r in np.split(np.flatnonzero(on), np.flatnonzero(np.diff(np.flatnonzero(on)) > 1) + 1) if len(r) > 1]
            fix, known = np.zeros((m, 2)), np.zeros(m, bool)
            for a, b in spans:
                r = np.arange(a, b + 1)
                place = np.median(v[r, :2] + belt * r[:, None] / FPS, 0)
                fix[r], known[r] = place - belt * r[:, None] / FPS - v[r, :2], True
            if known.any():
                x = np.concatenate([t[known] + r for r in ((-m, 0, m) if loop else (0,))])       # a loop's swing goes on over the seam
                for k in range(2):
                    fix[:, k] = np.interp(t, x, np.tile(fix[known, k], len(x) // known.sum()))
                v[:, :2] += np.where(known[:, None], fix, smooth(np.vstack([fix, fix[:1]]), 1., True)[:m] if loop else smooth(fix, 1.))
            v[:, 2] = np.where(known, 0, np.maximum(v[:, 2], 0))
            v[:, 4] = np.where(known & (np.abs(v[:, 4]) < 4), 0, v[:, 4])
            v[:, 5] = np.where(known, 0, v[:, 5])
            stands = []
            for a, b in spans:
                a, b = (a + first) % m + 1, (b + first) % m + 1
                stands += [[int(a), int(b)]] if a <= b else [[1, int(b)], [int(a), m + 1]]
            if loop:
                v = np.roll(v, first, 0)
                v = np.vstack([v, v[:1]])
            out[s.upper()] = Path(v, sorted(stands))
        self.belt = tuple(belt)
        return out


class Path:
    """A foot as numbers per frame, to be used as clip.paths['L']."""

    def __init__(self, rows, stands):
        self.rows, self.stands = np.asarray(rows, float), stands

    def __call__(self, f):
        i = np.clip(f - 1, 0, len(self.rows) - 1)
        a = min(int(i), len(self.rows) - 2)
        return self.rows[a] + (self.rows[a + 1] - self.rows[a]) * (i - a)


if __name__ == '__main__':
    for a in source().j['animations']:
        r, loc = tracks(a['name'])
        P, _ = rig.tracks_to_motion(r, loc)
        d = (P['pelvis'][-1] - P['pelvis'][0]) * STAGE
        print(f"{a['name']:26} {len(r):4} frames   the hips move {d[0]:+.2f} left, {d[1]:+.2f} forward, {d[2]:+.2f} up")
