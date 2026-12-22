"""The move language: every bending move is a set of timed body controls, plus contact and effect events.

The moves themselves are in moves_hero.py, moves_core.py and moves_more.py.

Reading a key:  m.k(12, wt=.5, chest=(-40, 8, 0), handL=(.05, .22, -.40))
  -> by frame 12, half the weight is on the left foot, the chest is turned 40 deg right and leans 8 deg
     forward, and the left hand is 5 cm out, 22 cm ahead and 40 cm below the left shoulder.
Each control only moves between its own keys, so hips, chest, arms and fingers overlap naturally.

The life layer: extra articulation. It is optional; a move that uses none of it is not changed at all.
  m.natural()                        automatic details for the whole move (call it before the first m.step()):
       hips=1    the pelvis drops a few degrees on the side that carries no weight, the ribs stay level
       head=2.5  eyes and head start to turn this many frames before the body does
       wrist=1   the hand trails while the arm speeds up and snaps through when it brakes (15 deg at most)
       roll=.8   frames between neighbouring fingers when a hand opens or closes, little finger first
       steps=1   m.step() peels the heel off, leaves over the toes and lands heel first (ball first going back or sideways)
       sway=1    held hands keep drifting a few millimetres, so a hold never freezes
  m.k(7, clavR=(-4, -9))             right collarbone 4 deg down and 9 deg back; clavL is independent of it
  m.k(6, breath=1).k(20, breath=-1)  breathe in on the load, out on the strike; replaces the idle breathing
  m.k(20, fanL=(-.1, 0, .1, .2))     extra curl for index, middle, ring and little finger (1 = closed)
  m.k(15, rollL=1).k(22, rollL=-1)   finger order: + little finger first, - index first; size = frames between fingers
  m.k(14, whipL=1.2)                 the elbow opens 1.2 frames after the upper arm swings (whip, not push)
  m.k(16, flexL=(30, 1))             set the elbow directly: 30 deg bent; 1 = this angle counts, 0 = the hand position decides
  m.k(15, rideL=1).k(20, rideL=0)    the forearm carries the hand along, then the wrist flicks into the keyed direction
Everything fades to nothing at the first and last frame, so moves still start and end in the shared guard. It also works in
mirror() and Chain without extra work.
"""
import json
import numpy as np
from .contract import JOINTS_LOCAL, SCALE, LIFT
from .solver import mat_quat, frame_from, ypr, unit, axis_rot, HEEL_BACK

FPS = 30


def ori(fingers, palm):
    """Hand direction from where the fingers point and where the palm faces, both as (out, fwd, up)."""
    return tuple(mat_quat(frame_from(fingers, palm)))


# channel: (size, default)
UP_FWD, PALM_IN = (.15, .62, .77), (-.72, .5, -.2)
CHANNELS = {
    'bend': 1, 'wt': 1, 'com': 2, 'pelvis': 3, 'chest': 3, 'head': 3, 'gaze': 3, 'knee': 1, 'shrug': 1,
    'footL': 5, 'footR': 5, 'handL': 3, 'handR': 3, 'oriL': 4, 'oriR': 4, 'poleL': 3, 'poleR': 3,
    'gripL': 3, 'gripR': 3, 'root': 6,
    'clavL': 2, 'clavR': 2, 'breath': 1, 'fanL': 4, 'fanR': 4, 'rollL': 1, 'rollR': 1, 'whipL': 1, 'whipR': 1,
    'flexL': 2, 'flexR': 2, 'rideL': 1, 'rideR': 1}

GUARD = dict(
    bend=16.5, wt=.50, com=(0, .005), pelvis=(-20, 4, 0), chest=(-27, 5, 0), head=(0, 0, 0), gaze=(0, 4, 1.62),
    knee=1, shrug=0,
    footL=(.175, .15, 0, 0, 0), footR=(-.175, -.15, 0, -34, 0),
    handL=(.16, .35, -.10), handR=(-.05, .32, -.17), oriL=ori(UP_FWD, PALM_IN), oriR=ori((-.05, .60, .80), PALM_IN),
    poleL=(.55, -.25, -1), poleR=(.55, -.25, -1), gripL=(.20, .25, .25), gripR=(.24, .2, .3),
    root=(0, 0, 0, 0, 0, 0),                       # lat, fwd, up, yaw, pitch, roll
    clavL=(0, 0), clavR=(0, 0), breath=0, fanL=(0,) * 4, fanR=(0,) * 4, rollL=0, rollR=0, whipL=0, whipR=0,
    flexL=(90, 0), flexR=(90, 0), rideL=0, rideR=0)

# frequently used hand directions (fingers, palm) in (out, fwd, up)
PALM_UP = ori((.1, 1, .05), (0, -.05, 1))
PALM_DOWN = ori((.05, 1, .1), (0, .1, -1))
PALM_FWD = ori((.05, .30, .95), (0, 1, -.3))
PALM_THRUST = ori((.1, .55, .83), (-.05, .85, -.5))
SCOOP = ori((.0, .75, -.65), (-.1, .55, .8))
FIST_IN = ori((0, 1, 0), (-1, 0, 0))              # thumb-up fist
FIST_DOWN = ori((-.15, 1, 0), (0, 0, -1))
FIST_UP = ori((-.05, .35, .94), (0, -1, .35))     # uppercut: knuckles up, palm to self
FIST_CHAMBER = ori((0, 1, 0), (-.2, 0, 1))
SIDE_IN = ori((-.1, .95, .3), (-1, -.05, .1))
OPEN, SOFT, FIST = (0, .9, 0), (.22, .25, .25), (1, 0, 1)


class Move:
    def __init__(self, mid, title, frames, element, root_mode='extract', chapter=None):
        self.id, self.title, self.frames, self.element = mid, title, frames, element
        self.root_mode, self.chapter = root_mode, chapter
        self.tracks = {c: {} for c in CHANNELS}
        self.events, self.contacts, self.fx = [], [], []
        self.effect_frame = frames // 2
        self.tremor = []                           # (start, end, amount in degrees)
        self.life = dict(hips=0., head=0., wrist=0., steps=0., sway=0.)
        self.touch = []                            # (foot, start, end): heel or ball already down, sole not flat yet
        self.g = dict(GUARD)
        self.k(1, **GUARD)

    @property
    def action(self):
        return f'Bend_{self.id}_v01'

    def k(self, f, **ch):
        for c, v in ch.items():
            v = np.atleast_1d(np.asarray(v, float))
            assert v.size == CHANNELS[c], (self.id, f, c)
            self.tracks[c][float(f)] = v
        return self

    def natural(self, hips=1., head=2.5, wrist=1., roll=.8, steps=1., sway=1.):
        """Switch on the automatic details (see the top of this file). 0 switches one off."""
        self.life = dict(hips=hips, head=head, wrist=wrist, steps=steps, sway=sway)
        return self.k(1, rollL=roll, rollR=roll)

    def hold(self, a, b, *chs):
        """Repeat the value a control has at key a on frame b."""
        for c in chs:
            self.tracks[c][float(b)] = self.tracks[c][float(a)].copy()
        return self

    def last(self, c, f):
        ks = [t for t in self.tracks[c] if t <= f]
        return self.tracks[c][max(ks)]

    def step(self, s, a, b, lat, fwd, yaw, lift=.055, heel=16, toe=12, land=1.8, peel=2.5):
        """Foot leaves the ground after frame a and is flat and still from frame b.

        Only with natural(): the heel starts to rise 'peel' frames before a, the toes come up by 'toe' degrees for a heel
        landing, and the heel (or ball) touches down 'land' frames before b."""
        c = 'foot' + s
        if self.life['steps']:
            return self._stride(s, a, b, np.array([lat, fwd, 0, yaw, 0.]), lift, heel, toe, land, peel)
        p = self.last(c, a).copy()
        p[2] = 0
        t = self.tracks[c]
        t[float(a)] = p
        q = np.array([lat, fwd, 0, yaw, 0.])
        t[float(b)] = q
        d = b - a
        t[a + d * .28] = np.array([*(p[:2] * .90 + q[:2] * .10), lift * .55, p[3] * .85 + q[3] * .15, max(heel, p[4] * .9)])
        t[a + d * .62] = np.array([*(p[:2] * .36 + q[:2] * .64), lift, p[3] * .35 + q[3] * .65, heel * .25])
        return self

    def _stride(self, s, a, b, q, lift, heel, toe, land, peel):
        """A step with a real roll at both ends, written as closely spaced foot keys."""
        t = self.tracks['foot' + s]
        p = self.last('foot' + s, a).copy()
        p[2] = 0
        go = q[:2] - p[:2]
        fw = np.array([np.sin(np.radians(q[3])), np.cos(np.radians(q[3]))])
        ahead = np.clip((go @ fw - .04) / .10, 0, 1) * np.clip(1.6 * (go @ fw) / max(np.linalg.norm(go), 1e-6) - .4, 0, 1)
        end = -toe * ahead if ahead > .25 else 9.                          # toes up, or heel up for back and side steps
        a0 = max(a - peel, max(k for k in t if k <= a))                    # a foot that is already rolled up just goes on
        td = b - land
        off = max(heel, p[4]) if a0 < a else p[4]
        ks = {a0: p[4], a: off, a + .3 * (td - a): max(off, heel) * 1.12, td: end, b: 0.}
        tilt = pchip(sorted(ks), [ks[k] for k in sorted(ks)])
        on = lambda v, f: heel_point([*v[:2], 0, v[3], tilt(f)])           # heel path while turning on the old / new spot
        h0, h1 = on(p, a), on(q, td)
        v0, v1 = (h0 - on(p, a - .02)) / .02 * (a0 < a), (on(q, td + .02) - h1) / .02
        T = td - a

        def swing(f, up):
            u = (f - a) / T
            w = u * u * u * (10 - 15 * u + 6 * u * u)
            h = h0 * (1 - w) + h1 * w + T * v0 * (u - 6 * u**3 + 8 * u**4 - 3 * u**5) + T * v1 * (-4 * u**3 + 7 * u**4 - 3 * u**5)
            h[2] += up * 16 * (u - u * u) ** 2
            return foot_value(h, p[3] + (q[3] - p[3]) * w, tilt(f)), h[2]
        up, fs = 0., np.linspace(a, td, 24)[1:-1]
        while up < .14:                                                    # just high enough for the wanted clearance
            low = [min(v[2], h) for v, h in (swing(f, up) for f in fs)]
            if min(low) >= 0 and max(low) >= .8 * lift:
                break
            up += .004
        for k in [k for k in t if a0 < k <= b]:
            del t[k]
        t[float(a0)] = p
        for f in np.unique(np.concatenate([np.arange(a0, b, .25), [a, td, *zero_crossing(tilt, a, td)]])):
            if a0 < f < b:
                on_ground = p if f <= a else q
                t[float(f)] = np.array([*on_ground[:2], 0, on_ground[3], tilt(f)]) if f <= a or f >= td else swing(f, up)[0]
        t[float(b)] = q
        self.touch.append(('foot_' + s.lower(), td, b))
        return self

    def heel(self, s, *keys):
        """Roll a planted foot on its ball: (frame, heel degrees[, yaw])."""
        c = 'foot' + s
        for f, h, *y in keys:
            p = self.last(c, f).copy()
            p[2], p[4] = 0, h
            if y:
                p[3] = y[0]
            self.tracks[c][float(f)] = p
        return self

    def guard(self, f, off=(0, 0), skip=()):
        """Return every control (not in skip) to guard on frame f; feet are placed with step()."""
        g = dict(GUARD)
        g['gaze'] = (g['gaze'][0] + off[0], g['gaze'][1] + off[1], g['gaze'][2])
        g['root'] = (off[0], off[1], 0, 0, 0, 0)
        for s in 'LR':
            v = np.array(g['foot' + s])
            v[0] += off[0]
            v[1] += off[1]
            g['foot' + s] = v
        return self.k(f, **{c: v for c, v in g.items() if c not in skip})

    def ev(self, f, name, kind, **data):
        self.events.append(dict(frame=f, name=name, kind=kind, **data))
        return self

    def planted(self, s, a, b):
        self.contacts.append(dict(foot='foot_' + s.lower(), start=a, end=b,
                                  space='platform' if self.root_mode == 'carry' else 'world'))
        return self

    # -- sampling -------------------------------------------------------------------------------------
    def compile(self):
        self._c = {}
        for c, t in self.tracks.items():
            fs = np.array(sorted(t))
            vs = np.array([t[f] for f in fs])
            if c.startswith('ori'):
                for i in range(1, len(vs)):
                    if np.dot(vs[i], vs[i-1]) < 0:
                        vs[i] = -vs[i]
            self._c[c] = (fs, vs, pchip_slopes(fs, vs))
        self._breathes = bool(np.any(self._c['breath'][1]))
        return self

    LAG = {'oriL': .7, 'oriR': .7, 'gripL': .5, 'gripR': .5}

    def sample(self, f, only=None):
        """All control values (or just the named ones) at (fractional) frame f."""
        out = {}
        near = np.clip(min(f - 1, self.frames - f) / 3, 0, 1)            # no blur on the first / last frame
        ease = lambda n: smooth(min(f - 1, self.frames - f) / n)         # 0 on the first and last frame, 1 from n frames in
        lead = self.life['head'] * ease(8)
        lag = {c: d * np.clip((self.frames - f) / 4, 0, 1) for c, d in self.LAG.items()}
        for c, (fs, vs, ms) in self._c.items():
            if only and c not in only:
                continue
            if c.startswith('foot') or c == 'root':
                out[c] = hermite(fs, vs, ms, f)              # never smoothed: contacts stay exact
            else:
                # small Gaussian blur turns the curves' speed changes into soft ones (no acceleration jumps)
                t = f + lead if c == 'gaze' and lead else f - lag.get(c, 0)
                out[c] = sum(w * hermite(fs, vs, ms, t + d * near) for d, w in BLUR)
        if only:
            return out
        self._living(out, f, near, ease, lag)
        env = np.clip(min(f - 1, self.frames - f) / 6, 0, 1)
        env = env * env * (3 - 2 * env)
        b = 0. if self._breathes else np.sin((f - 1) / FPS * 2 * np.pi * .42)
        g = -1 if getattr(self, 'mirror_of', None) else 1
        out['chest'] = out['chest'] + env * np.array([0, -.8 * b, .3 * g * np.sin(f * .13)])
        out['shrug'] = out['shrug'] + env * .9 * b
        out['head'] = out['head'] + env * np.array([.7 * g * np.sin(f * .11 + 1), .6 * b, .5 * g * np.sin(f * .09)])
        for a, z, amt in self.tremor:
            e = np.clip(min(f - a, z - f) / 4, 0, 1) * amt
            n = lambda p, q: np.sin(f * p + q) * .6 + np.sin(f * p * 1.73 + q * 2) * .4
            out['chest'] = out['chest'] + e * np.array([n(1.9, 0), n(2.3, 1) * .6, n(1.7, 2) * .6])
            for s, q in (('L', 0), ('R', 2)):
                out['hand' + s] = out['hand' + s] + e * .004 * np.array([n(2.1, q), n(1.8, q + 1), n(2.4, q + 2)])
        return out

    def _living(self, out, f, near, ease, lag):
        """The parts of the life layer that only need the move's own curves (the solver adds the physical ones)."""
        out['auto'] = np.array([self.life['hips'], self.life['wrist']]) * ease(6)
        for S in 'LR':
            out['flex' + S], out['ride' + S] = out['flex' + S] * [1, ease(6)], out['ride' + S] * ease(6)
        if self._breathes:                                       # in: ribs lift, shoulders rise and open, elbows float out
            b = out['breath'][0]
            out['chest'] = out['chest'] + [0, -2.4 * b, 0]
        for i, S in enumerate('LR'):
            if self._breathes:
                out['clav' + S] = out['clav' + S] + [2.4 * b, -1.5 * b]
                out['pole' + S] = out['pole' + S] + [.10 * b, 0, 0]
            late = out['whip' + S][0] * ease(6)
            if late:                                                       # direction now, reach as it was 'late' frames ago
                h = out['hand' + S]
                r = sum(w * hermite(*self._c['hand' + S], f - late + d * near) for d, w in BLUR)
                out['hand' + S] = h * np.linalg.norm(r) / np.linalg.norm(h)
            if self.life['sway']:
                k, q = self.life['sway'] * ease(8), 2.1 * (i ^ bool(getattr(self, 'mirror_of', None)))
                w = lambda a, c: np.sin(f * a + q + c) * .6 + np.sin(f * a * 1.62 + 2 * q + c) * .4
                out['hand' + S] = out['hand' + S] + k * np.array([.003 * w(.17, 0), .004 * w(.13, 1), .005 * w(.15, 2)])
            # one curl value per finger joint: rows thumb, index, middle, ring, little; columns knuckle to tip
            grip = out['grip' + S]
            curl = np.full((5, 3), grip[0])
            curl[0] = grip[2]
            r = out['roll' + S][0] * ease(6)
            if r:
                wait = np.array([[1.2 * abs(r) + .8 * r], [1.5 * r], [.5 * r], [-.5 * r], [-1.5 * r]])
                wait = wait + abs(r) * np.array([-.4, 0, .4])              # and each finger unrolls from the knuckle outwards
                ts = f - lag['grip' + S] - wait
                v = sum(w * hermite_at(*self._c['grip' + S], ts.ravel() + d * near) for d, w in BLUR).reshape(5, 3, 3)
                curl = np.vstack([v[:1, :, 2], v[1:, :, 0]])
            curl[1:] += out['fan' + S][:, None]
            out['curl' + S] = curl


BLUR = [(-1.2, .06), (-.6, .24), (0, .40), (.6, .24), (1.2, .06)]

# foot shape, for steps: distance from the heel's floor point to the ball joint, and height of the ball joint
BALL_AHEAD = (JOINTS_LOCAL['foot_l'][1] - JOINTS_LOCAL['ball_l'][1]) * SCALE + HEEL_BACK
BALL_UP = JOINTS_LOCAL['ball_l'][2] * SCALE + LIFT


def smooth(u):
    """0 to 1 with no jump in speed or acceleration."""
    u = min(max(u, 0.), 1.)
    return u * u * u * (10 - 15 * u + 6 * u * u)


def ball_from_heel(tilt):
    a = np.radians(max(tilt, 0.))                                          # toes up: the foot turns on the heel instead
    return BALL_AHEAD * np.cos(a) + BALL_UP * np.sin(a), BALL_UP * (np.cos(a) - 1) - BALL_AHEAD * np.sin(a)


def heel_point(v):
    """Where the heel's floor point is for a foot control value (lateral, forward, up)."""
    r, dz = ball_from_heel(v[4])
    y = np.radians(v[3])
    return np.array([v[0] - np.sin(y) * r, v[1] - np.cos(y) * r, v[2] - dz])


def foot_value(h, yaw, tilt):
    """The foot control value that puts the heel point at h."""
    r, dz = ball_from_heel(tilt)
    y = np.radians(yaw)
    return np.array([h[0] + np.sin(y) * r, h[1] + np.cos(y) * r, h[2] + dz, yaw, tilt])


def zero_crossing(fn, a, b):
    """The moment a falling curve passes zero between a and b (as a list, empty if it does not)."""
    if fn(a) <= 0 or fn(b) >= 0:
        return []
    for _ in range(40):
        m = (a + b) / 2
        a, b = (m, b) if fn(m) > 0 else (a, m)
    return [a]


def pchip_slopes(x, y):
    """Fritsch-Carlson slopes: smooth curves that never overshoot a key, so holds really hold."""
    m = np.zeros_like(y)
    if len(x) < 3:
        return m
    h = np.diff(x)[:, None]
    d = np.diff(y, axis=0) / h
    w1, w2 = 2 * h[1:] + h[:-1], h[1:] + 2 * h[:-1]
    with np.errstate(divide='ignore', invalid='ignore'):
        r = (w1 + w2) / (w1 / d[:-1] + w2 / d[1:])
    m[1:-1] = np.where(d[:-1] * d[1:] > 0, r, 0)
    return m


def pchip(x, y):
    """One smooth curve through single values, as a function."""
    x, y = np.asarray(x, float), np.asarray(y, float)[:, None]
    m = pchip_slopes(x, y)
    return lambda t: float(hermite(x, y, m, t)[0])


def hermite_at(x, y, m, ts):
    """hermite() for many times at once."""
    t = np.clip(ts, x[0], x[-1])
    if len(x) == 1:
        return np.repeat(y, len(t), 0)
    i = np.clip(np.searchsorted(x, t, 'right') - 1, 0, len(x) - 2)
    h = (x[i+1] - x[i])[:, None]
    u = (t - x[i])[:, None] / h
    return ((1 + 2*u) * (1-u)**2 * y[i] + u * (1-u)**2 * h * m[i] + u*u * (3 - 2*u) * y[i+1] + u*u * (u-1) * h * m[i+1])


def hermite(x, y, m, t):
    t = min(max(t, x[0]), x[-1])
    i = int(np.clip(np.searchsorted(x, t, 'right') - 1, 0, max(len(x) - 2, 0)))
    if len(x) == 1:
        return y[0].copy()
    h = x[i+1] - x[i]
    u = (t - x[i]) / h
    return ((1 + 2*u) * (1-u)**2 * y[i] + u * (1-u)**2 * h * m[i] + u*u * (3 - 2*u) * y[i+1] + u*u * (u-1) * h * m[i+1])


def mirror(m, mid, title):
    """Left / right mirrored copy."""
    o = Move(mid, title, m.frames, m.element, m.root_mode)
    swap = lambda n: n[:-1] + {'L': 'R', 'R': 'L'}[n[-1]] if n[-1] in 'LR' else n
    o.tracks = {c: {} for c in CHANNELS}
    sign = {'com': (-1, 1), 'pelvis': (-1, 1, -1), 'chest': (-1, 1, -1), 'head': (-1, 1, -1), 'gaze': (-1, 1, 1),
            'root': (-1, 1, 1, -1, 1, -1), 'footL': (-1, 1, 1, -1, 1), 'footR': (-1, 1, 1, -1, 1)}
    for c, t in m.tracks.items():
        for f, v in t.items():
            v = 1 - v if c == 'wt' else v * np.array(sign.get(c, np.ones(len(v))))
            o.tracks[swap(c)][f] = v
    sb = lambda b: b[:-1] + {'l': 'r', 'r': 'l'}[b[-1]] if b[-2:] in ('_l', '_r') else b
    for e in m.events:
        e = dict(e)
        e['name'] = {'_L_': '_R_', '_R_': '_L_'}.get(e['name'][-8:-5], None) and \
            e['name'][:-8] + {'_L_': '_R_', '_R_': '_L_'}[e['name'][-8:-5]] + e['name'][-5:] or e['name']
        if 'bone' in e:
            e['bone'] = sb(e['bone'])
        for v in ('target', 'direction'):
            if v in e:
                e[v] = (-e[v][0], *e[v][1:])
        o.events.append(e)
    o.contacts = [dict(c, foot=sb(c['foot'])) for c in m.contacts]
    o.touch = [(sb(n), a, b) for n, a, b in m.touch]
    o.fx, o.effect_frame, o.tremor, o.life = m.fx, m.effect_frame, m.tremor, m.life
    o.mirror_of = m.id
    return o


class Chain:
    """Two moves joined by an overlap: the end of the first cross-fades into the start of the second.

    Both halves already have the feet in the guard stance inside the overlap, so the feet stay locked."""

    def __init__(self, mid, title, a, b, overlap, chapter):
        self.id, self.title, self.a, self.b, self.n, self.chapter = mid, title, a, b, overlap, chapter
        self.shift = a.frames - overlap
        self.frames = self.shift + b.frames
        self.element, self.root_mode, self.effect_frame = a.element, 'extract', a.effect_frame
        up = lambda d: {k: (v + self.shift if k in ('frame', 'start', 'end', 'on', 'off', 'hit') else v) for k, v in d.items()}
        self.events = [dict(e) for e in a.events] + [dict(frame=self.shift + 1, name='CHAIN_BLEND', kind='state',
                                                          overlap_frames=overlap)] + [up(e) for e in b.events]
        self.contacts = [dict(c, end=min(c['end'], a.frames)) for c in a.contacts] + \
            [dict(up(c), **({'start': a.frames} if c['start'] == 1 else {})) for c in b.contacts]
        self.fx = list(a.fx) + [up(e) for e in b.fx]
        self.touch = a.touch + [(n, i + self.shift, j + self.shift) for n, i, j in b.touch]

    action = Move.action

    def compile(self):
        self.a.compile(), self.b.compile()
        return self

    def sample(self, f, only=None):
        u = (f - self.shift - 1) / (self.n - 1)
        if u <= 0:
            return self.a.sample(f, only)
        y = self.b.sample(max(f - self.shift, 1), only)
        if u >= 1:
            return y
        x = self.a.sample(min(f, self.a.frames), only)
        w = u * u * u * (10 - 15 * u + 6 * u * u)
        for c in y:
            if c.startswith('ori') and np.dot(x[c], y[c]) < 0:
                x[c] = -x[c]
            if c.startswith('foot') or c == 'root':              # already in guard on both sides: never blend
                y[c] = x[c] if f <= self.a.frames else y[c]
            else:
                y[c] = x[c] * (1 - w) + y[c] * w
        return y


def library():
    """All moves in reel order."""
    from .moves_hero import e01, e02, e04, w01, w04                       # here, because those files import this one
    from .moves_core import e03, s01, s02
    from .moves_more import s03, s04, w02, w03, w05, r01
    a = [e01(), e02(), e04(), e04('Uppercut'), e04('Hammer'),
         Chain('E02E04_WallGauntlets_Chain', 'Stone Wall > Rock Gauntlets', e02(), e04(), 9, 'Hero 2'),
         w01(), w04(), Chain('W01W04_JetTide_Chain', 'Water Jet > Tidal Rush', w01(), w04(), 8, 'Hero 3'),
         e03(), s01(), s02(), s03(), s04(), mirror(s04(), 'S04_Dodge_Mirror', 'Dodge (right, mirrored)'),
         w02(), w03(), w05(), w05(True), r01()]
    return [m.compile() for m in a]
