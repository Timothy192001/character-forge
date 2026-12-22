"""The move language: every bending move is a set of timed body controls, plus contact and effect events.

The moves themselves are in moves_hero.py, moves_core.py and moves_more.py.

Reading a key:  m.k(12, wt=.5, chest=(-40, 8, 0), handL=(.05, .22, -.40))
  -> by frame 12, half the weight is on the left foot, the chest is turned 40 deg right and leans 8 deg
     forward, and the left hand is 5 cm out, 22 cm ahead and 40 cm below the left shoulder.
Each control only moves between its own keys, so hips, chest, arms and fingers overlap naturally.
"""
import json
import numpy as np
from .solver import mat_quat, frame_from, ypr, unit, axis_rot

FPS = 30


def ori(fingers, palm):
    """Hand direction from where the fingers point and where the palm faces, both as (out, fwd, up)."""
    return tuple(mat_quat(frame_from(fingers, palm)))


# channel: (size, default)
UP_FWD, PALM_IN = (.15, .62, .77), (-.72, .5, -.2)
CHANNELS = {
    'bend': 1, 'wt': 1, 'com': 2, 'pelvis': 3, 'chest': 3, 'head': 3, 'gaze': 3, 'knee': 1, 'shrug': 1,
    'footL': 5, 'footR': 5, 'handL': 3, 'handR': 3, 'oriL': 4, 'oriR': 4, 'poleL': 3, 'poleR': 3,
    'gripL': 3, 'gripR': 3, 'root': 6}

GUARD = dict(
    bend=16.5, wt=.50, com=(0, .005), pelvis=(-20, 4, 0), chest=(-27, 5, 0), head=(0, 0, 0), gaze=(0, 4, 1.62),
    knee=1, shrug=0,
    footL=(.175, .15, 0, 0, 0), footR=(-.175, -.15, 0, -34, 0),
    handL=(.16, .35, -.10), handR=(-.05, .32, -.17), oriL=ori(UP_FWD, PALM_IN), oriR=ori((-.05, .60, .80), PALM_IN),
    poleL=(.55, -.25, -1), poleR=(.55, -.25, -1), gripL=(.20, .25, .25), gripR=(.24, .2, .3),
    root=(0, 0, 0, 0, 0, 0))                       # lat, fwd, up, yaw, pitch, roll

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

    def hold(self, a, b, *chs):
        """Repeat the value a control has at key a on frame b."""
        for c in chs:
            self.tracks[c][float(b)] = self.tracks[c][float(a)].copy()
        return self

    def last(self, c, f):
        ks = [t for t in self.tracks[c] if t <= f]
        return self.tracks[c][max(ks)]

    def step(self, s, a, b, lat, fwd, yaw, lift=.055, heel=16):
        """Foot leaves the ground after frame a and is flat and still from frame b."""
        c = 'foot' + s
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
        return self

    LAG = {'oriL': .7, 'oriR': .7, 'gripL': .5, 'gripR': .5}

    def sample(self, f):
        """All control values at (fractional) frame f."""
        out = {}
        near = np.clip(min(f - 1, self.frames - f) / 3, 0, 1)            # no blur on the first / last frame
        for c, (fs, vs, ms) in self._c.items():
            if c.startswith('foot') or c == 'root':
                out[c] = hermite(fs, vs, ms, f)              # never smoothed: contacts stay exact
            else:
                # small Gaussian blur turns the curves' speed changes into soft ones (no acceleration jumps)
                t = f - self.LAG.get(c, 0) * np.clip((self.frames - f) / 4, 0, 1)
                out[c] = sum(w * hermite(fs, vs, ms, t + d * near) for d, w in BLUR)
        env = np.clip(min(f - 1, self.frames - f) / 6, 0, 1)
        env = env * env * (3 - 2 * env)
        b = np.sin((f - 1) / FPS * 2 * np.pi * .42)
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


BLUR = [(-1.2, .06), (-.6, .24), (0, .40), (.6, .24), (1.2, .06)]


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
    o.fx, o.effect_frame, o.tremor = m.fx, m.effect_frame, m.tremor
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

    action = Move.action

    def compile(self):
        self.a.compile(), self.b.compile()
        return self

    def sample(self, f):
        u = (f - self.shift - 1) / (self.n - 1)
        if u <= 0:
            return self.a.sample(f)
        y = self.b.sample(max(f - self.shift, 1))
        if u >= 1:
            return y
        x = self.a.sample(min(f, self.a.frames))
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
