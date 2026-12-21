"""The bending library: every move as timed body controls, plus contact and effect events.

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


# =====================================================================================================
# HERO 1
# =====================================================================================================
def e01():
    m = Move('E01_Splitstone', 'Splitstone Wedge', 46, 'earth', chapter='Hero 1')
    m.k(7, bend=50, wt=.40, pelvis=(-32, 7, 0), chest=(-43, 13, -3), gaze=(0, 2.4, .9), shrug=-3,
        handL=(.09, .25, -.41), handR=(.15, .10, -.42), oriL=SCOOP, oriR=SCOOP, gripL=(.45, .1, .4), gripR=(.5, .1, .4))
    m.step('L', 7, 12, .175, .43, -4)
    m.k(12, bend=46, wt=.50, pelvis=(-31, 8, 0), chest=(-43, 14, -3), gaze=(0, 2.0, .6), poleL=(.6, -.3, -1),
        handL=(.12, .28, -.42), handR=(.17, .10, -.43))
    m.k(14, gripL=(.4, .1, .35), gripR=(.45, .1, .35))
    m.k(15.5, handL=(.17, .40, -.24), oriL=ori((0, .95, .3), (-.2, -.2, .95)))
    m.k(17, bend=37, wt=.60, pelvis=(-11, 6, 0), chest=(-26, 9, 0), handR=(.13, .29, -.31),
        oriR=ori((0, .95, .2), (-.25, -.1, .95)))
    m.k(20, bend=32, wt=.64, com=(0, .02), pelvis=(-7, 4, 0), chest=(-12, 4, 2), gaze=(0, 2.6, 1.0),
        handL=(.07, .43, .00), handR=(-.03, .40, -.13), oriL=ori((.1, .6, .8), (-.25, -.65, .7)),
        oriR=ori((0, .8, .6), (-.35, -.5, .8)), gripL=OPEN, gripR=OPEN, shrug=3)
    m.k(24, bend=36, wt=.60, com=(0, .01), pelvis=(-8, 4, 0), chest=(-11, 5, 1), gaze=(0, 3.6, 1.5),
        handL=(.09, .37, -.02), handR=(.00, .34, -.12), gripL=(.1, .6, .1), gripR=(.1, .6, .1), shrug=1)
    m.k(28, wt=.22, bend=31)
    m.step('L', 28, 34, .175, .15, 0)
    m.k(33, wt=.22, com=(0, 0), bend=25, pelvis=(-17, 4, 0), chest=(-23, 6, 0),
        handL=(.13, .30, -.17), handR=(-.02, .24, -.22), gaze=(0, 4, 1.62))
    m.guard(46)
    m.effect_frame = 20
    m.ev(7, 'LOAD', 'pose', weight_r=.60).ev(12, 'STEP_L_PLANT', 'contact', bone='ball_l')
    m.ev(20, 'EJECT_WEDGE', 'fx', bone='hand_l', target=(0, 1.55, 0), direction=(0, .55, .84), speed=9.0, cam_shake=.5)
    m.ev(24, 'BRAKE', 'pose')
    m.planted('R', 1, 46).planted('L', 1, 7).planted('L', 12, 28).planted('L', 34, 46)
    m.fx = [dict(kind='wedge', at=(0, 1.55, 0), on=20, off=40)]
    return m


# =====================================================================================================
# HERO 2
# =====================================================================================================
def e02():
    m = Move('E02_StoneWall', 'Stone Wall', 49, 'earth', chapter='Hero 2')
    m.k(3, wt=.26, com=(0, 0))
    m.step('L', 3, 8, .265, .15, 6)
    m.k(8, bend=49, wt=.60, pelvis=(-12, 6, 0), chest=(-14, 11, 0), gaze=(0, 2.4, 1.0), handL=(.17, .25, -.42),
        handR=(.17, .22, -.42), oriL=PALM_UP, oriR=PALM_UP, gripL=(.35, .3, .2), gripR=(.35, .3, .2), shrug=-3)
    m.k(9, wt=.76)
    m.step('R', 9, 14, -.265, -.12, -24)
    m.k(14, bend=46, wt=.50, pelvis=(-8, 7, 0), chest=(-8, 13, 0), handL=(.17, .27, -.43), handR=(.17, .25, -.43),
        gaze=(0, 1.9, .8), gripL=(.55, .1, .4), gripR=(.55, .1, .4))
    m.k(19, bend=25, pelvis=(-6, 3, 0), chest=(-6, 6, 0), handL=(.17, .33, -.30), handR=(.17, .31, -.32), gaze=(0, 2.0, 1.1))
    m.k(22, bend=22, pelvis=(-6, 2, 0), chest=(-6, 1, 0), handL=(.14, .37, -.11), handR=(.14, .35, -.13), gripL=OPEN,
        gripR=OPEN, shrug=4, gaze=(0, 2.4, 1.5))
    m.hold(22, 24, 'oriL', 'oriR') if 22. in m.tracks['oriL'] else m.k(23, oriL=PALM_UP, oriR=PALM_UP)
    m.k(30, bend=34, wt=.57, com=(0, .025), pelvis=(-14, 5, 0), chest=(-20, 9, 2), handL=(.10, .44, -.04),
        handR=(.10, .30, -.17), oriL=PALM_THRUST, oriR=PALM_THRUST, gripL=(.08, .6, .1), gripR=(.12, .4, .15), shrug=2)
    m.hold(30, 33, 'handL', 'oriL', 'wt', 'com')
    m.k(34, handR=(.10, .31, -.16), oriR=PALM_THRUST, wt=.22, bend=31, chest=(-20, 8, 2), com=(0, .01))
    m.step('L', 34, 39, .175, .15, 0, lift=.045)
    m.k(38, handL=(.17, .29, -.28), oriL=PALM_DOWN)
    m.k(39.5, wt=.74, com=(0, 0))
    m.step('R', 39.5, 44, -.175, -.15, -34, lift=.045)
    m.k(41, handR=(.12, .26, -.30), oriR=PALM_DOWN, gaze=(0, 4, 1.62))
    m.guard(49)
    m.effect_frame = 22
    m.ev(8, 'STANCE_L', 'contact', bone='ball_l').ev(14, 'HEELS_DOWN', 'contact', bone='ball_r')
    m.ev(22, 'WALL_RISE', 'fx', bone='hand_l', target=(0, 1.25, 0), size=(1.7, .28, 1.35), rise_frames=8, cam_shake=.4)
    m.ev(30, 'BRACE', 'pose').ev(38, 'WALL_RELEASE', 'fx')
    m.planted('L', 1, 3).planted('L', 8, 34).planted('L', 39, 49).planted('R', 1, 9).planted('R', 14, 39).planted('R', 44, 49)
    m.fx = [dict(kind='wall', at=(0, 1.25, 0), on=19, off=40)]
    return m


def e04(variant='Hook'):
    m = Move('E04_RockGauntlets' + ('' if variant == 'Hook' else '_' + variant), f'Rock Gauntlets ({variant})', 58, 'earth',
             chapter='Hero 2')
    m.k(7, bend=29, pelvis=(-16, 5, 0), chest=(-18, 9, 0), handL=(.09, .27, -.36), handR=(.09, .25, -.36),
        oriL=FIST_IN, oriR=FIST_IN, gripL=(.35, .4, .2), gripR=(.35, .4, .2), gaze=(0, 2.5, 1.15), shrug=-2)
    m.k(13, bend=34, pelvis=(-18, 4, 0), chest=(-22, 5, 0), handL=(.12, .30, -.12), handR=(.08, .27, -.15), oriL=FIST_UP,
        oriR=FIST_UP, gripL=FIST, gripR=FIST, shrug=3, gaze=(0, 3.5, 1.5))
    m.k(16, wt=.26, handL=(.13, .31, -.13))
    m.step('L', 16.5, 22, .185, .36, -4)
    m.k(20, bend=40, wt=.30, com=(0, 0), pelvis=(-36, 5, 0), chest=(-52, 7, -3), gaze=(0, 4, 1.55), handL=(.22, .33, -.10),
        oriL=FIST_IN)
    if variant == 'Hook':
        m.k(20, handR=(.17, .06, -.24), oriR=FIST_CHAMBER, poleR=(.7, -.7, -.6))
        m.k(22.5, handR=(.27, .27, -.14), oriR=FIST_IN, poleR=(1, -.3, -.15))
        m.k(25, handR=(-.04, .43, -.06), oriR=ori((-.75, .6, 0), (-.25, -.3, -.92)), poleR=(1, -.15, .05), pelvis=(9, 5, 0),
            chest=(24, 7, 3))
        m.k(27.5, handR=(-.05, .40, -.07), pelvis=(8, 4, 0), chest=(22, 6, 2))
        m.k(30, poleR=(.9, -.2, -.3))
    elif variant == 'Uppercut':
        m.k(20, handR=(.12, .10, -.38), oriR=FIST_CHAMBER, chest=(-50, 14, -7), bend=45)
        m.k(22.5, handR=(.08, .27, -.36), oriR=ori((-.05, .9, .3), (0, -.3, 1)))
        m.k(25, handR=(-.05, .37, .02), oriR=FIST_UP, pelvis=(8, 1, 0), chest=(19, -2, 4), bend=25, poleR=(.35, -.2, -1))
        m.k(27.5, handR=(-.03, .33, .00), pelvis=(7, 2, 0), chest=(17, 1, 3), bend=29)
    else:                                                      # Hammer: fist stays under the hood opening
        m.k(20.5, handR=(.20, .19, .09), oriR=ori((-.1, .5, .86), (-1, .1, 0)), poleR=(1, -.1, -.35), chest=(-48, -1, -4),
            bend=29)
        m.k(25, handR=(-.02, .41, -.21), oriR=ori((-.1, .97, -.2), (-1, -.1, 0)), pelvis=(6, 10, 0), chest=(16, 17, 2),
            bend=40, poleR=(.8, -.2, -.6))
        m.k(27.5, handR=(-.01, .38, -.20), pelvis=(5, 9, 0), chest=(14, 15, 2), bend=39)
    m.k(24, wt=.60).k(25, com=(0, .03), handL=(.12, .22, -.16)).k(26, wt=.63)
    m.heel('R', (20, 0), (25, 26, -14), (30, 24, -14))
    m.k(29, com=(0, .015), bend=37)
    # compact left lifting strike
    m.k(34, bend=43, wt=.66, pelvis=(15, 6, 0), chest=(30, 12, 5), handL=(.11, .14, -.36), oriL=FIST_CHAMBER,
        handR=(.02, .27, -.14), oriR=FIST_UP, poleR=(.6, -.3, -.9), poleL=(.5, -.5, -1))
    m.heel('R', (35, 14, -20), (40, 6, -26), (43, 0, -34))
    m.k(38, handL=(.09, .27, -.31), oriL=ori((0, .85, .45), (0, -.4, 1)))
    m.k(41, bend=28, wt=.55, com=(0, .01), pelvis=(-8, 2, 0), chest=(-15, -1, -3), handL=(.04, .38, .00), oriL=FIST_UP, shrug=3,
        handR=(-.02, .24, -.16))
    m.k(44, handL=(.05, .34, -.03), chest=(-14, 2, -2), bend=31, wt=.40)
    m.k(47, wt=.24, gripL=FIST, gripR=FIST, oriL=FIST_IN, oriR=FIST_IN)
    m.step('L', 47, 53, .175, .15, 0)
    m.k(49, handL=(.14, .31, -.18), handR=(-.02, .26, -.22), gripL=(.75, .1, .7), gripR=(.75, .1, .7), wt=.23)
    m.k(52, gripL=(.05, .7, 0), gripR=(.05, .7, 0))
    m.guard(58)
    m.effect_frame = 25
    m.ev(13, 'GAUNTLET_ON', 'fx', bones=('lowerarm_l', 'lowerarm_r')).ev(22, 'STEP_L_PLANT', 'contact', bone='ball_l')
    m.ev(25, 'STRIKE_R', 'hit', bone='hand_r', strike=variant.lower(), cam_shake=.7).ev(27, 'RECOIL', 'pose')
    m.ev(41, 'STRIKE_L', 'hit', bone='hand_l', strike='lifting', cam_shake=.5).ev(49, 'GAUNTLET_OFF', 'fx')
    m.planted('R', 1, 58).planted('L', 1, 16).planted('L', 22, 47).planted('L', 53, 58)
    m.fx = [dict(kind='gauntlets', on=13, off=49)]
    return m


# =====================================================================================================
# HERO 3
# =====================================================================================================
def w01():
    m = Move('W01_WaterJet', 'Water Jet', 43, 'water', chapter='Hero 3')
    m.k(8, bend=34, wt=.28, pelvis=(-30, 5, -2), chest=(-40, 12, -6), gaze=(-.3, 2.2, .9), handL=(.02, .27, -.40),
        handR=(.19, .13, -.40), oriL=SCOOP, oriR=SCOOP, gripL=(.35, .1, .25), gripR=(.35, .1, .25), shrug=-2)
    m.k(14, bend=31, wt=.24, pelvis=(-40, 3, -2), chest=(-62, 3, -3), gaze=(0, 4, 1.4), handL=(-.10, .34, -.13),
        handR=(.24, .16, -.07), oriL=ori((-.6, .75, .2), (-.1, -.1, 1)), oriR=ori((.1, .6, .8), (-.7, .6, .1)),
        gripL=(.25, .3, .1), gripR=(.25, .3, .1), poleL=(.8, -.1, -.8), poleR=(.9, -.4, -.6), shrug=2)
    m.step('L', 13, 19, .175, .36, -4, lift=.04)
    m.k(17, bend=34, wt=.42, pelvis=(-24, 4, -1), chest=(-44, 5, -1), handL=(.08, .35, -.19),
        oriL=ori((-.1, .95, .25), (-1, .1, -.1)))
    m.k(20, bend=31, wt=.62, com=(0, .05), pelvis=(-10, 4, 0), chest=(-19, 6, 1), handR=(.02, .27, -.13), gaze=(0, 5, 1.5))
    m.k(21, handL=(.12, .525, -.04), oriL=PALM_THRUST, gripL=(.03, .5, .05), oriR=PALM_THRUST, gripR=(.15, .3, .1),
        poleL=(.6, -.2, -1), poleR=(.6, -.3, -1), shrug=0)
    m.k(24, handL=(.12, .50, -.035), chest=(-17, 5, 1), bend=32)
    m.k(29, handL=(.12, .52, -.05), handR=(.01, .30, -.13), chest=(-15, 7, 1), wt=.63, com=(0, .055), oriL=PALM_THRUST,
        oriR=PALM_THRUST, gripL=(.04, .5, .05), bend=32, pelvis=(-9, 5, 0))
    m.k(32, gripL=(.3, .2, .2), oriL=ori((.05, .8, .5), (-.3, .3, -.9)), wt=.30)
    m.k(33.5, wt=.22, com=(0, 0), handL=(.14, .38, -.14))
    m.step('L', 32.5, 39, .175, .15, 0, lift=.04)
    m.guard(43)
    m.effect_frame = 23
    m.ev(8, 'WATER_GATHER', 'fx', bone='hand_r').ev(19, 'STEP_L_PLANT', 'contact', bone='ball_l')
    m.ev(21, 'JET_ON', 'fx', bone='hand_l', direction=(0, 1, .02), speed=14, radius=.07).ev(29, 'JET_OFF', 'fx')
    m.planted('R', 1, 43).planted('L', 1, 13).planted('L', 19, 32).planted('L', 39, 43)
    m.fx = [dict(kind='orb', on=9, off=21), dict(kind='jet', on=21, off=29)]
    return m


def w04():
    m = Move('W04_TidalRush', 'Tidal Rush', 61, 'water', chapter='Hero 3')
    adv = .46
    m.k(5, wt=.38, handL=(.20, .30, -.28), handR=(.08, .24, -.32), oriR=PALM_DOWN)
    m.k(10, bend=28, wt=.24, pelvis=(-34, 4, -2), chest=(-52, 6, -5), gaze=(0, 3, 1.2), handL=(-.02, .30, -.36),
        handR=(.25, .12, -.20), oriL=SCOOP, oriR=ori((.3, .8, .5), (-.6, .7, .1)), gripL=(.2, .4, .1), gripR=(.2, .4, .1))
    m.k(14, handL=(.00, .33, -.17), handR=(.26, .11, -.05), chest=(-58, 4, -4), poleL=(.8, -.1, -.8), poleR=(.9, -.4, -.6))
    m.step('L', 10, 17, .185, .55, -4, lift=.05)
    m.k(17, bend=30, wt=.52, pelvis=(-26, 6, -1), chest=(-55, 7, -2), handL=(.05, .32, -.16), handR=(.24, .12, -.07),
        oriL=ori((-.2, .8, .55), (-.3, .8, -.5)), oriR=ori((.1, .6, .8), (-.4, .85, -.2)), gaze=(0, 5, 1.4))
    m.heel('R', (12, 0), (17, 16, -28), (23, 36, -12), (31, 44, -8), (40, 54, -8))
    m.k(23, bend=26, wt=.68, com=(0, .04), pelvis=(8, 6, 0), chest=(-22, 8, 0), handL=(.08, .36, -.12), handR=(.12, .27, -.10))
    m.k(27, bend=24, wt=.70, com=(0, .07), pelvis=(12, 6, 0), chest=(13, 9, 1), handL=(.10, .45, -.05), handR=(.03, .46, -.05),
        oriL=PALM_THRUST, oriR=PALM_THRUST, gripL=(.03, .7, 0), gripR=(.03, .7, 0), poleL=(.7, -.2, -.9), poleR=(.7, -.2, -.9), shrug=2)
    m.k(31, handL=(.18, .43, -.05), handR=(-.04, .45, -.05))
    m.k(36, bend=26, wt=.70, com=(0, .06), pelvis=(17, 5, 0), chest=(37, 7, 3), handL=(.24, .37, -.08), handR=(-.06, .42, -.07),
        oriL=ori((.35, .85, .4), (-.3, .5, -.8)), oriR=ori((-.35, .85, .4), (-.1, .5, -.85)), gripL=(.1, .5, .1), gripR=(.1, .5, .1),
        gaze=(0, 5, 1.55))
    m.k(40, bend=32, wt=.78, com=(0, .03), pelvis=(8, 5, 0), chest=(20, 7, 2), handL=(.20, .33, -.17), handR=(-.02, .34, -.17))
    m.step('R', 40, 48, -.175, -.15 + adv, -34, lift=.05, heel=40)
    m.k(47, wt=.72, bend=24, com=(0, 0), pelvis=(-10, 4, 0), chest=(-12, 6, 0), handL=(.17, .31, -.20), handR=(-.02, .27, -.22),
        gripL=SOFT, gripR=SOFT)
    m.k(51, wt=.26, pelvis=(-17, 4, 0), chest=(-22, 6, 0))
    m.step('L', 51, 57, .175, .15 + adv, 0, lift=.03, heel=8)
    m.k(10, root=(0, 0, 0, 0, 0, 0))
    m.guard(61, off=(0, adv))
    m.hold(61, 57, 'root')
    m.effect_frame = 27
    m.ev(17, 'LUNGE_L_PLANT', 'contact', bone='ball_l').ev(27, 'TIDE_ON', 'fx', bones=('hand_l', 'hand_r'), direction=(0, 1, 0),
                                                           speed=7, width=2.4, cam_shake=.6)
    m.ev(40, 'TIDE_OFF', 'fx').ev(48, 'STEP_R_PLANT', 'contact', bone='ball_r')
    m.planted('L', 1, 10).planted('L', 17, 51).planted('L', 57, 61).planted('R', 1, 40).planted('R', 48, 61)
    m.fx = [dict(kind='orb', on=8, off=27), dict(kind='tide', on=27, off=40)]
    return m


# =====================================================================================================
# THE OTHER NINE
# =====================================================================================================
def e03():
    m = Move('E03_SlabShot', 'Slab Shot', 37, 'earth')
    m.k(4, bend=34, wt=.42, pelvis=(-24, 7, 0), chest=(-32, 12, -2), handR=(.12, .20, -.42), gaze=(0, 1.8, .8),
        handL=(.18, .31, -.22), gripR=(.5, .1, .4))
    m.k(9, bend=23, wt=.36, pelvis=(-28, 3, 0), chest=(-37, 3, -2), handR=(.12, .32, -.19), oriR=PALM_UP, gaze=(0, 2.0, 1.3), shrug=2,
        gripR=(.1, .5, .1))
    m.k(13, bend=34, wt=.28, pelvis=(-37, 5, 0), chest=(-56, 6, -3), handR=(.17, .06, -.16), handL=(.24, .34, -.09),
        gaze=(0, 4, 1.45), poleR=(.7, -.7, -.6))
    m.step('L', 11.5, 17, .18, .38, -4, lift=.045)
    m.k(15, oriR=PALM_THRUST).k(16.5, wt=.46, pelvis=(-20, 6, 0), chest=(-44, 7, -1), handR=(.17, .13, -.17))
    m.k(19.5, bend=39, wt=.64, com=(0, .04), pelvis=(6, 6, 0), chest=(20, 9, 2), handR=(.02, .52, -.06), oriR=PALM_THRUST,
        gripR=(.02, .5, 0), handL=(.13, .16, -.26), oriL=FIST_CHAMBER, gripL=(.7, 0, .6), poleL=(.5, -.6, -.8), poleR=(.7, -.2, -.8))
    m.heel('R', (12, 0), (19.5, 24, -14), (24, 22, -14), (31, 0, -34))
    m.k(23, handR=(.02, .46, -.07), chest=(19, 8, 2), wt=.62, com=(0, .03))
    m.k(26, wt=.26, com=(0, 0), chest=(4, 6, 1), pelvis=(-4, 5, 0), handR=(.02, .36, -.13), handL=(.14, .24, -.22))
    m.step('L', 26, 32, .175, .15, 0, lift=.04)
    m.guard(37)
    m.effect_frame = 20
    m.ev(6, 'SLAB_RISE', 'fx', bone='hand_r', target=(0, 1.15, 0)).ev(17, 'STEP_L_PLANT', 'contact', bone='ball_l')
    m.ev(20, 'SLAB_LAUNCH', 'fx', bone='hand_r', direction=(0, 1, .03), speed=13, cam_shake=.5)
    m.planted('R', 1, 37).planted('L', 1, 11).planted('L', 17, 26).planted('L', 32, 37)
    m.fx = [dict(kind='slab', at=(0, 1.15, 0), on=5, hit=20, off=33)]
    return m


def s01():
    m = Move('S01_EarthBlock', 'Earth Block', 43, 'earth')
    m.k(7, bend=39, wt=.44, pelvis=(-24, 6, 0), chest=(-30, 11, -2), handL=(.05, .28, -.37), handR=(.05, .27, -.37), oriL=FIST_DOWN,
        oriR=FIST_DOWN, gripL=(.6, .1, .5), gripR=(.6, .1, .5), gaze=(0, 2.6, 1.2), shrug=-2)
    m.k(14, bend=32, wt=.50, pelvis=(-17, 3, 0), chest=(-18, 3, 0), handL=(.09, .32, .00), handR=(.05, .27, -.04), oriL=FIST_UP,
        oriR=FIST_UP, gripL=FIST, gripR=FIST, shrug=4, gaze=(0, 4, 1.6))
    m.hold(14, 20, 'handL', 'handR', 'chest', 'wt')
    m.k(20, bend=34, com=(0, .015), pelvis=(-18, 4, 0))
    m.k(23, bend=43, wt=.36, com=(0, -.01), pelvis=(-20, 1, 0), chest=(-23, -1, 0), handL=(.09, .28, -.02), handR=(.05, .23, -.06),
        head=(0, 7, 0))
    m.k(29, bend=31, wt=.58, com=(0, .03), pelvis=(-12, 5, 0), chest=(-13, 9, 0), handL=(.10, .41, -.05), handR=(.06, .38, -.08),
        oriL=PALM_THRUST, oriR=PALM_THRUST, gripL=(.05, .5, .05), gripR=(.05, .5, .05), head=(0, 0, 0))
    m.k(32, handL=(.11, .39, -.06), handR=(.05, .36, -.09))
    m.guard(43)
    m.heel('L', (1, 0), (43, 0)).heel('R', (1, 0), (43, 0))
    m.effect_frame = 14
    m.ev(12, 'BLOCK_ON', 'fx', target=(0, .95, 0), size=(.95, .3, 1.25)).ev(22, 'IMPACT', 'hit', cam_shake=.8)
    m.ev(30, 'BLOCK_PUSH', 'fx', direction=(0, 1, 0), speed=3).ev(36, 'BLOCK_OFF', 'fx')
    m.planted('L', 1, 43).planted('R', 1, 43)
    m.fx = [dict(kind='block', at=(0, .95, 0), on=11, off=36)]
    return m


def s02():
    m = Move('S02_MountainSpikes', 'Mountain Spikes', 50, 'earth')
    m.k(3, wt=.27)
    m.step('L', 3, 8.5, .30, .10, 18, lift=.07)
    m.k(8, bend=24, pelvis=(-10, 2, 0), chest=(-11, -2, 0), handL=(.17, .30, .00), handR=(.17, .28, -.02), oriL=FIST_IN, oriR=FIST_IN,
        gripL=FIST, gripR=FIST, shrug=5, poleL=(.9, -.3, -.6), poleR=(.9, -.3, -.6), gaze=(0, 3, 1.5))
    m.k(9, wt=.74)
    m.step('R', 8.5, 15, -.30, -.10, -26, lift=.055)
    m.k(13, handL=(.18, .30, .01), handR=(.18, .29, .00), bend=25)
    m.k(18, bend=48, wt=.50, com=(0, .01), pelvis=(-5, 9, 0), chest=(-5, 16, 0), handL=(.17, .27, -.43), handR=(.17, .27, -.43),
        oriL=PALM_DOWN, oriR=PALM_DOWN, gripL=(.05, .8, 0), gripR=(.05, .8, 0), shrug=-4, gaze=(0, 2.6, .9), knee=2.4)
    m.k(22, bend=48, chest=(-5, 14, 0), handL=(.18, .28, -.41), handR=(.18, .28, -.41), gaze=(0, 3.2, 1.1))
    m.k(29, bend=48, chest=(-7, 9, 0), pelvis=(-6, 7, 0), handL=(.17, .33, -.24), handR=(.17, .32, -.25), oriL=PALM_UP, oriR=PALM_UP,
        gripL=(.4, .3, .2), gripR=(.4, .3, .2), shrug=0, gaze=(0, 4, 1.3))
    m.hold(29, 34, 'bend', 'chest', 'handL', 'handR')
    m.k(35, wt=.50, knee=1.6)
    m.k(38, wt=.26, com=(0, 0), bend=36, handL=(.17, .31, -.25), handR=(.12, .29, -.27))
    m.step('L', 38, 42.5, .175, .15, 0)
    m.k(43, wt=.74, bend=26)
    m.step('R', 42.5, 48.5, -.175, -.15, -34, lift=.045)
    m.guard(50)
    m.effect_frame = 18
    m.ev(14, 'STANCE_SET', 'contact').ev(18, 'SPIKES_ON', 'fx', target=(0, 1.6, 0), rows=3, rise_frames=4, cam_shake=.9)
    m.ev(29, 'SPIKES_SECOND_WAVE', 'fx', target=(0, 2.6, 0), rows=2).ev(40, 'SPIKES_OFF', 'fx')
    m.planted('L', 1, 3).planted('L', 9, 38).planted('L', 43, 50).planted('R', 1, 9).planted('R', 15, 42).planted('R', 49, 50)
    m.fx = [dict(kind='spikes', at=(0, 1.35, 0), on=18, wave2=29, off=42, mat='rock')]
    return m


def s03():
    m = Move('S03_StoneRide', 'Stone Ride', 73, 'earth', root_mode='carry')
    m.k(3, wt=.27)
    m.step('L', 3, 9, .20, .24, -14, lift=.045)
    m.k(9, bend=36, wt=.44, pelvis=(-30, 5, 0), chest=(-36, 9, 0), gaze=(0, 4, 1.2), handL=(.20, .28, -.37), handR=(.20, .16, -.37),
        oriL=PALM_UP, oriR=PALM_UP, gripL=(.4, .1, .3), gripR=(.4, .1, .3))
    m.k(15, bend=48, wt=.45, pelvis=(-36, 7, 0), chest=(-42, 13, 0), handL=(.22, .31, -.30), handR=(.24, .10, -.26), oriL=PALM_DOWN,
        oriR=PALM_DOWN, gripL=(.1, .6, .1), gripR=(.1, .6, .1), poleL=(.9, -.3, -.6), poleR=(.9, -.4, -.6), gaze=(0, 6, 1.4))
    m.k(24, bend=48, wt=.38, com=(0, .02), pelvis=(-36, 8, 3), chest=(-40, 14, 8), handL=(.24, .33, -.21), handR=(.25, .10, -.30))
    m.k(38, bend=48, wt=.52, pelvis=(-38, 7, -3), chest=(-45, 12, -9), handL=(.23, .31, -.31), handR=(.26, .12, -.19))
    m.k(50, bend=48, wt=.55, com=(0, 0), pelvis=(-34, 5, 1), chest=(-38, 7, 3), handL=(.23, .32, -.23), handR=(.24, .12, -.27))
    m.k(58, bend=48, wt=.40, com=(0, -.03), pelvis=(-32, 4, 0), chest=(-35, 6, 0), handL=(.20, .34, -.20), handR=(.20, .18, -.24))
    m.k(63.5, bend=39, wt=.28, com=(0, 0))
    m.step('L', 64, 69, .175, .15, 0, lift=.035)
    m.guard(73)
    m.tracks['root'] = {}
    # platform path: lateral, forward, up, yaw, pitch (nose down +), roll (left +)
    for f, *v in ((1, 0, 0, 0, 0, 0, 0), (11, 0, 0, 0, 0, 0, 0), (17, 0, .12, .10, 0, 3, 0), (24, .06, .70, .15, 3, 2, 4),
                  (31, .16, 1.38, .15, 0, 0, 0), (38, .14, 2.02, .15, -4, 0, -5), (45, .04, 2.55, .15, 0, -1, 0),
                  (52, 0, 2.90, .13, 0, -3, 1), (60, 0, 3.0, .02, 0, 0, 0), (63, 0, 3.0, 0, 0, 0, 0), (73, 0, 3.0, 0, 0, 0, 0)):
        m.k(f, root=v)
    m.effect_frame = 31
    m.ev(9, 'STANCE_SET', 'contact').ev(11, 'PLATFORM_ON', 'fx', size=(.95, 1.25, .16)).ev(24, 'BANK_L', 'pose').ev(38, 'BANK_R', 'pose')
    m.ev(63, 'PLATFORM_OFF', 'fx', cam_shake=.3)
    m.planted('R', 1, 73).planted('L', 1, 3).planted('L', 9, 64).planted('L', 69, 73)
    m.fx = [dict(kind='platform', on=11, off=63)]
    return m


def s04():
    m = Move('S04_Dodge', 'Dodge (left)', 31, 'neutral')
    off = (.42, -.10)
    m.k(3, wt=.30, bend=28, chest=(-30, 8, 0))
    m.step('L', 3, 8.5, .175 + off[0] + .06, .13 + off[1], 22, lift=.05)
    m.k(8, bend=34, wt=.52, pelvis=(-8, 7, 3), chest=(2, 15, 9), handL=(.12, .24, -.10), handR=(.02, .29, -.06), gaze=(0, 4, 1.55))
    m.heel('R', (3, 0), (8, 18, -20), (11, 28, 0))
    m.k(12, bend=38, wt=.82, com=(0, 0), pelvis=(38, 8, 4), chest=(66, 15, 10), handL=(.13, .24, -.12), handR=(-.04, .32, -.04),
        oriR=ori((-.3, .5, .8), (-.5, .8, -.2)), head=(0, 0, 4))
    m.step('R', 11.5, 20, -.175 + off[0], -.15 + off[1], -34, lift=.05, heel=26)
    m.k(16, bend=34, wt=.84, pelvis=(28, 6, 2), chest=(48, 11, 5))
    m.k(21, bend=28, wt=.60, pelvis=(-10, 5, 0), chest=(-12, 8, 0), handL=(.15, .31, -.13), handR=(-.03, .27, -.15), head=(0, 0, 0))
    m.k(23, wt=.27)
    m.step('L', 23, 28, .175 + off[0], .15 + off[1], 0, lift=.03, heel=8)
    m.k(3, root=(0,) * 6)
    m.guard(31, off=off)
    m.hold(31, 28, 'root')
    m.effect_frame = 12
    m.ev(4, 'DODGE_START', 'state', invulnerable=True).ev(9, 'PUSH_L_PLANT', 'contact', bone='ball_l').ev(12, 'SLIP_APEX', 'pose')
    m.ev(20, 'STEP_R_PLANT', 'contact', bone='ball_r').ev(21, 'DODGE_END', 'state', invulnerable=False)
    m.planted('L', 1, 3).planted('L', 9, 23).planted('L', 28, 31).planted('R', 1, 11).planted('R', 20, 31)
    m.fx = [dict(kind='threat', at=(0, 1.45), on=5, off=17)]
    return m


def w02():
    m = Move('W02_IceWall', 'Ice Wall', 49, 'water')
    m.k(8, bend=36, wt=.36, pelvis=(-28, 6, -2), chest=(-38, 10, -4), handL=(.24, .20, -.38), handR=(.27, .06, -.36), oriL=PALM_DOWN,
        oriR=PALM_DOWN, gripL=(.15, .5, .1), gripR=(.15, .5, .1), gaze=(0, 2.2, 1.0))
    m.step('L', 9, 14, .185, .32, -4, lift=.045)
    m.k(9, wt=.26)
    m.k(15, bend=37, wt=.54, pelvis=(-16, 6, 0), chest=(-24, 9, 0), handL=(.25, .31, -.24), handR=(.26, .22, -.26), oriL=SIDE_IN, oriR=SIDE_IN)
    m.k(21.5, bend=28, wt=.60, com=(0, .03), pelvis=(-10, 3, 0), chest=(-13, 3, 0), handL=(.05, .40, -.02), handR=(.03, .37, -.08),
        oriL=PALM_FWD, oriR=PALM_FWD, gripL=(.02, .7, 0), gripR=(.02, .7, 0), shrug=3, gaze=(0, 3.5, 1.5))
    m.k(25, bend=32, chest=(-13, 6, 0), handL=(.06, .43, -.05), handR=(.04, .40, -.10))
    m.k(33, handL=(.07, .42, -.05), handR=(.05, .40, -.11), wt=.60, com=(0, .03), chest=(-14, 6, 0), oriL=PALM_FWD, oriR=PALM_FWD, bend=33)
    m.k(37, handL=(.24, .37, -.13), handR=(.19, .32, -.18), oriL=SIDE_IN, oriR=SIDE_IN, wt=.30, com=(0, 0), chest=(-18, 5, 0))
    m.step('L', 37, 43, .175, .15, 0, lift=.04)
    m.guard(49)
    m.effect_frame = 24
    m.ev(8, 'WATER_GATHER', 'fx').ev(14, 'STEP_L_PLANT', 'contact', bone='ball_l')
    m.ev(18, 'WALL_WATER_RISE', 'fx', target=(0, 1.3, 0), size=(1.8, .16, 1.45)).ev(23, 'FREEZE', 'fx', cam_shake=.2).ev(37, 'ICE_OFF', 'fx')
    m.planted('R', 1, 49).planted('L', 1, 9).planted('L', 14, 37).planted('L', 43, 49)
    m.fx = [dict(kind='icewall', at=(0, 1.3, 0), on=16, off=39)]
    return m


def w03():
    m = Move('W03_IceSpikes', 'Ice Spikes', 46, 'water')
    flick = ori((-.1, .95, .25), (-.3, .1, -.95))
    m.k(9, bend=34, wt=.30, pelvis=(-34, 4, -1), chest=(-50, 6, -3), handL=(.02, .30, -.16), handR=(.22, .08, -.10), oriL=SIDE_IN,
        oriR=ori((.1, .5, .85), (-.8, .5, 0)), gripL=(.45, .1, .3), gripR=(.5, .1, .4), gaze=(0, 5, 1.5), poleR=(.9, -.4, -.6))
    m.k(13, handR=(.23, .10, -.09), chest=(-48, 6, -3), wt=.36)
    m.k(16.5, bend=36, wt=.56, com=(0, .02), pelvis=(-8, 5, 0), chest=(8, 7, 2), handR=(-.01, .46, -.07), oriR=flick, gripR=(.02, .5, 0),
        handL=(.10, .19, -.17), gripL=(.5, .1, .4), poleR=(.7, -.2, -.8))
    m.k(19, handL=(.12, .17, -.15), handR=(.02, .41, -.11))
    m.k(22.5, wt=.58, pelvis=(-20, 5, 0), chest=(-34, 7, -1), handL=(.13, .48, -.07), oriL=flick, gripL=(.02, .5, 0), handR=(.16, .13, -.16),
        gripR=(.5, .1, .4), oriR=SIDE_IN, bend=34)
    m.k(25, handR=(.20, .13, -.11), handL=(.13, .42, -.11), chest=(-37, 7, -1))
    m.k(29.5, bend=39, wt=.63, com=(0, .03), pelvis=(-3, 6, 0), chest=(18, 9, 3), handR=(.01, .48, -.05), oriR=flick, gripR=(.02, .7, 0),
        handL=(.13, .21, -.20), gripL=(.3, .2, .2))
    m.heel('R', (13, 0), (16.5, 14, -20), (22.5, 5, -28), (29.5, 20, -14), (34, 14, -20), (40, 0, -34))
    m.k(33, handR=(.02, .44, -.08), chest=(16, 8, 2), wt=.60, com=(0, .02))
    m.guard(46, skip=('footR',))
    m.heel('L', (46, 0))
    m.effect_frame = 29
    m.ev(6, 'WATER_GATHER', 'fx', bone='hand_r')
    for i, (f, b) in enumerate(((16, 'hand_r'), (22, 'hand_l'), (29, 'hand_r'))):
        m.ev(f, f'SPIKE_{i+1}', 'fx', bone=b, direction=(0, 1, .02), speed=16)
    m.planted('L', 1, 46).planted('R', 1, 46)
    m.fx = [dict(kind='icespike', on=f, bone=b, off=f + 12) for f, b in ((16, 'hand_r'), (22, 'hand_l'), (29, 'hand_r'))]
    return m


def w05(lift=False):
    m = Move('W05_RisingColumn' + ('Lift' if lift else ''), 'Rising Water Column' + (' (elevated)' if lift else ''), 64 if lift else 56,
             'water', root_mode='carry' if lift else 'extract')
    end = m.frames
    m.k(4, wt=.27)
    m.step('L', 4, 10, .235, .14, 8, lift=.045)
    m.k(10, bend=40, wt=.52, pelvis=(-12, 7, 0), chest=(-20, 13, -4), handL=(.13, .27, -.42), handR=(.22, .16, -.40), oriL=SCOOP, oriR=SCOOP,
        gripL=(.35, .1, .2), gripR=(.35, .1, .2), gaze=(0, 1.8, .8))
    m.k(17, bend=37, wt=.44, pelvis=(-18, 5, -1), chest=(-30, 9, -3), handL=(.02, .34, -.32), handR=(.25, .19, -.22), oriL=PALM_UP,
        oriR=SIDE_IN, gaze=(0, 1.9, 1.1))
    m.k(24, bend=32, wt=.55, pelvis=(-6, 4, 1), chest=(4, 6, 2), handL=(.21, .33, -.26), handR=(.05, .35, -.25), oriL=PALM_UP, oriR=PALM_UP,
        gripL=(.15, .5, .1), gripR=(.15, .5, .1), gaze=(0, 2.0, 1.5))
    m.k(33, bend=15, wt=.52, pelvis=(-8, 0, 0), chest=(-8, -5, 0), handL=(.16, .38, .06), handR=(.16, .36, .04),
        oriL=ori((.1, .8, .55), (-.1, -.5, .85)), oriR=ori((.1, .8, .55), (-.1, -.5, .85)), gripL=(.03, .8, 0), gripR=(.03, .8, 0), shrug=7,
        gaze=(0, 2.2, 2.6) if not lift else (0, 4, 2.3), poleL=(.8, -.2, -.8), poleR=(.8, -.2, -.8))
    q = 44 if lift else 40
    m.hold(33, q, 'handL', 'handR', 'oriL', 'oriR', 'chest', 'gripL', 'gripR', 'shrug')
    m.k(q, bend=19, wt=.50)
    m.k(q + 6, handL=(.20, .32, -.26), handR=(.18, .30, -.28), oriL=PALM_DOWN, oriR=PALM_DOWN, chest=(-14, 8, 0), pelvis=(-13, 5, 0),
        bend=42 if lift else .10, wt=.29, shrug=0, gaze=(0, 3, 1.4))
    m.step('L', q + 6.5, q + 12, .175, .15, 0, lift=.035)
    m.guard(end)
    m.heel('R', (end, 0))
    if lift:
        m.tracks['root'] = {}
        for f, z, p in ((1, 0, 0), (24, 0, 0), (34, .85, 0), (39, .92, 0), (43, .90, 0), (52, 0, 0), (end, 0, 0)):
            m.k(f, root=(0, 0, z, 0, p, 0))
    m.effect_frame = 33
    m.ev(10, 'WATER_GATHER', 'fx').ev(24, 'COLUMN_ON', 'fx', target=(0, 0, 0) if lift else (0, 1.7, 0), radius=.5 if lift else .42,
                                      height=.9 if lift else 2.6)
    m.ev(33, 'COLUMN_PEAK', 'fx').ev(q + 2, 'COLUMN_OFF', 'fx')
    if lift:
        m.ev(52, 'LAND', 'contact', cam_shake=.2)
    m.planted('R', 1, end).planted('L', 1, 4).planted('L', 10, q + 6).planted('L', q + 12, end)
    m.fx = [dict(kind='column', at=(0, 0 if lift else 1.7, 0), on=24, off=q + 6 + (2 if lift else 0), lift=lift)]
    return m


def r01():
    m = Move('R01_BreakFree', 'Break Free (from ice)', 54, 'reaction')
    m.k(1, bend=22)
    m.k(6, chest=(-24, 9, 2), handL=(.13, .30, -.16), handR=(-.02, .26, -.20), shrug=4, head=(0, 5, 0), gripL=(.5, .1, .4), gripR=(.5, .1, .4))
    m.k(12, chest=(-33, 11, -4), pelvis=(-23, 6, -1), handL=(.13, .27, -.19), handR=(.00, .24, -.21), head=(-9, 6, -5), bend=28, wt=.45,
        gripL=(.8, 0, .8), gripR=(.8, 0, .8))
    m.k(18, chest=(-15, 13, 4), pelvis=(-16, 6, 1), head=(8, 8, 5), wt=.56, bend=32, shrug=6)
    m.k(23, bend=48, wt=.50, chest=(-22, 21, 0), pelvis=(-18, 9, 0), handL=(.05, .28, -.24), handR=(.01, .27, -.26), oriL=FIST_IN, oriR=FIST_IN,
        gripL=FIST, gripR=FIST, shrug=7, head=(0, 8, 0), gaze=(0, 2.0, 1.0))
    m.tremor = [(4, 25, 2.2)]
    m.k(27.5, bend=17, wt=.50, chest=(-16, -9, 0), pelvis=(-14, -1, 0), handL=(.33, .24, -.14), handR=(.35, .20, -.15),
        oriL=ori((.7, .6, .35), (-.3, .8, -.4)), oriR=ori((.7, .6, .35), (-.3, .8, -.4)), gripL=OPEN, gripR=OPEN, shrug=0, head=(0, -5, 0),
        gaze=(0, 4, 1.7), poleL=(.6, -.7, -.7), poleR=(.6, -.7, -.7))
    m.k(30, wt=.25, handL=(.32, .22, -.18), handR=(.34, .18, -.19), chest=(-17, -6, 0))
    m.step('L', 30.5, 36, .185, .30, -4)
    m.k(37, bend=39, wt=.60, com=(0, .02), chest=(-22, 14, 1), pelvis=(-16, 7, 0), handL=(.22, .30, -.30), handR=(.18, .24, -.31), head=(0, 5, 0),
        gaze=(0, 3, 1.35), gripL=(.3, .3, .2), gripR=(.3, .3, .2))
    m.k(43, wt=.27, com=(0, 0), chest=(-25, 7, 0), head=(0, 0, 0))
    m.step('L', 43, 49, .175, .15, 0, lift=.04)
    m.guard(54)
    m.heel('R', (54, 0))
    m.effect_frame = 27
    m.ev(1, 'ENCASED', 'state').ev(6, 'STRAIN_CRACK_1', 'fx').ev(16, 'STRAIN_CRACK_2', 'fx').ev(26, 'ICE_BURST', 'fx', cam_shake=.9, speed=6)
    m.ev(36, 'STUMBLE_PLANT', 'contact', bone='ball_l')
    m.planted('R', 1, 54).planted('L', 1, 30).planted('L', 36, 43).planted('L', 49, 54)
    m.fx = [dict(kind='shell', on=1, burst=26, off=44)]
    return m


# =====================================================================================================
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
    a = [e01(), e02(), e04(), e04('Uppercut'), e04('Hammer'),
         Chain('E02E04_WallGauntlets_Chain', 'Stone Wall > Rock Gauntlets', e02(), e04(), 9, 'Hero 2'),
         w01(), w04(), Chain('W01W04_JetTide_Chain', 'Water Jet > Tidal Rush', w01(), w04(), 8, 'Hero 3'),
         e03(), s01(), s02(), s03(), s04(), mirror(s04(), 'S04_Dodge_Mirror', 'Dodge (right, mirrored)'),
         w02(), w03(), w05(), w05(True), r01()]
    return [m.compile() for m in a]
