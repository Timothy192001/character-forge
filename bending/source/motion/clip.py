"""The language that moves are written in: ws_channels.Move, plus everything that leaves the ground.

    m = Clip('Fire_Jab_Left', 28, 'Left jab')
    m.k(6, weight=.35, pelvis=(-30, 4, 0), chest=(-44, 8, 0), handL=(.30, .28, -.10), gripL='fist')
    m.step('L', 6, 11, (.17, .42, -4))
    m.k(11, ...)
    m.event(11, 'fire', hand='l').hit(11, 13)
    m.guard(28, travel=.27)

A control only moves between its own keys, and everything is in metres and degrees at the size of Athlete V68:
lat = to the character's left, fwd = forward, up. Yaw + turns left, pitch + leans forward, roll + leans left.
Frame 1 is the first frame, 30 frames are a second. The solver turns this into bones (solver.py).
"""
import copy

import numpy as np

from motion.alive import enliven
from ws_channels import (FINE, FLOW_LAG, FLOWING, FOOT_L, FOOT_R, FPS, GUARD, LAG, Move, blur, coast, ease, fan, fingers, flow_slopes,
                         hermite, pchip, shift, spring, swing)

G = 9.81
HOME = {'L': FOOT_L, 'R': FOOT_R}                                 # where the feet stand in the shared guard: lat, fwd, yaw
LEG = (.02, .0, -.90)                                             # a hanging leg: ankle seen from the hip: out, fwd, up
EXTRA = dict(tumble=(0, 0, 0), head=(0, 0, 0), headown=0, hips=(0, 0, 1.03), legL=LEG, legR=LEG, kneeL=8, kneeR=8,
             flexL=15, flexR=15, toeL=0, toeR=0, shrugL=0, shrugR=0)


def quat_dirs(q):
    """Finger and palm directions of hand quaternions (w, x, y, z), (n, 3) each."""
    w, x, y, z = (q / np.linalg.norm(q, axis=1, keepdims=True)).T
    return (np.stack([1 - 2*(y*y + z*z), 2*(x*y + z*w), 2*(x*z - y*w)], 1),
            np.stack([2*(x*y - z*w), 1 - 2*(x*x + z*z), 2*(y*z + x*w)], 1))


def spin(v, deg):
    """A (lat, fwd, ...) place turned left by deg round the origin."""
    c, s = np.cos(np.radians(deg)), np.sin(np.radians(deg))
    return (v[0] * c + v[1] * s, v[1] * c - v[0] * s, *v[2:])


class Clip(Move):
    stamina, cooldown, follow_up = 0, 0., None
    starts = finishes = 'guard'                                   # 'guard', None (a pose of its own) or ('Other_Clip', frame)
    blend = .12                                                   # seconds the game should take to fade into this clip
    aliases = ()                                                  # other names for the same motion
    flowing = FLOWING + ('tumble', 'head', 'hips', 'leg', 'knee', 'flex', 'shrug')
    grounded = True                                               # the body only goes where the soles can push it
    quiet = ()                                                    # spans (first, last frame) without any of that
    life = .6                                                     # wind-up, follow-through, breath and balance of its own accord (alive.py)
    soft_knees = 0.                                               # degrees that always stay in the knee of a leg off the ground (flips)
    billows = False                                               # the skirt swings free of the legs also upside down (drape.py)
    auto_root = True                                              # the root follows the hips' travel by itself

    def __init__(self, name, frames, title='', start=None, loop=False, flow=True):
        """start: a dict of controls (see poses.py) for clips that do not begin in the shared guard; it may hold `feet`, the two
        places (lat, fwd, yaw) where the feet stand."""
        super().__init__('', name, frames, title or name, '', hero=[])
        begin = {**GUARD, **EXTRA, **(start or {})}
        self.stance = dict(zip('LR', begin.pop('feet', (FOOT_L, FOOT_R))))
        self.keys = {}
        self.k(1, **begin)
        self.loop = loop
        self.airs, self.floats, self.lying, self.holds, self.paths = [], [], [], {'L': [], 'R': []}, {}
        self.hits, self.cancels, self.windows = [], [], {}
        self.enter = self.leave = (0., 0.)                        # speed (lat, fwd) in m/s at the first and last frame
        self.still = [True, True]                                 # does the clip begin / end at rest, balanced?
        self.touch = False                                        # True: the two hands may meet (a clap, praying hands)
        self.legspace = {'L': 'pelvis', 'R': 'pelvis'}
        self.tracks, self.belt, self.loads = [], (0., 0.), None   # recorded bases, speed of the ground in a loop, see gait.py
        self.travel, self.turned = (0., 0.), 0.
        if flow:
            self.flow(drag=18., alive=.8)
        if loop:
            self.k(frames, **begin)

    @property
    def action(self):
        return self.name

    # ---------------------------------------------------------------------------------------- feet
    def home(self, side, travel=(0., 0.), turn=0.):
        """Where a foot stands in the shared guard after the fighter has travelled and turned: (lat, fwd, yaw)."""
        x, y, yaw = HOME[side]
        x, y = spin((x, y), turn)
        return x + travel[0], y + travel[1], yaw + turn

    def free(self, side, f0, f1, to=None, out=5, into=5):
        """The foot leaves the ground after f0, follows `leg` / `knee` / `flex` (seen from the hip), and stands again on f1 at
        `to` (lat, fwd, yaw; by default where it was). out, into: frames it takes to leave its place and to reach the new one.
        f0 = None: the clip starts with the foot in the air. f1 = None: it ends that way."""
        self.steps[side].append(('free', -1e3 if f0 is None else f0, 1e3 if f1 is None else f1, to, out, into, 0, 0, False))
        self.steps[side].sort(key=lambda s: s[1])
        return self

    def leap(self, f0, f1, L=None, R=None, dip=6, crouch=.20, up=-.05, land=.03, give=5, absorb=.17, heel=52, out=4, into=5, gravity=1.):
        """Jump with both feet: down into the knees until f0 - dip, off the ground after f0, back on it on f1, deep into the knees
        until f1 + give. The time in the air sets the height: 12 frames are 20 cm, 18 are 44, 24 are 78. L, R: where the feet land."""
        self.air(f0, f1, gravity)
        for s, to in (('L', L), ('R', R)):
            self.free(s, f0, f1, to, out, into)
            self.k(f0 - dip, **{'heel' + s: 0.}).k(f0, **{'heel' + s: heel}).k(f0 + 2, **{'heel' + s: heel * .8})
            self.k(f1, **{'heel' + s: 24.}).k(f1 + 3, **{'heel' + s: 0.})
        return self.k(f0 - dip, sink=crouch).k(f0, sink=up).k(f1, sink=land).k(f1 + give, sink=absorb)

    def foot(self, side, f):
        """Ball of the foot: lat, fwd, lift, yaw, pitch, toe. Pitch + rolls over the ball (heel up), - over the heel (toes up)."""
        if side in self.paths:
            return np.asarray(self.paths[side](f), float)
        x, y, yaw = self.stance[side]
        heel = float(self._val('heel' + side, f)[0])
        lift, toe = 0., 0.
        for kind, a, b, to, h, hl, around, tuck, stamp in self.steps[side]:
            if f <= a:
                break
            t = min((f - a) / (b - a), 1)
            if kind == 'pivot':
                yaw = yaw + (to - yaw) * (coast(t) if abs(to - yaw) > 180 else ease(t))
                continue
            if kind == 'free':
                if to is not None and f - a > min(h, (b - a) / 2):      # out of sight: from here on it aims at its new place
                    x, y, yaw = to
                continue
            u = float(coast(t) if around else ease(t))
            if around:
                x, y = swing((x, y), to[:2], self.foot('LR'[side == 'L'], a)[:2], around, t, tuck)
            else:
                x, y = x + (to[0] - x) * u, y + (to[1] - y) * u
            yaw = yaw + (to[2] - yaw) * u
            if t < 1:
                lift = (h * (ease(t / .6) if t < .6 else 1 - ((t - .6) / .4) ** 2) if stamp else
                        h * np.sin(np.pi * t) ** 2 * (1.10 - .20 * t))
                sw = hl * np.sin(np.pi * min(t / .75, 1)) ** 2 - 4 * np.sin(np.pi * np.clip((t - .6) / .4, 0, 1)) ** 2
                heel += sw
                toe = sw * .55 * np.sin(np.pi * t)
        return np.array([x, y, lift, yaw, heel, toe])

    def loose(self, side, f):
        """How far the foot has let go of the ground: 0 = stands or steps, 1 = swings freely from the hip."""
        w = 0.
        for kind, a, b, _, out, into, *_ in self.steps[side]:
            if kind == 'free' and a < f < b:
                half = (b - a) / 2
                w = max(w, float(ease((f - a) / min(out, half)) * ease((b - f) / min(into, half))))
        return w

    def pressure(self, f):
        if self.loads:                                            # a gait knows which foot carries
            return self.loads(f)
        w = float(self._val('weight', f)[0])
        for side, stance in (('L', 0.), ('R', 1.)):
            for kind, a, b, *_ in self.steps[side]:
                if kind in ('step', 'free') and a - 3 < f < b + 3:
                    k = float(min(ease((f - a + 3) / 3.), ease((b + 3 - f) / 3.)))
                    past = w < stance if stance == 0 else w > stance
                    w = w if past else w + (stance - w) * k
        return w

    def contacts(self):
        """Frames in which each foot carries: {'l': {'planted': [[first, last], ...], 'pivot': [...]}, 'r': ...}."""
        out = {}
        for s in 'LR':
            r, a = [], 1
            for kind, f0, f1, *_ in self.steps[s]:
                if kind in ('step', 'free'):
                    if f0 >= a:
                        r.append([a, int(f0)])
                    a = int(min(f1, 1e3))
            if a <= self.frames:
                r.append([a, self.frames])
            if s in self.paths:
                r = self.paths[s].stands
            side = {'L': 'R', 'R': 'L'}[s] if self.mirrored else s
            out[side.lower()] = {'planted': r, 'pivot': [[int(a), int(b)] for k, a, b, *_ in self.steps[s] if k == 'pivot']}
        return out

    # ---------------------------------------------------------------------------------------- hands
    def hold(self, side, f0, f1, at, point=None, palm=None, into=5, out=5):
        """The hand rests on a fixed place in the world from f0 to f1: at = (lat, fwd, up) of the wrist. point, palm: where the
        fingers point and the palm faces, in the world; without them the hand keeps the turn of its pose."""
        self.holds[side].append((f0, f1, at, point, palm, into, out))
        return self

    def held(self, side, f):
        """Pull (0..1), place, and the wanted directions (with their own pull) of a hand that rests on something."""
        best = np.zeros(11)
        for f0, f1, at, point, palm, into, out in self.holds[side]:
            w = float(ease((f - f0 + into) / into) * ease((f1 + out - f) / out))
            if w > best[0]:
                turned = point is not None and palm is not None
                best = np.array([w, *at, float(turned), *(point if turned else (0, 1, 0)), *(palm if turned else (0, 0, -1))], float)
        return best

    # ---------------------------------------------------------------------------------------- the whole body
    def air(self, f0, f1, gravity=1., speed=None):
        """No contact at all between frames f0 and f1 (the last and the first one with contact): the body flies on a parabola and
        the time decides how high. f0 = None: the clip starts in the air, falling at `speed` m/s when it lands. f1 = None: it ends in
        the air, leaving the ground at `speed` m/s. gravity < 1: Air benders hang longer."""
        self.airs.append((f0, f1, gravity, speed))
        return self

    def float(self, f0, f1, into=6, out=6):
        """From f0 to f1 something else carries the fighter (air, a wave): the hips are where `hips` (lat, fwd, up) says."""
        self.floats.append((f0, f1, into, out))
        return self

    def lie(self, f0, f1, into=4, out=4, slip=True):
        """From f0 to f1 the body itself lies, rolls or sits on the ground: its lowest point is kept on the floor and `hips` only gives
        lat and fwd. With slip=False the body rolls on its contact without sliding and `hips` is not needed."""
        self.lying.append((f0, f1, into, out, slip))
        return self

    def jolt(self, f, power=1., hz=3.6, fade=.16):
        """A hard contact on frame f runs through the body: knees give, chest and head nod, hands drop, and it all rings out."""
        def ring(late, size):
            def fn(g):
                t = (g - f - late) / FPS
                return size * power * np.exp(-t / fade) * np.sin(2 * np.pi * hz * t) * ease((self.frames - g) / 6.) if t > 0 else 0. * size
            return fn
        self.add('sink', ring(0, np.array([.016]))).add('chest', ring(.6, np.array([0, 3.2, 0])))
        self.add('nod', ring(1.4, np.array([3.4])))
        for s in 'LR':
            self.add('hand' + s, ring(1.2, np.array([0, .004, -.022])))
        return self

    def guard(self, f, travel=0., side=0., turn=0., **over):
        """Every control is back in the shared guard on frame f, `travel` metres forward, `side` to the left, turned left by `turn`."""
        g = dict(GUARD, **over)
        g.update(tumble=(0, 0, 0), head=(0, 0, 0), headown=0, shrugL=0, shrugR=0)
        look = spin(g['look'], turn)
        g['look'] = (look[0] + side, look[1] + travel, look[2])
        for n in ('pelvis', 'chest'):
            g[n] = (g[n][0] + turn, *g[n][1:])
        self.travel, self.turned = (side, travel), turn
        if self.platform:
            g.pop('root')
        else:
            g['root'] = (side, travel, 0, turn, 0, 0)
        return self.k(f, **g)

    # ---------------------------------------------------------------------------------------- what the game needs to know
    def hit(self, f0, f1, at=None, size=.35, reach=None, damage=None, push=None, label='strike'):
        """The blow can land from f0 to f1. at: the part that hits ('hand_l', 'foot_r', ...) or a place (lat, fwd, up) in metres from where
        the fighter stood on frame 1; size: radius in metres; reach: how far it flies if it is thrown; push: metres of knockback."""
        extra = {k: v for k, v in (('reach', reach), ('damage', damage), ('push', push)) if v is not None}
        self.hits.append(dict(start=int(f0), end=int(f1), at=at, size=size, label=label, **extra))
        return self

    def cancel(self, f0, f1=None):
        """From f0 (to f1, or the end) the player may cut into any other move."""
        self.cancels.append((int(f0), int(f1 or self.frames)))
        return self

    def combo(self, following, f0, f1):
        """Pressing attack from f0 to f1 goes on with the clip `following`, also before the cancel window opens."""
        self.follow_up = dict(clip=following, start=int(f0), end=int(f1))
        return self

    def window(self, kind, f0, f1):
        """Other spans the game cares about: 'immune' (cannot be hit), 'block' (stops blows from the front), 'armor' (is not staggered)."""
        self.windows.setdefault(kind, []).append([int(f0), int(f1)])
        return self

    def cost(self, stamina, cooldown=0.):
        """Stamina points (of 100; below 0 gives some back) and seconds until the move can be used again."""
        self.stamina, self.cooldown = stamina, cooldown
        return self

    # ---------------------------------------------------------------------------------------- loops and rhythm
    def wave(self, channel, size, cycles=1, phase=0., shape=None):
        """A swing on top of the keys that repeats `cycles` times in the clip: size is the reach for each number of the control, phase
        is a share of one cycle. In a walk, 1 cycle goes left-right and 2 cycles go up-down. shape: another function of 0..1."""
        size, T = np.atleast_1d(np.asarray(size, float)), self.frames - 1
        fn = shape or (lambda u: np.sin(2 * np.pi * u))
        return self.add(channel, lambda f: size * fn(((f - 1) / T * cycles + phase) % 1.))

    def follow(self, take, f0=1, f1=None, into=4, out=4, only=None, but=()):
        """Take the controls of a recorded clip (take.py) from frame f0 to f1; before and after, the keys lead. only / but: names."""
        self.tracks.append((take, f0, f1 or self.frames, into, out, only, tuple(but)))
        return self

    def _rows(self, n):
        """Key frames and values of a control; a loop repeats them before and after itself."""
        x = sorted(self.keys[n])
        if self.loop and len(x) > 1 and x[-1] >= self.frames:
            x = x[:-1]
        y = [self.keys[n][i] for i in x]
        if any(v.size != y[0].size for v in y) or (self.fluid and n.startswith(('curl', 'spread'))):
            y = [fingers(v) if n.startswith('curl') else fan(v) for v in y]
        if self.loop:
            T = self.frames - 1
            x, y = [i + T * r for r in range(-3, 4) for i in x], [np.array(v) for _ in range(7) for v in y]
        if n[:-1] == 'pose':
            y = [np.array(v) for v in y]
            for i in range(1, len(y)):
                y[i] = -y[i] if y[i] @ y[i-1] < 0 else y[i]
        return np.array(x, float), np.array(y, float)

    def _val(self, n, f):
        lag = LAG.get(n, 0.)
        if lag and not self.loop:
            lag *= float(ease(min(f - 1, self.frames - f) / 6.))
        return pchip(*self._rows(n), f - lag)

    def _track(self, n, t):
        x, y = self._rows(n)
        stops = self.stops.get(n, set())
        if not self.loop:
            N = self.frames
            q = np.array(t - FLOW_LAG.get(n, 0.) * ease(np.minimum(t - 1, N - t) / 6.))
            for end, k, sg in ((1., 3., 1), (float(N), 4., -1)):
                u = np.clip((q - end) * sg / k, 0, 1)
                q = np.where(u < 1, end + sg * k * (2*u*u - u**3), q)
            return hermite(x, y, flow_slopes(x, y, stops), q)
        T = self.frames - 1
        stops = {s + T * r for s in stops for r in range(-3, 4)}
        return hermite(x, y, flow_slopes(x, y, stops), t - FLOW_LAG.get(n, 0.))

    def fine(self):
        """All flowing controls on a fine time grid, with wrist drag, finger ripple and follow-through; a loop flows round its seam."""
        if self._fine:
            return self._fine
        N, F, loop = self.frames, self.fluid, self.loop
        t = np.arange((N - 1) * FINE + 1) / FINE + 1
        c = {n: self._track(n, t) for n in self.keys if n.rstrip('LR') in self.flowing}
        enliven(self, c, t)
        fade = np.ones((len(t), 1)) if loop else ease(np.minimum((t - 1) / 5., (N - t) / 8.))[:, None]
        rest = np.ones((len(t), 1)) if loop else ease((N - t) / 7.)[:, None]
        around = (lambda fn, y: fn(np.concatenate([y[:-1]] * 2 + [y]))[-len(y):]) if loop else (lambda fn, y: fn(y))
        long = np.arange(3 * (len(t) - 1) + 1) / FINE + 1 if loop else t
        if F['alive']:                                            # nobody holds perfectly still
            T = (N - 1) / FPS
            turns = lambda hz: max(1, round(hz * T)) / T if loop else hz
            b = lambda hz, ph: np.sin(2 * np.pi * turns(hz) * (t - 1) / FPS + ph)[:, None]
            c['chest'] = c['chest'] + fade * F['alive'] * np.hstack([.7 * b(.83, .4), .8 * b(.71, 2.), .4 * b(.57, 1.)])
            for s, ph in (('L', 0.), ('R', 1.9)):
                c['hand' + s] = c['hand' + s] + fade * F['alive'] * .005 * np.hstack(
                    [b(.93, ph), b(.77, ph + 1.3), 1.4 * b(.67, ph + 2.6)])
        from motion.vec import ypr
        R = ypr(c['chest'])
        st = np.array([1, -1, 1.])
        for s in 'LR':
            pos = np.einsum('tij,tj->ti', R, c['hand' + s] * st)
            vel = around(lambda y: blur(np.gradient(y, axis=0) * FPS * FINE, .8), pos)     # m/s, in the world's axes
            q = c['pose' + s]
            q = q / np.linalg.norm(q, axis=1, keepdims=True)
            fingers_, palm = quat_dirs(q)
            pt, pn = np.einsum('tij,tj->ti', R, fingers_ * st), np.einsum('tij,tj->ti', R, palm * st)
            # the fingers point back along the path while the wrist leads
            side = np.cross(pt, -(vel - pt * (vel * pt).sum(1, keepdims=True)))
            size = np.linalg.norm(side, axis=1, keepdims=True)
            ang = np.radians(F['drag']) * np.tanh(size / F['speed']) * fade
            axis = np.einsum('tji,tj->ti', R, side / np.maximum(size, 1e-9)) * st * -1.    # back to authoring axes
            dq = np.hstack([np.cos(ang / 2), axis * np.sin(ang / 2)])
            w0, v0, w1, v1 = dq[:, :1], dq[:, 1:], q[:, :1], q[:, 1:]
            goal = np.hstack([w0 * w1 - (v0 * v1).sum(1, keepdims=True), w0 * v1 + w1 * v0 + np.cross(v0, v1)])
            if loop:                                              # a palm that turned right round comes back with the other sign
                sign = -1. if goal[0] @ goal[-1] < 0 else 1.
                x = spring(np.concatenate([goal[:-1], sign * goal[:-1], goal]), *F['wrist'])[-len(goal):]
            else:
                x = spring(goal, *F['wrist'])
            x = q + (x - q) * rest
            c['pose' + s] = x / np.linalg.norm(x, axis=1, keepdims=True)
            # fingers: each a little later than the last, pushed back by the air, then springing into place
            push = np.tanh((vel * pn).sum(1, keepdims=True) / F['speed']) * fade
            raw = c['curl' + s]
            late = np.hstack([around(lambda y: shift(long, y, F['ripple'] * d), raw[:, [j]])
                              for j, d in enumerate((.5, 0, 0, 1, 1, 2, 2, 3, 3))])
            shut = .20 * np.clip((1.1 - late) / .7, 0, 1)         # a clenched hand has no room left to close
            late = late - push * np.where(push > 0, .13, shut) * np.array([.4, 1, .4, 1, .4, 1, .4, 1, .4])
            c['curl' + s] = raw + (around(lambda y: spring(y, *F['finger']), late) - raw) * rest
        self._fine = {n: v[::FINE] for n, v in c.items()}, t, c
        return self._fine

    # ---------------------------------------------------------------------------------------- reading
    def sample(self, f):
        c = super().sample(f)                                     # with a mirror this flips the inherited controls already
        for s in 'LR':
            c['free' + s], c['held' + s] = np.array([self.loose(s, f)]), self.held(s, f)
        if self.mirrored:
            c['freeL'], c['freeR'] = c['freeR'], c['freeL']
            flip = np.array([1, -1, 1, 1, 1, -1, 1, 1, -1, 1, 1.])
            c['heldL'], c['heldR'] = c['heldR'] * flip, c['heldL'] * flip
            for n in ('tumble', 'head'):
                c[n] = c[n] * (-1, 1, -1)
            c['hips'] = c['hips'] * (-1, 1, 1)
        return c

    def sheet(self):
        """All controls of all frames: {name: (frames, size)}."""
        rows = [self.sample(f) for f in range(1, self.frames + 1)]
        c = {n: np.array([r[n] for r in rows], float) for n in rows[0]}
        for take, f0, f1, into, out, only, but in self.tracks:
            take.lay(c, f0, f1, into, out, only, but, self)
        return c

    def mirror(self, name=None):
        m = copy.deepcopy(self)
        m._fine = None
        m.mirrored, m.name = not self.mirrored, name or self.name + '_Mirror'
        m.travel, m.turned = (-m.travel[0], m.travel[1]), -m.turned
        m.enter, m.leave = (-m.enter[0], m.enter[1]), (-m.leave[0], m.leave[1])
        if m.spot:
            m.spot = (*m.spot[:2], -m.spot[2])
        swap = lambda v: v[:-1] + {'l': 'r', 'r': 'l'}[v[-1]] if isinstance(v, str) and v[-2:] in ('_l', '_r') else v
        for e in m.events:
            for limb in ('hand', 'foot'):
                if e.get(limb) in ('l', 'r'):
                    e[limb] = 'rl'['lr'.index(e[limb])]
        for h in m.hits:
            h['at'] = (-h['at'][0], *h['at'][1:]) if isinstance(h['at'], tuple) else swap(h['at'])
        return m


def adopt(move, name, title=None):
    """A clip made from a finished move of animations/water_stone (moves_stone.py, moves_water.py): same keys, steps and events. It can
    be changed further like any other clip; new keys on the same frame replace the old ones."""
    c = Clip(name, move.frames, title or move.title, flow=False)
    for k in ('keys', 'events', 'steps', 'extra', 'fluid', 'stops', 'loop', 'grounded', 'spot', 'world_look', 'platform'):
        setattr(c, k, copy.deepcopy(getattr(move, k)))
    for n, v in EXTRA.items():
        c.keys.setdefault(n, {1.: np.atleast_1d(np.asarray(v, float))})
    if not move.loop:
        end = c.keys['root'][max(c.keys['root'])]
        c.travel = (float(end[0]), float(end[1]))
        c.root_seat = (None, None)
    return c
