"""Timed controls for a move: smooth keyed channels, foot steps, contacts and effect events (numpy only)."""
import numpy as np

FPS = 30
VERSION = 'v02'                                                   # suffix of every action name

# Direction presets in chest space, written for the LEFT hand; the right hand mirrors them.
# (lat outwards, fwd, up): where the fingers point, and where the palm faces.
HANDS = {
    'guard': ((.14, .61, .78), (-.81, .53, -.26)),
    'guard_rear': ((-.06, .58, .81), (-.96, .18, -.20)),
    'push': ((.10, .30, .95), (.05, 1., -.12)),
    'scoop': ((-.25, .95, -.15), (-.10, .20, 1.)),
    'lift': ((.10, .97, .15), (-.15, -.10, 1.)),
    'down': ((-.10, .95, .20), (0., .20, -1.)),
    'press': ((-.05, .90, .35), (0., .45, -.90)),
    'blade': ((-.05, .98, .10), (-1., .05, 0.)),
    'spear': ((-.08, 1., .06), (-.35, .0, -.93)),
    'wide': ((.85, .45, .25), (.15, .75, .60)),
    'balance': ((.90, .35, .05), (.0, .25, -.97)),
    'fist': ((-.15, .75, .62), (-.92, .15, -.35)),
    'clamp': ((-.12, .90, -.25), (-.95, .0, -.20)),
    'burst': ((.80, .50, .30), (.20, .92, .10)),
}

# Finger shapes. curl: thumb, then (knuckle, middle joint) for index, middle, ring and little finger, as a share of a
# full fist (a little below 0 = bent back). spread: thumb, index .. little finger in degrees, + towards the thumb side.
GRIPS = {
    'soft': ((.20, .10, .14, .14, .18, .19, .24, .22, .28), (6, 3, .5, -3, -8)),              # relaxed, tile-shaped palm
    'water': ((.10, -.05, .06, .09, .10, .11, .13, -.01, .10), (6, 4, 0, -3, -9)),             # long, fanned fingers
    'scoop': ((.34, .20, .20, .27, .24, .32, .28, .35, .32), (0, 1, 0, -1, -2)),               # cupped, holds water
    'ball': ((.14, .13, .32, .17, .36, .21, .39, .23, .40), (12, 5, 1, -4, -10)),              # curved around a sphere
    'splay': ((-.04, -.14, .15, -.10, .18, -.08, .20, -.13, .16), (16, 9, 2, -6, -15)),        # tense, wide: ice
    'claw': ((.28, .02, .42, .06, .46, .10, .49, .11, .46), (10, 6, 1, -4, -10)),              # hooked: rips spikes up
    'spear': ((.46, .02, .03, .04, .04, .05, .05, .05, .07), (-4, -1, 0, 1, 2)),               # closed knife hand
    'fist': ((.84, .90, 1., .95, 1., .99, 1., 1., 1.), (-4, 0, 0, 0, 0)),
    'strain': ((.55, .40, .70, .46, .76, .52, .80, .50, .80), (4, 4, 1, -2, -6)),              # fighting against ice
    'burst': ((-.10, -.16, .03, -.13, .05, -.11, .06, -.17, .04), (20, 10, 3, -6, -16)),       # flung wide open
    'balance': ((.08, -.08, .08, -.01, .12, .03, .15, -.07, .10), (9, 5, 1, -4, -10)),         # light, lifted
}


def fingers(curl):
    """One number -> the nine curl values it has always meant; nine values pass through."""
    c = np.atleast_1d(np.asarray(curl, float))
    if c.size == 9:
        return c
    k = np.clip(c[0] + .035 * (np.arange(1, 5) - 2), 0, 1)
    return np.concatenate([[.8 * c[0]], np.repeat(k, 2)])


def fan(spread):
    """One number -> five spread angles in degrees; five values pass through."""
    c = np.atleast_1d(np.asarray(spread, float))
    return c if c.size == 5 else np.concatenate([[0.], (np.arange(1, 5) - 2.5) * -5. * c[0]])


# The shared Ready pose: feet shoulder width, left foot 0.30 m ahead, knees 14-20 degrees, elbows 92-99 degrees. It
# matches the guard of the Earth clips on branch v68-bending-lookdev to within 15 mm, so both sets chain.
FOOT_L, FOOT_R = (.175, .150, 0.), (-.175, -.150, -34.)           # lat, fwd of the ball of the foot, yaw
GUARD = dict(root=(0, 0, 0, 0, 0, 0), weight=.50, lean=(.004, -.007), sink=.0117, pelvis=(-20., 1.5, 0.),
             chest=(-27., 6.4, 0.), look=(0., 4., 1.62), nod=1.1,
             handL=(.394, .353, -.094), handR=(-.180, .327, -.167), elbowL=28., elbowR=35.,
             poseL='guard', poseR='guard_rear', curlL=.25, curlR=.27, spreadL=.35, spreadR=.30, heelL=0., heelR=0.)
# Overlap, in frames: the hips lead, the chest follows, the hands trail, the eyes arrive first.
LAG = {'chest': .8, 'handL': 1.3, 'handR': 1.3, 'poseL': 1.8, 'poseR': 1.8, 'curlL': 2.0, 'curlR': 2.0,
       'spreadL': 2., 'spreadR': 2., 'elbowL': 1., 'elbowR': 1., 'look': -1.5}
# Flowing moves get their overlap from springs as well, so the fixed delays are shorter.
FLOW_LAG = {'chest': .6, 'handL': .9, 'handR': .9, 'poseL': .5, 'poseR': .5, 'curlL': .6, 'curlR': .6,
            'spreadL': .6, 'spreadR': .6, 'elbowL': .7, 'elbowR': .7, 'look': -1.5}
FLOWING = ('pelvis', 'chest', 'sink', 'nod', 'hand', 'elbow', 'pose', 'curl', 'spread')
FINE = 8                                                          # spring steps per frame


def hand_quat(point, palm):
    """Quaternion (w, x, y, z) of the frame [fingers, palm, side], so hand poses blend as real rotations."""
    f = np.asarray(point, float) / np.linalg.norm(point)
    p = np.asarray(palm, float) - f * np.dot(palm, f)
    p /= np.linalg.norm(p)
    m = np.column_stack([f, p, np.cross(f, p)])
    k = np.array([[m[0,0]-m[1,1]-m[2,2], 0, 0, 0], [m[0,1]+m[1,0], m[1,1]-m[0,0]-m[2,2], 0, 0],
                  [m[0,2]+m[2,0], m[1,2]+m[2,1], m[2,2]-m[0,0]-m[1,1], 0],
                  [m[2,1]-m[1,2], m[0,2]-m[2,0], m[1,0]-m[0,1], np.trace(m)]]) / 3.
    v = np.linalg.eigh(k)[1][:, -1]                   # eigh reads the lower triangle
    return np.array([v[3], v[0], v[1], v[2]])


def quat_axes(q):
    """The finger and palm directions of a hand quaternion."""
    w, x, y, z = q / np.linalg.norm(q)
    return (np.array([1 - 2*(y*y + z*z), 2*(x*y + z*w), 2*(x*z - y*w)]),
            np.array([2*(x*y - z*w), 1 - 2*(x*x + z*z), 2*(y*z + x*w)]))


def ease(t):
    t = np.clip(t, 0, 1)
    return t * t * t * (10 - 15 * t + 6 * t * t)


def coast(t, ramp=.32):
    """0 to 1 like a real spin: it gathers speed, turns freely at a steady rate, then brakes."""
    t = np.clip(t, 0, 1)
    v = 1 / (1 - ramp)
    grow = lambda x: x ** 3 - x ** 4 / 2
    return np.where(t < ramp, v * ramp * grow(t / ramp),
                    np.where(t > 1 - ramp, 1 - v * ramp * grow((1 - t) / ramp), v * (t - ramp / 2)))


def swing(p, q, c, around, t, tuck):
    """Point at time t (0..1) of an arc from p to q round c, in (lat, fwd). `around`: about how many degrees, + to the
    left. The leg is pulled in to `tuck` metres from c first, which is what makes a turn quick, and reaches out last."""
    p, q, c = (np.asarray(v, float) for v in (p, q, c))
    a, b = (np.arctan2(v[1], v[0]) for v in (p - c, q - c))
    turn = b - a - 2 * np.pi * np.round((np.radians(around) + b - a) / (2 * np.pi))    # turning left shrinks this angle
    r0, r1 = np.linalg.norm(p - c), np.linalg.norm(q - c)
    r = tuck + (r0 - tuck) * (1 - ease(t / .5)) + (r1 - tuck) * ease((t - .45) / .55)
    a = a + turn * coast(t)
    return c + r * np.array([np.cos(a), np.sin(a)])


def pchip(x, y, q):
    """Monotone cubic through keys: no overshoot, and a true stop at every extreme and at both ends."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    q = float(np.clip(q, x[0], x[-1]))
    if len(x) == 1:
        return y[0]
    h = np.diff(x)
    d = np.diff(y, axis=0) / h[:, None]
    m = np.zeros_like(y)
    for i in range(1, len(x) - 1):
        a, b = 2 * h[i] + h[i-1], h[i] + 2 * h[i-1]
        ok = d[i-1] * d[i] > 0
        with np.errstate(divide='ignore', invalid='ignore'):
            m[i] = np.where(ok, (a + b) / (a / d[i-1] + b / d[i]), 0)
    i = int(np.clip(np.searchsorted(x, q, 'right') - 1, 0, len(x) - 2))
    t = (q - x[i]) / h[i]
    return ((1 + 2*t) * (1-t)**2 * y[i] + t * (1-t)**2 * h[i] * m[i]
            + t*t * (3 - 2*t) * y[i+1] + t*t * (t-1) * h[i] * m[i+1])


def flow_slopes(x, y, stops):
    """Key slopes of a cubic spline with continuous acceleration that only comes to rest at `stops` and both ends."""
    n = len(x)
    h, m = np.diff(x), np.zeros_like(y)
    if n < 3:
        return m
    d = np.diff(y, axis=0) / h[:, None]
    A, B = np.eye(n), np.zeros_like(y)
    for i in range(1, n - 1):
        if x[i] not in stops:
            A[i, i-1:i+2] = h[i], 2 * (h[i-1] + h[i]), h[i-1]
            B[i] = 3 * (h[i] * d[i-1] + h[i-1] * d[i])
    return np.linalg.solve(A, B)


def hermite(x, y, m, q):
    """Cubic Hermite through keys x, y with slopes m at the times q (array)."""
    q = np.clip(q, x[0], x[-1])
    if len(x) == 1:
        return np.repeat(y[:1], len(q), 0)
    i = np.clip(np.searchsorted(x, q, 'right') - 1, 0, len(x) - 2)
    h = (x[i+1] - x[i])[:, None]
    t = ((q - x[i]) / h[:, 0])[:, None]
    return ((1 + 2*t) * (1-t)**2 * y[i] + t * (1-t)**2 * h * m[i]
            + t*t * (3 - 2*t) * y[i+1] + t*t * (t-1) * h * m[i+1])


def spring(goal, hz, damp):
    """A mass on a spring chasing goal (rows are FINE steps per frame): trails it, overshoots a little, settles."""
    w, dt = 2 * np.pi * hz, 1. / (FPS * FINE)
    x, v = np.array(goal[0]), np.zeros_like(goal[0])
    out = np.empty_like(goal)
    for i, g in enumerate(goal):
        v = v + (w * w * (g - x) - 2 * damp * w * v) * dt
        x = x + v * dt
        out[i] = x
    return out


def shift(t, y, by):
    """y(t - by) on the same grid."""
    i = np.clip((t - by - t[0]) * FINE, 0, len(t) - 1)
    a = np.minimum(i.astype(int), len(t) - 2)
    return y[a] + (y[a+1] - y[a]) * (i - a)[:, None]


def blur(y, frames):
    n = int(3 * frames * FINE) + 1
    k = np.exp(-.5 * (np.arange(-n, n + 1) / (frames * FINE)) ** 2)
    k /= k.sum()
    pad = np.concatenate([np.repeat(y[:1], n, 0), y, np.repeat(y[-1:], n, 0)])
    return np.stack([np.convolve(pad[:, j], k, 'valid') for j in range(y.shape[1])], 1)


def turn_rows(ang):
    """Rotation matrices (n, 3, 3) of yaw, pitch, roll rows in degrees, same convention as the solver."""
    c, s = np.cos(np.radians(ang)).T, np.sin(np.radians(ang)).T
    o, i = np.zeros(len(ang)), np.ones(len(ang))
    m = lambda *v: np.moveaxis(np.array(v).reshape(3, 3, -1), -1, 0)
    return m(c[0], -s[0], o, s[0], c[0], o, o, o, i) @ m(i, o, o, o, c[1], -s[1], o, s[1], c[1]) @ \
        m(c[2], o, s[2], o, i, o, -s[2], o, c[2])


class Move:
    spot = None                                       # (first frame, last frame, degrees): the head whip of a full turn
    world_look = False                                # platform moves: `look` stays put in the world, not on the platform
    loop = False                                      # the clip runs on into its own first frame
    grounded = False                                  # the feet only push where a sole stands; `weight` is just a wish
    flowing = FLOWING                                 # the controls that flow() lets run through their keys

    def __init__(self, code, name, frames, title, purpose, hero, platform=False, target=None):
        self.code, self.name, self.frames = code, name, frames
        self.title, self.purpose, self.hero, self.platform = title, purpose, hero, platform
        self.keys, self.events = {}, []
        self.steps = {'L': [], 'R': []}
        self.extra = []
        self.mirrored = False
        self.fluid, self.stops, self._fine = None, {}, None
        self.start = dict(GUARD)
        self.k(1, **GUARD)
        if target:
            self.k(1, look=target)

    @property
    def action(self):
        return f'BendWS_{self.code}_{self.name}_{VERSION}'

    # ---- authoring
    def flow(self, drag=26., speed=3., wrist=(5.2, .60), finger=(4.6, .55), ripple=.45, alive=1.):
        """Opt in to flowing motion: torso and hands pass through their keys on round paths instead of stopping at
        each one (stop() marks real stops), the wrist trails the arm by up to `drag` degrees and springs back past
        its pose, and the fingers follow one after the other, `ripple` frames apart. speed: hand speed in m/s that
        gives most of the drag. wrist, finger: spring frequency in Hz and damping. alive: breathing in holds."""
        self.fluid = dict(drag=drag, speed=speed, wrist=wrist, finger=finger, ripple=ripple, alive=alive)
        self._fine = None
        return self

    def stop(self, f, *channels):
        """In a flowing move, bring these controls to rest at their key on frame f."""
        for n in channels:
            self.stops.setdefault(n, set()).add(float(f))
        self._fine = None
        return self

    def k(self, f, **ch):
        self._fine = None
        for s in 'LR':
            if 'grip' + s in ch:                                  # a named finger shape sets curl and spread together
                g = ch.pop('grip' + s)
                ch['curl' + s], ch['spread' + s] = GRIPS[g] if isinstance(g, str) else g
        for n, v in ch.items():
            if n in ('poseL', 'poseR'):
                a, b = HANDS[v] if isinstance(v, str) else v
                sg = 1 if n[-1] == 'L' else -1
                v = hand_quat((a[0] * sg, a[1], a[2]), (b[0] * sg, b[1], b[2]))
            v = np.atleast_1d(np.asarray(v, float))
            self.keys.setdefault(n, {})[float(f)] = v
        return self

    def guard(self, f, travel=0., side=0., **over):
        """Return every control to the shared guard, `travel` metres forward and `side` metres to the left."""
        g = dict(GUARD, **over)
        g['look'] = (g['look'][0] + side, g['look'][1] + travel, g['look'][2])
        if self.platform:
            g.pop('root')
        else:
            g['root'] = (side, travel, 0, 0, 0, 0)
        return self.k(f, **g)

    def step(self, side, f0, f1, to, lift=.07, heel=22., around=0, tuck=0., stamp=False):
        """Move a foot to (lat, fwd, yaw). It goes straight, or swings round the other, standing foot by roughly `around`
        degrees (+ to the left), pulled in to `tuck` metres from it on the way. A `stamp` hangs, then slams down."""
        self.steps[side].append(('step', f0, f1, to, lift, heel, around, tuck, stamp))
        self.steps[side].sort(key=lambda s: s[1])
        return self

    def pivot(self, side, f0, f1, yaw):
        """Turn a planted foot on the ball."""
        self.steps[side].append(('pivot', f0, f1, yaw, 0, 0, 0, 0, False))
        self.steps[side].sort(key=lambda s: s[1])
        return self

    def whirl(self, f0, f1, turn, lag=1.2, spot=(.30, .72)):
        """Turn the whole body right round by `turn` (360 = to the left): the hips from f0 to f1, the chest `lag` frames
        later. Keys stay relative to the turn. `spot`: the shares of the turn between which the head lets go of the target,
        whips round and finds it again."""
        for n, d in (('pelvis', 0.), ('chest', lag)):
            self.add(n, lambda f, d=d: (turn * coast((f - f0 - d) / (f1 - f0)), 0, 0))
        self.spot = (*(f0 + (f1 - f0) * s for s in spot), turn)
        return self

    def event(self, f, name, **info):
        self.events.append(dict(frame=int(f), name=name, **info))
        return self

    def add(self, channel, fn):
        """Extra motion on top of the keys: fn(frame) -> offset."""
        self.extra.append((channel, fn))
        return self

    # ---- reading
    def foot(self, side, f):
        x, y, yaw = FOOT_L if side == 'L' else FOOT_R
        heel = float(self._val('heel' + side, f)[0])
        lift, toe = 0., 0.
        for kind, a, b, to, h, hl, around, tuck, stamp in self.steps[side]:
            if f <= a:
                break
            t = min((f - a) / (b - a), 1)
            if kind == 'pivot':
                yaw = yaw + (to - yaw) * (coast(t) if abs(to - yaw) > 180 else ease(t))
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

    def pressure(self, f):
        """Share of the ground pressure on the LEFT foot: the `weight` key, but never on a foot that is in the air."""
        w = float(self._val('weight', f)[0])
        for side, stance in (('L', 0.), ('R', 1.)):
            for kind, a, b, *_ in self.steps[side]:
                if kind == 'step':
                    k = float(min(ease((f - a + 3) / 3.), ease((b + 3 - f) / 3.)))
                    past = w < stance if stance == 0 else w > stance
                    w = w if past else w + (stance - w) * k
        return w

    def guard_pressure(self):
        return 1 - GUARD['weight'] if self.mirrored else GUARD['weight']

    def _val(self, n, f):
        ks = self.keys[n]
        x = sorted(ks)
        y = [ks[i] for i in x]
        if any(v.size != y[0].size for v in y):                   # numbers and finger shapes mixed on one hand
            y = [fingers(v) if n.startswith('curl') else fan(v) for v in y]
        if n[:-1] == 'pose':                          # neighbouring quaternions on the same side
            for i in range(1, len(y)):
                y[i] = -y[i] if y[i] @ y[i-1] < 0 else y[i]
        lag = LAG.get(n, 0.)
        if lag:                                       # the lag fades out at both ends so clips start and end on guard
            lag *= float(ease(min(f - 1, self.frames - f) / 6.))
        return pchip(x, y, f - lag)

    def _track(self, n, t):
        """A flowing channel on the times t. Both ends are eased so that the clip starts and settles softly."""
        x = np.array(sorted(self.keys[n]))
        y = [self.keys[n][i] for i in x]
        if n.startswith(('curl', 'spread')):
            y = [fingers(v) if n.startswith('curl') else fan(v) for v in y]
        y = np.array(y)
        if n.startswith('pose'):
            for i in range(1, len(y)):
                y[i] = -y[i] if y[i] @ y[i-1] < 0 else y[i]
        N = self.frames
        lag = FLOW_LAG.get(n, 0.) * ease(np.minimum(t - 1, N - t) / 6.)
        q = np.array(t - lag)
        for end, k, sg in ((1., 3., 1), (float(N), 4., -1)):
            u = np.clip((q - end) * sg / k, 0, 1)
            q = np.where(u < 1, end + sg * k * (2*u*u - u**3), q)
        return hermite(x, y, flow_slopes(x, y, self.stops.get(n, ())), q)

    def fine(self):
        """All flowing channels on a fine time grid, with wrist drag, finger ripple and follow-through."""
        if self._fine:
            return self._fine
        N, F = self.frames, self.fluid
        t = np.arange((N - 1) * FINE + 1) / FINE + 1
        c = {n: self._track(n, t) for n in self.keys if n.rstrip('LR') in self.flowing}
        fade = ease(np.minimum((t - 1) / 5., (N - t) / 8.))[:, None]
        if F['alive']:                                            # nobody holds perfectly still
            b = lambda hz, ph: np.sin(2 * np.pi * hz * (t - 1) / FPS + ph)[:, None]
            c['chest'] = c['chest'] + fade * F['alive'] * np.hstack([.7 * b(.83, .4), .8 * b(.71, 2.), .4 * b(.57, 1.)])
            for s, ph in (('L', 0.), ('R', 1.9)):
                c['hand' + s] = c['hand' + s] + fade * F['alive'] * .005 * np.hstack(
                    [b(.93, ph), b(.77, ph + 1.3), 1.4 * b(.67, ph + 2.6)])
        R = turn_rows(c['chest'])
        st = np.array([1, -1, 1.])
        for s in 'LR':
            pos = np.einsum('tij,tj->ti', R, c['hand' + s] * st)
            vel = blur(np.gradient(pos, axis=0) * FPS * FINE, .8)                     # m/s, in the world's axes
            q = c['pose' + s]
            q = q / np.linalg.norm(q, axis=1, keepdims=True)
            ax = [quat_axes(v) for v in q]
            pt = np.einsum('tij,tj->ti', R, np.array([a for a, _ in ax]) * st)
            pn = np.einsum('tij,tj->ti', R, np.array([b for _, b in ax]) * st)
            # the fingers point back along the path while the wrist leads
            side = np.cross(pt, -(vel - pt * (vel * pt).sum(1, keepdims=True)))
            size = np.linalg.norm(side, axis=1, keepdims=True)
            ang = np.radians(F['drag']) * np.tanh(size / F['speed']) * fade
            axis = np.einsum('tji,tj->ti', R, side / np.maximum(size, 1e-9)) * st * -1.      # back to authoring axes
            dq = np.hstack([np.cos(ang / 2), axis * np.sin(ang / 2)])
            w0, v0, w1, v1 = dq[:, :1], dq[:, 1:], q[:, :1], q[:, 1:]
            goal = np.hstack([w0 * w1 - (v0 * v1).sum(1, keepdims=True), w0 * v1 + w1 * v0 + np.cross(v0, v1)])
            x = spring(goal, *F['wrist'])
            x = q + (x - q) * ease((N - t) / 7.)[:, None]
            c['pose' + s] = x / np.linalg.norm(x, axis=1, keepdims=True)
            # fingers: each a little later than the last, pushed back by the air, then springing into place
            push = np.tanh((vel * pn).sum(1, keepdims=True) / F['speed']) * fade
            raw = c['curl' + s]
            late = np.hstack([shift(t, raw[:, [j]], F['ripple'] * d)
                              for j, d in enumerate((.5, 0, 0, 1, 1, 2, 2, 3, 3))])
            shut = .20 * np.clip((1.1 - late) / .7, 0, 1)         # a clenched hand has no room left to close
            late = late - push * np.where(push > 0, .13, shut) * np.array([.4, 1, .4, 1, .4, 1, .4, 1, .4])
            c['curl' + s] = raw + (spring(late, *F['finger']) - raw) * ease((N - t) / 7.)[:, None]
        self._fine = {n: v[::FINE] for n, v in c.items()}, t, c
        return self._fine

    def sample(self, f):
        c = {n: self._val(n, f) for n in self.keys if not n.startswith('pose') and
             not (self.fluid and n.rstrip('LR') in self.flowing)}
        c['weight'] = np.array([self.pressure(f)])
        if self.fluid:
            whole, t, dense = self.fine()
            i = (f - 1) * FINE
            a = int(np.clip(np.floor(i), 0, len(t) - 2))
            at = {n: v[a] + (v[a+1] - v[a]) * (i - a) for n, v in dense.items()}
            c.update({n: v for n, v in at.items() if not n.startswith('pose')})
        for s in 'LR':
            v = at['pose' + s] if self.fluid else self._val('pose' + s, f)
            c['point' + s], c['palm' + s] = quat_axes(v)
            c['foot' + s] = self.foot(s, f)
        for n, fn in self.extra:
            c[n] = c[n] + np.asarray(fn(f), float)
        for n, i in (('pelvis', 0), ('chest', 0), ('root', 3)):
            if 'tip_' + n in c:                       # a lean to the (left, front) of the stage, whichever way n faces
                lat, fwd = c.pop('tip_' + n)
                s, k = np.sin(np.radians(c[n][i])), np.cos(np.radians(c[n][i]))
                c[n] = c[n] + np.eye(len(c[n]))[i+1:i+3].T @ (lat * s + fwd * k, lat * k - fwd * s)
        c = self._flip(c) if self.mirrored else c
        if self.spot:                                             # how far round the head has gone after its target,
            a, b, turn = self.spot                                # and how much this rule holds: not at all in the guard
            c['spot'] = np.array([turn * ease((f - a) / (b - a)), ease((f - 1) / 8.) * ease((self.frames - f) / 8.)])
        return c

    @staticmethod
    def _flip(c):
        o = {}
        for n, v in c.items():
            m = n[:-1] + {'L': 'R', 'R': 'L'}[n[-1]] if n[-1] in 'LR' else n
            v = np.array(v, float)
            if n == 'weight':
                v = 1 - v
            elif n in ('pelvis', 'chest'):
                v = v * (-1, 1, -1)
            elif n == 'root':
                v = v * (-1, 1, 1, -1, 1, -1)
            elif n[:-1] == 'foot':
                v = v * (-1, 1, 1, -1, 1, 1)
            elif n in ('lean', 'look', 'aim') or n[:-1] in ('hand', 'point', 'palm'):
                v[0] = -v[0]
            o[m] = v
        return o

    def mirror(self):
        import copy
        m = copy.deepcopy(self)
        m._fine = None
        m.mirrored, m.name, m.title = True, self.name + 'Mirror', self.title + ' (mirror)'
        if m.spot:
            m.spot = (*m.spot[:2], -m.spot[2])
        for e in m.events:
            for limb in ('hand', 'foot'):
                if e.get(limb) in ('l', 'r'):
                    e[limb] = 'rl'['lr'.index(e[limb])]
        return m

    def contacts(self):
        """Planted frame ranges per foot; `pivot` marks frames where the foot turns on its ball."""
        out = {}
        for s in 'LR':
            r, a = [], 1
            for kind, f0, f1, *_ in self.steps[s]:
                if kind == 'step':
                    if f0 > a:
                        r.append([a, int(f0)])
                    a = int(f1)
            r.append([a, self.frames])
            side = {'L': 'R', 'R': 'L'}[s] if self.mirrored else s
            out[side.lower()] = {'planted': r,
                                 'pivot': [[int(f0), int(f1)] for k, f0, f1, *_ in self.steps[s] if k == 'pivot']}
        return out
