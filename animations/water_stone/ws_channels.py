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


class Move:
    def __init__(self, code, name, frames, title, purpose, hero, platform=False, target=None):
        self.code, self.name, self.frames = code, name, frames
        self.title, self.purpose, self.hero, self.platform = title, purpose, hero, platform
        self.keys, self.events = {}, []
        self.steps = {'L': [], 'R': []}
        self.extra = []
        self.mirrored = False
        self.start = dict(GUARD)
        self.k(1, **GUARD)
        if target:
            self.k(1, look=target)

    @property
    def action(self):
        return f'BendWS_{self.code}_{self.name}_{VERSION}'

    # ---- authoring
    def k(self, f, **ch):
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

    def step(self, side, f0, f1, to, lift=.07, heel=22.):
        self.steps[side].append(('step', f0, f1, to, lift, heel))
        self.steps[side].sort(key=lambda s: s[1])
        return self

    def pivot(self, side, f0, f1, yaw):
        """Turn a planted foot on the ball."""
        self.steps[side].append(('pivot', f0, f1, yaw, 0, 0))
        self.steps[side].sort(key=lambda s: s[1])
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
        for kind, a, b, to, h, hl in self.steps[side]:
            if f <= a:
                break
            t = min((f - a) / (b - a), 1)
            if kind == 'pivot':
                yaw = yaw + (to - yaw) * ease(t)
                continue
            u = float(ease(t))
            x, y, yaw = x + (to[0] - x) * u, y + (to[1] - y) * u, yaw + (to[2] - yaw) * u
            if t < 1:
                lift = h * np.sin(np.pi * t) ** 2 * (1.10 - .20 * t)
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
        if n[:-1] == 'pose':                          # neighbouring quaternions on the same side
            for i in range(1, len(y)):
                y[i] = -y[i] if y[i] @ y[i-1] < 0 else y[i]
        lag = LAG.get(n, 0.)
        if lag:                                       # the lag fades out at both ends so clips start and end on guard
            lag *= float(ease(min(f - 1, self.frames - f) / 6.))
        return pchip(x, y, f - lag)

    def sample(self, f):
        c = {n: self._val(n, f) for n in self.keys if not n.startswith('pose')}
        c['weight'] = np.array([self.pressure(f)])
        for s in 'LR':
            v = self._val('pose' + s, f)
            c['point' + s], c['palm' + s] = quat_axes(v)
            c['foot' + s] = self.foot(s, f)
        for n, fn in self.extra:
            c[n] = c[n] + np.asarray(fn(f), float)
        return self._flip(c) if self.mirrored else c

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
            elif n in ('lean', 'look') or n[:-1] in ('hand', 'point', 'palm'):
                v[0] = -v[0]
            o[m] = v
        return o

    def mirror(self):
        import copy
        m = copy.deepcopy(self)
        m.mirrored, m.name, m.title = True, self.name + 'Mirror', self.title + ' (mirror)'
        for e in m.events:
            if e.get('hand') in ('l', 'r'):
                e['hand'] = 'rl'['lr'.index(e['hand'])]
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
