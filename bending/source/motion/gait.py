"""Walking and running in place: the ground runs under the feet, so the clip loops and the game moves the fighter.

    m = Clip('Walk_Forward', 33, 'Walk', loop=True)
    gait(m, (0, 1.4), duty=.62, wide=.09, lift=.05)       # 1.4 m/s forward; each foot stands for 62 % of the time

After that the body only needs its rhythm: m.wave('pelvis', (6, 0, 3)), m.wave('sink', .02, 2), and so on.
"""
import numpy as np

from ws_channels import FPS, ease, pchip


class Foot:
    """Path of one foot: called with a frame it gives lat, fwd, lift, yaw, pitch, toe (see Clip.foot)."""

    def __init__(self, frames, speed, start, duty, at, yaw, lift, strike, push, ahead, peak, out):
        self.T, self.v, self.start, self.duty = frames - 1, np.array(speed, float), start, duty
        self.at, self.yaw, self.lift, self.out = np.array(at, float), yaw, lift, out
        self.run = self.v * duty * self.T / FPS                   # how far the ground moves while the foot stands
        self.ahead = ahead
        d, s = duty, 1 - duty
        x = np.array([0, .16 * d, .52 * d, d, d + .12 * s, d + .62 * s, d + .93 * s])
        y = np.array([-strike, 0, 0, push, push * 1.06, -strike * .35, -strike * 1.05])
        self.px, self.py = np.concatenate([x - 1, x, x + 1]), np.tile(y, 3)[:, None]
        self.peak = peak
        t = np.arange(1, frames + 1)
        on = self.phase(t) <= duty + 1e-9
        self.stands, a = [], None
        for f, o in zip(t, on):
            if o and a is None:
                a = f
            if a is not None and (not o or f == frames):
                self.stands.append([int(a), int(f if o else f - 1)])
                a = None

    def phase(self, f):
        return ((np.asarray(f, float) - self.start) / self.T) % 1.

    def load(self, f):
        """How much this foot carries, 0 to 1."""
        p, k = float(self.phase(f)), .12
        return float(ease(p / k) * ease((self.duty - p) / k)) if p < self.duty else 0.

    def __call__(self, f):
        p = float(self.phase(f))
        first, last = self.run * self.ahead, self.run * (self.ahead - 1)
        pitch = float(pchip(self.px, self.py, p)[0])
        if p <= self.duty:
            x = self.at + first - self.run * (p / self.duty)
            return np.array([*x, 0., self.yaw, pitch, 0.])
        u = (p - self.duty) / (1 - self.duty)
        v = -self.v * (1 - self.duty) * self.T / FPS              # it leaves and meets the ground at the ground's own speed
        x = ((1 + 2*u) * (1-u)**2 * last + u * (1-u)**2 * v + u*u * (3 - 2*u) * first + u*u * (u-1) * v) + self.at
        w = u ** (np.log(.5) / np.log(self.peak))                # the highest place comes at `peak`
        up = np.sin(np.pi * w) ** 2 if w < .5 else np.sin(np.pi * w) ** 1.6
        x = x + np.array([np.sign(self.at[0]) * self.out * np.sin(np.pi * u) ** 2, 0])
        return np.array([*x, self.lift * up, self.yaw, pitch, max(pitch, 0) * .5 * np.sin(np.pi * min(u * 1.6, 1))])


def gait(clip, speed, duty=.62, wide=.09, fwd=(0., 0.), yaw=(6., -6.), lift=.05, strike=16., push=50., ahead=.5, peak=.38, out=.015,
         first=1., offset=.5, heels=45.):
    """Give both feet of a loop a walking (duty > .5) or running (duty < .5) path.

    speed: (lat, fwd) in m/s: a negative fwd walks backwards. wide: half the track width. fwd: how far each foot (L, R) stands ahead of
    the hips on average. strike: toes lifted at the first touch, in degrees (below 0: lands on the ball). push: heel at the last touch.
    ahead: the share of the step in front of the body. first: the frame on which the left foot touches down; offset: how much later the
    right one does, as a share of the loop."""
    T = clip.frames - 1
    feet = {}
    for s, sg, start, f, y in (('L', 1, first, fwd[0], yaw[0]), ('R', -1, first + offset * T, fwd[1], yaw[1])):
        feet[s] = Foot(clip.frames, speed, start, duty, (sg * wide, f), y, lift, strike, push, ahead, peak, out)
    clip.paths, clip.belt = feet, tuple(speed)

    def loads(f):
        a, b = feet['L'].load(f), feet['R'].load(f)
        if a + b < .02:                                           # in the air: from the foot that pushed to the one that lands
            p = ((f - feet['L'].start) / T) % 1.
            q = (p - offset) % 1.
            return float(ease((p - offset - duty) / max(1 - offset - duty, .01))) if q < p else float(1 - ease((p - duty) / max(offset - duty, .01)))
        return a / (a + b)
    clip.loads = loads
    clip.free_heels = heels
    clip.auto_root = False
    t = np.arange(1, clip.frames + 1)
    on = np.any([(t >= a) & (t <= b) for s in feet.values() for a, b in s.stands], 0)
    i = np.flatnonzero(~on)
    for run in np.split(i, np.flatnonzero(np.diff(i) > 1) + 1) if len(i) else []:
        clip.air(int(t[run[0]]) - 1, int(t[run[-1]]) + 1)         # may run over the seam: 0 or frames + 1
    return feet
