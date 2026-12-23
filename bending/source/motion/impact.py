"""Weight and impact for the moves that stand on the ground (Earth, Stone, Water, Ice): a clip whose hips, chest and arms each keep their own time.

    m = Grounded('Earth_...', ...)
    m.impact(24, hold=3, snap=1.2)                # both hands land on frame 24, and stay there for three frames
    m.heave(12, 18, 1.5)                          # something heavy: it hardly moves at first, then it comes all at once

A blow is not a pose that is passed through. The arm waits while the hips already drive, catches up in the last frames, and then the mass behind it
has to be stopped: the hand stands still in the target while the chest settles and the knees give. So the keys stay where they are, and only the
time in which they are played is bent round the impact. Feet, effects, blows and the length of the clip are not touched by any of this.
"""
import numpy as np

from motion.clip import Clip
from ws_channels import FPS, ease

# How much of the wait before and of the rest after a blow each part of the body takes: the ground moves first and is still last.
SHARE = {'arms': (1., 1.), 'wrist': (.3, 1.), 'chest': (.35, .55), 'hips': (.0, .25)}
PART = {n: 'arms' for n in ('hand', 'elbow')} | {n: 'wrist' for n in ('pose', 'curl', 'spread')} | {'chest': 'chest', 'nod': 'chest', 'pelvis': 'hips', 'sink': 'hips'}
CREEP = .10                                                       # what is left of the speed while a hand stands in the target


def late(u):
    """A delay that builds up slowly and is made good quickly: 0 at both ends, 1 at three quarters."""
    u = np.clip(u, 0, 1)
    return 256 / 27 * u ** 3 * (1 - u)


def under_load(u):
    """A delay that comes and goes evenly: what is heavy starts late, but it never jumps."""
    return np.sin(np.pi * np.clip(u, 0, 1)) ** 2


class Grounded(Clip):
    def __init__(self, *a, **k):
        self.bends = []                                           # (hands, first frame, blow, delay, hold, end, part it is limited to)
        super().__init__(*a, **k)

    def impact(self, f, hold=3., snap=.6, over=7., back=None, hands='LR'):
        """The hands land on frame f. hold: frames in which they stay; snap: frames the arm waits behind the hips and makes good at the end;
        over: how long before f that begins; back: frames in which the lost time is caught up afterwards; hands: which of the two."""
        self._fine = None
        self.bends.append((hands, f - over, f, snap, hold, f + hold + (back or max(6., 2.6 * hold)), None))
        return self

    def heave(self, f0, f1, weight=1.):
        """From f0 to f1 a load is torn loose: legs, back and arms push against it before it comes. weight: the frames it wins
        (more than a sixth of the span makes it jump at the end)."""
        self._fine = None
        self.bends.append(('LR', f0, f1, weight, 0., f1, 'all'))
        return self

    def bent(self, n, t):
        """The time at which control n is read at time t."""
        part = PART.get(n.rstrip('LR'))
        if not part or self.loop:
            return t
        s = np.zeros(len(t))
        for hands, a, f, snap, hold, end, whole in self.bends:
            if n[-1] in 'LR' and n[-1] not in hands:
                continue
            wait, rest = (1., 1.) if whole else SHARE[part]
            s = s - snap * wait * (under_load if whole else late)((t - a) / (f - a))
            h = hold * rest
            if h:
                end = min(end, self.frames - 4., *(b[1] + 2 for b in self.bends if b[1] > f and set(b[0]) & set(hands)))
                gone = np.clip((t - f) / h, 0, 1) * (1 - CREEP) * h
                s = s - gone * (1 - ease((t - f - h) / max(end - f - h, 2.)))
        return np.maximum.accumulate(np.clip(t + s, 1., self.frames))

    def _track(self, n, t):
        return super()._track(n, self.bent(n, t))

    def jolt(self, f, power=1., hz=3.6, fade=.16):
        """A hard contact runs up through the body: the knees give, then the back, last the head. A hand that has landed only shivers."""
        def ring(wait, size, hz=hz, fade=fade):
            def fn(g):
                x = (g - f - wait) / FPS
                return size * power * np.exp(-x / fade) * np.sin(2 * np.pi * hz * x) * ease((self.frames - g) / 6.) if x > 0 else 0. * size
            return fn
        self.add('sink', ring(0, np.array([.018]))).add('chest', ring(.7, np.array([0, 3.0, 0])))
        self.add('nod', ring(1.5, np.array([3.2])))
        for s, sg in (('L', 1), ('R', -1)):
            self.add('hand' + s, ring(.4, np.array([sg * .0015, .003, -.004]), 6.5, .10))
        return self
