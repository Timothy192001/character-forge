"""What makes a blow look trained. Only the moves that are a Striker use this (Fire, Air, the flips and jumps).

    from motion.strike import Striker, STRAIGHT, FOLDED, long, cover

A leg of this body measures .968 from the hip joint to the ankle. STRAIGHT leaves the 10 to 18 degrees of bend in the knee that a real kick keeps so that the
joint is not hit; .92 still is a knee bent by 36 degrees, .90 one of 43. FOLDED is a chamber: the heel at the back of the thigh, 125 degrees.
"""
import numpy as np

from motion.clip import Clip

STRAIGHT, NEARLY, FOLDED = .955, .93, .46


def long(v, to=STRAIGHT):
    """The same direction (out, fwd, up) for `leg`, but so long: a place that was written by eye becomes a leg that is really straight."""
    v = np.asarray(v, float)
    return tuple(float(x) for x in v * to / np.linalg.norm(v))


def cover(m, side, load, blow, back, lift=10.):
    """The shoulder behind a straight punch comes up to guard the chin: down while it loads, up at the blow, down again when the fist is home."""
    s = 'shrug' + side
    return m.k(load, **{s: 0}).k(blow, **{s: lift}).k(back, **{s: 0}).stop(load, s).stop(back, s)


class Striker(Clip):
    """A clip whose legs never lock: between two keys of a straight leg the curve bulges, and a leg that is asked to be longer than it is snaps stiff.
    From .95 m on the wish is held back softly, so that at least 13 degrees stay in the knee."""

    def sheet(self):
        c = super().sheet()
        for s in 'LR':
            far = np.linalg.norm(c['leg' + s], axis=1, keepdims=True)
            c['leg' + s] = c['leg' + s] * np.where(far > .95, .95 + .0125 * np.tanh((far - .95) / .0125), far) / np.maximum(far, 1e-9)
        return c
