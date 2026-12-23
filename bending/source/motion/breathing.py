"""How a body that waits breathes and shifts its weight: used by every stance that is held (idles, guards)."""
import numpy as np


def breath(u):
    """In within the first third of a cycle, slowly out over the rest: 0 to 1 and back."""
    return np.sin(np.pi * u ** .72) ** 2


def breathe(m, breaths=1, deep=1., late=.0, hands=1.):
    """The chest opens with every breath (deep: how much), the shoulders and hands ride on it a moment later, the head stays where it was.
    hands: how far the hands go with it; small for a guard that has to stay shut."""
    m.wave('chest', (0, -2.6 * deep, 0), breaths, late, breath).wave('pelvis', (0, -.7 * deep, 0), breaths, late - .03, breath)
    m.wave('sink', -.006 * deep, breaths, late, breath).wave('nod', 1.5 * deep, breaths, late - .02, breath)
    for s, sg, lag in (('L', 1, .05), ('R', -1, .08)):
        m.wave('hand' + s, (sg * .007 * deep * hands, 0, .017 * deep * hands), breaths, late - lag, breath).wave('shrug' + s, 2.6 * deep, breaths, late - .02, breath)
        m.wave('elbow' + s, 3.5 * deep * hands, breaths, late - lag, breath)
    return m


def settle(m, way=.12, hips=1.8, phase=0.):
    """Once in the loop the weight goes over to the other leg and back. The hip on the side that carries stands higher, and the shoulders give
    against it, so that the spine makes a slight S and the head stays over the feet."""
    return m.wave('weight', way, 1, phase).wave('pelvis', (0, 0, -hips), 1, phase - .03).wave('chest', (0, 0, hips * .7), 1, phase - .07)
