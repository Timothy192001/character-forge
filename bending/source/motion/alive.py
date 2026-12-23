"""What a living body does without being asked, laid over the keys of a move (called from Clip.fine):

  wind-up and follow-through   nothing heavy starts or stops at once: hips, chest and hands first give a little the other way, and run a little past
                               the place where they stop, before they settle there
  breath                       in before the effort, sharply out with the blow, and slowly in between
  balance                      the hips never stand quite still over the feet

clip.life says how much of it (0 = none, .6 unless the move says otherwise). It never touches frames, feet, events or the way travelled.
"""
import numpy as np

from ws_channels import FINE, FPS, ease

SPREAD, PUSH = 2.2, .55                                           # frames, share
MOST = dict(pelvis=(4., 2., 2.), chest=(7., 3., 2.5), sink=(.018,), hand=(.035, .045, .035), elbow=(6.,), nod=(2.5,), head=(3., 2., 2.))


def blur(y, sigma):
    n = int(3.5 * sigma)
    k = np.exp(-.5 * (np.arange(-n, n + 1) / sigma) ** 2)
    pad = np.concatenate([np.repeat(y[:1], n, 0), y, np.repeat(y[-1:], n, 0)])
    return np.stack([np.convolve(pad[:, i], k / k.sum(), 'valid') for i in range(y.shape[1])], 1)


def overshoot(y, most):
    """How far a mass that is thrown and caught leaves the drawn path: against its bend, a little before and after it."""
    s = SPREAD * FINE
    bend = np.gradient(np.gradient(blur(y, s), axis=0), axis=0)
    most = np.array(most)
    return most * np.tanh(-PUSH * s * s * bend / most)


def efforts(clip):
    """Frames of the blows, or of the first thing that happens; those that follow fast belong to one breath."""
    f = sorted({h['start'] for h in clip.hits}) or sorted(e['frame'] for e in clip.events if e['frame'] > 6)[:1]
    out = []
    for x in f:
        if not out or x - out[-1] > 11:
            out.append(x)
    return out


def breath(clip, t):
    """1 = lungs full, -1 = empty."""
    b = .30 * np.sin(2 * np.pi * .34 * (t - 1) / FPS)
    bump = lambda at, a, z: np.exp(-.5 * ((t - at) / np.where(t < at, a, z)) ** 2)
    for f in efforts(clip):
        b = b + 1.0 * bump(f - 7, 3.5, 3.) - .9 * bump(f + 1.5, 1.8, 6.)
    return np.clip(b, -1.1, 1.1)[:, None]


def enliven(clip, c, t):
    """Adds all of it to the fine tracks c {name: (len(t), size)} of a clip that is not a loop."""
    life, n = clip.life, clip.frames
    if clip.loop or not life:
        return
    ends = ease(np.clip(np.minimum(t - 1, n - t) / 4., 0, 1))[:, None]
    for a, b in clip.quiet:                                       # frozen, or stunned: nothing moves but what the keys say
        ends = ends * ease(np.clip(np.maximum(a - t, t - b) / 3., 0, 1))[:, None]
    for name in list(c):
        most = MOST.get(name.rstrip('LR'))
        if most and len(clip.keys[name]) > 1:
            c[name] = c[name] + life * ends * overshoot(c[name], most)
    b = breath(clip, t) * ends * life
    c['chest'] = c['chest'] + b * [0, -1.6, 0]
    c['nod'] = c['nod'] - .5 * b
    for s in 'LR':
        c['shrug' + s] = c['shrug' + s] + 2.2 * b
    wave = lambda hz, ph: np.sin(2 * np.pi * hz * (t - 1) / FPS + ph)[:, None] - np.sin(ph)
    c['pelvis'] = c['pelvis'] + life * ends * np.hstack([.6 * wave(.45, .3), .4 * wave(.62, 1.9), .7 * wave(.38, 1.1)])
    c['sink'] = c['sink'] + life * ends * .003 * wave(.68, 0.)
