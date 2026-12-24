"""Cloth that comes after the body: the skirt of a coat, its hem, wide sleeves and the hood (the cloth bones of rig.DRAPE).

    hang(solved, first, last)                                     changes solved.rot of the cloth bones only

Every cloth bone is a damped pendulum. It hangs on a moving bone and feels gravity, the push and pull of that bone's movement and the air it is
drawn through. A skirt can swing away from the leg it lies on but never into it. The swing is worked out once, here, and written into the clip:
a game only plays it. In a pose that is held, the cloth hangs still, always in the same way for the same pose, so clips can be joined.
"""
from dataclasses import dataclass

import numpy as np

import rig
from motion.vec import back, rot, smooth, turn
from ws_channels import ease

SUB = 8                                                           # steps per frame
G = np.array([0, 0, -9.81])


@dataclass(frozen=True)
class Cloth:
    """at: the middle of the cloth from its joint in the rest pose (left, back, up; metres). pitch, side: how far it can swing about the
    left and the backward axis, in degrees (lowest, highest). stiff: how hard it wants back to its cut (Hz), damp: share of critical damping,
    air: drag, weight: how much of gravity it feels in a pose that is held."""
    at: tuple
    pitch: tuple
    side: tuple
    stiff: float
    damp: float = .38
    air: float = .16
    weight: float = 1.


def table():
    """Pitch + swings hanging cloth back; side + swings it to the right, and lowers what sticks out to the left."""
    out = {}
    for s, m in (('l', 1), ('r', -1)):
        side = lambda a: (-a, 0) if m > 0 else (0, a)          # away from the other leg
        out[f'skirt_front_{s}'] = Cloth((.05 * m, -.12, -.38), (-13, 0), side(6), 1.0)
        out[f'skirt_back_{s}'] = Cloth((.05 * m, .12, -.38), (0, 13), side(6), 1.0)
        out[f'hem_front_{s}'] = Cloth((.05 * m, -.12, -.55), (-15, 0), side(7), .8, .32)
        out[f'hem_back_{s}'] = Cloth((.05 * m, .12, -.55), (0, 15), side(7), .8, .32)
        out[f'sleeve_{s}'] = Cloth((.22 * m, 0, -.09), (-14, 14), (-8, 2) if m < 0 else (-2, 8), 2.0, .4, .10, .6)
        out[f'cuff_{s}'] = Cloth((.36 * m, 0, -.09), (-14, 14), (-8, 2) if m < 0 else (-2, 8), 1.7, .36, .10, .6)
    out['hood'] = Cloth((0, .16, .03), (-5, 1), (-3, 3), 2.0, .5, .10, 0.)
    return out


CLOTH = table()
END, NEAR = .66, .12                                              # metres: length of a skirt from the hip joint; it swings no lower than this


def limit(q, low, high):
    """Free in the middle, softer and softer towards the ends."""
    return np.where(q > 0, high * np.tanh(q / max(high, 1e-6)), low * np.tanh(q / min(low, -1e-6)))


def room(b, D, billows=False):
    """How much of its range a skirt has, (frames, 1): all of it on a hanging leg, next to nothing where the thigh is raised or drawn up to the body
    and the cloth lies on it. billows: the whole body turns over in the air, so that only a leg drawn up to the body holds the cloth."""
    if not b.startswith(('skirt', 'hem')):
        return np.ones((len(D['pelvis']), 1))
    thigh = D['thigh_' + b[-1]][:, :, 2]
    line = (thigh * D['pelvis'][:, :, 2]).sum(1)
    down = (line if billows else np.minimum(thigh[:, 2], line))[:, None]    # 1 = straight down and in line with the hips, 0 = level
    return .05 + .95 * ease((down - .58) / .4)


def on_the_floor(b, a, P, D):
    """How much of the swing a (frames, 2) is left where the end of a skirt would swing into the floor, (frames, 1)."""
    if not b.startswith(('skirt', 'hem')):
        return np.ones((len(P), 1))
    end = np.array(CLOTH[b].at) * (1, 1, END / -CLOTH[b].at[2])
    R = rot((1., 0, 0), a[:, 0]) @ rot((0, 1., 0), a[:, 1])
    hung, swung = (P + turn(D, end))[:, 2], (P + turn(D @ R, end))[:, 2]
    share = np.where(swung < np.minimum(hung, NEAR) - 1e-6, np.clip((hung - NEAR) / np.maximum(hung - swung, 1e-6), 0, 1), 1.)
    wide = np.pad(share, 5, mode='edge')                          # it comes and goes softly, and is never late
    least = np.min([np.roll(wide, k) for k in range(-2, 3)], axis=0)
    return np.minimum(smooth(least[:, None], 1.2)[5:-5], 1)


def pull(cloth, D, acc, vel):
    """What the cloth feels along its two ways of swinging, in 1/s2 per radian of the pendulum, and how strongly it hangs."""
    felt = turn(back(D), G * cloth.weight - acc - cloth.air * vel * np.linalg.norm(vel, axis=-1, keepdims=True) * 9.81 / 4)
    at = np.array(cloth.at)
    long = at @ at
    return np.cross(at, felt)[..., :2] / long, felt


def swing(cloth, D, P, loop, belt):
    """Angles (frames, 2) in degrees about the left and the backward axis. D, P: turn and place of what it hangs on."""
    n, dt = len(P), 1 / rig.FPS / SUB
    p = P + turn(D, np.array(cloth.at))
    if loop:
        q = p[:-1] - np.linspace(0, 1, n)[:-1, None] * (p[-1] - p[0])
        wrap = lambda x: np.concatenate([x[-6:], x, x[:7]])
        q = smooth(wrap(q), 1.1)
        vel, acc = np.gradient(q, axis=0) * rig.FPS, np.gradient(np.gradient(q, axis=0), axis=0) * rig.FPS ** 2
        vel, acc = vel[6:6 + n] + (p[-1] - p[0]) / (n - 1) * rig.FPS + belt, acc[6:6 + n]
    else:                                                         # it stands still before and after
        q = smooth(np.concatenate([np.repeat(p[:1], 6, 0), p, np.repeat(p[-1:], 6, 0)]), 1.1)
        vel, acc = np.gradient(q, axis=0) * rig.FPS, np.gradient(np.gradient(q, axis=0), axis=0) * rig.FPS ** 2
        vel, acc = vel[6:-6], acc[6:-6]
    size = np.linalg.norm(acc, axis=1, keepdims=True)
    acc = acc * np.minimum(1, 45 / np.maximum(size, 1e-9))        # no whip crack from a hard landing
    push, felt = pull(cloth, D, acc, vel)
    low, high = np.radians(np.array([cloth.pitch, cloth.side], float)).T
    hangs = np.maximum(-felt[:, 2:] / np.linalg.norm(cloth.at), 0) if cloth.weight and cloth.at[2] < -.2 else np.zeros((n, 1))
    k = (2 * np.pi * cloth.stiff) ** 2 + hangs
    rest = held(cloth, D)
    x, v, out = rest[0].copy(), np.zeros(2), np.zeros((n, 2))
    for turnround in range(4 if loop else 1):
        out[0] = x
        for i in range(n - 1):
            for j in range(SUB):
                u = (j + .5) / SUB
                a, kk = push[i] * (1 - u) + push[i + 1] * u, k[i] * (1 - u) + k[i + 1] * u
                v = v + dt * (a - kk * x - 2 * cloth.damp * np.sqrt(kk) * v)
                x = x + dt * v
                for bound, sign in ((low * 2, 1), (high * 2, -1)):
                    hit = (x - bound) * sign < 0
                    x, v = np.where(hit, bound, x), np.where(hit, -.15 * v, v)
            out[i + 1] = x
    if loop:                                                      # after four rounds only a trace is left at the seam
        out += np.linspace(0, 1, n)[:, None] * (out[0] - out[-1])
    return np.degrees(np.stack([limit(out[:, i], low[i], high[i]) for i in range(2)], 1))


def held(cloth, D):
    """Where the cloth comes to rest in poses that are held, in radians, before the soft limit."""
    push, felt = pull(cloth, D, 0, np.zeros((len(D), 3)))
    hangs = np.maximum(-felt[:, 2:] / np.linalg.norm(cloth.at), 0) if cloth.weight and cloth.at[2] < -.2 else np.zeros((len(D), 1))
    low, high = np.radians(np.array([cloth.pitch, cloth.side], float)).T
    return np.clip(push / ((2 * np.pi * cloth.stiff) ** 2 + hangs), low * 2, high * 2)


def write(rot4, i, angles):
    """The two angles as the turn of bone i against its parent, into rows of file rotations."""
    R = rig.AXES @ rot((1., 0, 0), angles[..., 0]) @ rot((0, 1., 0), angles[..., 1]) @ rig.AXES.T
    q = rig.matrix_quat(rig.quat_matrix(rig.REST_Q[i]) @ R)
    rot4[..., i, :] = np.where((q @ rig.REST_Q[i])[..., None] < 0, -q, q)


def still(rot4, D):
    """One pose (rot (78, 4), D {bone: (1, 3, 3)}) with its cloth at rest."""
    for b, c in CLOTH.items():
        low, high = np.radians(np.array([c.pitch, c.side], float)).T
        x = held(c, D[rig.PARENT[b]])[0]
        write(rot4, rig.INDEX[b], np.degrees([limit(x[k], low[k], high[k]) for k in range(2)]) * room(b, D)[0])
    return rot4


def hang(s, first=None, last=None, settle=9):
    """Let the cloth of a solved clip swing. first, last: rotations (78, 4) of the pose it is joined to, if its cloth is known there."""
    n, belt = s.frames, np.array([s.clip.belt[0], -s.clip.belt[1], 0.])
    swings = {b: swing(c, s.D[rig.PARENT[b]], s.P[b], s.clip.loop, belt) for b, c in CLOTH.items()}
    for b in CLOTH:
        i, a = rig.INDEX[b], swings[b]
        if b.startswith('hem'):                                   # one piece of cloth: the hem goes part of the way with the skirt above it
            a = .7 * a + .3 * swings[b.replace('hem', 'skirt')]
        a = a * room(b, s.D, s.clip.billows)
        a = a * on_the_floor(b, a, s.P[b], s.D[rig.PARENT[b]])
        if not s.clip.loop:
            t = np.arange(n)
            for goal, w in ((first, 1 - ease(t / settle)), (last, 1 - ease((n - 1 - t) / settle))):
                if goal is not None:
                    a = a + (angles_of(goal[i], i) - a) * w[:, None]
        write(s.rot, i, a)
    return s


def angles_of(q, i):
    """The two angles back from a file rotation."""
    R = rig.AXES.T @ rig.quat_matrix(rig.REST_Q[i]).T @ rig.quat_matrix(q) @ rig.AXES
    return np.degrees([np.arctan2(R[2, 1], R[1, 1]), np.arctan2(R[0, 2], R[0, 0])])
