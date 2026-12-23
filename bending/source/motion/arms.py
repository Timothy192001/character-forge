"""Keeps hands and arms out of the robe, the head, the legs and each other.

For each arm and frame there are four small freedoms: the hand may give way in three directions, and the elbow may swing round the line from the
shoulder to the hand. `clear` looks for the smallest and smoothest change over the whole clip that leaves every point of the arm free, all frames
at once (Gauss-Newton; the limits only push when they are broken). So an arm starts to give way before it would touch, and no frame jumps.
"""
import numpy as np

import envelope
import rig
from motion.solver import OFF
from motion.vec import dot, smooth, turn
from ws_solver import SIDES

POINTS = (('lowerarm', None, 0., .050, 0.), ('lowerarm', 'hand', .35, .072, .35), ('lowerarm', 'hand', .64, .066, .64),   # from, to, how far,
          ('lowerarm', 'hand', .88, .061, .88), ('hand', None, 0., .044, 1.), ('middle_01', None, 0., .038, 1.),        # radius, lever:
          ('thumb_02', None, 0., .021, 1.), ('thumb_04_leaf', None, 0., .012, 1.), ('pinky_01', None, 0., .021, 1.),    # measured on the
          ('middle_02', None, 0., .020, 1.), ('pinky_02', None, 0., .017, 1.), ('ring_03', None, 0., .015, 1.),         # fighters' bracers
          ('index_04_leaf', None, 0., .011, 1.), ('middle_04_leaf', None, 0., .012, 1.), ('pinky_04_leaf', None, 0., .011, 1.))   # and hands
SIZE = np.array([a[3] for a in POINTS])
SKULL, SKULL_SIZE = np.array([0, -.012, .098]), .128                # the head seen from its joint, without the hood
KEEP = .006                                                         # metres that always stay free
CIRCLE = .18                                                        # metres that the elbow goes per radian of swing
COST = np.array([1., 1., 1., .8])                                   # the elbow gives way sooner than the hand
STAY, FLOW, HARD = .04, 1., 600.                                    # weights: as little as possible, smooth, free of the body
SWINGS = np.radians(np.arange(-60, 121, 15.))


def points(P, s):
    return np.stack([P[f'{a}_{s}'] if b is None else P[f'{a}_{s}'] + (P[f'{b}_{s}'] - P[f'{a}_{s}']) * k for a, b, k, _, _ in POINTS], 1)


def from_segment(p, a, b):
    """Distance of points p (frames, k, 3) from the segment a-b (frames, 3)."""
    d = (b - a)[:, None]
    t = np.clip(dot(p - a[:, None], d) / np.maximum(dot(d, d), 1e-9), 0, 1)
    return np.linalg.norm(p - a[:, None] - d * t[..., None], axis=-1)


def inside(D, P, s, touch=False):
    """How deep the points of an arm are in the torso, the head, the legs or the other arm, in metres: (frames, cases, points)."""
    p, size = points(P, s), SIZE
    out = [envelope.get().depth(p, D, P, s) + size]
    out.append(SKULL_SIZE + size - np.linalg.norm(p - (P['Head'] + turn(D['Head'], SKULL))[:, None], axis=-1))
    for q in 'lr':
        thigh, calf, foot = P[f'thigh_{q}'], P[f'calf_{q}'], P[f'foot_{q}']
        out.append(.088 + size - from_segment(p, thigh + (calf - thigh) * .25, calf))
        out.append(.062 + size - from_segment(p, calf, foot))
    if not touch:
        o = 'r' if s == 'l' else 'l'
        for a, b, wide in (('lowerarm', 'hand', .046), ('hand', 'middle_02', .030)):
            out.append((wide + size - from_segment(p, P[f'{a}_{o}'], P[f'{b}_{o}'])) * .5)       # both arms give way, half each
    return np.stack(out, 1)


def _chain(s):
    """The bones from the elbow to the finger tips that `points` needs, parents first."""
    want = set()
    for b in [f'{x[0]}_{s}' for x in POINTS] + [f'middle_02_{s}']:
        while b.endswith('_' + s) and b != f'clavicle_{s}':
            want.add(b)
            b = rig.PARENT[b]
    return [b for b in rig.ORDER if b in want | {f'clavicle_{s}'}]


CHAIN = {s: _chain(s) for s in 'lr'}


def place(body, D, P, s, sg):
    body.arm(D, P, s, sg)
    for b in CHAIN[s]:
        p = rig.PARENT[b]
        P[b] = P[p] + turn(D[p], OFF[b])


def depths(body, D, P, s, sg, u):
    """The depths (frames, everything) if the arm gave way by u (frames, 4)."""
    body.push[s], body.swing[s] = u[:, :3], u[:, 3] / CIRCLE
    D, P = dict(D), dict(P)
    place(body, D, P, s, sg)
    return inside(D, P, s, body.clip.touch).reshape(body.n, -1)


def _swing(body, D, P, s, sg, u, loop):
    """A first guess for elbows that are deep inside: the best of all positions round the circle, without jumps from frame to frame."""
    n, k = body.n, len(SWINGS)
    cost = np.zeros((n, k))
    for i, a in enumerate(SWINGS):
        v = u.copy()
        v[:, 3] = a * CIRCLE
        cost[:, i] = (np.maximum(depths(body, D, P, s, sg, v) + KEEP, 0) ** 2).sum(1) / .01 ** 2 + (a / 1.2) ** 2
    m = n - 1 if loop else n
    order = np.arange(3 * m) % m if loop else np.arange(n)        # a loop: three times round, and the middle one counts
    step = ((SWINGS[:, None] - SWINGS[None]) / .20) ** 2
    best, back = cost[order[0]], []
    for f in order[1:]:
        c = best[:, None] + step
        back.append(c.argmin(0))
        best = c.min(0) + cost[f]
    i = [int(best.argmin())]
    for b in reversed(back):
        i.append(int(b[i[-1]]))
    path = SWINGS[i[::-1]]
    if loop:
        path = np.append(path[m:2 * m], path[m])
    out = u.copy()
    out[:, 3] = smooth(path, 1., loop) * CIRCLE
    return out


def _second(n, loop):
    """Second differences over frames; the last frame of a loop is its first one."""
    m = n - 1 if loop else n
    A = np.zeros((m if loop else m - 2, m))
    for r in range(len(A)):
        for d, v in enumerate((1, -2, 1)):
            A[r, (r + d) % m] += v
    return A.T @ A


def clear(body, D, P, loop, rounds=5):
    """Let both arms give way where they are inside something. Returns the deepest place left, in metres."""
    m = body.n - 1 if loop else body.n
    D, P = dict(D), dict(P)
    body.seat(D, P)
    still = np.kron(_second(body.n, loop) * FLOW + np.eye(m) * STAY, np.diag(COST))
    worst = 0.
    for s, sg in SIDES:
        def look(u):
            """How deep everything is, and how bad that is altogether."""
            r = depths(body, D, P, s, sg, u) + KEEP
            v = u[:m].ravel()
            return r, HARD * (np.maximum(r[:m], 0) ** 2).sum() + v @ still @ v

        u = np.column_stack([body.push[s], body.swing[s] * CIRCLE])
        r, bad = look(u)
        if r.max() > 0 or np.abs(u).max() > 0:
            if r[:, :2 * len(POINTS)].max() > .035:
                v = _swing(body, D, P, s, sg, u, loop)
                r2, bad2 = look(v)
                if bad2 < bad:
                    u, r, bad = v, r2, bad2
            for _ in range(rounds):
                J = np.zeros((*r.shape, 4))
                for i in range(4):
                    v = u.copy()
                    v[:, i] += .004
                    J[..., i] = (depths(body, D, P, s, sg, v) + KEEP - r) / .004
                was = bad
                for care in (0., 4., 40.):                        # if a bold step does not help, a careful one does
                    new = u
                    for _ in range(4):                            # which limits push is only known once the arm has moved
                        push = r + np.einsum('fki,fi->fk', J, new - u) > 0
                        K = J * push[..., None]
                        A = still + care * np.diag(np.tile(COST, m))
                        b = ((np.einsum('fki,fk->fi', K, np.einsum('fki,fi->fk', J, u) - r) * HARD) + care * COST * u)[:m].ravel()
                        H = np.einsum('fki,fkj->fij', K, K)[:m] * HARD
                        for f in range(m):
                            A[4*f:4*f+4, 4*f:4*f+4] += H[f]
                        x = np.linalg.solve(A, b).reshape(m, 4)
                        new = np.vstack([x, x[:1]]) if loop else x
                    go = new - u
                    go *= np.minimum(1, .08 / np.maximum(np.linalg.norm(go, axis=1), 1e-9))[:, None]
                    for part in (1., .5, .25, .1):
                        v = u + go * part
                        v[:, 3] = np.clip(v[:, 3], -1.2 * CIRCLE, 2.3 * CIRCLE)
                        r2, bad2 = look(v)
                        if bad2 < bad:
                            u, r, bad = v, r2, bad2
                            break
                    if bad < was:
                        break
                if bad > was * .98 and (bad == was or r.max() < KEEP + .001):
                    break
        body.push[s], body.swing[s] = u[:, :3], u[:, 3] / CIRCLE
        worst = max(worst, r[body.c['held' + s.upper()][:, 0] < .5].max(initial=0) - KEEP)
        place(body, D, P, s, sg)                                  # the other arm sees where this one is now
    return worst
