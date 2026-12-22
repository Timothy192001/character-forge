"""What a solved clip is measured by. The first four are the limits every clip has to keep; the rest are hints for the eye.

  slide   how far a standing foot creeps over the ground, in mm: at most 20
  under   how far a foot (or a body that lies) sinks into the ground, in mm: at most 5
  arm     how deep a forearm or hand is inside the dressed body, in mm: at most 0 (the envelope has a little air in it)
  ends    how far the first and last frame are from the pose the clip promises to start and end in, in mm: at most 10
  twist   the same for the joints themselves, in degrees: at most 3 (a hand can be in its place and still be the wrong way round)
  legs    how deep the shins and feet are in each other, in mm
  skim    how far the lower than 5 cm feet fly over the ground at once, in mm: a game that reads contacts from the height would see a slide
  jerk    hardest change of speed of the hips and head, and of a hand or foot, in g
  turn    the largest turn of one joint between two frames, in degrees: a jump there is a flip of the solver
"""
import numpy as np

import envelope
import rig
from motion.arms import from_segment, inside
from motion.solver import HEEL, P0
from motion.vec import turn
from ws_solver import SIDES

FPS = rig.FPS
LIMIT = dict(slide=20., under=5., arm=2., ends=10., twist=3.)
HINT = dict(legs=15., body=9., limb=70., turn=62., skim=80.)
BIG = [b for b in rig.BONES if not any(k in b for k in ('_01_', '_02_', '_03_', '_04_', 'leaf', 'thumb')) and b != 'root']


def sole_points(D, P, s):
    """Back of the heel, ball (middle, inner, outer) and tip of the toes at floor level, (frames, 5, 3)."""
    ball, F, T, low = P[f'ball_{s}'], D[f'foot_{s}'], D[f'ball_{s}'], -P0[f'ball_{s}'][2]
    return np.stack([ball + turn(F, HEEL), ball + turn(F, np.array([0, 0, low])), ball + turn(F, np.array([-.035, 0, low])), ball + turn(F, np.array([.035, 0, low])),
                     ball + turn(T, np.array([0, -.105, low]))], 1)


def slide(points, on, belt, loop):
    """Creep of a standing foot: over each stance the least moving of its touching points decides, so rolling and turning on the ball are
    free. Returns the longest way in metres and the frame."""
    n = len(points)
    move = np.array([belt[0], -belt[1]]) / FPS                    # the ground runs backwards under a loop
    p = points[:, :, :2] + move * np.arange(n)[:, None, None]
    worst, at = 0., 0
    way = np.zeros(2)
    for i in range(n - 1):
        if not (on[i] and on[i + 1]):
            way = np.zeros(2)
            continue
        low = (points[i, :, 2] < .012) & (points[i + 1, :, 2] < .012)
        d = (p[i + 1] - p[i])[low if low.any() else slice(None)]
        way = way + d[np.linalg.norm(d, axis=1).argmin()]
        if np.linalg.norm(way) > worst:
            worst, at = np.linalg.norm(way), i + 2
    return worst, at


def skim(D, P):
    """The way elemental-bastions looks for sliding feet (tools/forge/check.ts): a foot counts as down below 5 cm; if every foot that is
    down moves, the whole figure skates. Returns the longest way in metres and the frame."""
    low = np.stack([np.minimum(P[f'foot_{s}'][:, 2] - P0[f'foot_{s}'][2], P[f'ball_{s}'][:, 2] - P0[f'ball_{s}'][2]) for s in 'lr'])
    down = low - low.min() < .05
    n = down.shape[1]
    for row in down:
        for f in range(n):
            if row[f] != row[f - 1] and row[f] != row[(f + 1) % n]:
                row[f] = row[f - 1]
    worst, at, far = 0., 0, 0.
    for f in range(1, n):
        way = [min(np.linalg.norm((P[f'{b}_{s}'][f] - P[f'{b}_{s}'][f - 1])[:2]) for b in ('foot', 'ball')) for s, on in zip('lr', down) if on[f] and on[f - 1]]
        step = min(way, default=0.)
        far = far + step if step >= .006 else 0.
        if far > worst:
            worst, at = far, f + 1
    return worst, at


def check(s):
    """All numbers of one solved clip: {name: value} plus `bad` (limits broken) and `see` (hints)."""
    clip, D, P, n = s.clip, s.D, s.P, s.frames
    r = dict(name=clip.name, frames=n, loop=clip.loop, bad=[], see=list(s.notes))
    at = {}
    r['slide'], r['under'] = 0., 0.
    for k, _ in SIDES:
        pts = sole_points(D, P, k)
        way, f = slide(pts, s.planted[k] & ~s.riding, clip.belt, clip.loop)
        if way * 1000 > r['slide']:
            r['slide'], at['slide'] = way * 1000, f
        low = np.where(s.riding, 1., pts[..., 2].min(1))
        if -low.min() * 1000 > r['under']:
            r['under'], at['under'] = -low.min() * 1000, int(low.argmin()) + 1
    if clip.lying:
        low = np.where(s.lying, envelope.get().skin(D, P)[..., 2].min(1), 1.)
        if -low.min() * 1000 > r['under']:
            r['under'], at['under'] = -low.min() * 1000, int(low.argmin()) + 1
    r['arm'] = 0.
    for k, _ in SIDES:
        deep = inside(D, P, k, True).max((1, 2)) * 1000
        if deep.max() > r['arm']:
            r['arm'], at['arm'] = deep.max(), int(deep.argmax()) + 1
    from motion.solve import ready
    r['ends'], r['twist'] = 0., 0.
    apart = lambda a, b: float(np.degrees(2 * np.arccos(np.clip(np.abs((a * b).sum(-1)), 0, 1))).max())
    if clip.loop:
        r['ends'], r['twist'] = max(np.linalg.norm(P[b][0] - P[b][-1]) for b in BIG) * 1000, apart(s.rot[0], s.rot[-1])
    else:
        for side, what in ((0, clip.starts), (-1, clip.finishes)):
            if what == 'guard':
                q, p = ready()
                mine = s.rot[side].copy()
                mine[rig.INDEX['root']] = q[rig.INDEX['root']]    # which way it faces does not matter
                pose = rig.pose_world(np.stack([q, mine]), {'pelvis': np.stack([p, s.loc['pelvis'][side]]), 'root': np.zeros((2, 3))})
                r['ends'], r['twist'] = max(r['ends'], np.linalg.norm(pose[0, :, :3, 3] - pose[1, :, :3, 3], axis=1).max() * 1000 * rig.SCALE), max(r['twist'], apart(q, mine))
    r['legs'] = 0.
    for a, b, wide in (('calf', 'foot', .047), ('foot', 'ball', .036)):
        for c, d, wide2 in (('calf', 'foot', .047), ('foot', 'ball', .036)):
            pts = np.stack([P[f'{a}_l'] + (P[f'{b}_l'] - P[f'{a}_l']) * u for u in (.2, .4, .6, .8, 1)], 1)
            deep = (wide + wide2 - from_segment(pts, P[f'{c}_r'], P[f'{d}_r'])).max(1) * 1000
            if deep.max() > r['legs']:
                r['legs'], at['legs'] = deep.max(), int(deep.argmax()) + 1
    r['skim'], at['skim'] = (0., 0) if s.riding.any() or any(clip.belt) else skim(D, P)
    r['skim'] *= 1000
    acc = lambda b: np.linalg.norm(np.diff(P[b], 2, axis=0), axis=1) * FPS ** 2 / 9.81 if n > 2 else np.zeros(1)
    for name, bones in (('body', ('pelvis', 'Head')), ('limb', ('hand_l', 'hand_r', 'foot_l', 'foot_r'))):
        a = np.max([acc(b) for b in bones], 0)
        r[name], at[name] = a.max(), int(a.argmax()) + 2
    q = s.rot[:, [rig.INDEX[b] for b in BIG]]
    a = np.degrees(2 * np.arccos(np.clip(np.abs((q[1:] * q[:-1]).sum(-1)), 0, 1)))
    i = np.unravel_index(a.argmax(), a.shape)
    r['turn'], at['turn'] = a.max(), f'{BIG[i[1]]} {i[0] + 2}'
    r['at'] = at
    for k, lim in LIMIT.items():
        if r[k] > lim:
            r['bad'].append(f"{k} {r[k]:.0f} {'degrees' if k == 'twist' else 'mm'}" + (f" on frame {at[k]}" if k in at else ''))
    for k, lim in HINT.items():
        if r[k] > lim:
            r['see'].append(f"{k} {r[k]:.0f} at {at.get(k)}")
    for e in clip.events:
        if not 1 <= e['frame'] <= n:
            r['bad'].append(f"event {e['name']} is outside the clip")
    combo = clip.follow_up
    for a, b in [*((h['start'], h['end']) for h in clip.hits), *clip.cancels, *([(combo['start'], combo['end'])] if combo else [])]:
        if not 1 <= a <= b <= n:
            r['bad'].append(f'window {a}-{b} is outside the clip')
    x, y, z, yaw = s.root[-1] - s.root[0]
    r['travel'] = (x, y, z, yaw)
    return r


def table(rows):
    """Print the numbers of several clips; returns how many break a limit."""
    print(f"{'clip':34}{'frames':>7}{'travel l/f/up m':>18}{'yaw':>5} {'slide':>6}{'under':>6}{'arm':>5}{'ends':>5} |{'legs':>5}{'body':>6}{'limb':>6}{'turn':>5}")
    for r in rows:
        x, y, z, yaw = r['travel']
        print(f"{r['name']:34}{r['frames']:>5}{' o' if r['loop'] else '  '}{x:>6.2f}{y:>6.2f}{z:>6.2f}{yaw:>5.0f} {r['slide']:>6.1f}{r['under']:>6.1f}{r['arm']:>5.0f}{r['ends']:>5.0f} |"
              f"{r['legs']:>5.0f}{r['body']:>6.1f}{r['limb']:>6.0f}{r['turn']:>5.0f}  {'FAIL ' + '; '.join(r['bad']) if r['bad'] else 'ok'}")
        for line in r['see']:
            print(f"{'':36}look: {line}")
    bad = sum(bool(r['bad']) for r in rows)
    if len(rows) > 1:
        print(f'{len(rows)} clips, {bad} break a limit')
    return bad
