"""How good the motion is, not just whether it is legal: whip order, effect timing, stalls, turn, centre of gravity.

Pure numpy, on whole frames, so the same numbers come out of Blender's evaluated rig and out of the solver alone.
P: {bone: (N, 3)} joint positions, D: {bone: (N, 3, 3)} rotations away from rest, both in SUPPORT space (on moving
platforms, relative to the platform) unless a function says world. Frame f of the clip is row f - 1.
"""
import numpy as np

STRIKE_SLACK = .5                                                 # frames a later link may peak early
LOOSE = ('pelvis', 'spine_03', 'Head', 'upperarm_l', 'upperarm_r', 'lowerarm_l', 'lowerarm_r', 'hand_l', 'hand_r')


def turn_speed(D, b):
    """Angular speed in degrees per frame, between frames: entry i is the step from frame i+1 to i+2."""
    m = np.einsum('tij,tkj->tik', D[b][1:], D[b][:-1])
    return np.degrees(np.arccos(np.clip((np.trace(m, axis1=1, axis2=2) - 1) / 2, -1, 1)))


def move_speed(P, b, ref=None):
    """Speed in mm per frame, between frames, of joint b (relative to joint ref)."""
    p = P[b] - P[ref] if ref else P[b]
    return np.linalg.norm(np.diff(p, axis=0), axis=1) * 1000


def peak(v, a, b):
    """Time (in frames) and size of the largest speed between frames a and b, refined with a parabola."""
    a, b = max(int(a), 1), min(int(b), len(v))
    i = a - 1 + int(np.argmax(v[a-1:b]))
    d = 0.
    if 0 < i < len(v) - 1:
        c = v[i-1] - 2 * v[i] + v[i+1]
        d = float(np.clip(.5 * (v[i-1] - v[i+1]) / c, -.5, .5)) if c < 0 else 0.
    return i + 1.5 + d, float(v[i])


def crossing(y, a, b, level, rising=True):
    """First time between frames a and b where y passes level (linear between frames), or None."""
    y = np.asarray(y, float) if rising else -np.asarray(y, float)
    level = level if rising else -level
    a, b = max(int(a), 1), min(int(b), len(y))
    for f in range(a, b + 1):
        if y[f-1] >= level:
            if f == a:
                return float(a)
            return f - 1 + float((level - y[f-2]) / max(y[f-1] - y[f-2], 1e-9))
    return None


def whip(P, D, ev):
    """A strike must travel outwards: hips, then chest, then hand, then fingertips.

    ev['strike'] is the frame where the wind-up ends and the drive starts. Returns the peak time of each link, the
    links that peak out of order, and the delay from hips to fingertips in frames.
    """
    f, a = ev['frame'], ev['strike']
    best = None
    for s in ev.get('hand', 'lr'):
        t = {'hips': peak(turn_speed(D, 'pelvis'), a, f + 4), 'chest': peak(turn_speed(D, 'spine_03'), a, f + 4),
             'hand': peak(move_speed(P, 'hand_' + s, 'spine_03'), a, f + 5),
             'fingertips': peak(move_speed(P, f'middle_04_leaf_{s}', 'hand_' + s), a, f + 6)}
        names = list(t)
        late = [f'{y} peaks before {x}' for x, y in zip(names, names[1:]) if t[y][0] < t[x][0] - STRIKE_SLACK]
        r = {'event': ev['name'], 'hand': s, 'peak_frames': {n: round(v[0], 2) for n, v in t.items()},
             'peak_speeds': {n: round(v[1], 1) for n, v in t.items()}, 'out_of_order': late,
             'lag_frames': round(t['fingertips'][0] - t['hips'][0], 2)}
        if best is None or len(late) < len(best['out_of_order']):
            best = r
    return best


def cue_time(P, D, ev, root_track=None, clearance=None, reach=7):
    """When the body really does what the effect event claims. Returns a time in frames, or None if it never does.

    cue        needs   measured moment
    reach      hand    the knuckles arrive: 95 % of the way to their furthest point ahead of the chest
    snap       hand    the fingertips are fastest (whip crack)
    stop       hand    the fingertips have braked to a quarter of their top speed (freeze, clench)
    plant      foot    the ball of the foot lands (within 4 mm of its standing height)
    lift       foot    the ball of the foot leaves the ground
    low, high          the hips reach their lowest / highest point (within 4 mm)
    go, arrive         the platform starts / has stopped (6 % of its top speed); needs root_track (N, 3) in world
    clear, apex        the body leaves the line of the shot / is furthest from it; needs clearance (N,) in mm
    """
    f, cue = ev['frame'], ev['cue']
    N = len(P['pelvis'])
    a, b = max(f - reach, 1), min(f + reach, N)
    hands = ev.get('hand', 'lr')
    tip = np.mean([move_speed(P, f'middle_04_leaf_{s}') for s in hands], axis=0)
    if cue == 'reach':
        y = -np.mean([P[f'middle_01_{s}'][:, 1] - P['spine_03'][:, 1] for s in hands], axis=0) * 1000
        top = a - 1 + int(np.argmax(y[a-1:b]))
        lo = y[a-1:top+1].min()
        return crossing(y, a + int(np.argmin(y[a-1:top+1])), top + 1, lo + .95 * (y[top] - lo))
    if cue == 'snap':
        return peak(tip, a, b)[0]
    if cue == 'stop':
        t, v = peak(tip, max(f - 10, 1), f + 2)
        c = crossing(tip, int(t), min(f + reach, len(tip)), .25 * v, rising=False)
        return None if c is None else c + .5
    if cue in ('plant', 'lift'):
        z = (P['ball_' + ev['foot']][:, 2] - P['ball_' + ev['foot']][0, 2]) * 1000
        if cue == 'lift':
            return crossing(z, a, b, 4.)
        up = [g for g in range(a, f + reach) if g <= N and z[g-1] > 10]
        return crossing(z, up[0], b, 4., rising=False) if up else None
    if cue in ('low', 'high'):
        z = P['pelvis'][:, 2] * 1000 * (1 if cue == 'high' else -1)
        return crossing(z, a, b, z[a-1:b].max() - 4.)
    if cue in ('go', 'arrive'):
        v = np.linalg.norm(np.diff(root_track, axis=0), axis=1) * 1000
        c = crossing(v, a, min(b, len(v)), .06 * v.max(), rising=cue == 'go')
        return None if c is None else c + .5
    if cue in ('clear', 'apex'):
        c = np.asarray(clearance, float)
        return crossing(c, a, b, 0. if cue == 'clear' else c[a-1:b].max() - 5.)
    raise ValueError(f'Unknown cue {cue!r} on event {ev["name"]}')


def stall(D, first, last, still=.5):
    """Longest run of frames between two events in which nothing turns faster than `still` degrees per frame."""
    v = np.max([turn_speed(D, b) for b in LOOSE], axis=0)[max(first, 1)-1:last-1]
    run = best = 0
    for x in v:
        run = run + 1 if x < still else 0
        best = max(best, run)
    return best


def yaw(D, b):
    """Heading of a bone in degrees, unwrapped over the clip. + is a turn to the left. Use world rotations."""
    return np.degrees(np.unwrap(np.arctan2(D[b][:, 1, 0] - D[b][:, 0, 1], D[b][:, 0, 0] + D[b][:, 1, 1])))


def away(D, limit=100.):
    """True on frames where the chest faces more than `limit` degrees away from the target. Use world rotations."""
    y = yaw(D, 'spine_03')
    return np.abs((y + 180) % 360 - 180) > limit


def longest(flags):
    run = best = 0
    for x in flags:
        run = run + 1 if x else 0
        best = max(best, run)
    return best


def recovery(P, D, travel=(0, 0, 0)):
    """How far the last frame is from the first (the shared guard), after removing the travel: mm, degrees, mm/frame."""
    mm = max(np.linalg.norm(P[b][-1] - np.asarray(travel, float) - P[b][0]) for b in P) * 1000
    deg = max(np.degrees(np.arccos(np.clip((np.trace(D[b][-1] @ D[b][0].T) - 1) / 2, -1, 1))) for b in D)
    return float(mm), float(deg), float(max(move_speed(P, b)[-1] for b in P))
