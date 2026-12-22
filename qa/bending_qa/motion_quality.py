"""How good the motion is, not just whether it is legal: whip order, effect timing, stalls, turn, centre of gravity.

Pure numpy, on whole frames, so the same numbers come out of Blender's evaluated rig and out of the solver alone.
P: {bone: (N, 3)} joint positions, D: {bone: (N, 3, 3)} rotations away from rest, both in SUPPORT space (on moving
platforms, relative to the platform) unless a function says world. Frame f of the clip is row f - 1.
"""
import numpy as np

STRIKE_SLACK = .5                                                 # frames a later link may peak early
WHIP_LAG = (1.5, 10.)                                             # frames from the hips' peak to the fingertips'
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

    ev['strike'] is the frame where the wind-up ends and the drive starts. Returns the peak time of each link and the
    faults: links that peak out of order, or a delay from hips to fingertips outside WHIP_LAG. With two hands the
    better one counts, because one hand may be the counterweight.
    """
    f, a = ev['frame'], ev['strike']
    best = None
    for s in ev.get('hand', 'lr'):
        t = {'hips': peak(turn_speed(D, 'pelvis'), a, f + 4), 'chest': peak(turn_speed(D, 'spine_03'), a, f + 4),
             'hand': peak(move_speed(P, 'hand_' + s, 'spine_03'), a, f + 5),
             'fingertips': peak(move_speed(P, f'middle_04_leaf_{s}', 'hand_' + s), a, f + 6)}
        names = list(t)
        bad = [f'{y} peak before {x}' for x, y in zip(names, names[1:]) if t[y][0] < t[x][0] - STRIKE_SLACK]
        lag = t['fingertips'][0] - t['hips'][0]
        if not WHIP_LAG[0] <= lag <= WHIP_LAG[1]:
            bad.append(f'{lag:.1f} frames from hips to fingertips (wanted {WHIP_LAG[0]:g} to {WHIP_LAG[1]:g})')
        r = {'event': ev['name'], 'hand': s, 'peak_frames': {n: round(v[0], 2) for n, v in t.items()},
             'peak_speeds': {n: round(v[1], 1) for n, v in t.items()}, 'faults': bad, 'lag_frames': round(lag, 2)}
        if best is None or len(bad) < len(best['faults']):
            best = r
    return best


def cue_time(P, D, ev, root_track=None, clearance=None, reach=7):
    """When the body really does what the effect event claims. Returns a time in frames, or None if it never does.

    cue        needs   measured moment
    reach      hand    the knuckles arrive: 95 % of the way to their furthest point ahead of the chest
    snap       hand    the fingertips are fastest (whip crack)
    stop       hand    the fingertips brake to a quarter of their top speed (freeze, clench); the nearest such moment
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
        # a move can brake more than once (lift, then flick), so take the braking nearest to the event
        lo = .25 * peak(tip, max(f - 10, 1), f + 2)[1]
        stops = [i + .5 + (tip[i-1] - lo) / (tip[i-1] - tip[i]) for i in range(max(f - 10, 1), min(f + reach, len(tip)))
                 if tip[i-1] > lo >= tip[i]]
        return min(stops, key=lambda t: abs(t - f)) if stops else None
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


def still(D, limit=.5):
    """True for each step between two frames in which nothing turns faster than `limit` degrees per frame."""
    return np.max([turn_speed(D, b) for b in LOOSE], axis=0) < limit


def stall(D, first, last, limit=.5):
    """Longest standstill, in frames, between two events.

    Use support space: a rider who freezes on a turning slab is still frozen.
    """
    return longest(still(D, limit)[max(first, 1)-1:last-1])


def yaw(D, b):
    """Heading of a bone in degrees, unwrapped over the clip. + is a turn to the left. Use world rotations."""
    return np.degrees(np.unwrap(np.arctan2(D[b][:, 1, 0] - D[b][:, 0, 1], D[b][:, 0, 0] + D[b][:, 1, 1])))


def away(D, limit=100.):
    """True on frames where the chest faces more than `limit` degrees away from the target. Use world rotations."""
    y = yaw(D, 'spine_03')
    return np.abs((y + 180) % 360 - 180) > limit


def runs_of(flags):
    """[(start, end)] of every run of True, end not included."""
    f = np.diff(np.concatenate([[0], np.asarray(flags, int), [0]]))
    return list(zip(np.flatnonzero(f == 1).tolist(), np.flatnonzero(f == -1).tolist()))


def skim(sole, planted, height=.006, band=.004):
    """How far a foot that is not planted travels sideways close to the floor: metres, one value per sample.

    sole: (samples, points, 3) skin of the foot, relative to what it stands on; planted: is it in a contact?
    The points that are lowest at that moment are followed to where the same points land, or were when they lifted off;
    if the foot only brushes the floor, to where that began. The lowest spot itself proves nothing: in a good landing it
    jumps from heel to toe.
    """
    low, out = sole[..., 2].min(1), np.zeros(len(sole))
    for a, b in runs_of(~planted & (low < height)):
        ends = [i for i in (a - 1, b) if 0 <= i < len(low) and planted[i]] or [a]
        for i in range(a, b):
            p = sole[:, sole[i, :, 2] < low[i] + band, :2]
            out[i] = max(np.linalg.norm(p[i] - p[e], axis=1).min() for e in ends)
    return out


def run_of(flags):
    """(first index, length) of the longest run of True."""
    return max(((a, b - a) for a, b in runs_of(flags)), key=lambda r: r[1], default=(0, 0))


def longest(flags):
    return run_of(flags)[1]


def recovery(P, D, travel=(0, 0, 0)):
    """How far the last frame is from the first (the shared guard), after removing the travel: mm, degrees, mm/frame."""
    mm = max(np.linalg.norm(P[b][-1] - np.asarray(travel, float) - P[b][0]) for b in P) * 1000
    deg = max(np.degrees(np.arccos(np.clip((np.trace(D[b][-1] @ D[b][0].T) - 1) / 2, -1, 1))) for b in D)
    return float(mm), float(deg), float(max(move_speed(P, b)[-1] for b in P))


def contacts_from_motion(low, ball, floor=.012, slow=.015, least=3):
    """Planted frame ranges of one foot, read from the motion: near the floor and nearly still for a few frames.

    low: lowest point of the front of the foot per frame (m). ball: (N, 3) position of the ball of the foot (m).
    A foot that slides faster than `slow` per frame while it is down is not planted; the skid check looks at that.
    """
    step = np.linalg.norm(np.diff(ball[:, :2], axis=0), axis=1)
    speed = np.minimum(np.append(step, np.inf), np.insert(step, 0, np.inf)) if len(step) else np.zeros(len(low))
    return [[a + 1, b] for a, b in runs_of((np.asarray(low) < floor) & (speed < slow)) if b - a >= least]
