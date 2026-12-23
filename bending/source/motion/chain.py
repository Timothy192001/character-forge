"""Clips that begin or end in the middle of another one: a sprint start that runs into the sprint, a mount that ends surfing.

    m = Clip('Sprint_Start', 22, start=None)
    m.finishes = ('Sprint_Loop', 1)                       # the last frame is exactly frame 1 of the loop ...
    arrive(m, 22, 'Sprint_Loop', 1, at=(0, 1.9))          # ... and all controls travel there, 1.9 m ahead

    m = Clip('Sprint_Stop', 30, start=pose('Sprint_Loop', 1));  m.starts = ('Sprint_Loop', 1)
"""
import numpy as np

KEEP = ('weight', 'lean', 'sink', 'pelvis', 'chest', 'look', 'nod', 'tumble', 'head', 'headown', 'hips')
SIDED = ('hand', 'elbow', 'curl', 'spread', 'heel', 'leg', 'knee', 'flex', 'toe', 'shrug')


def pose(name, frame):
    """The controls of another library clip on one frame, ready for Clip(start=...). `feet` holds where its feet are."""
    import clips
    c = clips.get(name).clip.sheet()
    row = {n: v[frame - 1] for n, v in c.items()}
    out = {n: row[n] for n in KEEP if n in row}
    for s, sg in (('L', 1), ('R', -1)):
        out.update({n + s: row[n + s] for n in SIDED if n + s in row})
        out['pose' + s] = tuple(row[v + s] * (sg, 1, 1) for v in ('point', 'palm'))
        out['heel' + s] = row['foot' + s][4:5]
    out['feet'] = tuple(tuple(row['foot' + s][[0, 1, 3]]) for s in 'LR')
    return out


def arrive(m, f, name, frame, at=(0., 0.)):
    """Bring every control of m into that pose on frame f, with the fighter at (lat, fwd). Returns the places (lat, fwd, yaw) of the
    feet there, for the last steps: {'L': ..., 'R': ...}."""
    p = pose(name, frame)
    feet = p.pop('feet')
    p['look'] = p['look'] + np.array([at[0], at[1], 0])
    m.k(f, **p)
    m.finishes, m.travel, m.still[1] = (name, frame), tuple(at), False
    return {s: (feet[i][0] + at[0], feet[i][1] + at[1], feet[i][2]) for i, s in enumerate('LR')}


def seat(name, frame):
    """Where the hips are over the root in that pose: (lat, fwd)."""
    import clips
    s = clips.get(name)
    d = (s.P['pelvis'][frame - 1] - s.P['root'][frame - 1])[:2] * (1, -1)
    a = np.radians(s.root[frame - 1, 3])
    return d[0] * np.cos(a) - d[1] * np.sin(a), d[1] * np.cos(a) + d[0] * np.sin(a)


def speed(name, frame=1):
    """How fast (lat, fwd in m/s) the hips of a clip move over the ground on that frame, the running ground of a loop included."""
    import clips
    s = clips.get(name)
    p, i = s.P['pelvis'][:, :2] * (1, -1), frame - 1
    v = (p[min(i + 1, len(p) - 1)] - p[max(i - 1, 0)]) * 30 / (min(i + 1, len(p) - 1) - max(i - 1, 0))
    if s.clip.loop and i in (0, len(p) - 1):
        v = (p[1] - p[-2]) * 15
    return float(v[0] + s.clip.belt[0]), float(v[1] + s.clip.belt[1])
