"""From a clip to finished frames: balance, flight, clear arms, feet off the floor, the root, and matching ends.

    s = solve(clip)          -> Solved: s.D, s.P (every bone, every frame), s.rot, s.loc (what goes into the file)
"""
from dataclasses import dataclass, field

import numpy as np

import envelope
import rig
from motion.arms import clear
from motion.clip import Clip
from motion.drape import still
from motion.solver import HEEL, OFF, P0, STAGE, STAND, Body, Track, centre
from motion.vec import Y, Z, back, dot, rot, smooth, turn, unit, ypr
from ws_channels import ease
from ws_solver import SIDES

@dataclass
class Solved:
    clip: object
    D: dict
    P: dict
    com: np.ndarray
    gaze: np.ndarray
    planted: dict
    short: np.ndarray
    rot: np.ndarray = None
    loc: dict = None
    root: np.ndarray = None                                       # (frames, 4): lat, fwd, up in metres and yaw in degrees
    riding: np.ndarray = None                                     # frames in which something else than the floor carries the fighter
    lying: np.ndarray = None                                      # frames in which the body itself touches the ground
    notes: list = field(default_factory=list)

    @property
    def frames(self):
        return len(self.com)


def lift_feet(body, D, P, loop):
    """Swinging feet stay above the floor. Returns how far the lowest one is below it, in metres."""
    worst = 0.
    for s, _ in SIDES:
        free = ~body.planted[s]
        if not free.any():
            continue
        ball, ankle = P[f'ball_{s}'], P[f'foot_{s}']
        F, T = D[f'foot_{s}'], D[f'ball_{s}']
        b0 = P0[f'ball_{s}']
        low = [ball + turn(F, HEEL), ball + turn(F, np.array([0, .02, -b0[2]])), ball + turn(T, np.array([0, -.105, -b0[2]])),
               ankle + turn(F, np.array([0, .078, -P0[f'foot_{s}'][2]]))]
        need = np.where(free, np.maximum(-np.min([v[:, 2] for v in low], 0), 0), 0)
        if body.clip.platform:
            need = need * 0
        worst = max(worst, need.max())
        body.raise_foot[s] += np.maximum(smooth(need, 1., loop), need)
    return worst


def roll_path(body, D, P, track):
    """Where the hips go when the body rolls or lies on the ground without sliding: (frames, 2), motion axes."""
    env, n = envelope.get(), body.n
    pts = env.skin(D, P) - P['pelvis'][:, None]
    out = P['pelvis'][:, :2].copy()
    for f0, f1, _, _, slip in body.clip.lying:
        if slip:
            continue
        a, b = max(int(f0) - 1, 0), min(int(f1) - 1, n - 1)
        for i in range(a, b):
            z = pts[i, :, 2] + pts[i + 1, :, 2]
            w = np.exp(-(z - z.min()) / .012)
            out[i + 1] = out[i] - (w[:, None] * (pts[i + 1] - pts[i])[:, :2]).sum(0) / w.sum()
        out[b:] += 0 if b == n - 1 else (out[b] - out[b])
        out[b + 1:] = out[b]
    return out


def root_path(clip, P, body):
    """The root on the floor under the fighter: (frames, 4) lat, fwd, up, yaw. It only moves when the clip really goes somewhere, and then
    straight from start to end at the pace of the hips. A clip that stays in place keeps its root still, so that a game that throws the
    root's movement away does not see a foot slide."""
    n, c = clip.frames, body.c
    t = np.arange(1, n + 1)
    out = np.zeros((n, 4))
    if clip.loop:
        return out
    pel = P['pelvis'] * STAGE
    if clip.turned:
        yaw = smooth(c['pelvis'][:, 0] - c['pelvis'][0, 0], 1.5)
        yaw = np.clip((yaw - yaw[0]) / (yaw[-1] - yaw[0]) * clip.turned, *sorted((0, clip.turned)))
        out[:, 3] = yaw + (0 - yaw[0]) * (1 - ease((t - 1) / 5)) + (clip.turned - yaw[-1]) * ease((t - n + 5) / 5)
    if not clip.auto_root:
        out[:, :3] = c['root'][:, :3]
        return out
    begin, way = np.array(clip.begin_at, float), np.array(clip.travel) - clip.begin_at
    length = np.linalg.norm(way)
    out[:, :2] = begin
    if length > .03:
        along = (pel[:, :2] - pel[0, :2]) @ way / length
        k, pad = along[-1], 10
        before = along[0] - (0 if clip.still[0] else along[1] - along[0]) * np.arange(pad, 0, -1)
        after = k + (0 if clip.still[1] else along[-1] - along[-2]) * np.arange(1, pad + 1)
        along = smooth(np.concatenate([before, along, after]), 2.)[pad:-pad]
        along = np.maximum.accumulate(np.clip((along - along[0]) / max(along[-1] - along[0], 1e-6), 0, 1))       # never backwards
        out[:, :2] += along[:, None] * way
    com = body.com[:, 2]
    for f0, f1, _, _ in clip.airs:                                # a clip that starts or ends in the air carries its height on the root
        if f0 is None:
            i = int(f1) - 1
            out[:i + 1, 2] = np.maximum(com[:i + 1] - com[i], 0) * ease((i - np.arange(i + 1)) / 4)
        elif f1 is None:
            i = int(f0) - 1
            out[i:, 2] = np.maximum(com[i:] - com[i], 0) * ease(np.arange(n - i) / 4)
    return out


def solve(clip, passes=4, clean=True, log=None, rounds=5):
    """All frames of a clip. log: a function that gets one line about what the solver had to correct."""
    body = Body(clip)
    n, c = clip.frames, body.c
    body.rolled = None
    rolls = any(not slip for *_, slip in clip.lying)
    root = c['root']
    body.T, body.R = root[:, :3] * STAGE, ypr(root[:, 3:])        # of the platform, if there is one
    track = Track(clip, body)
    offset = np.tile(P0['pelvis'] * 0 + (0, -.02, .06), (n, 1))
    pz = np.clip(STAND - c['sink'][:, 0], .2, None)
    height = pz + .06
    goal, calm, last, best = None, 1., np.inf, None
    for k in range(4 * passes):                                   # balance, height and pose depend on each other: go round until they agree
        want = track.where(height, offset)
        off = 1. if goal is None else np.abs(want - goal).max()
        goal = want if goal is None else goal + (want - goal) * calm
        D, P = body.balance(goal, pz)
        if clean:
            for _ in range(2 if 0 < k < passes else 1):
                clear(body, D, P, clip.loop, rounds), lift_feet(body, D, P, clip.loop)
                D, P = body.balance(goal, pz)
        offset = centre(P) - P['pelvis']
        floor = np.zeros(n)
        if clip.lying:
            floor = pz - envelope.get().skin(D, P)[..., 2].min(1)
            body.rolled = roll_path(body, D, P, track) if rolls else None
        want = track.height(offset[:, 2], body.highest(P['pelvis']), floor)
        off = max(off, np.abs(want - pz).max())
        pz = pz + (want - pz) * calm
        height = pz + offset[:, 2]
        if k >= passes - 1 and off < .002:
            break
        if k >= passes and (best is None or off < best[0]):
            best = off, goal, pz
        if k > 1 and off > .6 * last:                             # it swings to and fro (fast runs do): smaller steps
            calm = max(calm * .6, .2)
        last = off
    else:
        _, goal, pz = best                                        # they never quite did: the round that came closest
    goal = track.where(height, offset) if calm == 1 else goal
    deep = 0.
    for k in range(4 if clean else 1):
        D, P = body.balance(goal, pz)
        if clean:
            deep = clear(body, D, P, clip.loop, rounds=rounds if k < 2 else max(rounds, 12))
            lift_feet(body, D, P, clip.loop)
    if deep > .012 and rounds < 25:                               # an arm is stuck, such as hands behind the back: again, thoroughly
        return solve(clip, passes, clean, log, rounds=25)
    D, P = body.balance(goal, pz)
    body.com = centre(P)
    gaze = body.gaze
    R4 = root_path(clip, P, body)
    if clip.platform:
        D = {b: body.R @ m for b, m in D.items()}
        P = {b: turn(body.R, v) + body.T for b, v in P.items()}
        R4 = np.column_stack([root[:, :4]])
        body.com, gaze = turn(body.R, body.com) + body.T, turn(body.R, gaze) + body.T
    else:
        D = {**D, 'root': rot(Z, R4[:, 3])}
        P = {**P, 'root': P0['root'] + R4[:, :3] * STAGE}
    ride = track.carried > .02 if not clip.platform else np.ones(n, bool)
    s = Solved(clip, D, P, body.com, gaze, body.planted, body.short, root=R4, riding=ride, lying=track.lying > 0)
    s.rot, s.loc = rig.solver_to_tracks(D, P)
    if body.short.max() > .002:
        f = int(body.short.argmax()) + 1
        s.notes.append(f'a standing leg is {body.short.max() * 1000:.0f} mm too short on frame {f}: step closer, sink deeper or lift the heel')
    if deep > .012:
        s.notes.append(f'an arm still goes {deep * 1000:.0f} mm into the body')
    if log:
        for line in s.notes:
            log(f'{clip.name}: {line}')
    return s


def refresh(s):
    """Work out places and turns again after the tracks have been changed."""
    s.P, s.D = rig.tracks_to_motion(s.rot, s.loc)
    s.com = centre(s.P)
    return s


FADE = np.array([1, .79, .21])


def match(s, first=None, last=None, fade=FADE):
    """Let the clip begin and end exactly in other poses: (rot (78, 4), pelvis place against the root (3,)). A few frames ease over."""
    for pose, end, step in ((first, 0, 1), (last, -1, -1)):
        if pose is None:
            continue
        rows = end + step * np.arange(len(fade))
        q0, p0 = pose
        have, want = rig.quat_matrix(s.rot[end]), rig.quat_matrix(q0)
        off = want @ np.swapaxes(have, 1, 2)
        root = rig.INDEX['root']
        from motion.vec import part
        for i, f in zip(rows, fade):
            q = rig.matrix_quat(part(off, f) @ rig.quat_matrix(s.rot[i]))
            keep = s.rot[i, root].copy()
            s.rot[i] = np.where((q * s.rot[i]).sum(1)[:, None] < 0, -q, q)
            s.rot[i, root] = keep
        s.loc['pelvis'][rows] += np.outer(fade, p0 - s.loc['pelvis'][end])
    return refresh(s)


_ready = None


def ready():
    """The shared guard, exactly: (rot (78, 4), pelvis place against the root)."""
    global _ready
    if _ready is None:
        s = solve(Clip('ready', 12, flow=False).guard(12))
        _ready = still(s.rot[5].copy(), {b: m[5:6] for b, m in s.D.items()}), s.loc['pelvis'][5].copy()
    return _ready


Clip.begin_at = (0., 0.)                                          # where the root stands on frame 1
Clip.root_seat = (None, None)                                     # hips over the root (lat, fwd) at the start and the end, if not a guard
