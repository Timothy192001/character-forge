"""The one skeleton that every fighter and every clip shares (numpy only): 65 bones of the body, and 13 more that only carry cloth.

The cloth bones (DRAPE) hang on a thigh, a calf, an arm or the head and stand still against it until motion/drape.py lets them swing. A game
that knows only the 65 leaves them at rest, and the clothes then simply follow the body.

Two sets of axes are used, never mixed up:
  * files (glTF):  x = the character's left, y = up, z = forward
  * motion:        x = the character's left, y = backward, z = up   (Blender's axes: +Z up, the character looks along -Y)

Sizes: the skeleton itself is stored at size 1 (a 1.80 m person). A fighter's `Armature` node makes it bigger or smaller
and lifts it so that the soles stand exactly on the floor. Athlete V68 is SCALE times size 1. Motion is authored and
checked at V68 size, in metres; the clips are stored at size 1, so they fit every fighter and no foot ever slips.
"""
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
for _p in ('game_ready',):
    if os.path.join(ROOT, _p) not in sys.path:
        sys.path.insert(0, os.path.join(ROOT, _p))
import glb_pack                                                   # noqa: E402

FPS = 30
SCALE = 1.0909                                                    # Athlete V68 against the skeleton in the files
SOLE = .00953                                                     # the soles are this far under the skeleton's own floor
AXES = np.array([[1., 0, 0], [0, 0, 1], [0, -1, 0]])              # motion axes -> file axes

with open(os.path.join(HERE, 'skeleton65.json')) as _f:
    _S = json.load(_f)
BODY = [b['name'] for b in _S['bones']]                           # the 65 of the body, in the order of the skin's joints
DRAPE = {f'{k}_{s}': (f'{on}_{s}', f'{at}_{s}') for k, on, at in (
    ('skirt_front', 'thigh', 'thigh'), ('skirt_back', 'thigh', 'thigh'), ('hem_front', 'calf', 'thigh'), ('hem_back', 'calf', 'thigh'),
    ('sleeve', 'upperarm', 'upperarm'), ('cuff', 'lowerarm', 'upperarm')) for s in 'lr'}
DRAPE['hood'] = 'Head', 'Head'                                    # cloth bone: (the bone it hangs on, the joint it swings about)
BONES = BODY + list(DRAPE)
PARENT = {b['name']: b['parent'] for b in _S['bones']} | {b: on for b, (on, _) in DRAPE.items()}
INDEX = {b: i for i, b in enumerate(BONES)}
REST_T = np.array([b['translation'] for b in _S['bones']] + [[0, 0, 0]] * len(DRAPE), float)        # against the parent, file axes, size 1
REST_Q = np.array([b['rotation'] for b in _S['bones']] + [[0, 0, 0, 1]] * len(DRAPE), float)        # x y z w
ORDER = []                                                        # parents before children
while len(ORDER) < len(BONES):
    ORDER += [b for b in BONES if b not in ORDER and (PARENT[b] is None or PARENT[b] in ORDER)]


def quat_matrix(q):
    """x y z w -> 3 x 3, any leading shape."""
    q = np.asarray(q, float)
    x, y, z, w = np.moveaxis(q / np.linalg.norm(q, axis=-1, keepdims=True), -1, 0)
    return np.moveaxis(np.array([[1 - 2 * (y*y + z*z), 2 * (x*y - z*w), 2 * (x*z + y*w)],
                                 [2 * (x*y + z*w), 1 - 2 * (x*x + z*z), 2 * (y*z - x*w)],
                                 [2 * (x*z - y*w), 2 * (y*z + x*w), 1 - 2 * (x*x + y*y)]]), (0, 1), (-2, -1))


def matrix_quat(m):
    """3 x 3 rotations -> x y z w, any leading shape."""
    m = np.asarray(m, float)
    lead = m.shape[:-2]
    m = m.reshape(-1, 3, 3)
    t = np.array([m[:, 0, 0] - m[:, 1, 1] - m[:, 2, 2], m[:, 1, 1] - m[:, 0, 0] - m[:, 2, 2],
                  m[:, 2, 2] - m[:, 0, 0] - m[:, 1, 1], m[:, 0, 0] + m[:, 1, 1] + m[:, 2, 2]])
    k = t.argmax(0)
    q = np.empty((len(m), 4))
    for c in range(4):
        i = np.where(k == c)[0]
        if not len(i):
            continue
        n = m[i]
        s = np.sqrt(np.maximum(1 + t[c, i], 1e-12)) * 2
        if c == 3:
            q[i] = np.column_stack([(n[:, 2, 1] - n[:, 1, 2]) / s, (n[:, 0, 2] - n[:, 2, 0]) / s, (n[:, 1, 0] - n[:, 0, 1]) / s, s / 4])
        else:
            a, b, d = c, (c + 1) % 3, (c + 2) % 3
            v = np.empty((len(i), 4))
            v[:, a], v[:, b] = s / 4, (n[:, a, b] + n[:, b, a]) / s
            v[:, d], v[:, 3] = (n[:, a, d] + n[:, d, a]) / s, (n[:, d, b] - n[:, b, d]) / s
            q[i] = v
    return (q / np.linalg.norm(q, axis=1, keepdims=True)).reshape(*lead, 4)


def world_rest():
    """Rest matrices of all bones against the armature, file axes, size 1: (78, 4, 4) in BONES order."""
    out = np.zeros((len(BONES), 4, 4))
    for b in ORDER:
        i, p = INDEX[b], PARENT[b]
        m = np.eye(4)
        m[:3, :3], m[:3, 3] = quat_matrix(REST_Q[i]), REST_T[i]
        out[i] = out[INDEX[p]] @ m if p else m
    return out


def _hang():
    """The cloth bones rest with the axes of the file (x left, y up, z forward) at the joint they swing about."""
    W = world_rest()
    for b, (on, at) in DRAPE.items():
        R, i = W[INDEX[on]], INDEX[b]
        REST_Q[i] = matrix_quat(R[:3, :3].T)
        REST_T[i] = R[:3, :3].T @ (W[INDEX[at], :3, 3] - R[:3, 3])


_hang()
REST = world_rest()
IBM = np.linalg.inv(REST)                                         # inverse bind matrices, (78, 4, 4)
JOINT = {b: REST[INDEX[b], :3, 3] for b in BONES}                 # joint places, file axes, size 1


def motion_joints():
    """Joint places of the rest pose for the solver: motion axes, V68 size, metres above the real floor."""
    return {b: (AXES.T @ p + np.array([0, 0, SOLE])) * SCALE for b, p in JOINT.items()}


def pose_world(rot, loc=None):
    """Local rotations (frames, 78, 4; x y z w) and, for some bones, local places {bone: (frames, 3)} ->
    bone matrices against the armature, (frames, 78, 4, 4), file axes, size 1."""
    n = len(rot)
    R = quat_matrix(rot)
    out = np.zeros((n, len(BONES), 4, 4))
    out[:, :, 3, 3] = 1
    for b in ORDER:
        i, p = INDEX[b], PARENT[b]
        t = np.broadcast_to(loc[b] if loc and b in loc else REST_T[i], (n, 3))
        if p is None:
            out[:, i, :3, :3], out[:, i, :3, 3] = R[:, i], t
        else:
            P = out[:, INDEX[p]]
            out[:, i, :3, :3] = P[:, :3, :3] @ R[:, i]
            out[:, i, :3, 3] = np.einsum('fij,fj->fi', P[:, :3, :3], t) + P[:, :3, 3]
    return out


def to_floor(p, scale=SCALE):
    """Armature space (file axes, size 1) -> metres in the world of a fighter of this size, floor at y = 0."""
    return (np.asarray(p) + np.array([0, SOLE, 0])) * scale


def skin(points, joints, weights, world):
    """Linear blend skinning. points (v, 3) in the rest pose, joints / weights (v, 4), world (78, 4, 4) or (f, 78, 4, 4)."""
    m = np.asarray(world) @ IBM
    h = np.c_[points, np.ones(len(points))]
    if m.ndim == 3:
        return np.einsum('vk,vkij,vj->vi', weights, m[joints], h)[:, :3]
    out = np.empty((len(m), len(points), 3))
    for f in range(len(m)):
        out[f] = np.einsum('vk,vkij,vj->vi', weights, m[f][joints], h, optimize=True)[:, :3]
    return out


def solver_to_tracks(D, P):
    """Solver output {bone: (f, 3, 3) turn away from rest} and {bone: (f, 3) place} (motion axes, V68 size) ->
    (rot (f, 78, 4), loc {'root': (f, 3), 'pelvis': (f, 3)}) as the files store them."""
    n = len(P['pelvis'])
    W = np.zeros((n, len(BONES), 3, 3))
    for i, b in enumerate(BONES):
        W[:, i] = AXES @ D[b] @ AXES.T @ REST[i, :3, :3]
    rot = np.zeros((n, len(BONES), 4))
    for i, b in enumerate(BONES):
        p = PARENT[b]
        q = matrix_quat(W[:, i] if p is None else np.swapaxes(W[:, INDEX[p]], 1, 2) @ W[:, i])
        q = q * np.cumprod(np.r_[1, np.where((q[1:] * q[:-1]).sum(1) < 0, -1, 1)])[:, None]
        rot[:, i] = -q if q[0] @ REST_Q[i] < 0 else q
    place = lambda b: P[b] @ AXES.T / SCALE - np.array([0, SOLE, 0])
    root = place('root')
    return rot, {'root': root, 'pelvis': np.einsum('fji,fj->fi', W[:, INDEX['root']], place('pelvis') - root)}


def tracks_to_motion(rot, loc):
    """The other way round, for checks: joint places in motion axes, V68 size: {bone: (frames, 3)} and turns {bone: (f, 3, 3)}."""
    w = pose_world(rot, loc)
    P = {b: (w[:, i, :3, 3] @ AXES + np.array([0, 0, SOLE])) * SCALE for i, b in enumerate(BONES)}
    D = {b: AXES.T @ (w[:, i, :3, :3] @ REST[i, :3, :3].T) @ AXES for i, b in enumerate(BONES)}
    return P, D
