"""Athlete V68 rig layer: find the armature, check it, read its rest pose, and write baked actions to it.

Runs inside Blender 4.3.2. World axes: +Z up, -Y forward, character's left = +X. Everything is measured from
the bones' own rest matrices, so bone roll and axis conventions never matter.
"""
import hashlib

import bpy
import numpy as np
from mathutils import Matrix, Quaternion

FPS = 30
SCALE, LIFT = 1.0909, 0.0104          # V68 object scale and height offset
PREFIX = 'BendWS_'                    # every action this package creates starts with this
FINGERS = ('thumb', 'index', 'middle', 'ring', 'pinky')

PARENT = {'root': None, 'pelvis': 'root', 'spine_01': 'pelvis', 'spine_02': 'spine_01', 'spine_03': 'spine_02',
          'neck_01': 'spine_03', 'Head': 'neck_01'}
for _s in 'lr':
    PARENT.update({f'clavicle_{_s}': 'spine_03', f'upperarm_{_s}': f'clavicle_{_s}',
                   f'lowerarm_{_s}': f'upperarm_{_s}', f'hand_{_s}': f'lowerarm_{_s}'})
    for _f in FINGERS:
        _p = f'hand_{_s}'
        for _i in ('01', '02', '03', '04_leaf'):
            PARENT[f'{_f}_{_i}_{_s}'] = _p
            _p = f'{_f}_{_i}_{_s}'
    _p = 'pelvis'
    for _b in ('thigh', 'calf', 'foot', 'ball', 'ball_leaf'):
        PARENT[f'{_b}_{_s}'] = _p
        _p = f'{_b}_{_s}'
BONES = list(PARENT)                  # parents always come before their children
assert len(BONES) == 65

# Verified V68 joint heads, in armature space (metres before the object scale).
JOINTS = {'Head': (0, .017, 1.600), 'upperarm_l': (.212, .065, 1.456), 'hand_l': (.706, .065, 1.456),
          'thigh_l': (.114, .036, .971), 'calf_l': (.114, .036, .542), 'foot_l': (.114, .088, .086),
          'ball_l': (.114, -.055, .015)}
JOINTS.update({k[:-2] + '_r': (-v[0], v[1], v[2]) for k, v in list(JOINTS.items()) if k.endswith('_l')})


class RigError(RuntimeError):
    pass


def find_armature(name=None):
    arms = [o for o in bpy.context.scene.objects if o.type == 'ARMATURE'
            and set(BONES) <= {b.name for b in o.data.bones} and name in (None, o.name)]
    if not arms:
        raise RigError('No armature with the 65 Athlete V68 bones in this scene' + (f' named {name!r}.' if name else '.'))
    if len(arms) > 1:
        raise RigError('More than one matching armature; pick one with --armature: ' + ', '.join(o.name for o in arms))
    return arms[0]


def check_rig(arm, tol_mm=6.0):
    """Compare with the verified V68 numbers. Returns a list of differences; an empty list is a match."""
    bad = []
    if len(arm.data.bones) != 65:
        bad.append(f'{len(arm.data.bones)} bones instead of 65')
    for n, p in PARENT.items():
        got = arm.data.bones[n].parent
        if (got.name if got else None) != p:
            bad.append(f'{n} is parented to {got.name if got else None}, expected {p}')
    for n, want in JOINTS.items():
        d = 1000 * float(np.linalg.norm(np.array(arm.data.bones[n].head_local) - want))
        if d > tol_mm:
            bad.append(f'{n} is {d:.1f} mm from its verified position')
    s = arm.matrix_world.to_scale()
    if max(abs(v - SCALE) for v in s) > 2e-3:
        bad.append(f'object scale is {tuple(round(v, 4) for v in s)}, expected {SCALE}')
    if abs(arm.matrix_world.translation.z - LIFT) > 2e-3:
        bad.append(f'object height is {arm.matrix_world.translation.z:.4f} m, expected {LIFT}')
    return bad


def rest_world(arm):
    """World-space rest joint positions {bone: xyz}. Needs an upright, uniformly scaled, unrotated armature."""
    mw = arm.matrix_world
    s = mw.to_scale()
    if max(s) - min(s) > 1e-4 or min(s) <= 0:
        raise RigError(f'The armature needs one uniform positive scale, found {tuple(s)}.')
    if mw.to_quaternion().angle > 1e-3:
        raise RigError('The armature object is rotated; its rotation must be zero (+Z up, -Y forward).')
    return {n: np.array(mw @ arm.data.bones[n].head_local) for n in BONES}


def deform_meshes(arm):
    out = [o for o in bpy.context.scene.objects if o.type == 'MESH' and
           any(m.type == 'ARMATURE' and m.object == arm for m in o.modifiers)]
    return sorted(out, key=lambda o: -len(o.data.vertices))


# ---------------------------------------------------------------- safety: prove existing data is untouched

def _digest(parts):
    m = hashlib.sha256()
    for p in parts:
        m.update(p if isinstance(p, bytes) else repr(p).encode())
    return m.hexdigest()[:16]


def fingerprint(arm):
    """Hash of what must not change: existing actions, NLA, bind pose, constraints, rotation modes, meshes."""
    out = {}
    for a in bpy.data.actions:
        if a.name.startswith(PREFIX):
            continue
        parts = []
        for c in a.fcurves:
            co = np.empty(len(c.keyframe_points) * 2, np.float32)
            c.keyframe_points.foreach_get('co', co)
            parts += [c.data_path, c.array_index, co.tobytes()]
        out['action ' + a.name] = _digest(parts)
    ad = arm.animation_data
    out['nla'] = _digest([(t.name, t.mute, [(s.name, s.action and s.action.name, s.frame_start, s.frame_end)
                                            for s in t.strips]) for t in ad.nla_tracks] if ad else [])
    out['bind pose'] = _digest([(b.name, [round(v, 6) for r in b.matrix_local for v in r]) for b in arm.data.bones])
    out['pose setup'] = _digest([(p.name, p.rotation_mode, [c.type for c in p.constraints]) for p in arm.pose.bones])
    for o in deform_meshes(arm):
        co = np.empty(len(o.data.vertices) * 3, np.float32)
        o.data.vertices.foreach_get('co', co)
        parts = [co.tobytes(), [(g.group, round(g.weight, 5)) for v in o.data.vertices for g in v.groups]]
        for k in (o.data.shape_keys.key_blocks if o.data.shape_keys else []):
            kc = np.empty(len(k.data) * 3, np.float32)
            k.data.foreach_get('co', kc)
            parts += [k.name, kc.tobytes()]
        out['mesh ' + o.name] = _digest(parts)
    return out


# ---------------------------------------------------------------- writing

def channels(quats, mode, near=None):
    """Quaternions as numbers of a bone's own rotation mode, without jumps. near: Euler angles to start close to."""
    if mode == 'QUATERNION':
        return 'rotation_quaternion', np.array([tuple(q) for q in quats])
    if mode == 'AXIS_ANGLE':
        return 'rotation_axis_angle', np.array([(q.to_axis_angle()[1], *q.to_axis_angle()[0]) for q in quats])
    e = []
    for q in quats:
        last = e[-1] if e else near
        e.append(q.to_euler(mode, last) if last else q.to_euler(mode))
    return 'rotation_euler', np.array([tuple(v) for v in e])


def turn_done(quats, within=10.):
    """Index of the first frame from which a bone stays within so many degrees of its last pose."""
    a = np.array([tuple(q) for q in quats])
    left = 2 * np.degrees(np.arccos(np.clip(np.abs(a @ a[-1]), 0, 1)))
    return int(np.flatnonzero(left > within)[-1]) + 1


def write_action(arm, name, frames, markers=(), meta=None):
    """Bake solved frames to a new action.

    frames: list of (D, P): {bone: 3x3 world rotation away from rest} and {bone: world joint position}.
    Frame 1 is the first entry. Each bone is keyed on every frame, in its own existing rotation mode.

    A bone that turned right round ends in its old pose but with other numbers (all signs reversed, or 360 degrees
    more), and a cross-fade to the next clip would spin it back. So its numbers switch back once the turn is done,
    just before a whole frame; the pose does not change.
    """
    if not name.startswith(PREFIX):
        raise ValueError(f'Refusing to write {name!r}: package actions must start with {PREFIX}')
    old = bpy.data.actions.get(name)
    if old:
        bpy.data.actions.remove(old)
    act = bpy.data.actions.new(name)
    act.use_fake_user = True
    act.id_root = 'OBJECT'
    n = len(frames)
    to_local = arm.matrix_world.inverted()
    rest = {b: arm.data.bones[b].matrix_local.copy() for b in BONES}
    rel_inv = {b: ((rest[p].inverted() @ rest[b]).inverted() if p else rest[b].inverted()) for b, p in PARENT.items()}
    rot = {b: [] for b in BONES}
    loc = {b: [] for b in ('root', 'pelvis')}
    for D, P in frames:
        M = {}
        for b in BONES:
            m = (Matrix(D[b].tolist()) @ rest[b].to_3x3()).to_4x4()
            m.translation = to_local @ Matrix.Translation(P[b]).translation
            M[b] = m
            p = PARENT[b]
            basis = rel_inv[b] @ (M[p].inverted() @ m if p else m)
            rot[b].append(basis.to_quaternion())
            if b in loc:
                loc[b].append(basis.translation.copy())
    x = np.arange(1, n + 1, dtype=np.float32)

    def curve(path, i, group, vals, at=x, hold=None):
        fc = act.fcurves.new(path, index=i, action_group=group)
        fc.keyframe_points.add(len(at))
        co = np.empty(2 * len(at), np.float32)
        co[0::2], co[1::2] = at, vals
        fc.keyframe_points.foreach_set('co', co)
        kind = np.full(len(at), 1, np.int32)                                         # 1 = LINEAR, 0 = CONSTANT
        if hold is not None:
            kind[hold] = 0
        fc.keyframe_points.foreach_set('interpolation', kind)
        fc.update()

    for b in BONES:
        mode = arm.pose.bones[b].rotation_mode
        base = f'pose.bones["{b}"].'
        q = rot[b]
        for i in range(n):                                  # sign continuity, starting on the short side
            if (i and q[i].dot(q[i - 1]) < 0) or (not i and q[0].w < 0):
                q[i] = -q[i]
        at, k = x, None
        if mode != 'QUATERNION':                            # these modes take a bent path between keys: four per frame
            q = [(q[i] * (1 - t) + q[i + 1] * t).normalized() for i in range(n - 1) for t in (0, .25, .5, .75)] + [q[-1]]
            at = np.arange(4 * n - 3, dtype=np.float32) / 4 + 1
        path, a = channels(q, mode)
        if q[-1].w < 0:                                     # turned right round: see above
            k = turn_done(q)
            back = channels([-v for v in q[k:]], mode, q[0].to_euler(mode) if path == 'rotation_euler' else None)[1]
            a, at = np.vstack([a[:k + 1], back]), np.concatenate([at[:k], [at[k] - .02], at[k:]])
        for i in range(a.shape[1]):
            curve(base + path, i, b, a[:, i], at, k)
        if b in loc:
            a = np.array([tuple(v) for v in loc[b]])
            for i in range(3):
                curve(base + 'location', i, b, a[:, i])
    for label, f in markers:
        act.pose_markers.new(label).frame = int(f)
    act.use_frame_range = True
    act.frame_start, act.frame_end = 1, n
    for k, v in (meta or {}).items():
        act[k] = v
    return act


def identity_pose(arm):
    """Zero only the channels our actions key, so nothing left over from another clip shows through."""
    for b in BONES:
        p = arm.pose.bones[b]
        p.location, p.scale = (0, 0, 0), (1, 1, 1)
        if p.rotation_mode == 'QUATERNION':
            p.rotation_quaternion = Quaternion()
        elif p.rotation_mode == 'AXIS_ANGLE':
            p.rotation_axis_angle = (0, 0, 1, 0)
        else:
            p.rotation_euler = (0, 0, 0)


class Playback:
    """Temporarily play one action on the rig with the NLA muted; put everything back afterwards."""

    def __init__(self, arm):
        self.arm = arm

    def __enter__(self):
        a, sc = self.arm, bpy.context.scene
        if a.animation_data is None:
            a.animation_data_create()
        ad = a.animation_data
        self.state = (ad.action, ad.use_nla, a.data.pose_position, sc.frame_current, sc.frame_start, sc.frame_end,
                      sc.render.fps, sc.render.fps_base)
        self.pose = {p.name: (p.location.copy(), p.rotation_quaternion.copy(), p.rotation_euler.copy(),
                              tuple(p.rotation_axis_angle), p.scale.copy()) for p in a.pose.bones}
        ad.use_nla = False
        a.data.pose_position = 'POSE'
        sc.render.fps, sc.render.fps_base = FPS, 1.0
        return self

    def play(self, action):
        identity_pose(self.arm)
        self.arm.animation_data.action = action
        bpy.context.view_layer.update()

    def frame(self, f):
        i = int(np.floor(f + 1e-9))
        bpy.context.scene.frame_set(i, subframe=max(0., min(float(f) - i, .999)))
        return bpy.context.evaluated_depsgraph_get()

    def __exit__(self, *exc):
        a, sc = self.arm, bpy.context.scene
        ad = a.animation_data
        act, nla, pp, fc, fs, fe, fps, base = self.state
        ad.action = act
        for p in a.pose.bones:
            p.location, p.rotation_quaternion, p.rotation_euler, p.rotation_axis_angle, p.scale = self.pose[p.name]
        ad.use_nla, a.data.pose_position = nla, pp
        sc.render.fps, sc.render.fps_base, sc.frame_start, sc.frame_end = fps, base, fs, fe
        sc.frame_set(fc)
