"""Turn moves into Blender actions on the V68 rig, without touching anything that is already there."""
import json
import os
import bpy
import numpy as np
from mathutils import Quaternion
from . import contract as C, moves as M
from .solver import Solver, unit


def solver_for(arm):
    """Solver built from the rig's own rest pose (world metres, so object scale and lift are included)."""
    W = np.array(arm.matrix_world)
    s = np.cbrt(np.linalg.det(W[:3, :3]))
    R = W[:3, :3] / s
    if not np.allclose(R, np.eye(3), atol=1e-4):
        raise SystemExit('The armature object is rotated; expected up +Z, forward -Y with no object rotation.')
    rest = {}
    for n in C.BONES:
        b = arm.data.bones[n]
        rest[n] = (W[:3, :3] @ np.array(b.head_local) + W[:3, 3], R @ np.array(b.matrix_local.to_3x3()))
    return Solver(rest), s


def new_curves(action, arm, name):
    """Function that makes F-curves in an action, for 4.3 (flat) and 4.4+ (slotted) Blender."""
    if hasattr(action, 'slots'):
        slot = action.slots.new(id_type='OBJECT', name=arm.name)
        strip = action.layers.new('Layer').strips.new(type='KEYFRAME')
        bag = strip.channelbag(slot, ensure=True)
        groups = {}

        def make(path, i, bone):
            c = bag.fcurves.new(path, index=i)
            if bone not in groups:
                groups[bone] = bag.groups.new(bone)
            c.group = groups[bone]
            return c
        return make
    return lambda path, i, bone: action.fcurves.new(path, index=i, action_group=bone)


def fill(curve, frames, values):
    """One key per frame, with handles that follow the motion's own speed (smooth between frames at 60 / 120 Hz)."""
    n = len(frames)
    v = np.asarray(values, float)
    slope = np.gradient(v)
    slope[0] = slope[-1] = 0                                     # moves start and end at rest
    k = curve.keyframe_points
    k.add(n)
    for name, dx in (('co', 0.), ('handle_left', -1 / 3), ('handle_right', 1 / 3)):
        a = np.empty(n * 2, np.float32)
        a[0::2], a[1::2] = frames + dx, v + slope * dx
        k.foreach_set(name, a)
    for name, value in (('interpolation', 'BEZIER'), ('handle_left_type', 'FREE'), ('handle_right_type', 'FREE')):
        e = bpy.types.Keyframe.bl_rna.properties[name].enum_items[value].value
        k.foreach_set(name, [e] * n)
    curve.update()


def root_state(c, mode):
    from .solver import ypr
    r = c['root']
    return ypr(r[3], r[4], r[5]), np.array([r[0], -r[1], r[2]]), mode


def world_pose(D, P, root):
    """Final world joint positions (platform moves carry the pose with the root)."""
    RR, RP, mode = root
    return {b: (RR @ p + RP if mode == 'carry' else p) for b, p in P.items()}


def bake(arm, move, solver, scale):
    old = bpy.data.actions.get(move.action)
    if old:                                                      # only ever replaces this kit's own actions
        bpy.data.actions.remove(old)
    act = bpy.data.actions.new(move.action)
    act.use_fake_user = True
    act['v68_kit'] = json.dumps(dict(id=move.id, title=move.title, frames=move.frames))
    make = new_curves(act, arm, move.action)
    n = move.frames
    fr = np.arange(1, n + 1)
    Q = {b: np.zeros((n, 4)) for b in C.BONES}
    L = {b: np.zeros((n, 3)) for b in ('root', 'pelvis')}
    joints = []
    for i, (f, c, D, P) in enumerate(solver.solve_move(move)):
        root = root_state(c, move.root_mode)
        q, loc = solver.basis(D, P, root)
        for b in C.BONES:
            v = q[b]
            Q[b][i] = -v if i and np.dot(v, Q[b][i-1]) < 0 else v
        for b in L:
            L[b][i] = loc[b] / scale
        joints.append(world_pose(D, P, root))
    for b in C.BONES:
        pb = arm.pose.bones[b]
        path = pb.path_from_id()
        if pb.rotation_mode == 'QUATERNION':
            for k in range(4):
                fill(make(path + '.rotation_quaternion', k, b), fr, Q[b][:, k])
        elif pb.rotation_mode == 'AXIS_ANGLE':
            raise SystemExit(f'{b} uses axis-angle rotation; this kit keys quaternion or Euler bones only.')
        else:                                                    # keep the bone's own mode: old clips rely on it
            e, last = [], None
            for v in Q[b]:
                last = Quaternion(v).to_euler(pb.rotation_mode, last) if last else Quaternion(v).to_euler(pb.rotation_mode)
                e.append(tuple(last))
            for k in range(3):
                fill(make(path + '.rotation_euler', k, b), fr, np.array(e)[:, k])
        if b in L:
            for k in range(3):
                fill(make(path + '.location', k, b), fr, L[b][:, k])
    act.use_frame_range = True
    act.frame_start, act.frame_end = 1, n
    return act, joints


def metadata(move, joints, solver):
    """Contacts, effect events and gaze for the game or effects artist. World metres, rig at the origin."""
    r = lambda v: [round(float(x), 4) for x in v]
    ev = []
    for e in sorted(move.events, key=lambda e: e['frame']):
        e = dict(e)
        P = joints[e['frame'] - 1]
        for key in ('bone', 'bones'):
            if key in e:
                bs = [e[key]] if key == 'bone' else e[key]
                e['bone_positions'] = {b: r(P[b]) for b in bs}
        for key in ('target', 'direction'):
            if key in e:
                a, b, c = e[key]
                e[key] = r((a, -b, c))                           # authored (left, forward, up) -> world X, Y, Z
        e['time'] = round((e['frame'] - 1) / C.FPS, 4)
        ev.append(e)
    contacts = []
    for c in sorted(move.contacts, key=lambda c: (c['foot'], c['start'])):
        s = c['foot'][-1]
        contacts.append(dict(c, bone=f'ball_{s}', position=r(joints[c['start'] - 1][f'ball_{s}'])))
    gaze = []
    for f in range(1, move.frames + 1, 3):
        g = move.sample(f)['gaze']
        gaze.append([f, *r((g[0], -g[1], g[2]))])
    end = move.sample(move.frames)['root']
    return dict(action=move.action, id=move.id, title=move.title, element=move.element, chapter=move.chapter, fps=C.FPS,
                frame_start=1, frame_end=move.frames, effect_frame=move.effect_frame, root_motion=dict(
                    mode=move.root_mode, end_offset=r((end[0], -end[1], end[2])),
                    note="'carry': feet are locked to the root bone / platform. 'extract': feet are locked to the world."),
                axes='world metres, +Z up, -Y forward, +X = character left', mirror_of=getattr(move, 'mirror_of', None),
                events=ev, contacts=contacts,
                gaze_targets=dict(columns=['frame', 'x', 'y', 'z'], keys=gaze,
                                  note='Suggested eye target. Not keyed: the V68 gaze and eyelid controls are left alone.'))


def build_all(arm, meta_dir, only=None):
    """Bake the library. Returns [(move, action, joints)]. The armature's current action and NLA are left as they were."""
    solver, scale = solver_for(arm)
    os.makedirs(meta_dir, exist_ok=True)
    out, index = [], []
    for m in M.library():
        if only and m.id not in only:
            continue
        act, joints = bake(arm, m, solver, scale)
        md = metadata(m, joints, solver)
        with open(os.path.join(meta_dir, act.name + '.json'), 'w') as f:
            json.dump(md, f, indent=1)
        index.append(dict(action=act.name, title=m.title, frames=m.frames, metadata=act.name + '.json'))
        out.append((m, act, joints))
        print(f'  baked {act.name} ({m.frames} frames)', flush=True)
    if not only:
        with open(os.path.join(meta_dir, 'index.json'), 'w') as f:
            json.dump(dict(fps=C.FPS, actions=index), f, indent=1)
    return out


class Preview:
    """Temporarily play an action on the rig, then put everything back."""

    def __init__(self, arm):
        self.arm = arm

    def __enter__(self):
        a = self.arm
        self.had = a.animation_data is not None
        ad = a.animation_data_create()
        self.action, self.nla = ad.action, ad.use_nla
        self.slot = getattr(ad, 'action_slot', None)
        self.frame = bpy.context.scene.frame_current
        self.pose = {b.name: b.matrix_basis.copy() for b in a.pose.bones}
        ad.use_nla = False
        return self

    def play(self, action):
        ad = self.arm.animation_data
        for b in self.arm.pose.bones:
            b.matrix_basis.identity()
        ad.action = action
        if hasattr(ad, 'action_slot') and action and len(action.slots):
            ad.action_slot = action.slots[0]

    def __exit__(self, *_):
        ad = self.arm.animation_data
        ad.action = self.action
        if self.slot is not None:
            ad.action_slot = self.slot
        ad.use_nla = self.nla
        for b in self.arm.pose.bones:
            b.matrix_basis = self.pose[b.name]
        bpy.context.scene.frame_set(self.frame)
        if not self.had:
            self.arm.animation_data_clear()
