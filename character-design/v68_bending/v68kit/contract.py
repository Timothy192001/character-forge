"""The V68 rig contract: names, joint positions, and a read-only check of the armature.

Contract joint coordinates are ARMATURE-LOCAL (before the 1.0909 object scale and +0.0104 m lift).
Everything this kit authors is in WORLD metres, so step lengths and clearances are real sizes.
"""
import hashlib
import numpy as np

SCALE, LIFT, FPS = 1.0909, 0.0104, 30
FINGERS = ('thumb', 'index', 'middle', 'ring', 'pinky')

# Parent of every bone, in parent-first order (65 bones).
PARENT = {'root': None, 'pelvis': 'root', 'spine_01': 'pelvis', 'spine_02': 'spine_01', 'spine_03': 'spine_02',
          'neck_01': 'spine_03', 'Head': 'neck_01'}
for _s in 'lr':
    PARENT.update({f'clavicle_{_s}': 'spine_03', f'upperarm_{_s}': f'clavicle_{_s}',
                   f'lowerarm_{_s}': f'upperarm_{_s}', f'hand_{_s}': f'lowerarm_{_s}'})
    for _f in FINGERS:
        PARENT.update({f'{_f}_01_{_s}': f'hand_{_s}', f'{_f}_02_{_s}': f'{_f}_01_{_s}',
                       f'{_f}_03_{_s}': f'{_f}_02_{_s}', f'{_f}_04_leaf_{_s}': f'{_f}_03_{_s}'})
    PARENT.update({f'thigh_{_s}': 'pelvis', f'calf_{_s}': f'thigh_{_s}', f'foot_{_s}': f'calf_{_s}',
                   f'ball_{_s}': f'foot_{_s}', f'ball_leaf_{_s}': f'ball_{_s}'})
BONES = list(PARENT)
assert len(BONES) == 65

JOINTS_LOCAL = {'Head': (0, .017, 1.600), 'upperarm_l': (.212, .065, 1.456), 'hand_l': (.706, .065, 1.456),
                'thigh_l': (.114, .036, .971), 'calf_l': (.114, .036, .542), 'foot_l': (.114, .088, .086),
                'ball_l': (.114, -.055, .015)}
for _k, _v in list(JOINTS_LOCAL.items()):
    if _k.endswith('_l'):
        JOINTS_LOCAL[_k[:-2] + '_r'] = (-_v[0], _v[1], _v[2])


def find_armature(name=None):
    import bpy
    arms = [o for o in bpy.data.objects if o.type == 'ARMATURE' and set(BONES) <= {b.name for b in o.data.bones}]
    if name:
        arms = [o for o in arms if o.name == name]
    if not arms:
        raise SystemExit('No armature with the 65 V68 bones found' + (f' named {name!r}' if name else '') + '.')
    if len(arms) > 1:
        raise SystemExit('Several V68 armatures found, choose one with --armature: ' + ', '.join(o.name for o in arms))
    return arms[0]


def body_meshes(arm):
    """Meshes that the armature deforms, largest first."""
    import bpy
    out = [o for o in bpy.data.objects if o.type == 'MESH' and
           any(m.type == 'ARMATURE' and m.object == arm for m in o.modifiers)]
    return sorted(out, key=lambda o: -len(o.data.vertices))


def check(arm, tol=.006):
    """Compare a rig with the contract. Returns a list of problems (empty = matches)."""
    bad = []
    names = {b.name for b in arm.data.bones}
    if len(names) != 65:
        bad.append(f'{len(names)} bones, expected 65')
    for n, p in PARENT.items():
        got = arm.data.bones[n].parent
        if (got.name if got else None) != p:
            bad.append(f'{n}: parent is {got.name if got else None}, expected {p}')
    for n, want in JOINTS_LOCAL.items():
        d = float(np.linalg.norm(np.array(arm.data.bones[n].head_local) - want))
        if d > tol:
            bad.append(f'{n}: {d * 1000:.1f} mm from the contract position')
    s = arm.matrix_world.to_scale()
    if max(abs(v - SCALE) for v in s) > 1e-3:
        bad.append(f'armature scale {tuple(round(v, 4) for v in s)}, expected {SCALE}')
    if abs(arm.matrix_world.translation.z - LIFT) > 1e-3:
        bad.append(f'armature Z {arm.matrix_world.translation.z:.4f}, expected {LIFT}')
    return bad


def fcurves(action):
    """All F-curves of an action, for 4.3 (flat) and 4.4+ (slotted) actions."""
    if hasattr(action, 'layers') and len(action.layers):
        return [c for l in action.layers for s in l.strips for b in s.channelbags for c in b.fcurves]
    return list(getattr(action, 'fcurves', []))


def fingerprint(arm, skip_prefix='Bend_'):
    """Hash of everything the kit promises not to touch: actions, NLA, bind pose, weights, shape keys, UVs."""
    import bpy
    out = {}

    def h(parts):
        m = hashlib.sha256()
        for p in parts:
            m.update(p if isinstance(p, bytes) else repr(p).encode())
        return m.hexdigest()[:16]
    for a in bpy.data.actions:
        if a.name.startswith(skip_prefix) or a.name.startswith('FX_'):
            continue
        parts = []
        for c in fcurves(a):
            co = np.empty(len(c.keyframe_points) * 2, np.float32)
            c.keyframe_points.foreach_get('co', co)
            parts += [c.data_path, c.array_index, co.tobytes()]
        out['action:' + a.name] = h(parts)
    ad = arm.animation_data
    out['nla'] = h([(t.name, t.mute, [(s.name, s.action.name if s.action else None, s.frame_start, s.frame_end)
                                      for s in t.strips]) for t in ad.nla_tracks] if ad else [])
    out['bind'] = h([(b.name, [round(v, 6) for r in b.matrix_local for v in r]) for b in arm.data.bones])
    out['constraints'] = h([(b.name, [c.type for c in b.constraints]) for b in arm.pose.bones])
    for o in body_meshes(arm):
        if o.name.startswith('PROXY_') or o.name.startswith('LD_'):
            continue
        me = o.data
        co = np.empty(len(me.vertices) * 3, np.float32)
        me.vertices.foreach_get('co', co)
        parts = [co.tobytes(), [(g.group, round(g.weight, 6)) for v in me.vertices for g in v.groups]]
        for uv in me.uv_layers:
            u = np.empty(len(me.loops) * 2, np.float32)
            uv.data.foreach_get('uv', u)
            parts.append(u.tobytes())
        for k in (me.shape_keys.key_blocks if me.shape_keys else []):
            kc = np.empty(len(k.data) * 3, np.float32)
            k.data.foreach_get('co', kc)
            parts += [k.name, kc.tobytes()]
        out['mesh:' + o.name] = h(parts)
    return out
