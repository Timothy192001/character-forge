"""Self-test: the kit leaves existing data alone, and the checks really catch broken animation.

  blender -b -P tests/test_kit.py        (or: python tests/test_kit.py with the bpy module)
"""
import json
import os
import sys
import tempfile
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import kitcli


def main():
    import bpy
    import numpy as np
    from v68kit import bake, contract as C, moves, qa, refrig
    bpy.ops.wm.read_factory_settings(use_empty=True)
    arm = refrig.build(False)
    tmp = tempfile.mkdtemp()
    ok = lambda c, m: print(('ok   ' if c else 'FAIL ') + m) or bool(c)
    good = [ok(not C.check(arm), 'stand-in matches the V68 rig contract')]
    # pretend this is the real file: an old clip, an NLA strip, a shape key, a posed bone, a Euler bone
    body = bpy.data.objects['Body']
    body.shape_key_add(name='Basis')
    body.shape_key_add(name='Smile').data[0].co.x += .01
    arm.pose.bones['ball_leaf_r'].rotation_mode = 'XYZ'
    old = bpy.data.actions.new('Idle_Old')
    make = bake.new_curves(old, arm, 'Idle_Old')
    bake.fill(make('pose.bones["Head"].location', 0, 'Head'), np.arange(1, 11), np.linspace(0, .1, 10))
    ad = arm.animation_data_create()
    st = ad.nla_tracks.new().strips.new('Idle_Old', 1, old)
    if hasattr(st, 'action_slot') and st.action_slot is None:
        st.action_slot = old.slots[0]
    ad.action = old
    if hasattr(ad, 'action_slot'):
        ad.action_slot = old.slots[0]
    before = C.fingerprint(arm)
    ids = ['E01_Splitstone', 'S04_Dodge', 'S03_StoneRide']
    built = bake.build_all(arm, tmp, ids)
    with bake.Preview(arm) as p:
        p.play(built[0][1])
    good.append(ok(C.fingerprint(arm) == before and ad.action == old and ad.use_nla, 'old actions, NLA, bind pose, weights and shape keys unchanged'))
    solver, _ = bake.solver_for(arm)
    lib = {m.id: m for m in moves.library()}

    def check(act, id_):
        md = json.load(open(os.path.join(tmp, f'Bend_{id_}_v01.json')))
        with bake.Preview(arm) as p:
            p.play(bpy.data.actions['Bend_E01_Splitstone_v01'])
            _, P, D = qa.sample(arm, bpy.data.actions['Bend_E01_Splitstone_v01'], 1)
            p.play(act)
            r = qa.check_action(arm, solver, act, md, (P[0], D[0]), move=lib[id_])
            pen, _ = qa.check_mesh(arm, body, act, md, solver)
        return [f.split(':')[0] for f in r['failures']] + (['ground_penetration_mm'] if pen > qa.LIMITS['penetration_mm'] else [])
    for m, act, _ in built:
        good.append(ok(not check(act, m.id), f'{m.id} passes'))
    # sabotage: each defect must be reported by the check that is meant to find it
    src = built[0][1]

    def edit(bone, prop, fn):
        a = src.copy()
        a.name = 'TEST_broken'
        for c in C.fcurves(a):
            if c.data_path == f'pose.bones["{bone}"].{prop}':
                for k in c.keyframe_points:
                    d = fn(k.co.x, c.array_index)
                    k.co.y += d
                    k.handle_left.y += d
                    k.handle_right.y += d
                c.update()
        return a
    down = np.array(arm.data.bones['pelvis'].matrix_local.to_3x3()).T @ [0, 0, -.02]
    side = np.array(arm.data.bones['pelvis'].matrix_local.to_3x3()).T @ [.05, 0, 0]
    for name, a, want in (
            ('hips sunk 2 cm', edit('pelvis', 'location', lambda f, i: down[i]), 'ground_penetration_mm'),
            ('hips drifting sideways', edit('pelvis', 'location', lambda f, i: side[i] * (f - 1) / 45), 'foot_slide_mm'),
            ('one-frame arm pop', edit('upperarm_l', 'rotation_quaternion', lambda f, i: .5 * (i == 1) * (f == 27)), 'pop_limb_deg_frame2')):
        f = check(a, 'E01_Splitstone')
        good.append(ok(want in f, f'caught: {name} -> {", ".join(f)}'))
        bpy.data.actions.remove(a)
    # knee bent the wrong way
    q = np.array(arm.data.bones['calf_l'].matrix_local.to_3x3()).T @ [1., 0, 0]
    a = src.copy()
    for c in C.fcurves(a):
        if c.data_path == 'pose.bones["calf_l"].rotation_quaternion':
            v = [np.cos(np.radians(20)), *(-np.sin(np.radians(20)) * q)][c.array_index]
            for k in c.keyframe_points:
                k.co.y = k.handle_left.y = k.handle_right.y = v
    f = check(a, 'E01_Splitstone')
    good.append(ok('knee_range_deg' in f, 'caught: knee bent backwards'))
    print('ALL PASSED' if all(good) else 'SOME TESTS FAILED')
    return 0 if all(good) else 1


kitcli.run(main)
