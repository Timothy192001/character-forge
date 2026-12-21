"""Self-test: good motion must pass, and motion broken on purpose must fail the matching check.

  blender -b --factory-startup -P qa/bending_qa/test_bending_qa.py

Uses the stand-in body, writes nothing. Exit code 0 = all tests pass.
"""
import os
import sys
import traceback

HERE = os.path.dirname(os.path.abspath(__file__))
KIT = os.path.normpath(os.path.join(HERE, '..', '..', 'animations', 'water_stone'))
sys.path[:0] = [KIT, HERE]

import bpy                                                        # noqa: E402
import numpy as np                                                # noqa: E402

import build_water_stone as builder                               # noqa: E402
import run_bending_qa as qa                                       # noqa: E402
import standin                                                    # noqa: E402
import ws_channels                                                # noqa: E402
import ws_moves                                                   # noqa: E402
import ws_rig                                                     # noqa: E402
import ws_solver                                                  # noqa: E402
from ws_solver import X, rot                                      # noqa: E402


def solved(move, P0):
    return ws_solver.solve_move(move, P0, ws_rig.PARENT)


def slide(fr):
    for i, f in enumerate(fr):
        for b in f['P']:
            f['P'][b] = f['P'][b] + np.array([.06 * np.clip((i - 5) / 15, 0, 1), 0, 0])


def shift(dz):
    def fn(fr):
        for f in fr:
            for b in f['P']:
                f['P'][b] = f['P'][b] + np.array([0, 0, dz])
    return fn


def twist(bone, deg, only=None):
    def fn(fr):
        for i, f in enumerate(fr):
            if only is None or i == only:
                f['D'][bone] = f['D'][bone] @ rot(X, deg)
    return fn


def still_dodge():
    m = ws_channels.Move('S04', 'Dodge', 31, 'No dodge', '', hero=[15, 17])
    return m.event(17, 'DODGE_APEX').guard(31)


def keyed(**ch):
    def make():
        m = ws_moves.water_jet()
        for f in (18, 24):
            m.k(f, **ch)
        return m
    return make


jet = ws_moves.water_jet
BROKEN = [('planted foot drifts 60 mm', jet, slide, 'foot_slide_mm'),
          ('body sinks 20 mm into the floor', jet, shift(-.02), 'ground_penetration_mm'),
          ('body floats 40 mm up', jet, shift(.04), 'foot_hover_mm'),
          ('knee bends backwards', jet, twist('calf_l', -60), 'joint_violations'),
          ('hand snaps for one frame', jet, twist('hand_l', 60, 20), 'pop_deg'),
          ('weight thrown far off the feet', keyed(lean=(0, .9)), None, 'balance_mm'),
          ('hand covers the face', keyed(handL=(.0, .30, .22), handR=(-.02, .28, .20), poseL='push', poseR='push'),
           None, 'face_visible_pct'),
          ('hand pushed into the hood', keyed(handL=(.12, .16, .28)), None, 'hood_margin_mm'),
          ('hand dropped into the coat', keyed(handL=(.12, .10, -.50), poseL='down'), None, 'skirt_margin_mm'),
          ('head never turns to the target', keyed(look=(-4., -1., 1.5)), None, 'eye_angle_deg'),
          ('no dodge at all', still_dodge, None, 'dodge_clearance_mm'),
          ('no weight shift', still_dodge, None, 'com_shift_mm')]


def main():
    for o in list(bpy.context.scene.objects):
        bpy.data.objects.remove(o)
    arm = standin.build()
    assert not ws_rig.check_rig(arm), ws_rig.check_rig(arm)
    P0 = ws_rig.rest_world(arm)
    fails = []

    def check(name, ok, detail=''):
        print(f"  {'ok  ' if ok else 'FAIL'}  {name}{'  ' + detail if detail else ''}")
        if not ok:
            fails.append(name)

    # existing work on the rig must survive: give it an action and a pose first
    arm.animation_data_create()
    mine = bpy.data.actions.new('Existing_Clip')
    c = mine.fcurves.new('pose.bones["Head"].rotation_quaternion', index=0)
    c.keyframe_points.insert(1, 1.)
    arm.animation_data.action = mine
    before = ws_rig.fingerprint(arm)

    print('Good motion')
    first = last = None
    for m in ws_moves.library():
        fr = solved(m, P0)
        a, z = ({b: f['P'][b] - f['platform'][0] for b in ws_rig.BONES} for f in (fr[0], fr[-1]))
        first, last = first or a, last or a
        if not m.mirrored:
            d0 = max(np.linalg.norm(a[b] - first[b]) for b in a) * 1000
            d1 = max(np.linalg.norm(z[b] - first[b]) for b in a) * 1000
            check(f'{m.title} starts and ends on the shared guard', d0 < 1 and d1 < 5, f'{d0:.1f} / {d1:.1f} mm')
        ev = [e['frame'] for e in m.events]
        check(f'{m.title} events lie inside the clip', ev and 1 <= min(ev) and max(ev) <= m.frames)
    acts = builder.build(arm, {'W01'}, log=lambda *_: None)
    r = qa.run(arm, acts, log=lambda *_: None)[0]
    check('Water Jet passes every gate', r['pass'], str([k for k, v in r['metrics'].items() if v['gate'] and not v['pass']] or ''))

    print('Broken motion must be caught')
    for name, make, damage, metric in BROKEN:
        m = make()
        fr = solved(m, P0)
        if damage:
            damage(fr)
        meta = {**builder.metadata(m, fr), 'action': 'BendWS_Test'}
        act = ws_rig.write_action(arm, 'BendWS_Test', [(f['D'], f['P']) for f in fr])
        x = qa.run(arm, [(act, meta)], log=lambda *_: None)[0]['metrics'][metric]
        check(f'{name} -> {metric}', not x['pass'], f"{x['value']} (limit {x['limit']})")
        bpy.data.actions.remove(act)

    print('Safety')
    check('existing action, bind pose, weights and meshes unchanged', ws_rig.fingerprint(arm) == before)
    check('the rig is handed back with its own action active', arm.animation_data.action == mine)
    try:
        ws_rig.write_action(arm, 'Existing_Clip', [])
        check('refuses to overwrite foreign actions', False)
    except ValueError:
        check('refuses to overwrite foreign actions', True)
    print(f"{'ALL TESTS PASS' if not fails else str(len(fails)) + ' FAILED: ' + ', '.join(fails)}")
    return 1 if fails else 0


if __name__ == '__main__':
    try:
        code = main()
    except Exception:
        traceback.print_exc()
        code = 2
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(code)
