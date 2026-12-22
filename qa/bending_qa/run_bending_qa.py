"""Motion and robe-clearance QA, plus the MP4 showcase, for the bending actions (headless Blender 4.3.2).

  blender -b Athlete_V68_WaterStone.blend -P qa/bending_qa/run_bending_qa.py -- --out qa_out --video

Water & Stone actions missing from the file are built in memory first, so the plain V68 file works too. Without one:

  blender -b --factory-startup -P qa/bending_qa/run_bending_qa.py -- --standin --out qa_out --video

Test any other action that is already on the rig, without changing it:

  blender -b Athlete_V68.blend -P qa/bending_qa/run_bending_qa.py -- --match "Bend_E0*" --out qa_out

Writes report.md (for people), report.json, per_frame.csv and, with --video, bending_showcase.mp4 into --out.
Exit code: 0 = everything passed, 1 = a check failed, 2 = could not run. The open .blend is never saved.
"""
import argparse
import fnmatch
import json
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
KIT = os.path.normpath(os.path.join(HERE, '..', '..', 'animations', 'water_stone'))
for p in (KIT, HERE):
    if p not in sys.path:
        sys.path.insert(0, p)

import bpy                                                        # noqa: E402

import build_water_stone as builder                               # noqa: E402
import qa_capture                                                 # noqa: E402
import qa_metrics                                                 # noqa: E402
import qa_report                                                  # noqa: E402
import showcase                                                   # noqa: E402
import ws_moves                                                   # noqa: E402
import ws_rig                                                     # noqa: E402
from qa_limits import IDLE, show                                  # noqa: E402


def on_rig(action):
    return any(c.data_path.startswith(f'pose.bones["{b}"]') for c in action.fcurves for b in ('pelvis', 'spine_03', 'thigh_l'))


def read_meta(action):
    """What the action says about itself, or a bare description if it says nothing. Never writes to the action."""
    if 'ws_metadata' in action:
        return json.loads(action['ws_metadata'])
    a, b = (int(round(x)) for x in action.frame_range)
    return {'action': action.name, 'code': '', 'title': action.name.replace('_', ' '), 'mirrored': False, 'detected': True,
            'purpose': 'Existing action; the planted feet are read from the motion', 'fps': 30, 'first_frame': a,
            'frames': [1, b - a + 1], 'hero_frames': [], 'events': [], 'contacts': None, 'platform': False, 'gaze_target': None}


def matching(patterns):
    """Actions already in the file whose name fits a pattern such as "Bend_E0*"."""
    acts = [a for a in bpy.data.actions if any(fnmatch.fnmatchcase(a.name, p) for p in patterns)]
    found = [a for a in acts if on_rig(a)]
    if not found:
        names = ', '.join(sorted(a.name for a in bpy.data.actions if on_rig(a))[:12])
        raise ws_rig.RigError(f'No action on this rig matches {" ".join(patterns)}. The file has: {names or "no actions"}')
    metas = [(a, read_meta(a)) for a in sorted(found, key=lambda a: a.name)]
    short = [a.name for a, m in metas if m['frames'][1] < 3]
    if short:
        print('Left out, shorter than 3 frames: ' + ', '.join(short))
    return [x for x in metas if x[0].name not in short]


def collect(arm, only=None, rebuild=False):
    """The Water & Stone actions already in the file, plus any that still have to be built."""
    moves = ws_moves.pick(ws_moves.library(), only)
    have = {} if rebuild else {m.action: bpy.data.actions.get(m.action) for m in moves}
    have = {k: a for k, a in have.items() if a and 'ws_metadata' in a}
    todo = {m.name for m in moves if m.action not in have}
    built = {a.name: a for a, _ in builder.build(arm, todo)} if todo else {}
    return in_order([(a, read_meta(a)) for a in (have.get(m.action) or built[m.action] for m in moves)]), sorted(have)


def in_order(actions):
    """One clip of every move first, then other versions of the same moves, then mirrored ones, the idle last."""
    seen, rank = set(), {}
    for a, m in actions:
        rank[a.name] = 3 if m['code'] == IDLE else 2 if m.get('mirrored') else int(m['code'] in seen)
        seen.add(m['code'])
    return sorted(actions, key=lambda x: rank[x[0].name])


def share_of(actions, part):
    """'2/4' -> the clips the second of four processes should work on; every share has about the same number of frames."""
    try:
        k, n = (int(x) for x in part.split('/'))
        assert 1 <= k <= n
    except (ValueError, AssertionError):
        raise ws_rig.RigError(f'--share {part}: expected something like 1/4, 2/4, 3/4, 4/4') from None
    bins = [[] for _ in range(n)]
    for x in sorted(actions, key=lambda x: -x[1]['frames'][1]):
        min(bins, key=lambda b: sum(m['frames'][1] for _, m in b)).append(x)
    return [x for x in actions if x in bins[k - 1]]


def run(arm, actions, garments=None, log=print, gate_garment=False, see=True):
    """Measure every (action, metadata). see=False skips the slow checks of face and garment visibility."""
    meshes = qa_capture.Meshes(arm, garments)
    rest_P = ws_rig.rest_world(arm)
    results = []
    with ws_rig.Playback(arm) as play:
        arm.data.pose_position = 'REST'
        bpy.context.view_layer.update()
        meshes.read_rest(bpy.context.evaluated_depsgraph_get(), rest_P['Head'])
        arm.data.pose_position = 'POSE'
        log(f'Body {meshes.body.name!r}, garments {[o.name for o in meshes.garments] or "none (simple shapes only)"}')
        for act, meta in actions:
            t = time.time()
            play.play(act)
            r = qa_metrics.measure(qa_capture.capture(arm, meshes, play, meta, see), meta, meshes, rest_P, gate_garment)
            results.append(r)
            m = {k: show(x['value'], x['unit']) for k, x in r['metrics'].items()}
            log(f"  {'PASS' if r['pass'] else 'FAIL'}  {r['title']:24s} foot slide {m['foot_slide_mm']:>7s}, "
                f"into the ground {m['ground_penetration_mm']:>6s}, joints over limit {m['joint_violations']}, "
                f"hood gap {m['hood_margin_mm']:>6s}  ({time.time() - t:.0f} s)")
            for x in r['problems']:
                log('          ' + x)
    return results


def report(arm, results, unchanged):
    diff = ws_rig.check_rig(arm)
    return {'schema': qa_report.SCHEMA, 'rig': arm.name, 'standin': arm.name.startswith('STANDIN_'),
            'rig_status': 'matches the verified V68 numbers' if not diff else 'differs from the verified V68 numbers: ' + '; '.join(diff),
            'blender': bpy.app.version_string, 'file': os.path.basename(bpy.data.filepath),
            'existing_data_unchanged': unchanged, 'passed': all(r['pass'] for r in results), 'actions': results}


def options():
    p = argparse.ArgumentParser(prog='run_bending_qa.py')
    builder.rig_options(p)
    p.add_argument('--match', nargs='+', metavar='PATTERN', help='test existing actions by name, e.g. "Bend_E0*" (read-only)')
    p.add_argument('--out', default='qa_out', help='folder for the results (default: qa_out)')
    p.add_argument('--garments', nargs='+', metavar='OBJECT', help='garment mesh names (default: found by name)')
    p.add_argument('--gate-garment', action='store_true', help='fail when skin pokes through the real garment')
    p.add_argument('--rebuild', action='store_true', help='rebuild the Water & Stone actions even if the file has them')
    p.add_argument('--share', metavar='K/N', help='do only share K of N of the clips, to split a big render over several processes')
    showcase.options(p)
    return p


def main():
    a = options().parse_args(builder.script_args())
    out = os.path.abspath(a.out)
    showcase.check_options(a)
    arm = builder.prepare(a)
    before = ws_rig.fingerprint(arm)
    if a.match:
        actions = matching(a.match)
        print(f'{len(actions)} existing actions match; they are only read.')
    else:
        actions, found = collect(arm, set(a.only) if a.only else None, a.rebuild)
        print(f'{len(found)} actions read from the file, {len(actions) - len(found)} built in memory.')
    if not actions:
        raise ws_rig.RigError('No move matches --only.')
    if a.share:
        actions = share_of(actions, a.share)
        print(f"Share {a.share}: " + (', '.join(m['title'] for _, m in actions) or 'nothing left to do'))
        if not actions:
            return 0
    results = run(arm, actions, a.garments, gate_garment=a.gate_garment)
    rep = report(arm, results, ws_rig.fingerprint(arm) == before)
    print('Report:', qa_report.write(rep, out))
    if not rep['existing_data_unchanged']:
        raise ws_rig.RigError('Existing animation or mesh data changed while testing.')
    showcase.make(arm, actions, results, a, out)
    if ws_rig.fingerprint(arm) != before:
        raise ws_rig.RigError('Existing animation or mesh data changed while making the showcase.')
    return 0 if rep['passed'] else 1


def finish(fn):
    """Run fn and leave with its exit code; blender -b would otherwise always return 0."""
    try:
        code = fn()
    except (ws_rig.RigError, OSError) as e:
        print('ERROR:', e)
        code = 2
    except SystemExit as e:                                       # argparse: wrong or missing options
        code = e.code if isinstance(e.code, int) else 2
    except Exception:
        import traceback
        traceback.print_exc()
        code = 2
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(code)


if __name__ == '__main__':
    finish(main)
