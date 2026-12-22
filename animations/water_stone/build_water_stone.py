"""Add the Water & Stone bending actions to an Athlete V68 file (Blender 4.3.2).

  blender -b Athlete_V68.blend -P animations/water_stone/build_water_stone.py -- --out Athlete_V68_WaterStone.blend

Without a V68 file, --standin builds the same actions on a matching test body:

  blender -b --factory-startup -P animations/water_stone/build_water_stone.py -- --standin --out WaterStone_standin.blend

Options:  --armature NAME   choose the rig if the file holds several
          --only W01 S04    build some of the moves (codes, or names such as DodgeMirror)
          --metadata DIR    where to write the event / contact JSON (default: metadata/ next to --out)
          --allow-rig-differences   continue although the rig differs from the verified V68 numbers
The input .blend is never overwritten. Existing actions, NLA, bind pose, weights and shape keys are fingerprinted
before and after, and nothing is saved if any of them changed. Exit code: 0 = done, 2 = stopped (it prints why).
"""
import argparse
import json
import os
import sys
import traceback

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import bpy                                                        # noqa: E402
import numpy as np                                                # noqa: E402

import standin                                                    # noqa: E402
import ws_moves                                                   # noqa: E402
import ws_rig                                                     # noqa: E402
import ws_solver                                                  # noqa: E402


def metadata(move, frames):
    """Contacts, effect events, platform track and gaze, all in world metres."""
    r = lambda v: [round(float(x), 4) for x in v]
    ev = []
    for e in sorted(move.events, key=lambda e: e['frame']):
        P = frames[e['frame'] - 1]['P']
        at = (P['middle_01_' + e['hand']] if 'hand' in e else P['ball_' + e['foot']] if 'foot' in e
              else (P['middle_01_l'] + P['middle_01_r']) / 2)
        ev.append({**e, 'seconds': round((e['frame'] - 1) / 30, 4), 'position': r(at)})
    eyes = []
    for fr in frames:                                             # what is left for the eyes after the head turned
        H = fr['D']['Head']
        d = H.T @ (fr['gaze'] - (fr['P']['Head'] + H @ np.array([0, -.10, .115])))
        eyes.append([round(float(np.degrees(np.arctan2(d[0], -d[1]))), 2),
                     round(float(np.degrees(np.arctan2(d[2], np.hypot(d[0], d[1])))), 2)])
    return {'action': move.action, 'code': move.code, 'title': move.title, 'purpose': move.purpose, 'fps': 30,
            'mirrored': move.mirrored,
            'frames': [1, move.frames], 'units': 'world metres, +Z up, -Y forward, left = +X',
            'hero_frames': move.hero, 'events': ev, 'contacts': move.contacts(), 'platform': move.platform,
            'root_travel': r(np.subtract(frames[-1]['platform'][0], frames[0]['platform'][0])),
            'platform_track': [r(fr['platform'][0]) for fr in frames] if move.platform else None,
            'gaze_target': [r(fr['gaze']) for fr in frames], 'eye_yaw_pitch_deg': eyes}


def build(arm, only=None, mirrors=True, log=print):
    """Create the actions on arm. Returns [(action, metadata)]."""
    P0 = ws_rig.rest_world(arm)
    out = []
    for move in ws_moves.pick(ws_moves.library(mirrors), only):
        frames = ws_solver.solve_move(move, P0, ws_rig.PARENT)
        meta = metadata(move, frames)
        act = ws_rig.write_action(arm, move.action, [(f['D'], f['P']) for f in frames],
                                  [(e['name'], e['frame']) for e in meta['events']],
                                  {'ws_metadata': json.dumps(meta, separators=(',', ':'))})
        short = max(f['short'] for f in frames) * 1000
        log(f'  {act.name:38s} {move.frames:3d} frames, {len(act.fcurves)} curves, worst leg reach gap {short:.1f} mm')
        out.append((act, meta))
    return out


def prepare(args):
    """Find or create the rig and check it against the verified numbers."""
    if args.standin:
        for o in list(bpy.context.scene.objects):
            if o.type in ('MESH', 'CAMERA', 'LIGHT') and o.name in ('Cube', 'Camera', 'Light'):
                bpy.data.objects.remove(o)                        # factory start-up scene
        arm = standin.build()
    else:
        arm = ws_rig.find_armature(args.armature)
    bad = ws_rig.check_rig(arm)
    if bad:
        print('Rig differs from the verified Athlete V68:\n  - ' + '\n  - '.join(bad))
        if not args.allow_rig_differences:
            raise ws_rig.RigError('Stopped. Add --allow-rig-differences to build anyway.')
    else:
        print(f'Rig {arm.name!r} matches the verified Athlete V68 (65 bones, joints, scale, height).')
    return arm


def rig_options(p):
    p.add_argument('--standin', action='store_true')
    p.add_argument('--armature')
    names = [n for m in ws_moves.library() for n in (m.code, m.name)]
    p.add_argument('--only', nargs='+', metavar='MOVE', choices=sorted(set(names)), help='codes or names, e.g. W01 DodgeSpin')
    p.add_argument('--allow-rig-differences', action='store_true')


def script_args():
    return sys.argv[sys.argv.index('--') + 1:] if '--' in sys.argv else sys.argv[1:]


def main():
    p = argparse.ArgumentParser(prog='build_water_stone.py')
    rig_options(p)
    p.add_argument('--out', required=True)
    p.add_argument('--metadata')
    a = p.parse_args(script_args())
    out = os.path.abspath(a.out)
    if bpy.data.filepath and os.path.exists(out) and os.path.samefile(out, bpy.data.filepath):
        raise ws_rig.RigError('--out is the file that is open; choose a new name so the original stays untouched.')
    arm = prepare(a)
    before = ws_rig.fingerprint(arm)
    old = bpy.data.actions.keys()
    done = build(arm, set(a.only) if a.only else None)
    after = ws_rig.fingerprint(arm)
    changed = [k for k in before if before[k] != after.get(k)]
    if changed:
        raise ws_rig.RigError('Nothing saved: existing data changed: ' + ', '.join(changed))
    print(f'Existing data unchanged ({sum(not n.startswith(ws_rig.PREFIX) for n in old)} earlier actions).')
    os.makedirs(os.path.dirname(out), exist_ok=True)
    md = os.path.abspath(a.metadata or os.path.join(os.path.dirname(out), 'metadata'))
    os.makedirs(md, exist_ok=True)
    for act, meta in done:
        with open(os.path.join(md, act.name + '.json'), 'w') as f:
            f.write('{\n' + ',\n'.join(f' {json.dumps(k)}: ' + (
                '[\n  ' + ',\n  '.join(json.dumps(e) for e in v) + '\n ]' if k == 'events' else json.dumps(v))
                for k, v in meta.items()) + '\n}\n')
    bpy.ops.wm.save_as_mainfile(filepath=out, copy=True)
    print(f'Saved {len(done)} actions to {out}\nMetadata in {md}')


def finish(fn):
    """Run fn; without a window, leave with an exit code, because blender -b reports success even after a crash."""
    code = 0
    try:
        fn()
    except (ws_rig.RigError, OSError) as e:
        print('ERROR:', e)
        code = 2
    except SystemExit as e:                                       # argparse: wrong or missing options, or --help
        code = e.code if isinstance(e.code, int) else 0
    except Exception:
        traceback.print_exc()
        code = 2
    sys.stdout.flush()
    sys.stderr.flush()
    if bpy.app.background:
        os._exit(code)


if __name__ == '__main__':
    finish(main)
