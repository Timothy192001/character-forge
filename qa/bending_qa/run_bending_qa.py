"""Motion and robe-clearance QA, plus the MP4 showcase, for the Water & Stone actions (headless Blender 4.3.2).

  blender -b Athlete_V68_WaterStone.blend -P qa/bending_qa/run_bending_qa.py -- --out qa_out --video

Actions missing from the file are built in memory first, so the plain V68 file works too. Without a V68 file:

  blender -b --factory-startup -P qa/bending_qa/run_bending_qa.py -- --standin --out qa_out --video

Writes report.json, report.md and (with --video) water_stone_showcase.mp4 into --out.
Exit code: 0 = everything passed, 1 = a check failed, 2 = could not run. The open .blend is never saved.
"""
import argparse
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
import qa_metrics                                                 # noqa: E402
import showcase                                                   # noqa: E402
import ws_moves                                                   # noqa: E402
import ws_rig                                                     # noqa: E402


def collect(arm, only=None, rebuild=False):
    """The actions already in the file, plus any that still have to be built."""
    moves = [m for m in ws_moves.library() if not only or m.code in only]
    have = {} if rebuild else {m.action: bpy.data.actions.get(m.action) for m in moves}
    have = {k: a for k, a in have.items() if a and 'ws_metadata' in a}
    todo = {m.code for m in moves if m.action not in have}
    built = {a.name: a for a, _ in builder.build(arm, todo)} if todo else {}
    out = []
    for m in moves:
        a = have.get(m.action) or built[m.action]
        out.append((a, json.loads(a['ws_metadata'])))
    return out, sorted(have)


def run(arm, actions, garments=None, log=print):
    meshes = qa_metrics.Meshes(arm, garments)
    rest_P = ws_rig.rest_world(arm)
    results = []
    with ws_rig.Playback(arm) as play:
        arm.data.pose_position = 'REST'
        bpy.context.view_layer.update()
        meshes.read_rest(bpy.context.evaluated_depsgraph_get(), rest_P['Head'])
        arm.data.pose_position = 'POSE'
        log(f'Body {meshes.body.name!r}, garments {[o.name for o in meshes.garments] or "none (bone envelope only)"}')
        for act, meta in actions:
            t = time.time()
            play.play(act)
            r = qa_metrics.measure(qa_metrics.capture(arm, meshes, play, meta), meta, meshes, rest_P)
            results.append(r)
            m = r['metrics']
            log(f"  {'PASS' if r['pass'] else 'FAIL'}  {r['title']:22s} slide {m['foot_slide_mm']['value']:5.1f} mm  "
                f"ground {m['ground_penetration_mm']['value']:4.1f} mm  joints {m['joint_violations']['value']:.0f}  "
                f"face {m['face_visible_pct']['value']:3.0f}%  hood {m['hood_margin_mm']['value']:4.0f} mm  "
                f"({time.time() - t:.0f} s)")
            for k, x in m.items():
                if x['gate'] and not x['pass']:
                    log(f"          {k} = {x['value']} (limit {x['rule']} {x['limit']})")
    return results


def markdown(results, head):
    keys = list(results[0]['metrics'])
    for r in results:
        keys += [k for k in r['metrics'] if k not in keys]
    ok = sum(r['pass'] for r in results)
    L = ['# Water & Stone motion and robe QA', '', f'**{ok} of {len(results)} actions pass.**', '',
         f"Rig: `{head['rig']}` ({head['rig_status']}). Blender {head['blender']}.", '']
    if head['standin']:
        L += ['> Measured on the stand-in body and preview robe, not on the Athlete V68 file. Run the same command on '
              'the V68 `.blend` for the final result.', '']
    L += ['| Check | Limit | ' + ' | '.join(r['title'] for r in results) + ' |',
          '|---|---|' + '---|' * len(results),
          '| **Result** | | ' + ' | '.join('**PASS**' if r['pass'] else '**FAIL**' for r in results) + ' |']
    for k in keys:
        row = []
        for r in results:
            x = r['metrics'].get(k)
            row.append('' if not x else f"{x['value']:g}" + ('' if x['pass'] else ' ❌' if x['gate'] else ' ⚠️'))
        x = next(r['metrics'][k] for r in results if k in r['metrics'])
        L.append(f"| {k}{'' if x['gate'] else ' (advisory)'} | {'≤' if x['rule'] == 'max' else '≥'} {x['limit']:g} {x['unit']} | "
                 + ' | '.join(row) + ' |')
    L += ['', '## What each check means', '']
    L += [f'- `{k}`: {v[4]}' for k, v in qa_metrics.LIMITS.items()]
    L += ['- `dodge_clearance_mm`: gap between the body and a chest-high shot at the dodge apex', '', '## Notes', '']
    for r in results:
        L += [f"**{r['title']}** (`{r['action']}`, {r['frames']} frames)", ''] + [f'- {n}' for n in r['notes']] + ['']
    return '\n'.join(L)


def main():
    p = argparse.ArgumentParser(prog='run_bending_qa.py')
    builder.rig_options(p)
    p.add_argument('--out', default='qa_out')
    p.add_argument('--garments', nargs='+', metavar='OBJECT', help='garment mesh names (default: found by name)')
    p.add_argument('--gate-garment', action='store_true', help='fail when the real garment check fails')
    p.add_argument('--rebuild', action='store_true', help='rebuild the actions even if the file has them')
    showcase.options(p)
    a = p.parse_args(builder.script_args())
    out = os.path.abspath(a.out)
    os.makedirs(out, exist_ok=True)
    arm = builder.prepare(a)
    if a.gate_garment:
        lim = qa_metrics.LIMITS['garment_exposure_pct']
        qa_metrics.LIMITS['garment_exposure_pct'] = (*lim[:3], True, lim[4])
    before = ws_rig.fingerprint(arm)
    actions, found = collect(arm, set(a.only) if a.only else None, a.rebuild)
    if not actions:
        raise ws_rig.RigError('No move matches --only.')
    print(f'{len(found)} actions read from the file, {len(actions) - len(found)} built in memory.')
    results = run(arm, actions, a.garments)
    diff = ws_rig.check_rig(arm)
    head = {'rig': arm.name, 'standin': arm.name.startswith('STANDIN_'), 'blender': bpy.app.version_string,
            'rig_status': 'matches the verified V68 numbers' if not diff else 'DIFFERS: ' + '; '.join(diff),
            'existing_data_unchanged': ws_rig.fingerprint(arm) == before, 'passed': all(r['pass'] for r in results)}
    with open(os.path.join(out, 'report.json'), 'w') as f:
        json.dump({**head, 'actions': results}, f, separators=(',', ':'))
    with open(os.path.join(out, 'report.md'), 'w') as f:
        f.write(markdown(results, head) + '\n')
    print(f'Report: {os.path.join(out, "report.md")}')
    if not head['existing_data_unchanged']:
        raise ws_rig.RigError('Existing animation or mesh data changed while testing.')
    if a.video or a.stills:
        showcase.make(arm, actions, results, a, out)
    return 0 if head['passed'] else 1


if __name__ == '__main__':
    try:
        code = main()
    except ws_rig.RigError as e:
        print('ERROR:', e)
        code = 2
    except Exception:
        import traceback
        traceback.print_exc()
        code = 2
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(code)                                                # blender -b would otherwise always return 0
