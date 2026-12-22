"""Deliverable 3: build the actions, check them, and render the labelled demo reel.

  blender -b V68.blend -P run_all.py --                    everything
  blender -b V68.blend -P run_all.py -- --no-reel          build and checks only
  blender -b -P run_all.py -- --stand-in                   without the V68 file

Writes <out>/qa_report.md, qa_report.json, metadata/, V68_bending_working.blend and V68_bending_reel.mp4.
Exit code 0 = all checks passed. Run it again after an interruption and the reel continues where it stopped; after a
change to one move, only the pictures of that move are rendered again.
"""
import json
import os
import subprocess
import sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import kitcli


def main():
    p = kitcli.parser(__doc__)
    p.add_argument('--no-reel', action='store_true')
    p.add_argument('--only', nargs='*', metavar='MOVE', help='build and check only these move ids (no reel)')
    p.add_argument('--no-mesh', action='store_true', help='skip the skin-versus-ground check')
    p.add_argument('--lookdev', action='store_true', help='also apply the look-dev materials to the V68 body for the reel (always on for the stand-in)')
    p.add_argument('--map', nargs='*', default=[], metavar='OBJECT=MATERIAL')
    p.add_argument('--engine', choices=('cycles', 'eevee'), default='cycles')
    p.add_argument('--quality', choices=('draft', 'preview', 'final'), default='draft')
    p.add_argument('--res', default='960x540')
    p.add_argument('--rig', choices=('studio', 'daylight'), default='studio')
    p.add_argument('--jobs', type=int, default=0, help='render processes side by side (default: 1 with a graphics card, else half the processor cores, at most 4)')
    p.add_argument('--step', type=int, default=1, help='render every Nth frame, for a quick look')
    p.add_argument('--moves', nargs='*', help='only these move ids in the reel')
    p.add_argument('--fresh', action='store_true', help='render every reel picture again')
    p.add_argument('--shard', help=argparse_hidden())
    a = kitcli.args(p)
    if a.shard:
        return shard(a)
    arm = kitcli.open_rig(a)
    import bpy
    import numpy as np
    from v68kit import bake, contract, lighting, lookdev, qa, reel
    meta = os.path.join(a.out, 'metadata')
    before = contract.fingerprint(arm)
    print('Building actions')
    built = bake.build_all(arm, meta, a.only)
    if not built:
        raise SystemExit('No move matches --only.')
    print('Checking')
    rep = qa.run(arm, meta, a.out, not a.no_mesh)
    after = contract.fingerprint(arm)
    changed = [k for k in before if before[k] != after.get(k)]
    rep['untouched'] = dict(ok=not changed, items=len(before), changed=changed)
    rep['passed'] = rep['passed'] and not changed
    qa.write(rep, a.out)
    print('QA', 'PASSED' if rep['passed'] else 'FAILED', '-', os.path.join(a.out, 'qa_report.md'))
    if a.no_reel or a.only:
        return 0 if rep['passed'] else 1
    if a.stand_in or a.lookdev or a.map:
        print('Look-dev')
        lookdev.apply(arm, a.out, dict(m.rsplit('=', 1) for m in a.map), True, True, a.stand_in)
    work = os.path.join(a.out, 'V68_bending_working.blend')
    np.savez_compressed(os.path.join(a.out, 'joints.npz'), **{m.id: np.array([[j[b] for b in contract.BONES] for j in J]) for m, _, J in built})
    kitcli.save(work, a)
    frames = os.path.join(a.out, 'reel_frames')
    os.makedirs(frames, exist_ok=True)
    src = a.stand_in or [bpy.data.filepath, os.path.getsize(bpy.data.filepath), int(os.path.getmtime(bpy.data.filepath))]
    stamp = reel.stamps(built, [a.engine, a.quality, a.res, a.rig, a.lookdev, a.map, src, bpy.app.version_string])
    reel.prune(frames, {} if a.fresh else stamp)
    with open(os.path.join(a.out, 'reel_plan.json'), 'w') as f:
        json.dump(stamp, f, indent=1)
    if not a.jobs:
        a.jobs = 1 if a.engine == 'eevee' or lighting.use_gpu() else min(4, max(1, (os.cpu_count() or 2) // 2))
    here = os.path.abspath(__file__)
    exe = bpy.app.binary_path
    base = [exe, '-b', work, '--python-exit-code', '1', '-P', here, '--'] if exe else [sys.executable, here, '--blend', work]
    opts = ['--out', a.out, '--engine', a.engine, '--quality', a.quality, '--res', a.res, '--rig', a.rig, '--step', str(a.step),
            '--jobs', str(a.jobs), '--armature', arm.name] + (['--moves', *a.moves] if a.moves else [])
    print(f'Rendering the reel with {a.jobs} process(es); frames go to {frames}', flush=True)
    logs = [open(os.path.join(a.out, f'reel_{i}.log'), 'w') for i in range(a.jobs)]
    ps = [subprocess.Popen(base + ['--shard', f'{i}/{a.jobs}'] + opts, stdout=logs[i], stderr=subprocess.STDOUT) for i in range(a.jobs)]
    bad = [i for i, q in enumerate(ps) if q.wait()]
    if bad:
        raise SystemExit('A render process stopped early; see ' + ', '.join(f'reel_{i}.log' for i in bad) + '. Running again continues from there.')
    lib = {m.id: m for m, _, _ in built}
    out = reel.encode(reel.plan(lib, a.moves, a.step), frames, stamp, lib, os.path.join(a.out, 'V68_bending_reel.mp4'), size(a), max(1, round(30 / a.step)))
    print('Reel', out)
    return 0 if rep['passed'] else 1


def argparse_hidden():
    import argparse
    return argparse.SUPPRESS


def size(a):
    return tuple(int(v) for v in a.res.lower().split('x'))


def shard(a):
    """Render one part of the reel (started by main)."""
    import bpy
    import numpy as np
    arm = kitcli.open_rig(a)
    from v68kit import contract, lighting, moves, reel
    J = np.load(os.path.join(a.out, 'joints.npz'))
    built = [(m, bpy.data.actions[m.action], [dict(zip(contract.BONES, f)) for f in J[m.id]]) for m in moves.library()]
    if a.engine == 'cycles':
        lighting.use_gpu()
    with open(os.path.join(a.out, 'reel_plan.json')) as f:
        stamp = json.load(f)
    i, n = map(int, a.shard.split('/'))
    threads = 0 if n == 1 else max(1, (os.cpu_count() or 4) // n)
    reel.render(arm, built, os.path.join(a.out, 'reel_frames'), reel.plan({m.id: m for m, _, _ in built}, a.moves, a.step), stamp,
                a.engine.upper(), a.quality, size(a), (i, n), threads, a.rig)
    return 0


kitcli.run(main)
