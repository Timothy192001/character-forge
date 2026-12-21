"""Deliverable 2: skin, eyes, brows, lashes, hair, cloth and leather materials, light rigs and render presets.

  blender -b V68.blend -P apply_lookdev.py -- --rig studio --map Robe=robe Belt=strap Boots=boot --save V68_look.blend --stills

--map gives the garment objects a material: robe, under, strap (stitched), belt, wrap, boot, hem.
"""
import os
import sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import kitcli


def main():
    p = kitcli.parser(__doc__)
    p.add_argument('--rig', choices=('studio', 'daylight'), default='studio')
    p.add_argument('--engine', choices=('cycles', 'eevee'), default='cycles')
    p.add_argument('--quality', choices=('draft', 'preview', 'final'), default='preview')
    p.add_argument('--map', nargs='*', default=[], metavar='OBJECT=MATERIAL')
    p.add_argument('--hem', nargs='*', default=[], metavar='OBJECT', help='add stitched hem bands along the open edges of these garments')
    p.add_argument('--keep-body-materials', action='store_true', help='make the materials but leave the body and eyes as they are')
    p.add_argument('--export-materials', action='store_true', help='use the glTF-safe versions of the materials (for a GLB export)')
    p.add_argument('--no-hair', action='store_true')
    p.add_argument('--stills', action='store_true', help='render full body, portrait and detail stills')
    p.add_argument('--res', default='1080x1350')
    p.add_argument('--threads', type=int, default=0)
    p.add_argument('--only', nargs='*', help='which stills: full portrait eyes hands belt')
    p.add_argument('--save')
    a = kitcli.args(p)
    arm = kitcli.open_rig(a)
    import bpy
    from v68kit import bake, contract, lighting as L, lookdev, moves
    before = contract.fingerprint(arm)
    mapping = dict(m.rsplit('=', 1) for m in a.map)
    lookdev.apply(arm, a.out, mapping, not a.keep_body_materials, not a.no_hair, a.stand_in)
    for n in a.hem:
        if n not in bpy.data.objects:
            raise SystemExit(f'--hem {n}: no such object')
        print('hem:', lookdev.hem(bpy.data.objects[n], arm))
    changed = [k for k, v in contract.fingerprint(arm).items() if before.get(k) != v]
    if changed:
        raise SystemExit('Existing data changed: ' + ', '.join(changed))
    if a.export_materials:
        print('glTF materials on; used as they are:', ', '.join(lookdev.use_export_materials()) or 'none')
    L.rig(a.rig)
    res = tuple(int(v) for v in a.res.split('x'))
    s = L.preset(a.engine.upper(), a.quality, res)
    if a.threads:
        s.render.threads_mode, s.render.threads = 'FIXED', a.threads
    print('GPU:', L.use_gpu() or 'none, using the processor')
    cam = L.camera('full')
    P = {b: arm.matrix_world @ arm.data.bones[b].head_local for b in contract.BONES}
    L.aim(cam, (0, 0, 1.02), 28, 4, 5.4)
    if a.save:
        kitcli.save(a.save, a)
    if a.stills:
        solver, scale = bake.solver_for(arm)
        guard = moves.e01().compile()
        act, J = bake.bake(arm, guard, solver, scale)
        H = J[0]['Head']
        shots = dict(full=('full', (J[0]['pelvis'][0], J[0]['pelvis'][1], 1.00), 30, 4, 5.4), portrait=('portrait', H + [0, -.03, .07], 20, 1, 1.75),
                     eyes=('portrait', H + [0, -.09, .105], 12, 0, .55), hands=('portrait', J[0]['hand_l'], 24, 8, 1.2),
                     belt=('portrait', J[0]['pelvis'] + [0, -.12, .06], 24, 6, 1.3))
        with bake.Preview(arm) as pv:
            pv.play(act)
            s.frame_set(1)
            for n, (lens, at, az, el, d) in shots.items():
                if a.only and n not in a.only:
                    continue
                cam.data.lens = L.LENS[lens]
                L.aim(cam, at, az, el, d)
                s.render.filepath = os.path.join(a.out, 'stills', f'{a.rig}_{a.engine}_{n}.png')
                bpy.ops.render.render(write_still=True)
                print('Still', s.render.filepath)


kitcli.run(main)
