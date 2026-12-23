"""Do the files arrive in Blender as they should?

  blender -b --factory-startup -P bending/source/qa/in_blender.py -- [FILE.glb ...]        (no files: fighters, gear, packs and the one-file version)

Checks what an animator relies on: 65 bones and the 13 that carry cloth, +Z up, the fighter looks along -Y with the left hand on +X, soles on the floor, 30 fps, every clip
an action with its exact name (plus Blender's own ending "_Armature") and length, and every part of the fighter bound to the skeleton. Exit code 1 if anything is wrong.
"""
import json
import os
import sys

import bpy

HERE = os.path.dirname(os.path.abspath(__file__))
HOME = os.environ.get('FORGE_BENDING', os.path.abspath(os.path.join(HERE, '..', '..')))


def plain(action, rig):
    """The name of the clip: Blender hangs the name of the object behind it."""
    return action.name.removesuffix('_' + rig.name)


def look(path, manifest):
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    scene.render.fps = 30
    bpy.ops.import_scene.gltf(filepath=path)
    bad, name = [], os.path.relpath(path, HOME)
    rigs = [o for o in scene.objects if o.type == 'ARMATURE']
    if len(rigs) != 1:
        return [f'{name}: {len(rigs)} skeletons instead of 1'], ''
    rig = rigs[0]
    if len(rig.data.bones) != 65 + len(manifest['rig']['cloth_bones']):
        bad.append(f"{len(rig.data.bones)} bones instead of 65 + {len(manifest['rig']['cloth_bones'])}")
    clips = {**manifest['clips'], **manifest['extra_clips']}
    clips |= {a: c for c in list(clips.values()) for a in c.get('aliases', [])}
    want = None
    for p in manifest['packs'].values():
        if name == p['file']:
            want = p['clips']
    if name.startswith('game'):
        want = list(clips)
    if want:
        have = {plain(a, rig) for a in bpy.data.actions}
        if have != set(want):
            bad.append(f'actions missing: {sorted(set(want) - have)[:4]}, not expected: {sorted(have - set(want))[:4]}')
        for a in bpy.data.actions:
            n = clips.get(plain(a, rig), {}).get('frames')
            first, last = a.frame_range
            if n and abs((last - first) - (n - 1)) > .01:
                bad.append(f'{a.name} is {last - first + 1:.2f} frames long instead of {n}')
    meshes = [o for o in scene.objects if o.type == 'MESH' and any(m.type == 'ARMATURE' for m in o.modifiers)]      # (Blender adds a ball as bone shape)
    note = f'{len(bpy.data.actions)} actions'
    if name.startswith('fighters') or name.endswith('V68.glb'):
        if not meshes:
            bad.append('no part hangs on the skeleton')
        rig.animation_data_clear()
        for b in rig.pose.bones:
            b.matrix_basis.identity()
        bpy.context.view_layer.update()
        at = lambda b: rig.matrix_world @ rig.pose.bones[b].head
        graph = bpy.context.evaluated_depsgraph_get()
        low, high = 9., -9.
        for o in meshes:
            e = o.evaluated_get(graph)
            z = [(e.matrix_world @ v.co).z for v in e.data.vertices]
            low, high = min(low, *z), max(high, *z)
            loose = sum(not any(g.weight > 0 for g in v.groups) for v in o.data.vertices)
            if loose:
                bad.append(f'{o.name}: {loose} points hang on no bone')
        if not 1.5 < high - low < 2.2:
            bad.append(f'{high - low:.2f} m tall: +Z is not up, or the size is wrong')
        if abs(low) > .003:
            bad.append(f'the soles are {low * 1000:.0f} mm off the floor')
        if not (at('ball_l').y < at('foot_l').y and at('hand_l').x > .3 > at('hand_r').x):
            bad.append('does not look along -Y')
        note += f', {len(meshes)} parts, {high - low:.2f} m tall'
    return [f'{name}: {b}' for b in bad], f'ok    {name:30} {note}'


def main():
    args = sys.argv[sys.argv.index('--') + 1:] if '--' in sys.argv else []
    with open(os.path.join(HOME, 'animation-manifest.json')) as f:
        manifest = json.load(f)
    paths = args or [os.path.join(HOME, d, f) for d in ('fighters', 'gear', 'packs', 'game') for f in sorted(os.listdir(os.path.join(HOME, d))) if f.endswith('.glb')]
    wrong = [] if paths else ['no files']
    for p in paths:
        bad, line = look(p, manifest)
        print('\n'.join('WRONG ' + b for b in bad) if bad else line, flush=True)
        wrong += bad
    print('Blender:', 'everything arrives as it should' if not wrong else f'{len(wrong)} things are wrong')
    return 1 if wrong else 0


try:
    code = main()
except Exception as e:                                            # Blender would end with 0
    import traceback
    traceback.print_exc()
    code = 1
sys.stdout.flush()
os._exit(code)
