"""Make the one GLB that the game loads: Athlete V68's skeleton, the hooded robe, plain glTF materials and all bending clips.

  blender -b Athlete_V68.blend -P game_ready/export_game_glb.py -- --out V68.glb

Without a V68 file, --standin makes the same file from the free test body in its test robe:

  blender -b --factory-startup -P game_ready/export_game_glb.py -- --standin --out game_ready/V68-preview.glb

The clips are always this project's newest versions, also when the .blend holds clips of the same names from an earlier day.

Options:  --clips-from-file   use the clips of the .blend where it has them
          --texture 1024    size of the pictures on robe and skin
          --armature NAME, --body NAME, --garments NAME NAME    if it does not find the right ones by itself
          --allow-rig-differences   continue although the rig differs from the verified V68 numbers
The .blend is only read: everything is made in memory, what was there is compared before and after, and the file is never
saved. Next to the GLB it writes NAME.clips.json, the list of clips with their lengths and effect frames. At the end the
finished file is played back and compared with Blender, frame by frame. Exit code: 0 = done, 2 = stopped (it prints why).
"""
import argparse
import json
import os
import sys
import tempfile
import time

sys.dont_write_bytecode = True                                    # leave no __pycache__ folders in the project
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
for _p in ('character-design/v68_bending', 'lookdev', 'qa/bending_qa', 'animations/water_stone', 'game_ready'):
    sys.path.insert(0, os.path.join(ROOT, _p))

import bpy                                                        # noqa: E402
import numpy as np                                                # noqa: E402

import game_clips                                                 # noqa: E402
import game_look                                                  # noqa: E402
import glb_pack                                                   # noqa: E402
import ws_rig                                                     # noqa: E402
from build_water_stone import finish, script_args                 # noqa: E402

CLOSE = .5                                                        # millimetres the finished file may differ from Blender


def open_character(a):
    """The armature of the open file, or of the test character. Stops when it is not the V68 skeleton."""
    if a.standin:
        import importlib.util
        for o in list(bpy.data.objects):
            bpy.data.objects.remove(o)                            # the start-up cube, camera and light
        spec = importlib.util.spec_from_file_location('lookdev_standin', os.path.join(ROOT, 'lookdev', 'standin.py'))
        standin = importlib.util.module_from_spec(spec)           # two folders have a standin.py; this one wears the robe
        spec.loader.exec_module(standin)
        standin.build(idle=False)
    arm = ws_rig.find_armature(a.armature)
    bad = ws_rig.check_rig(arm)
    if bad:
        print('The rig differs from the verified Athlete V68:\n  - ' + '\n  - '.join(bad))
        if not a.allow_rig_differences:
            raise ws_rig.RigError('Stopped. Add --allow-rig-differences to export anyway.')
    return arm


def named(name):
    """The object that the user named on the command line."""
    if name not in bpy.data.objects:
        meshes = ', '.join(o.name for o in bpy.data.objects if o.type == 'MESH')
        raise ws_rig.RigError(f'The file has no object called "{name}". It has these meshes: {meshes}')
    return bpy.data.objects[name]


class Stage:
    """A scene of its own with nothing but the armature in it, so that clips play fast and the user's scene stays as it is."""

    def __init__(self, arm):
        self.arm = arm

    def __enter__(self):
        self.scene = bpy.data.scenes.new('game_ready')
        self.scene.collection.objects.link(self.arm)
        self.player = ws_rig.Playback(self.arm)
        self.player.__enter__()
        return self

    def poses(self, action, frames):
        """Every bone's matrix in the armature, frame by frame."""
        self.player.play(action)
        for f in range(1, frames + 1):
            self.scene.frame_set(f)
            pose = self.arm.evaluated_get(self.scene.view_layers[0].depsgraph).pose.bones
            yield {b: pose[b].matrix.copy() for b in ws_rig.BONES}

    def __exit__(self, *exc):
        self.player.__exit__(*exc)
        bpy.data.scenes.remove(self.scene)


class Aside:
    """Moves the file's own clips of these names out of the way for a while, so that new ones can be built."""

    def __init__(self, names):
        self.old = {n: bpy.data.actions[n] for n in names if n in bpy.data.actions}

    def __enter__(self):
        for i, a in enumerate(self.old.values()):
            a.name = f'aside {i}'
        return self

    def compare(self, stage, clips):
        """Say which of the file's clips move differently from the ones that go into the GLB."""
        for name, a in self.old.items():
            new = next((c for c in clips if c.action.name == name), None)
            if new:
                heads = [np.array([[p[b].translation for b in ws_rig.BONES] for p in stage.poses(x, new.frames)]) for x in (a, new.action)]
                mm = np.linalg.norm(heads[0] - heads[1], axis=2).max() * 1000
                if mm > 1:
                    print(f'[game] {name} in the .blend is another version, up to {mm:.0f} mm apart. The GLB has the newest one.')

    def __exit__(self, *exc):
        for name, a in self.old.items():
            if name in bpy.data.actions:
                bpy.data.actions[name].name = 'new ' + name
            a.name = name


def track(stage, clip):
    """One clip as glTF wants it: rotation (x y z w) and position of every bone against its parent, on every frame."""
    rot = {b: np.zeros((clip.frames, 4)) for b in ws_rig.BONES}
    loc = {b: np.zeros((clip.frames, 3)) for b in ws_rig.BONES}
    for i, pose in enumerate(stage.poses(clip.action, clip.frames)):
        for b, p in ws_rig.PARENT.items():
            t, q, s = (pose[p].inverted() @ pose[b] if p else UP @ pose[b]).decompose()
            if max(abs(v - 1) for v in s) > 1e-3:
                raise ws_rig.RigError(f'{clip.name} changes the size of {b} on frame {i + 1}; the game cannot show that.')
            rot[b][i], loc[b][i] = (q.x, q.y, q.z, q.w), t
    return dict(name=clip.name, rotation=rot, translation=loc, extras=dict(frames=clip.frames, fps=ws_rig.FPS, events=events(clip)))


UP = ws_rig.Matrix(((1, 0, 0, 0), (0, 0, 1, 0), (0, -1, 0, 0), (0, 0, 0, 1)))       # Blender's up (Z) to glTF's up (Y)


def events(clip):
    return {str(f): n for f, n in sorted(clip.events.items())}


def export_model(arm, meshes, path):
    """Skeleton in its rest pose, the dressed character and its materials, written by Blender's own glTF exporter."""
    scene = bpy.data.scenes.new('game_ready')
    for o in (arm, *meshes):
        scene.collection.objects.link(o)
    before = arm.data.pose_position
    arm.data.pose_position = 'REST'
    layer = scene.view_layers[0]
    for o in (arm, *meshes):
        o.select_set(True, view_layer=layer)
    try:
        with bpy.context.temp_override(scene=scene, view_layer=layer):
            bpy.ops.export_scene.gltf(filepath=path, export_format='GLB', use_active_scene=True, use_selection=True,
                                      export_yup=True, export_animations=False, export_skins=True, export_all_influences=False, export_morph=False,
                                      export_def_bones=False, export_rest_position_armature=True, export_apply=False,
                                      export_tangents=False, export_extras=False, export_cameras=False, export_lights=False,
                                      export_image_format='AUTO')
    finally:
        arm.data.pose_position = before
        bpy.data.scenes.remove(scene)


def compare(arm, meshes, stage, clips, glb):
    """Largest difference in millimetres between Blender and the finished file: joints on every frame, skin on a few."""
    order = [next(i for i, n in enumerate(glb.j['nodes']) if n.get('name') == b) for b in ws_rig.BONES]
    to_y = np.array(UP @ arm.matrix_world)
    rest = {b: np.linalg.inv(np.array(arm.data.bones[b].matrix_local)) for b in ws_rig.BONES}
    joints = skin = 0.
    for c in clips:
        world = glb_pack.play(glb, c.name)
        if len(world) != c.frames:
            raise ws_rig.RigError(f'{c.name} has {len(world)} frames in the file instead of {c.frames}.')
        for i, pose in enumerate(stage.poses(c.action, c.frames)):
            want = {b: to_y @ np.array(pose[b]) for b in ws_rig.BONES}
            joints = max(joints, np.linalg.norm(np.array([want[b][:3, 3] for b in ws_rig.BONES]) - world[i, order, :3, 3], axis=1).max())
            if i + 1 in {1, c.frames, *c.events}:
                move = {b: want[b] @ rest[b] for b in ws_rig.BONES}
                skin = max(skin, far(np.vstack([deformed(o, arm, move) for o in meshes]), glb_pack.skinned(glb, world[i])))
    return joints * 1000, skin * 1000


def deformed(o, arm, move):
    """Points of a mesh in the pose, worked out from its weights."""
    me = o.data
    co = np.empty(len(me.vertices) * 3, np.float32)
    me.vertices.foreach_get('co', co)
    to_arm = np.array(arm.matrix_world.inverted() @ o.matrix_world)
    p = np.c_[co.reshape(-1, 3), np.ones(len(me.vertices))] @ to_arm.T
    names = {g.index: g.name for g in o.vertex_groups}
    out, total = np.zeros((len(p), 3)), np.zeros(len(p))
    rows = [(v.index, names[g.group], g.weight) for v in me.vertices for g in v.groups if names[g.group] in move and g.weight > 0]
    for b in {r[1] for r in rows}:
        i = np.array([r[0] for r in rows if r[1] == b])
        w = np.array([r[2] for r in rows if r[1] == b])
        np.add.at(out, i, (p[i] @ move[b].T)[:, :3] * w[:, None])
        np.add.at(total, i, w)
    return out / total[:, None]


def far(a, b):
    """The file has every point of a, some of them several times: distance from each point of b to the nearest of a."""
    from mathutils.kdtree import KDTree
    tree = KDTree(len(a))
    for i, p in enumerate(a):
        tree.insert(p, i)
    tree.balance()
    return max(tree.find(p)[2] for p in b)


def table(clips, args, glb, path):
    """The list of clips, for people and programs."""
    rows = [dict(name=c.name, frames=c.frames, seconds=round((c.frames - 1) / ws_rig.FPS, 4), needed_by_game=c.for_game,
                 effect_frames=events(c), motion_from=c.source) for c in clips]
    d = dict(file=os.path.basename(args.out), character='test body in its test robe' if args.standin else os.path.basename(bpy.data.filepath),
             fps=ws_rig.FPS, first_frame=1, clips=rows)
    with open(path, 'w') as f:
        f.write(json.dumps(d, indent=1, ensure_ascii=False) + '\n')


def main():
    p = argparse.ArgumentParser(prog='export_game_glb.py')
    p.add_argument('--out', required=True)
    p.add_argument('--standin', action='store_true')
    p.add_argument('--texture', type=int, default=1024)
    p.add_argument('--armature')
    p.add_argument('--body')
    p.add_argument('--garments', nargs='+')
    p.add_argument('--clips-from-file', action='store_true')
    p.add_argument('--allow-rig-differences', action='store_true')
    a = p.parse_args(script_args())
    a.out = os.path.abspath(a.out)
    if not a.out.lower().endswith('.glb'):
        raise ws_rig.RigError('--out must end in .glb')
    start = time.time()
    arm = open_character(a)
    body = named(a.body) if a.body else None
    garments = [named(n) for n in a.garments] if a.garments else None
    before = ws_rig.fingerprint(arm)
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp, Aside([] if a.clips_from_file else game_clips.NAMES) as aside:
        clips = game_clips.collect(arm)
        # after the clips: their poses tell it which cloth and skin can ever be seen
        meshes = game_look.dress(arm, body, garments, a.texture)
        raw = os.path.join(tmp, 'model.glb')
        export_model(arm, meshes, raw)
        with Stage(arm) as stage:
            aside.compare(stage, clips)
            glb = glb_pack.pack(raw, a.out, [track(stage, c) for c in clips])
            joints, skin = compare(arm, meshes, stage, clips, glb)
    after = ws_rig.fingerprint(arm)
    changed = [k for k in before if before[k] != after.get(k)]
    if changed:
        raise ws_rig.RigError('Existing data changed in memory: ' + ', '.join(changed) + '. The file on disk is untouched.')
    if max(joints, skin) > CLOSE:
        raise ws_rig.RigError(f'The GLB does not move like Blender: joints differ by {joints:.2f} mm, skin by {skin:.2f} mm.')
    table(clips, a, glb, os.path.splitext(a.out)[0] + '.clips.json')
    print(f'\nMoves like Blender: joints within {joints:.2f} mm, skin within {skin:.2f} mm.')
    print(f'{len(clips)} clips, {os.path.getsize(a.out) / 1e6:.2f} MB, {time.time() - start:.0f} s: {a.out}')


if __name__ == '__main__':
    finish(main)
