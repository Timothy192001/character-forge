"""--save-rig: writes a .blend copy in which the clips play one after another in front of the showcase cameras.

The copy gets one extra scene. In it a twin of the character (same mesh and bone data) plays every clip once per view;
markers switch the cameras. The original character, its actions and its NLA stay as they are, also in the copy.
"""
import math
import os

import bpy

import qa_cameras as cams
import ws_rig
from qa_stage import Stage, aim, mat

HOLD = 15                                                         # frames to rest on the last pose


def check_path(path):
    path = os.path.abspath(path)
    if not path.endswith('.blend'):
        raise ws_rig.RigError('--save-rig needs a file name that ends in .blend')
    if bpy.data.filepath and os.path.exists(path) and os.path.samefile(path, bpy.data.filepath):
        raise ws_rig.RigError('--save-rig is the file that is open; choose a new name so the original stays untouched.')
    return path


def twin(arm, scene):
    """Copies of the armature and its meshes that share all data but can play their own animation."""
    new = {o: o.copy() for o in [arm] + ws_rig.deform_meshes(arm)}
    for old, o in new.items():
        o.name = 'Showcase_' + old.name
        scene.collection.objects.link(o)
        if o.parent in new:
            o.parent = new[o.parent]
        for owner in [*o.modifiers, *o.constraints, *(c for p in (o.pose.bones if o.pose else ()) for c in p.constraints)]:
            for p in owner.bl_rna.properties:
                if p.type == 'POINTER' and not p.is_readonly and getattr(owner, p.identifier) in new:
                    setattr(owner, p.identifier, new[getattr(owner, p.identifier)])
    a = new[arm]
    ad = a.animation_data or a.animation_data_create()
    ad.action = None
    for t in list(ad.nla_tracks):
        ad.nla_tracks.remove(t)
    ad.use_nla = True
    return a, list(new.values())


def platform(st, who):
    """A plain disc on the root bone, so that nobody stands on thin air in the clips with a moving platform."""
    n = 28
    ring = [(math.cos(2 * math.pi * i / n) * .62, math.sin(2 * math.pi * i / n) * .62) for i in range(n)]
    verts = [(x, y, z) for z in (-.003, -.10) for x, y in ring]
    faces = [tuple(range(n)), tuple(range(2 * n - 1, n - 1, -1))] + [(i, n + i, n + (i + 1) % n, (i + 1) % n) for i in range(n)]
    o = st.mesh('Platform', verts, faces, mat('Platform', (.30, .27, .24), .9))
    o.vertex_groups.new(name='root').add(list(range(2 * n)), 1., 'REPLACE')
    o.modifiers.new('Armature', 'ARMATURE').object = who
    return o


def save(arm, actions, args, views, camera_targets):
    path = check_path(args.save_rig)
    st = Stage(arm, args, character=False)
    sc, extra = st.scene, []
    old = bpy.context.window.scene
    shots = []
    with ws_rig.Playback(arm) as play:                            # read the camera paths from the original
        for act, meta in actions:
            play.play(act)
            shots.append((act, meta, camera_targets(arm, play, meta)))
    try:
        sc.name = 'Bending showcase'
        sc.render.engine = 'BLENDER_EEVEE_NEXT'                   # plays and renders quickly on a computer with a screen
        sc.render.resolution_x, sc.render.resolution_y = cams.W, cams.H
        who, extra = twin(arm, sc)
        track = who.animation_data.nla_tracks.new()
        track.name = 'Bending showcase'
        disc, cameras = platform(st, who), {}
        for v in views:
            cam = cameras[v] = st.obj('Camera ' + cams.NAMES[v], bpy.data.cameras.new('WSQA_' + v))
            st.lens(cam.data, cams.VIEWS[v][3])
        t = 1
        for act, meta, target in shots:
            n, first = meta['frames'][1], meta.get('first_frame', 1)
            disc.hide_viewport = disc.hide_render = not meta['platform']
            for channel in ('hide_viewport', 'hide_render'):
                disc.keyframe_insert(channel, frame=t)
            for v in views:
                s = track.strips.new(act.name, t, act)
                s.action_frame_start, s.action_frame_end = first, first + n - 1
                s.extrapolation = 'HOLD_FORWARD' if t > 1 else 'HOLD'
                for i, f in enumerate(target[v]):
                    aim(cameras[v], f, cams.place(v, f)[0])
                    for channel in ('location', 'rotation_euler'):
                        cameras[v].keyframe_insert(channel, frame=t + i)
                sc.timeline_markers.new(f"{meta['title']}, {cams.NAMES[v]}", frame=t).camera = cameras[v]
                for e in meta['events']:
                    sc.timeline_markers.new(e['name'], frame=t + e['frame'] - 1)
                t += n + HOLD
        sc.camera = cameras[views[0]]
        sc.frame_start, sc.frame_end = 1, t - 1
        bpy.context.window.scene = sc
        sc.frame_set(1)
        for area in bpy.context.window.screen.areas:
            if area.type == 'VIEW_3D':
                area.spaces.active.region_3d.view_perspective = 'CAMERA'
        os.makedirs(os.path.dirname(path), exist_ok=True)
        bpy.ops.wm.save_as_mainfile(filepath=path, copy=True)
    finally:
        bpy.context.window.scene = old
        for o in extra:
            acts = o.animation_data
            if acts and o.type == 'ARMATURE':
                o.animation_data_clear()
            bpy.data.objects.remove(o)
        for o in st.made:
            if o.animation_data and o.animation_data.action:
                bpy.data.actions.remove(o.animation_data.action)
        st.close()
    print(f'Playable rig: {path} ({t - 1} frames, {len(shots)} clips x {len(views)} cameras). Open it and press the space bar.')
    return path
