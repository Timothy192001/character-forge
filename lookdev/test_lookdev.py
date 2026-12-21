"""Self-test of the look-dev kit on the CC0 stand-in. Run one case or all:

    blender -b -P lookdev/test_lookdev.py -- merged separate noeyes nohood

merged    eyes are part of the Body mesh, one grey material, gaze / brow shape keys   (the hardest layout)
separate  eyes are their own object with their own gaze key
noeyes    no eyeballs at all; new ones are placed from the V68 landmarks
nohood    no robe: strap, belt and wraps are fitted to the bare body; hair as cards
"""
import argparse
import os
import sys

import bpy
import numpy as np
from bpy_extras.object_utils import world_to_camera_view as wv
from mathutils import Quaternion

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import apply_all  # noqa: E402
import common as C  # noqa: E402
import lighting_turntable as T  # noqa: E402
import standin  # noqa: E402

fails, TRUE_EYE = [], [None, None]


def check(ok, what):
    print(('  ok    ' if ok else '  FAIL  ') + what, flush=True)
    if not ok:
        fails.append(what)


def posed(o):
    dg = bpy.context.evaluated_depsgraph_get()
    e = o.evaluated_get(dg)
    m = e.to_mesh()
    a = np.empty(len(m.vertices) * 3, np.float32)
    m.vertices.foreach_get('co', a)
    w = np.array(e.matrix_world)
    a = a.reshape(-1, 3) @ w[:3, :3].T + w[:3, 3]
    e.to_mesh_clear()
    return a


def looks(o):
    return [(s.link, s.material.name if s.material else None) for s in o.material_slots]


def run(case):
    print(f'\n== {case}', flush=True)
    arm, body = standin.build(separate_eyes=case == 'separate', robe=case != 'nohood')
    if case == 'noeyes':
        ch = C.find_character()
        idx = np.concatenate([i for _, i in C.landmarks(ch)['eye_src']])
        TRUE_EYE[:] = C.landmarks(ch)['eyes'][0]
        import bmesh
        bm = bmesh.new()
        bm.from_mesh(body.data)
        bm.verts.ensure_lookup_table()
        bmesh.ops.delete(bm, geom=[bm.verts[i] for i in idx], context='VERTS')
        bm.to_mesh(body.data)
        bm.free()
    p = argparse.ArgumentParser()
    apply_all.add_arguments(p)
    a = p.parse_args(['--hair', 'cards'] if case == 'nohood' else [])
    ch = C.find_character()
    originals = [body] + ch.garments + ch.extras
    before = C.fingerprint(ch)
    was = {o.name: (looks(o), [q.material_index for q in o.data.polygons], sorted(x.name for x in o.data.attributes))
           for o in originals}
    count = {k: len(getattr(bpy.data, k)) for k in ('objects', 'meshes', 'materials')}
    apply_all.apply(a)
    first = sorted(o.name for o in bpy.data.objects)
    ch = apply_all.apply(a)                                         # a second run must replace, not duplicate
    check(first == sorted(o.name for o in bpy.data.objects), 'running twice gives the same objects')
    check(not [m for m in bpy.data.materials if m.name.startswith('LDK_') and m.name[-4:-3] == '.'], 'no duplicate materials')
    want = ['LDK_Eye_L', 'LDK_Eye_R', 'LDK_Tear_L', 'LDK_Lashes_L', 'LDK_Lashes_R', 'LDK_Brows_L', 'LDK_Brows_R', 'LDK_Hair',
            'LDK_Strap', 'LDK_Strap_Buckle', 'LDK_Wraps'] + (['LDK_Belt'] if case == 'nohood' else [])
    check(all(n in bpy.data.objects for n in want), f'all {len(want)} expected parts exist')
    check(('LDK_Belt' in bpy.data.objects) == (case == 'nohood'), 'belt is added only when the robe has none')

    # weights: at most four per vertex, adding up to one, on real bones
    bad = 0
    for o in bpy.data.objects:
        if o.name.startswith('LDK_') and o.type == 'MESH' and o.vertex_groups:
            w = [[g.weight for g in v.groups] for v in o.data.vertices]
            bad += sum(1 for x in w if not x or len(x) > 4 or abs(sum(x) - 1) > 1e-3)
            bad += sum(1 for g in o.vertex_groups if g.name not in arm.data.bones)
    check(bad == 0, 'new parts: 1 to 4 weights per point, normalised, valid bones')

    # expressions and gaze
    sk = body.data.shape_keys.key_blocks
    bpy.context.view_layer.update()
    b0, k0 = posed(bpy.data.objects['LDK_Brows_L']), posed(body)
    sk['BrowsUp'].value = 1
    bpy.context.view_layer.update()
    up, skin = posed(bpy.data.objects['LDK_Brows_L']) - b0, posed(body) - k0
    check(.002 < np.linalg.norm(up, axis=1).max() <= np.linalg.norm(skin, axis=1).max() * 1.02,
          f'brow hairs rise with the brow ({np.linalg.norm(up, axis=1).max() * 1000:.1f} mm)')
    sk['BrowsUp'].value = 0
    if case == 'noeyes':
        c, r = C.landmarks(ch)['eyes'][0]
        off = np.abs(c - TRUE_EYE[0]) * 1000                        # against the eyeball that was deleted
        # Height uses V68's landmark (1.6964), which is 2.2 mm below this stand-in's own eyes (1.6986).
        check(off[0] < 1 and off[1] < 1.5 and off[2] < 3 and abs(r - TRUE_EYE[1]) < .0005,
              f'eyes rebuilt from the lids: side {off[0]:.1f}, depth {off[1]:.1f}, height {off[2]:.1f} mm off')
    else:
        src, idx = C.landmarks(ch)['eye_src'][0]
        key = src.data.shape_keys.key_blocks['GazeLeft']
        eye = bpy.data.objects['LDK_Eye_L']
        mid = eye.data.attributes['LDK_eye'].data
        cen = min(range(len(mid)), key=lambda i: abs(mid[i].vector[0]) + abs(mid[i].vector[1])
                  - (1 if eye.data.vertices[i].co.y < C.landmarks(ch)['eye'][1] else 0))
        bpy.context.view_layer.update()
        e0, s0 = posed(eye), posed(src)[idx]
        lash_at = posed(bpy.data.objects['LDK_Lashes_L'])
        key.value = 1
        bpy.context.view_layer.update()
        e1, s1 = posed(eye), posed(src)[idx]
        # the same rotation, measured on the original eyeball, applied to the new one
        u, _, vt = np.linalg.svd((s0 - s0.mean(0)).T @ (s1 - s1.mean(0)))
        R = vt.T @ u.T
        err = np.linalg.norm((e0 - s0.mean(0)) @ R.T + s1.mean(0) - e1, axis=1).max() * 1000
        move = np.linalg.norm(e1[cen] - e0[cen]) * 1000
        check(np.abs(posed(bpy.data.objects['LDK_Lashes_L']) - lash_at).max() < 2e-4, 'lashes stay put when the eye looks sideways')
        check(move > 3 and err < .4, f'gaze: iris travels {move:.1f} mm, stays within {err:.2f} mm of the original eyeball')
        key.value = 0

    # the head turns: hair, lashes and eyes must stay on it
    bpy.context.view_layer.update()
    parts = [n for n in ('LDK_Lashes_L', 'LDK_Brows_L') if n in bpy.data.objects]
    kd = C.KDTree(len(body.data.vertices))

    def ride():
        """Where each part sits relative to the skin next to it."""
        B, out = posed(body), {}
        for n in parts:
            Q = posed(bpy.data.objects[n])
            if n not in near:
                near[n] = np.array([kd.find(q)[1] for q in Q[::23]])
            out[n] = np.linalg.norm(Q[::23] - B[near[n]], axis=1)
        return out
    balls = {i for o, ids in C.landmarks(ch)['eye_src'] if o == body for i in ids}
    for i, q in enumerate(posed(body)):
        if i not in balls:
            kd.insert(q, i)
    kd.balance()
    near = {}
    r0 = ride()
    ball = C.landmarks(ch)['eye_src'][0] if C.landmarks(ch)['eye_src'] else None
    gap = lambda: posed(bpy.data.objects['LDK_Eye_L']).mean(0) - posed(ball[0])[ball[1]].mean(0) if ball else np.zeros(3)
    g0 = np.linalg.norm(gap())
    pb = arm.pose.bones['Head']
    act, arm.animation_data.action = arm.animation_data.action, None
    pb.rotation_quaternion = pb.rotation_quaternion @ Quaternion((0, 1, 0), .6)
    bpy.context.view_layer.update()
    r1 = ride()
    g1 = np.linalg.norm(gap())
    if ball:
        check(abs(g1 - g0) < .0005, f'head turn: new eye stays on the original eyeball ({abs(g1 - g0) * 1000:.2f} mm)')
    err = {n: float(np.quantile(np.abs(r1[n] - r0[n]), .99)) * 1000 for n in parts}
    check(max(err.values()) < 1, 'head turn of 34 degrees: face parts stay on the skin (mm: ' +
          ', '.join(f'{n[4:]} {e:.2f}' for n, e in err.items()) + ')')
    if case != 'nohood':
        hair = bpy.data.objects['LDK_Hair']
        want_m = arm.matrix_world @ pb.matrix @ arm.data.bones['Head'].matrix_local.inverted()
        check(np.abs(np.array(hair.matrix_world) - np.array(want_m)).max() < 1e-4, 'hair strands ride on the head bone')
    arm.animation_data.action = act
    bpy.context.scene.frame_set(1)

    # hair stays inside the hood, gear sits outside the cloth
    if case != 'nohood':
        hood = ch.bvh(ch.garments)
        cu = bpy.data.objects['LDK_Hair'].data
        a_ = np.empty(len(cu.points) * 3, np.float32)
        cu.points.foreach_get('position', a_)
        a_ = a_.reshape(-1, 3)[::37]
        L = C.landmarks(ch)
        mid = C.Vector((0, L['skull'][1], L['eye'][2] + .02))
        out = 0
        for q in a_:
            d = C.Vector(q) - mid
            h = hood.ray_cast(mid, d.normalized(), d.length)
            out += h[0] is not None
        check(out / len(a_) < .005, f'hair is inside the hood ({100 * out / len(a_):.2f}% of points cross it)')
    for light in T.LIGHTS:
        s = T.subject(ch)
        L = T.LIGHTS[light](s)
        T.configure('cycles', T.QUALITY['draft'], (96, 120), 1, 'cpu')
        cam = T.camera()
        for shot in ('turnaround', 'portrait', 'eyes'):
            T.pose_camera(cam, L['rig'], s, shot, .3)
            bpy.context.view_layer.update()
            tgt = s['centre'] if shot == 'turnaround' else s['face']
            v = wv(bpy.context.scene, cam, tgt)
            ok = .15 < v.x < .85 and .1 < v.y < .9 and v.z > 0
            if shot == 'turnaround':
                pts = [wv(bpy.context.scene, cam, C.Vector(q)) for q in posed(body)[::50]]
                ok = ok and all(0 <= q.x <= 1 and 0 <= q.y <= 1 for q in pts)
            check(ok, f'{light} / {shot}: subject in frame')
    check(not C.compare(before, C.fingerprint(C.find_character())), 'character data unchanged')

    try:
        bpy.data.filepath and apply_all.safe_save(bpy.data.filepath)
        refused = not bpy.data.filepath
    except SystemExit:
        refused = True
    check(refused, 'refuses to save over the opened file')

    C.revert()
    now = {o.name: (looks(o), [q.material_index for q in o.data.polygons], sorted(x.name for x in o.data.attributes))
           for o in originals}
    check(now == was, 'revert restores every material slot, face and attribute')
    check(not C.compare(before, C.fingerprint(C.find_character())), 'character data unchanged after revert')
    left = [d.name for k in ('objects', 'meshes', 'materials', 'lights', 'cameras', 'node_groups', 'worlds', 'hair_curves')
            for d in getattr(bpy.data, k) if d.name.startswith('LDK_')]
    check(not left, f'nothing left behind {left[:4]}')
    check(len(bpy.data.objects) == count['objects'], 'object count back to the start')


if __name__ == '__main__':
    print('Blender', bpy.app.version_string)
    cases = [x for x in apply_all.script_args() if not x.startswith('-')] or ['merged', 'separate', 'noeyes', 'nohood']
    for c_ in cases:
        run(c_)
    print(f'\n{"ALL PASSED" if not fails else str(len(fails)) + " FAILED: " + "; ".join(fails)}')
    sys.stdout.flush()
    if fails:
        os._exit(1)
