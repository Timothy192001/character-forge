"""Stand-in for the Athlete V68 file, for tests and previews when the real .blend is not at hand.

It is the CC0 body already in this repo (assets/ubc, Quaternius). Its 65 bones sit on the verified V68 joint
positions and it gets the same object scale and height, so motion made on it transfers one to one. The robe is a
plain preview garment (STANDIN_Robe). It is NOT the Fit robe and must never be merged with it.
"""
import os

import bpy
import numpy as np
from mathutils import Matrix, Vector

import ws_rig

HERE = os.path.dirname(os.path.abspath(__file__))
BODY = os.path.normpath(os.path.join(HERE, '..', '..', 'assets', 'ubc', 'Base Characters', 'Godot - UE',
                                     'Superhero_Male_FullBody.gltf'))


def material(name, color, rough=.8, metal=0., emit=0., alpha=1.):
    m = bpy.data.materials.get(name) or bpy.data.materials.new(name)
    m.use_nodes = True
    b = next(n for n in m.node_tree.nodes if n.type == 'BSDF_PRINCIPLED')
    b.inputs['Base Color'].default_value = (*color, 1)
    b.inputs['Roughness'].default_value = rough
    b.inputs['Metallic'].default_value = metal
    b.inputs['Alpha'].default_value = alpha
    b.inputs['Emission Color'].default_value = (*color, 1)
    b.inputs['Emission Strength'].default_value = emit
    m.diffuse_color = (*color, alpha)
    return m


def build(robe=True):
    """Add the stand-in to the current scene and return its armature."""
    if not os.path.exists(BODY):
        raise ws_rig.RigError(f'Stand-in body not found: {BODY}')
    before = set(bpy.data.objects)
    bpy.ops.import_scene.gltf(filepath=BODY)
    new = [o for o in bpy.data.objects if o not in before]
    arm = next(o for o in new if o.type == 'ARMATURE')
    for o in new:
        if o.type == 'MESH' and not any(md.type == 'ARMATURE' for md in o.modifiers):
            bpy.data.objects.remove(o)                            # the importer's bone-shape helper
    arm.name = 'STANDIN_AthleteV68'
    arm.scale = (ws_rig.SCALE,) * 3
    arm.location = (0, 0, ws_rig.LIFT)
    if arm.animation_data:
        arm.animation_data_clear()
    bpy.context.view_layer.update()
    if robe:
        make_robe(arm)
    bpy.context.view_layer.update()
    return arm


def make_robe(arm):
    """Tunic cut from the body surface, a split coat skirt, a sash and a raised hood, all on existing bones."""
    body = ws_rig.deform_meshes(arm)[0]
    mw = arm.matrix_world
    names = {g.index: g.name for g in body.vertex_groups}
    me = body.data
    nrm = [(body.matrix_world.to_3x3() @ v.normal).normalized() for v in me.vertices]
    pos = [body.matrix_world @ v.co for v in me.vertices]
    verts, faces, weights, mats = [], [], [], []

    def add(vs, fs, ws, mat):
        o = len(verts)
        verts.extend(vs), weights.extend(ws)
        faces.extend([tuple(i + o for i in f) for f in fs])
        mats.extend([mat] * len(fs))

    # tunic and sleeves: body surface pushed outwards, same weights as the body
    def wear(v):
        p = pos[v.index]
        main = names[max(v.groups, key=lambda g: g.weight).group] if v.groups else ''
        return (main.startswith(('spine', 'clavicle', 'upperarm', 'pelvis')) and p.z > .98) or \
               (main.startswith('lowerarm') and abs(p.x) < .66) or (main == 'neck_01' and p.z < 1.70)
    keep = {v.index for v in me.vertices if wear(v)}
    fs = [tuple(p.vertices) for p in me.polygons if all(i in keep for i in p.vertices)]
    used = sorted({i for f in fs for i in f})
    idx = {v: i for i, v in enumerate(used)}
    puff = lambda p: .014 + .020 * np.clip((abs(p.x) - .30) / .4, 0, 1)
    add([pos[i] + nrm[i] * float(puff(pos[i])) for i in used], [tuple(idx[i] for i in f) for f in fs],
        [{names[g.group]: g.weight for g in me.vertices[i].groups} for i in used], 0)

    # coat skirt: open at the front, following each thigh, with a little of the calf at the hem
    n, rows = 56, 14
    gap = np.radians(11)
    vs, ws, fs = [], [], []
    for r in range(rows):
        t = r / (rows - 1)
        z = 1.13 - t * .70
        rx, ry = .190 + .140 * t ** .6, .165 + .160 * t ** .6
        for i in range(n):
            a = gap * (1 + .9 * t) + (2 * np.pi - 2 * gap * (1 + .9 * t)) * i / (n - 1)
            ripple = 1 + .035 * t * np.sin(a * 11)
            x, y = np.sin(a) * rx * ripple, -np.cos(a) * ry * ripple + .035
            vs.append(Vector((x, y, z)))
            f = float(np.clip((t - .06) / .26, 0, 1))
            f = f * f * (3 - 2 * f) * .97
            back = max(np.cos(a - np.pi), 0) ** 2                 # the back panel hangs from the pelvis more
            f *= 1 - .30 * back
            l = float(1 / (1 + np.exp(-x / .028)))
            k = .45 * float(np.clip((t - .68) / .32, 0, 1)) * f
            ws.append({'pelvis': 1 - f, 'thigh_l': (f - k) * l, 'thigh_r': (f - k) * (1 - l),
                       'calf_l': k * l, 'calf_r': k * (1 - l)})
    for r in range(rows - 1):
        for i in range(n - 1):
            a = r * n + i
            fs.append((a, a + n, a + n + 1, a + 1))
    add(vs, fs, ws, 0)

    # sash
    vs, ws, fs = [], [], []
    for r, (z, g) in enumerate(((1.085, .0), (1.09, .012), (1.165, .012), (1.17, 0))):
        for i in range(n):
            a = 2 * np.pi * i / n
            vs.append(Vector((np.sin(a) * (.188 + g), -np.cos(a) * (.158 + g) + .025, z)))
            ws.append({'pelvis': .5, 'spine_01': .5})
    for r in range(3):
        for i in range(n):
            j = (i + 1) % n
            fs.append((r*n + i, r*n + j, (r+1)*n + j, (r+1)*n + i))
    add(vs, fs, ws, 1)

    # hood: a shell around the head, open over the face, falling onto the shoulders
    c = np.array([0, .040, 1.865])
    vs, ws, fs = [], [], []
    cols, rows = 40, 16
    for r in range(rows):
        t = r / (rows - 1)
        z = 2.035 - t * .43
        k = np.sqrt(max(1 - ((z - 1.865) / .180) ** 2, 0)) if z > 1.865 else 1 - .10 * min((1.865 - z) / .12, 1)
        flare = max((1.70 - z) / .10, 0)
        rx, ry = .128 * k + .075 * flare, .150 * k + .030 * flare
        opening = np.radians(58) * np.clip((2.000 - z) / .05, 0, 1) * (1 - .55 * np.clip((1.76 - z) / .10, 0, 1))
        for i in range(cols):
            a = opening + (2 * np.pi - 2 * opening) * i / (cols - 1)
            vs.append(Vector((np.sin(a) * rx, -np.cos(a) * ry + c[1], z)))
            h = float(np.clip((z - 1.64) / .12, 0, 1))
            ws.append({'Head': h, 'neck_01': (1 - h) * .5, 'spine_03': (1 - h) * .5})
    for r in range(rows - 1):
        for i in range(cols - 1):
            a = r * cols + i
            fs.append((a, a + 1, a + cols + 1, a + cols))
    add(vs, fs, ws, 0)

    m = bpy.data.meshes.new('STANDIN_Robe')
    inv = mw.inverted()
    m.from_pydata([inv @ v for v in verts], [], faces)
    o = bpy.data.objects.new('STANDIN_Robe', m)
    bpy.context.scene.collection.objects.link(o)
    o.parent = arm
    o.matrix_parent_inverse = Matrix()
    m.materials.append(material('STANDIN_Robe', (.030, .034, .046), .9))
    m.materials.append(material('STANDIN_Sash', (.05, .22, .34), .7))
    m.polygons.foreach_set('material_index', mats)
    m.polygons.foreach_set('use_smooth', [True] * len(faces))
    groups = {}
    for i, w in enumerate(weights):
        tot = sum(w.values()) or 1
        for b, x in w.items():
            if x > 1e-4:
                g = groups.get(b) or groups.setdefault(b, o.vertex_groups.new(name=b))
                g.add([i], x / tot, 'REPLACE')
    md = o.modifiers.new('Armature', 'ARMATURE')
    md.object = arm
    th = o.modifiers.new('Cloth', 'SOLIDIFY')
    th.thickness, th.offset = .006, 1
    return o
