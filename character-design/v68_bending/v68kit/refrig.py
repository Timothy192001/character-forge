"""Stand-in for the V68 file: same skeleton, same scale and lift, CC0 body from this repo.

Used for testing and for the demo reel when the real V68 .blend is not available. The body
(assets/ubc, Quaternius, CC0) has the V68 joint positions to within a millimetre.
PROXY_ objects are a simple demo outfit. They are NOT the Fit 1.4 robe and must not be merged with it.
"""
import json
import os
import bpy
import numpy as np
from mathutils import Matrix, Vector, Quaternion
from . import contract as C

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, '..', '..', '..'))
UBC = os.path.join(REPO, 'assets', 'ubc', 'Base Characters', 'Godot - UE')
UP = np.array([[1, 0, 0], [0, 0, -1], [0, 1, 0]], float)               # glTF (Y up) -> Blender (Z up)


class Gltf:
    def __init__(self, path):
        self.j = json.load(open(path))
        self.b = open(os.path.join(os.path.dirname(path), self.j['buffers'][0]['uri']), 'rb').read()

    def acc(self, i):
        a = self.j['accessors'][i]
        v = self.j['bufferViews'][a['bufferView']]
        dt = {5126: np.float32, 5125: np.uint32, 5123: np.uint16, 5121: np.uint8}[a['componentType']]
        nc = {'SCALAR': 1, 'VEC2': 2, 'VEC3': 3, 'VEC4': 4, 'MAT4': 16}[a['type']]
        size = np.dtype(dt).itemsize * nc
        st = v.get('byteStride') or size
        raw = np.frombuffer(self.b, np.uint8, st * (a['count'] - 1) + size, v.get('byteOffset', 0) + a.get('byteOffset', 0))
        out = np.lib.stride_tricks.as_strided(raw, (a['count'], size), (st, 1)).copy().view(dt).reshape(-1, nc)
        return out / np.iinfo(dt).max if a.get('normalized') else out


def build(with_outfit=True):
    g = Gltf(os.path.join(UBC, 'Superhero_Male_FullBody.gltf'))
    j = g.j
    skin = j['skins'][0]
    names = [j['nodes'][i]['name'] for i in skin['joints']]
    ibm = g.acc(skin['inverseBindMatrices']).reshape(-1, 4, 4).transpose(0, 2, 1)
    A4 = np.eye(4)
    A4[:3, :3] = UP
    bind = {n: A4 @ np.linalg.inv(m) for n, m in zip(names, ibm)}
    data = bpy.data.armatures.new('Armature')
    arm = bpy.data.objects.new('Armature', data)
    bpy.context.scene.collection.objects.link(arm)
    bpy.context.view_layer.objects.active = arm
    bpy.ops.object.mode_set(mode='EDIT')
    kids = {}
    for b, p in C.PARENT.items():
        kids.setdefault(p, []).append(b)
    for n in C.BONES:
        e = data.edit_bones.new(n)
        m = bind[n]
        head = m[:3, 3]
        main = {'pelvis': 'spine_01', 'spine_03': 'neck_01', 'root': None}.get(n, (kids.get(n) or [None])[0])
        if n.startswith('hand_'):
            main = 'middle_01_' + n[-1]
        ln = np.linalg.norm(bind[main][:3, 3] - head) if main else (.12 if n in ('root', 'Head') else .02)
        e.head, e.tail = Vector(head), Vector(head + m[:3, 1] / np.linalg.norm(m[:3, 1]) * max(ln, .015))
        e.align_roll(Vector(m[:3, 2]))
        if C.PARENT[n]:
            e.parent = data.edit_bones[C.PARENT[n]]
    bpy.ops.object.mode_set(mode='OBJECT')
    for b in arm.pose.bones:
        b.rotation_mode = 'QUATERNION'
    arm.scale = (C.SCALE,) * 3
    arm.location.z = C.LIFT
    for node in j['nodes']:
        if 'mesh' not in node:
            continue
        pr = j['meshes'][node['mesh']]['primitives'][0]
        at = pr['attributes']
        co = g.acc(at['POSITION']) @ UP.T
        idx = g.acc(pr['indices']).reshape(-1, 3)
        uv = g.acc(at['TEXCOORD_0']).astype(float)
        J, W = g.acc(at['JOINTS_0']), g.acc(at['WEIGHTS_0'])
        # weld vertices split by UV seams so normals are smooth
        key = np.round(co, 6)
        _, first, inv = np.unique(key, axis=0, return_index=True, return_inverse=True)
        inv = inv.ravel()
        name = {'SuperHero_Male': 'Body'}.get(node['name'], node['name'])
        me = bpy.data.meshes.new(name)
        tris = inv[idx]
        ok = (tris[:, 0] != tris[:, 1]) & (tris[:, 1] != tris[:, 2]) & (tris[:, 0] != tris[:, 2])
        me.from_pydata(co[first].tolist(), [], tris[ok].tolist())
        lay = me.uv_layers.new(name='UVMap')
        u = uv[idx[ok].ravel()]
        lay.data.foreach_set('uv', np.column_stack([u[:, 0], 1 - u[:, 1]]).ravel().astype(np.float32))
        me.polygons.foreach_set('use_smooth', [True] * len(me.polygons))
        o = bpy.data.objects.new(name, me)
        bpy.context.scene.collection.objects.link(o)
        add_weights(o, J[first], W[first], names)
        o.parent = arm
        o.modifiers.new('Armature', 'ARMATURE').object = arm
        mat = bpy.data.materials.new({'Body': 'V68_Skin', 'Eyes': 'V68_Eyes', 'Eyebrows': 'V68_Brows'}[name])
        mat.use_nodes = True
        tex = {'Body': 'T_Superhero_Male_Dark.png', 'Eyes': 'T_Eye_Brown.png', 'Eyebrows': 'T_Hair_1_BaseColor.png'}[name]
        node_i = mat.node_tree.nodes.new('ShaderNodeTexImage')
        node_i.image = bpy.data.images.load(os.path.join(UBC, tex), check_existing=True)
        bsdf = mat.node_tree.nodes['Principled BSDF']
        mat.node_tree.links.new(node_i.outputs['Color'], bsdf.inputs['Base Color'])
        me.materials.append(mat)
    bpy.context.view_layer.update()
    if with_outfit:
        outfit(arm, bpy.data.objects['Body'])
    return arm


def add_weights(o, J, W, names):
    gs = {}
    for v in range(len(J)):
        for k in range(J.shape[1]):
            if W[v, k] > 1e-4:
                n = names[J[v, k]]
                if n not in gs:
                    gs[n] = o.vertex_groups.new(name=n)
                gs[n].add([v], float(W[v, k]), 'ADD')


# -- demo outfit --------------------------------------------------------------------------------------
def weight_matrix(o):
    names = [g.name for g in o.vertex_groups]
    W = np.zeros((len(o.data.vertices), len(names)))
    for v in o.data.vertices:
        for g in v.groups:
            W[v.index, g.group] = g.weight
    return W, names


def smoothstep(a, b, x):
    t = np.clip((x - a) / (b - a), 0, 1)
    return t * t * (3 - 2 * t)


def make_object(name, co, faces, uv, mat, arm, W=None, names=None):
    me = bpy.data.meshes.new(name)
    me.from_pydata(np.asarray(co).tolist(), [], [list(map(int, f)) for f in faces])
    me.polygons.foreach_set('use_smooth', [True] * len(me.polygons))
    if uv is not None:
        lay = me.uv_layers.new(name='UVMap')
        uv = np.asarray(uv, float)
        if len(uv) != len(me.loops):                             # one per point -> one per face corner
            uv = uv[[l.vertex_index for l in me.loops]]
        lay.data.foreach_set('uv', uv.astype(np.float32).ravel())
    m = bpy.data.materials.get(mat) or bpy.data.materials.new(mat)
    m.use_nodes = True
    me.materials.append(m)
    o = bpy.data.objects.new(name, me)
    bpy.context.scene.collection.objects.link(o)
    o.parent = arm
    if W is not None:
        for k, n in enumerate(names):
            nz = np.nonzero(W[:, k] > 1e-3)[0]
            if len(nz):
                g = o.vertex_groups.new(name=n)
                for v in nz:
                    g.add([int(v)], float(W[v, k]), 'REPLACE')
        o.modifiers.new('Armature', 'ARMATURE').object = arm
    return o


def tube(rings, close=True):
    """Faces for a stack of equal-length closed rings."""
    n, m = len(rings), len(rings[0])
    f = []
    for i in range(n - 1):
        for k in range(m if close else m - 1):
            q = (k + 1) % m
            f.append((i * m + k, i * m + q, (i + 1) * m + q, (i + 1) * m + k))
    return f


def ring_uv(rings, vscale=1.0):
    """Metre-true UVs: U around, V along (1 UV unit = 1 m)."""
    out = []
    v = 0.
    for i, r in enumerate(rings):
        r = np.asarray(r)
        if i:
            v += float(np.mean(np.linalg.norm(r - np.asarray(rings[i - 1]), axis=1)))
        s = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(r, axis=0), axis=1))])
        out += [(a, v) for a in s]
    return np.array(out)


def shell(body, arm, parts, offset, mat, W, names, soften=0, trim=()):
    """Close-fitting garment: a copy of part of the body skin, pushed out along its normals. parts: {object name: mask}.
    Several parts share one surface (robe and sleeves), so there is no gap between them in any pose.
    trim: (axis, value) planes that give open ends a clean straight edge."""
    me = body.data
    co = np.array([v.co for v in me.vertices])
    p = co + np.array([v.normal for v in me.vertices]) * np.broadcast_to(offset, len(co))[:, None]
    whole = np.any(list(parts.values()), 0)
    fs = [q.vertices[:] for q in me.polygons if all(whole[v] for v in q.vertices)]
    if soften:                                                   # cloth lies softer than the muscles underneath
        e = np.array(sorted({(min(a, b), max(a, b)) for f in fs for a, b in zip(f, f[1:] + f[:1])}))
        n = np.zeros(len(co))
        np.add.at(n, e.ravel(), 1)
        for _ in range(soften):
            s = np.zeros_like(p)
            np.add.at(s, e[:, 0], p[e[:, 1]])
            np.add.at(s, e[:, 1], p[e[:, 0]])
            p = np.where(n[:, None] > 2, .5 * p + .5 * s / np.maximum(n, 1)[:, None], p)
    if trim:
        seen = {}
        for f in fs:
            for a, b in zip(f, f[1:] + f[:1]):
                seen[(min(a, b), max(a, b))] = seen.get((min(a, b), max(a, b)), 0) + 1
        rim = np.unique([k for k, c in seen.items() if c == 1])
        for ax, at in trim:
            q = rim[np.abs(np.abs(p[rim, ax]) - at) < .03]
            p[q, ax] = np.sign(p[q, ax]) * at
    out, left = [], fs
    for name, mask in parts.items():
        mine = [f for f in left if all(mask[v] for v in f)]
        left = [f for f in left if not all(mask[v] for v in f)]
        used = np.unique(np.concatenate(mine))
        back = {int(v): i for i, v in enumerate(used)}
        # metre-true projection for the weave: round the limb and along it; the seam is under the arm or down the back
        uv = []
        for f in mine:
            q = p[list(f)]
            if np.abs(co[list(f), 0]).mean() > .26:
                a, r, along = np.arctan2(q[:, 1] - .065, q[:, 2] - 1.45), .06, np.abs(q[:, 0])
            elif q[:, 2].mean() < .85:
                sd = np.sign(q[:, 0].mean())
                a, r, along = np.arctan2(q[:, 0] - .114 * sd, .06 - q[:, 1]), .075, q[:, 2]
            else:
                a, r, along = np.arctan2(q[:, 0], .03 - q[:, 1]), .17, q[:, 2]
            a = np.where(a.max() - a > np.pi, a + 2 * np.pi, a)
            uv += list(zip(a * r, along))
        out.append(make_object(name, p[used], [[back[v] for v in f] for f in mine], uv, mat, arm, W[used], names))
    return out


def outfit(arm, body):
    """Hooded travelling clothes, just detailed enough to judge silhouettes and materials."""
    W, names = weight_matrix(body)
    I = {n: i for i, n in enumerate(names)}
    co = np.array([v.co for v in body.data.vertices])
    x, y, z = np.abs(co[:, 0]), co[:, 1], co[:, 2]
    hand = sum(W[:, i] for n, i in I.items() if any(n.startswith(f) for f in C.FINGERS + ('hand',)))
    head = W[:, I['Head']] + .0
    arm_w = sum(W[:, I[f'{b}_{s}']] for b in ('upperarm', 'lowerarm') for s in 'lr')
    # under-layer (torso, sleeves to the wrist, trousers)
    under = (z < 1.565) & (z > .10) & (x < .69) & (hand < .35) & (head < .25) & ((z < 1.02) | (x > .50) | (z > 1.47) & (x < .16))   # not under the robe
    loose = .012 + .010 * smoothstep(.36, .55, z) * (z < .9) * smoothstep(.33, .45, z) + .003 * smoothstep(.6, .66, x)
    loose = np.where(z < .36, .005, loose)
    shell(body, arm, {'PROXY_Underlayer': under}, loose, 'LD_Underlayer', W, names, 0, [(2, 1.555)])
    # robe: body and sleeves are one surface; the sleeves widen towards the elbow and end under the wraps
    whole = (z < 1.55) & (z > .93) & (x < .56) & (head < .25) & ((x < .30) | (z > 1.24))
    robe, _ = shell(body, arm, {'PROXY_RobeBody': whole & (x < .235), 'PROXY_Sleeves': whole},
                    .026 + .010 * smoothstep(.26, .42, x) * (1 - smoothstep(.46, .54, x)), 'LD_RobeFabric', W, names, 5)
    boots = z < .34
    shell(body, arm, {'PROXY_Boots': boots}, np.where(z < .012, .0005, .015 + .006 * smoothstep(.10, .2, z)), 'LD_BootLeather', W, names, 0, [(2, .325)])
    wrap = (x > .49) & (x < .705) & (hand < .5)
    shell(body, arm, {'PROXY_Wraps': wrap}, .040 - .021 * smoothstep(.5, .68, x), 'LD_WrapLeather', W, names, 2, [(0, .50), (0, .69)])
    # waistline: the robe's outline at belt height, stretched tight like a real belt
    from mathutils.bvhtree import BVHTree
    tree = BVHTree.FromPolygons([v.co[:] for v in robe.data.vertices], [q.vertices[:] for q in robe.data.polygons])
    ang = np.linspace(0, 2 * np.pi, 49)
    D = np.column_stack([np.sin(ang), -np.cos(ang)])
    far = np.zeros(49)
    for zz in np.linspace(1.00, 1.07, 5):
        for k, d in enumerate(D):
            hit = tree.ray_cast((d[0] * .5, .03 + d[1] * .5, zz), (-d[0], -d[1], 0))[0]
            far[k] = max(far[k], np.hypot(hit[0], hit[1] - .03) if hit else 0)
    pull = (D @ (D * far[:, None]).T).max(1)                     # tightest convex loop round the outline
    c = D @ D.T
    waist = np.where(c > .2, pull[None] / np.maximum(c, .2), 9).min(1)
    # skirt panels: open front and back below the hips so the legs can move
    rings, ww = [], []
    zs = np.linspace(1.03, .50, 15)
    for zz in zs:
        t = (1.03 - zz) / .53
        a, b = .188 + .105 * min(t * 2.2, 1) ** .7 * .6 + .055 * t, .150 + .100 * min(t * 2.2, 1) ** .7 * .6 + .055 * t
        fold = 1 + .035 * t * np.sin(ang * 11) + .02 * t * np.sin(ang * 7 + 1)
        r = 1 / np.hypot(D[:, 0] / a, D[:, 1] / b) * fold
        r = waist + .008 + (np.maximum(r, waist + .008) - waist - .008) * smoothstep(0, .35, t)
        rings.append(np.column_stack([D[:, 0] * r, .030 + D[:, 1] * r, np.full(49, zz)]))
        for k in ang:
            sx = np.sin(k)
            leg = .80 * smoothstep(.02, .8, t)
            l = smoothstep(-.5, .5, sx)
            w = np.zeros(len(names))
            w[I['pelvis']] = 1 - leg
            cf = .30 * smoothstep(.45, 1., t)
            for s, q in (('l', l), ('r', 1 - l)):
                w[I[f'thigh_{s}']] = leg * q * (1 - cf)
                w[I[f'calf_{s}']] = leg * q * cf
            ww.append(w)
    P = np.vstack(rings)
    faces = tube(rings, close=False)
    make_object('PROXY_Skirt', P, faces, ring_uv(rings), 'LD_RobeFabric', arm, np.array(ww), names)
    # belt
    rings, ww = [], []
    for dz, r in ((-.030, .010), (-.026, .017), (.026, .017), (.030, .010)):
        rings.append(np.column_stack([D[:, 0] * (waist + r), .030 + D[:, 1] * (waist + r), np.full(49, 1.035 + dz)]))
    w = np.zeros(len(names))
    w[I['pelvis']], w[I['spine_01']] = .7, .3
    make_object('PROXY_Belt', np.vstack(rings), tube(rings, close=False), ring_uv(rings), 'LD_BeltLeather', arm,
                np.tile(w, (4 * 49, 1)), names)
    # hood: worn up, open face, flowing into a short mantle over the shoulders
    rings, ww = [], []
    n = 33
    for i, t in enumerate(np.linspace(0, 1, 13)):
        th = np.linspace(-1, 1, n) * np.pi * (.76 + .24 * float(1 - smoothstep(.02, .22, t)))                         # opening faces -Y
        # t: 0 = crown, .6 = neck, 1 = mantle edge
        if t < .62:
            u = t / .62
            r = .140 * np.sin(np.clip(.18 + u * 1.75, 0, 1.75)) + .004
            zz = 1.845 - .285 * (1 - np.cos(u * np.pi / 2)) - .03 * u
            cx, cy = r * .88, r * 1.05
            yc = .020
        else:
            u = (t - .62) / .38
            cx, cy = .118 + .165 * u ** .8, .130 + .085 * u ** .8
            zz, yc = 1.530 - .025 * u - .095 * u ** 3, .030
        fx = 1 + .02 * np.sin(th * 9) * t
        front = np.clip(np.abs(th) - np.pi * .60, 0, 1) * float(smoothstep(.02, .25, t))
        rings.append(np.column_stack([np.sin(th) * cx * fx, yc + np.cos(th) * cy * fx - front * .10, np.full(n, zz) + front * .02]))
        for _ in th:
            w = np.zeros(len(names))
            a = float(smoothstep(.45, .75, t))
            w[I['Head']], w[I['neck_01']], w[I['spine_03']] = (1 - a) * .9, (1 - a) * .1 + a * .1, a * .9
            ww.append(w)
    make_object('PROXY_Hood', np.vstack(rings), tube(rings, close=False), ring_uv(rings), 'LD_RobeFabric', arm, np.array(ww), names)
    for o in bpy.data.objects:
        if o.name == 'PROXY_Skirt':                              # keep the cloth outside the legs in every pose
            s = o.modifiers.new('KeepOutside', 'SHRINKWRAP')
            s.target, s.wrap_method, s.wrap_mode, s.offset = bpy.data.objects['PROXY_Underlayer'], 'NEAREST_SURFACEPOINT', 'OUTSIDE', .014
            s = o.modifiers.new('Relax', 'SMOOTH')
            s.iterations, s.factor = 2, .4
        if o.name == 'PROXY_Hood':                               # the mantle lies on the shoulders, whatever the arms do
            g = o.vertex_groups.new(name='PROXY_mantle')
            for k in range(7 * n, 13 * n):
                g.add([k], min(1., (k // n - 6) / 3), 'REPLACE')
            for t, gap in (('PROXY_RobeBody', .016), ('PROXY_Sleeves', .022), (None, 0), ('PROXY_RobeBody', .012), ('PROXY_Sleeves', .014)):
                if t is None:
                    s = o.modifiers.new('Relax', 'SMOOTH')
                    s.iterations, s.factor, s.vertex_group = 4, .5, g.name
                    continue
                s = o.modifiers.new('Drape', 'SHRINKWRAP')
                s.target, s.wrap_method, s.wrap_mode, s.offset, s.vertex_group = bpy.data.objects[t], 'NEAREST_SURFACEPOINT', 'OUTSIDE', gap, g.name
        if o.name in ('PROXY_Skirt', 'PROXY_Hood', 'PROXY_Belt'):  # round silhouettes in renders
            s = o.modifiers.new('Round', 'SUBSURF')
            s.levels, s.render_levels = 0, 1
        if o.name.startswith('PROXY_') and o.name != 'PROXY_Underlayer':
            s = o.modifiers.new('Thickness', 'SOLIDIFY')
            s.thickness, s.offset = .005, 1
        if o.name == 'PROXY_Boots':
            s = o.modifiers.new('Soften', 'SMOOTH')
            s.iterations, s.factor = 14, .5
    # toes would show through the smoothed boots: hide the covered skin of this stand-in at render time only
    g = body.vertex_groups.new(name='PROXY_covered')
    g.add([int(v) for v in np.nonzero(co[:, 2] < .27)[0]], 1., 'REPLACE')
    k = body.modifiers.new('PROXY_HideUnderBoots', 'MASK')
    k.vertex_group, k.invert_vertex_group, k.show_viewport = g.name, True, False
