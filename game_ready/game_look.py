"""Turns the dressed look-dev character into two light meshes with ordinary textures, ready for a phone game.

The look-dev kit (lookdev/) makes its look inside Blender only: calculated cloth and skin, hair strands, 216,000 triangles.
A game needs few triangles and pictures. `dress()` makes that version of whatever character is in the open file:

    import game_look
    objects = game_look.dress(armature)            # [Game_Skin, Game_Robe], skinned to the armature

What happens, in this order:
 1. Copies of body and robe get the kit's materials, strap, wraps, eyes, brows and lashes. The strap is laid onto the cloth.
 2. Rays from every side, in the rest pose, in about 34 very different poses of the clips and in long steps, find what can
    ever be seen. Everything else goes, except a border that runs on under the neighbouring garment.
 3. The rest is simplified in a half-bent pose, face and hands much less than cloth, and gets the bone weights of the
    surface it came from (at most four bones per point).
 4. The surface is cut like a tailor would, unrolled and packed into two square pictures, one for skin, one for the robe.
 5. Cycles takes the pictures from the kit's materials: colour, normal map, and one image with occlusion (red), roughness
    (green) and metal (blue). They are packed into the file as JPEG. The materials use core glTF only, no extensions.

All of this is done in a scratch scene that is deleted at the end. The file's own meshes, rig, weights and actions are only
read. It takes about three minutes on two processor cores and needs nothing but Blender 4.3.2 and the lookdev folder.
"""
import math
import os
import sys
import tempfile
import time
from types import SimpleNamespace

import bmesh
import bpy
import numpy as np
from mathutils import Matrix, Vector
from mathutils.bvhtree import BVHTree
from mathutils.kdtree import KDTree

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', 'lookdev'))
import common as C  # noqa: E402
import eyes_hair  # noqa: E402
import robe_materials  # noqa: E402
import skin_shader  # noqa: E402

TRIANGLES = 37000
TMP = 'GLK_'                                                        # the kit names its things LDK_; ours never meet those
unit = lambda v: v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-12)


def read(coll, what, n=1, kind=np.float32):
    a = np.empty(len(coll) * n, kind)
    coll.foreach_get(what, a)
    return a.reshape(-1, n) if n > 1 else a


# ---------------------------------------------------------------------------------------------- a clean place to work

class Stage:
    """A scratch scene with copies of the character. On leaving, everything made on the way is deleted."""

    KINDS = ('objects', 'meshes', 'hair_curves', 'materials', 'images', 'node_groups', 'collections', 'worlds', 'scenes')

    def __init__(self, ch):
        self.real, self.keep = ch, []

    def ids(self):
        return {d.as_pointer(): d for k in self.KINDS for d in getattr(bpy.data, k)}

    def __enter__(self):
        self.before = set(self.ids())
        self.window = bpy.context.window
        self.was = self.window.scene, self.window.view_layer
        self.prefix = C.PREFIX, C.COLLECTION
        C.PREFIX, C.COLLECTION = TMP, TMP + 'Look'
        self.ch = working_copies(self.real)
        self.scene = bpy.data.scenes.new(TMP + 'Stage')
        self.window.scene = self.scene
        for o in [self.ch.body] + self.ch.garments + self.ch.extras:
            self.scene.collection.objects.link(o)
        return self

    def __exit__(self, *_):
        C.PREFIX, C.COLLECTION = self.prefix
        self.window.scene, self.window.view_layer = self.was
        keep = {d.as_pointer() for d in self.keep}
        bpy.data.batch_remove([d for p, d in self.ids().items() if p not in self.before and p not in keep])


def rest_mesh(o, arm):
    """The object with its modifiers and shape keys applied, in rig space. Works for the pose the rig is in."""
    dg = bpy.context.evaluated_depsgraph_get()
    e = o.evaluated_get(dg)
    me = bpy.data.meshes.new_from_object(e, preserve_all_data_layers=True, depsgraph=dg)
    me.transform(arm.matrix_world.inverted() @ e.matrix_world)
    return me


def working_copies(ch):
    """The same character made of plain meshes: rest pose, every modifier but the skeleton already applied."""
    out = {}
    pose, ch.arm.data.pose_position = ch.arm.data.pose_position, 'REST'
    bpy.context.view_layer.update()
    try:
        for o in [ch.body] + ch.garments + ch.extras:
            c = out[o] = bpy.data.objects.new(TMP + o.name, rest_mesh(o, ch.arm))
            c.parent = ch.arm
            if not C._deformed_by(o, ch.arm):                       # a rigid piece: all of it rides on one bone
                c.vertex_groups.clear()
                bone = o.parent_bone if o.parent_type == 'BONE' else 'root'
                c.vertex_groups.new(name=bone).add(list(range(len(c.data.vertices))), 1, 'REPLACE')
            m = c.modifiers.new('Armature', 'ARMATURE')
            m.object, m.show_viewport = ch.arm, False
    finally:
        ch.arm.data.pose_position = pose
        bpy.context.view_layer.update()
    for o in ch.garments:
        add_lining(out[o].data)
    return C.Character(ch.arm, out[ch.body], [out[o] for o in ch.garments], [out[o] for o in ch.extras])


def add_lining(me, thick=.003):
    """Cloth made of a single sheet gets a thickness, so that a hood and a coat have an inside of their own."""
    V, FC, FN = read(me.vertices, 'co', 3), read(me.polygons, 'center', 3), read(me.polygons, 'normal', 3)
    first = read(me.polygons, 'loop_start', kind=np.int32)
    lab = C._components(me)[read(me.loops, 'vertex_index', kind=np.int32)[first]]
    tree = BVHTree.FromPolygons(V.tolist(), [tuple(p.vertices) for p in me.polygons])
    pick = np.arange(0, len(FC), max(1, len(FC) // 6000))
    backed = np.zeros(len(pick))
    for k, i in enumerate(pick):
        n = Vector(FN[i])
        hit = tree.ray_cast(Vector(FC[i]) - n * .0004, -n, .012)
        backed[k] = hit[0] is not None and hit[1].dot(n) < -.3
    single = [c for c in np.unique(lab) if (lab[pick] == c).any() and backed[lab[pick] == c].mean() < .4]
    if single:
        bm = bmesh.new()
        bm.from_mesh(me)
        bm.faces.ensure_lookup_table()
        bmesh.ops.solidify(bm, geom=[bm.faces[i] for i in np.where(np.isin(lab, single))[0]], thickness=thick)
        bm.to_mesh(me)
        bm.free()
    return len(single)


# ---------------------------------------------------------------------------------------------- the source surfaces as arrays

class Source:
    """All surfaces that carry the look, as one bag of triangles in rig space. Corner data is (triangle, corner, ...)."""

    def __init__(self, bones):
        self.bones = {n: i for i, n in enumerate(bones)}
        self.bag, self.mats, self.nv, self.names = [], [], 0, []

    def add(self, o, skip=()):
        """Add a mesh object. Its layer number tells its faces apart from other garments, or other parts of the same one."""
        me = o.data
        me.calc_loop_triangles()
        T = me.loop_triangles
        poly = read(T, 'polygon_index', kind=np.int32)
        ok = ~np.isin(poly, list(skip))
        F, L, poly = read(T, 'vertices', 3, np.int32)[ok], read(T, 'loops', 3, np.int32)[ok], poly[ok]
        W = np.zeros((len(me.vertices), len(self.bones)), np.float32)
        to = {g.index: self.bones[g.name] for g in o.vertex_groups if g.name in self.bones}
        for v in me.vertices:
            for g in v.groups:
                if g.group in to:
                    W[v.index, to[g.group]] = g.weight
        slot = []
        for s in o.material_slots:
            if s.material not in self.mats:
                self.mats.append(s.material)
            slot.append(self.mats.index(s.material))
        part = np.zeros(len(me.polygons), np.int32)
        a = me.attributes.get('S1Part')
        if a and a.domain == 'FACE':
            a.data.foreach_get('value', part)
        d = {'V': read(me.vertices, 'co', 3).astype(float), 'W': W, 'F': F + self.nv, 'N': read(me.corner_normals, 'vector', 3)[L],
             'mat': np.array(slot)[np.minimum(read(me.polygons, 'material_index', kind=np.int32), len(slot) - 1)][poly],
             'part': part[poly], 'layer': np.unique(part, return_inverse=True)[1][poly] + len(self.names)}
        for name, size in (('LDK_weave', 3), ('LDK_wear', 3), (TMP + 'trim', 3), (TMP + 'eye', 3), ('uv', 2)):
            a = (me.uv_layers and next(u for u in me.uv_layers if u.active_render)) if name == 'uv' else me.attributes.get(name)
            x = read(a.data, 'uv' if size == 2 else 'vector', size) if a else np.zeros((len(me.loops), size), np.float32)
            d[name] = x[L if len(x) == len(me.loops) else F]
        self.nv += len(me.vertices)
        self.names += [o.name] * len(np.unique(part))
        self.bag.append(d)

    def close(self):
        for k in self.bag[0]:
            setattr(self, k.replace('LDK_', '').replace(TMP, ''), np.concatenate([d[k] for d in self.bag]))
        s = self.W.sum(1, keepdims=True)
        self.W /= np.maximum(s, 1e-9)
        del self.bag


def put_on_look(ch):
    """The kit's own scripts on the copies: robe, strap, wraps, skin, lashes and brows. Returns the
    added pieces, the face landmarks and the paths of lashes, brows and front hair."""
    L = C.landmarks(ch)
    gear = robe_materials.apply(ch)
    skin = skin_shader.build_material(ch)
    for i in range(max(1, len(ch.body.material_slots))):
        C.override(ch.body, i, skin)
    fine = eyes_hair.hair_material('HairFine', 'dark_brown')
    for c, r in L['eyes']:
        op = eyes_hair.lid_opening(L['tree'], c, r)
        if op:
            L.setdefault('lids', {})['L' if c[0] > 0 else 'R'] = op
    paths = lambda o, k: read(o.data.vertices, 'co', 3).reshape(-1, k, 3, 3).mean(2)
    lashes = {o.name[-1]: paths(o, 7) for o in eyes_hair.build_lashes(ch, fine)}
    brows = np.concatenate([paths(o, 6) for o in eyes_hair.build_brows(ch, fine)])
    fringe = eyes_hair._scalp_guides(ch, 9000, .028, np.random.default_rng(4))[0][:, :6]
    return gear, L, lashes, brows, fringe[fringe[:, 0, 1] < L['skull'][1]]


def settled(o, arm):
    """The same object with its modifiers applied (all but the skeleton), under the same name."""
    for m in o.modifiers:
        m.show_viewport = m.type != 'ARMATURE'
    q = bpy.data.objects.new(o.name, rest_mesh(o, arm))
    name, o.name = o.name, o.name + '.raw'
    q.name = name
    bpy.context.scene.collection.objects.link(q)
    return q


def eye_pair(ch, L, bones):
    """Two finely divided eyes with the kit's white, iris and pupil, as something to take the texture from."""
    parts = [eyeball(c, r, 60, 3) for c, r in L['eyes']]
    n = len(parts[0][0])
    mats = [eyes_hair.sclera_material(), eyes_hair.iris_material('brown'), eyes_hair.pupil_material()]
    o = C.new_mesh(ch, TMP + 'Eyes', np.concatenate([p[0] for p in parts]), np.concatenate([p[1] + i * n for i, p in enumerate(parts)]),
                   mats, np.concatenate([p[2] for p in parts]), {TMP + 'eye': np.concatenate([p[3] for p in parts])})
    o.vertex_groups.new(name='Head').add(list(range(2 * n)), 1, 'REPLACE')
    return o


class Surface:
    """Nearest point on some triangles, told as triangle number and weights of its three corners."""

    def __init__(self, V, F):
        self.V, self.F = V, F
        self.tree = BVHTree.FromPolygons(V.tolist(), F.tolist())
        self.n, _ = normals(V, F)

    def bary(self, P, tri, inside=True):
        a, b, c = (self.V[self.F[tri, k]] for k in range(3))
        n = np.cross(b - a, c - a)
        d = np.maximum((n * n).sum(1), 1e-20)
        w = np.c_[(np.cross(c - b, P - b) * n).sum(1) / d, (np.cross(a - c, P - c) * n).sum(1) / d]
        w = np.c_[w, 1 - w.sum(1)]
        if not inside:                                              # may run on beyond the triangle, along its plane
            return np.where(np.abs(w).max(1, keepdims=True) < 12, w, 1 / 3)
        w = np.clip(w, 0, 1)
        return w / w.sum(1, keepdims=True)

    def at(self, P, D, lift=.0025):
        """The point under P on a surface that faces along D (thin cloth has another face right behind)."""
        find, many = self.tree.find_nearest, self.tree.find_nearest_range
        tri = np.array([find(p)[2] for p in (P + D * lift).tolist()])
        for i in np.where((self.n[tri] * D).sum(1) < .2)[0]:
            near = [(h[3] - .006 * h[1].dot(Vector(D[i])), h[2]) for h in many(P[i].tolist(), .012)]
            tri[i] = min(near)[1] if near else tri[i]
        return tri, self.bary(P, tri)

    def take(self, values, tri, w):
        """Blend values that belong to the points of the surface."""
        return np.einsum('kj,kj...->k...', w, values[self.F[tri]])


def fit_strap(strap, buckle, cloth, W, bones, radius=.07):
    """Lay the kit's strap onto the cloth. The kit pulls it straight over every hollow, which looks fine from the front but
    leaves it hanging in the air beside the waist. Here it bends into hollows as far as leather of this stiffness would,
    lies flat, and moves with the cloth that is right under it."""
    m = 9
    V = read(strap.data.vertices, 'co', 3).astype(float).reshape(-1, m, 3)[:-1]
    n = len(V)
    A = unit(V[:, 8] - V[:, 0])                                     # across the strap
    P, half = (V[:, 0] + V[:, 8]) / 2, np.linalg.norm(V[0, 8] - V[0, 0]) / 2
    O = unit(np.cross(A, np.roll(P, -1, 0) - np.roll(P, 1, 0)))
    O *= np.sign((O * (V[:, 4] - P)).sum(1))[:, None]
    local = np.stack([(V - P[:, None]) @ A[0], ((V - P[:, None]) * O[:, None]).sum(2)], 2)
    step = np.linalg.norm(np.roll(P, -1, 0) - P, axis=1).mean()
    across = np.linspace(-1, 1, 5)

    def under(P, A, O):
        """Height of the cloth over each ring and which way it faces, looked up at five places across the strap."""
        h, tri = np.full((n, 5), -.2), np.full((n, 5), -1)
        for i in range(n):
            for j, x in enumerate(across):
                q = cloth.tree.ray_cast(Vector(P[i] + A[i] * x * half + O[i] * .06), Vector(-O[i]), .26)
                if q[0] is not None:
                    h[i, j], tri[i, j] = .06 - q[3], q[2]
        return h, tri
    smooth = lambda x, k: x if not k else smooth((np.roll(x, 1, 0) + 2 * x + np.roll(x, -1, 0)) / 4, k - 1)
    for turn in range(2):
        h, tri = under(P, A, O)
        top = h.max(1)
        s = top.copy()
        for _ in range(4000):                                       # a band that sags onto the cloth, no tighter than `radius`
            s = np.maximum(top, (np.roll(s, 1) + np.roll(s, -1)) / 2 - step ** 2 / radius / 2)
        P = P + O * (smooth(s, 2) + .0016)[:, None]
        T = unit(np.roll(P, -1, 0) - np.roll(P, 1, 0))
        face = np.where((tri >= 0)[..., None], cloth.n[tri], 0).sum(1)
        N = unit(smooth(unit(face + O * .5), 12))
        A2 = np.cross(N, T)
        A = unit(A2 * np.sign((A2 * A).sum(1))[:, None])
        O2 = np.cross(A, T)
        O = unit(O2 * np.sign((O2 * N).sum(1))[:, None])
    h, tri = under(P, A, O)
    push = np.maximum(smooth(np.maximum(h.max(1) + .0012, 0), 2), h.max(1) + .0008)
    P = P + O * np.maximum(push, 0)[:, None]
    new = P[:, None] + A[:, None] * local[..., :1] + O[:, None] * local[..., 1:]
    strap.data.vertices.foreach_set('co', np.r_[new, new[:1]].astype(np.float32).ravel())
    ok = (tri >= 0)[..., None]
    w = (np.where(ok, W[cloth.F[tri]].mean(2), 0)).sum(1) / np.maximum(ok.sum(1), 1)
    w = smooth(w, 3)
    set_weights(strap, np.repeat(np.r_[w, w[:1]], m, 0), bones)
    B = read(buckle.data.vertices, 'co', 3).astype(float)           # the buckle rides on the ring it sat on
    i = np.linalg.norm(V[:, 4] - B.mean(0), axis=1).argmin()
    F0 = np.stack([unit(V[i, 8] - V[i, 0]), unit(np.cross(V[i, 8] - V[i, 0], V[(i + 1) % n, 4] - V[i - 1, 4]))], 0)
    F0 = np.r_[F0, [np.cross(*F0)]]
    F1 = np.stack([A[i], O[i] * np.sign(O[i] @ F0[1])], 0)
    F1 = np.r_[F1, [np.cross(*F1)]]
    B = (B - V[i, 4]) @ F0.T @ F1 + new[i, 4]
    buckle.data.vertices.foreach_set('co', B.astype(np.float32).ravel())
    set_weights(buckle, np.repeat(w[i:i + 1], len(B), 0), bones)


def set_weights(o, W, bones):
    """Give an object these bone weights: the four strongest per point, adding up to one."""
    top = np.argsort(-W, axis=1)[:, :4]
    w = np.take_along_axis(W, top, 1)
    w[w < .004] = 0
    w /= np.maximum(w.sum(1, keepdims=True), 1e-9)
    o.vertex_groups.clear()
    group = {b: o.vertex_groups.new(name=bones[b].name) for b in np.unique(top[w > 0])}
    for v, (bs, xs) in enumerate(zip(top.tolist(), w.tolist())):
        for b, x in zip(bs, xs):
            if x > 0:
                group[b].add([v], x, 'REPLACE')


# ---------------------------------------------------------------------------------------------- poses

def bent(bones, turns):
    """Bone movements (from rest) for a pose written as {bone: (axis, degrees)}: each joint turned about a rig axis."""
    M = {}
    for b in bones:                                                 # parents come first
        up = M[b.parent.name] if b.parent else Matrix()
        if b.name in turns:
            axis, a = turns[b.name]
            j = Matrix.Translation(b.head_local)
            up = up @ j @ Matrix.Rotation(math.radians(a), 4, axis) @ j.inverted()
        M[b.name] = up
    return np.array([M[b.name] for b in bones])


def half_bent(bones):
    """Every joint moderately bent. Surfaces are simplified in this pose, so that knuckles, elbows and knees keep the
    rows of points they need to bend well."""
    t = {'spine_01': ('X', 6), 'spine_02': ('X', 6), 'spine_03': ('X', 6), 'neck_01': ('X', 8), 'Head': ('Z', 14)}
    for s, k in (('l', 1), ('r', -1)):
        t |= {f'clavicle_{s}': ('Y', 6 * k), f'upperarm_{s}': ('Y', 38 * k), f'lowerarm_{s}': ('Z', -65 * k), f'hand_{s}': ('Y', 24 * k),
              f'thigh_{s}': ('X', -34), f'calf_{s}': ('X', 62), f'foot_{s}': ('X', -12), f'ball_{s}': ('X', -24)}
        t |= {f'{f}_0{i}_{s}': ('Y', 42 * k) for f in ('index', 'middle', 'ring', 'pinky') for i in (1, 2, 3)}
        t |= {f'thumb_0{i}_{s}': ('Z', 26 * k) for i in (2, 3)}
    return bent(bones, t)


def strides(bones):
    """Long steps to either side: while walking, the game drives the legs with its own clips."""
    out = []
    for k in (1, -1):
        for front, knee in ((-32, 12), (-58, 84)):
            t = {f'thigh_{"lr"[k < 0]}': ('X', front), f'calf_{"lr"[k < 0]}': ('X', knee), f'thigh_{"rl"[k < 0]}': ('X', 28),
                 f'calf_{"rl"[k < 0]}': ('X', 48), 'upperarm_l': ('Y', 62), 'upperarm_r': ('Y', -62)}
            out.append(bent(bones, t))
    return out


def clip_poses(arm, scene, most, every=4):
    """Bone movements for the poses that differ most from each other among all actions made for this rig."""
    rig = arm.copy()                                                # shares the bones, not the pose or the action
    scene.collection.objects.link(rig)
    rig.animation_data_create().use_nla = False
    rig.data.pose_position, was = 'POSE', rig.data.pose_position
    back = [b.matrix_local.inverted() for b in arm.data.bones]
    found = []
    for act in bpy.data.actions:
        named = {c.data_path.split('"')[1] for c in act.fcurves if c.data_path.startswith('pose.bones["')}
        if len(named & C.CORE_BONES) < 8:
            continue
        rig.animation_data.action = act
        lo, hi = (int(x) for x in act.frame_range)
        for f in range(lo, hi + 1, max(every, (hi - lo) // 40)):
            scene.frame_set(f)
            e = rig.evaluated_get(bpy.context.evaluated_depsgraph_get())
            found.append([e.pose.bones[b.name].matrix @ k for b, k in zip(arm.data.bones, back)])
    rig.data.pose_position = was
    bpy.data.objects.remove(rig)
    if not found:
        return []
    M = np.array(found)
    hip = list(arm.data.bones.keys()).index('pelvis')
    tail = np.array([(*b.tail_local, 1) for b in arm.data.bones])
    P = np.einsum('fbij,bj->fbi', np.linalg.inv(M[:, hip])[:, None] @ M, tail)[..., :3].reshape(len(M), -1)
    pick, far = [0], np.linalg.norm(P - P[0], axis=1)
    while len(pick) < min(most, len(M)):
        pick.append(int(far.argmax()))
        far = np.minimum(far, np.linalg.norm(P - P[pick[-1]], axis=1))
    return list(M[pick])


def pose(V, W, M):
    T = (W @ M.reshape(len(M), 16)).reshape(-1, 4, 4)
    return np.einsum('nij,nj->ni', T[:, :3, :3], V) + T[:, :3, 3]


# ---------------------------------------------------------------------------------------------- fewer triangles

def make_mesh(name, V, F):
    me = bpy.data.meshes.new(name)
    me.vertices.add(len(V))
    me.vertices.foreach_set('co', V.astype(np.float32).ravel())
    me.loops.add(F.size)
    me.loops.foreach_set('vertex_index', F.astype(np.int32).ravel())
    me.polygons.add(len(F))
    me.polygons.foreach_set('loop_start', np.arange(0, F.size, 3, dtype=np.int32))
    me.update(calc_edges=True)
    return me


def simplify(V, F, count):
    """Collapse edges down to `count` triangles. Also returns which old triangle each new one stems from."""
    me = make_mesh(TMP + 'simple', V, F)
    me.attributes.new('src', 'INT', 'FACE').data.foreach_set('value', np.arange(len(F), dtype=np.int32))
    o = bpy.data.objects.new(me.name, me)
    bpy.context.scene.collection.objects.link(o)
    o.modifiers.new('d', 'DECIMATE').ratio = min(1, count / len(F))
    e = o.evaluated_get(bpy.context.evaluated_depsgraph_get())
    q = e.to_mesh()
    out = read(q.vertices, 'co', 3).astype(float), read(q.loops, 'vertex_index', kind=np.int32).reshape(-1, 3), \
        read(q.attributes['src'].data, 'value', kind=np.int32)
    e.to_mesh_clear()
    bpy.data.objects.remove(o)
    bpy.data.meshes.remove(me)
    return out


def normals(V, F):
    n = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]])
    return unit(n), np.linalg.norm(n, axis=1) / 2


# ---------------------------------------------------------------------------------------------- what can ever be seen

def ever_seen(V, F, layer, W, poses, rng, tries=7000):
    """True for each triangle that some camera could see in some pose, and which layer lies over it at rest (-1: none).
    poses[0] must be the rest pose. A surface that breaks through the garment over it does not count as seen."""
    k = np.arange(44) + .5
    z, a = 1 - 2 * k / 44, k * 2.39996
    dirs = np.c_[np.cos(a) * np.sqrt(1 - z * z), np.sin(a) * np.sqrt(1 - z * z), z]
    dirs = dirs[(z > -.62)][rng.permutation((z > -.62).sum())]
    seen, cover = np.zeros(len(F), bool), np.full(len(F), -1)
    Fl = F.tolist()
    for i, M in enumerate(poses):
        P = pose(V, W, M)
        tree = BVHTree.FromPolygons(P.tolist(), Fl)
        n, _ = normals(P, F)
        mid = P[F].mean(1)
        ask = np.where(~seen)[0]
        if i and len(ask) > tries:
            ask = rng.choice(ask, tries, replace=False)
        start = mid + n * .0006
        new = []
        for d in dirs:
            v = Vector(d)
            go = ask[(n[ask] @ d) > .07]
            out = np.array([tree.ray_cast(p, v)[0] is None for p in start[go].tolist()], bool)
            new.append(go[out])
            ask = np.setdiff1d(ask, go[out], assume_unique=True)
        new = np.concatenate(new)
        if i == 0:
            seen[new] = True
            for j in np.where(~seen)[0]:                            # what lies over it at rest
                h = tree.ray_cast(start[j].tolist(), Vector(n[j]), .2)
                if h[0] is not None:
                    cover[j] = layer[h[2]]
        for j in new:                                               # does it lie outside something that should hide it?
            p, v, reach, broke = Vector(mid[j]), Vector(-n[j]), .045, False
            while reach > 0 and not broke and (cover[j] >= 0 or layer[j] == 0):
                h = tree.ray_cast(p + v * .0005, v, reach)
                if h[0] is None:
                    break
                broke = layer[h[2]] != layer[j] and (layer[h[2]] == cover[j] or layer[j] == 0)
                reach -= h[3] + .0005
                p = h[0]
            seen[j] = not broke
    return seen, cover


def labels(F, n):
    """Number of the connected piece that each point belongs to. F: triangles or pairs."""
    lab = np.arange(n)
    while True:
        new, m = lab.copy(), lab[F].min(1)
        for k in range(F.shape[1]):
            np.minimum.at(new, F[:, k], m)
        new = new[new]
        if (new == lab).all():
            return np.unique(lab, return_inverse=True)[1]
        lab = new


def edges(F):
    """Every edge once, how many triangles use it, and the edge numbers of each triangle (corner k to k + 1)."""
    e = np.sort(F[:, [[0, 1], [1, 2], [2, 0]]].reshape(-1, 2), 1)
    E, of, n = np.unique(e, axis=0, return_inverse=True, return_counts=True)
    return E, n, of.reshape(-1, 3)


def point_normals(V, F):
    n, a = normals(V, F)
    N = np.zeros_like(V)
    for k in range(3):
        np.add.at(N, F[:, k], n * a[:, None])
    return unit(N)


def shown_part(src, poses, rng):
    """The triangles worth keeping: all that ever show, plus a border that runs on under the neighbouring garment, so that
    a wider move or a lower camera still finds no hole. Returns new points (cut lines smoothed) and the triangles."""
    of = np.zeros(len(src.V), np.int64)
    of[src.F] = src.layer[:, None]
    apart = lambda P, layer: P + layer[:, None] * np.array((10., 0, 0))     # so that "nearest" stays on the same layer
    S, SN = apart(src.V, of), point_normals(src.V, src.F)
    V, F, I = simplify(S, src.F, 70000)
    lay = src.layer[I]
    at = np.zeros(len(V), np.int64)
    at[F] = lay[:, None]
    full = Surface(S, src.F)
    W = full.take(src.W, *full.at(V, point_normals(V, F)))
    seen, cover = ever_seen(apart(V, -at), F, lay, W, poses, rng)
    room = np.where((cover >= 0) & (cover != lay), .035, np.where(lay == 0, .014, .015))
    E, _, _ = edges(F)
    long = np.linalg.norm(V[E[:, 0]] - V[E[:, 1]], axis=1)
    far, spare = np.full(len(V), 1.), np.zeros(len(V))
    far[F[seen]] = 0
    for k in range(3):
        np.maximum.at(spare, F[:, k], room)
    for _ in range(12):                                             # distance along the cloth from what shows
        np.minimum.at(far, E[:, 0], far[E[:, 1]] + long)
        np.minimum.at(far, E[:, 1], far[E[:, 0]] + long)
    rough = Surface(V, F)
    left = rough.take(spare - far, *rough.at(S, SN))
    left[np.array([n.startswith((TMP + 'Strap', TMP + 'Belt')) for n in src.names])[of]] = 1       # too thin to judge: stays whole
    F = src.F[left[src.F].mean(1) > 0]
    lab = labels(F, len(S))[F[:, 0]]
    F = F[np.bincount(lab, normals(src.V, F)[1])[lab] > 2e-4]       # crumbs under 2 square centimetres
    P = src.V.copy()
    key = lambda e: e[:, 0] * len(P) + e[:, 1]
    whole, n0, _ = edges(src.F)
    E, n, _ = edges(F)
    cut = E[(n == 1) & np.isin(key(E), key(whole[n0 == 2]))]
    count = np.maximum(np.bincount(cut.ravel(), minlength=len(P)), 1)[:, None]
    on = np.unique(cut)
    for _ in range(12):
        m = np.zeros_like(P)
        np.add.at(m, cut[:, 0], P[cut[:, 1]])
        np.add.at(m, cut[:, 1], P[cut[:, 0]])
        P[on] = (P[on] + (m / count)[on]) / 2
    return P, F, of[F[:, 0]]


HAND = ('hand', 'thumb', 'index', 'middle', 'ring', 'pinky')
# how much finer than plain cloth these are kept: a millimetre on the face matters more than one on a sleeve
FINE = {'face': 2.3, 'hand': 1.8, 'hood': 1.25, 'Wraps': .6, 'Strap': .8}


def reduce(src, V, F, layer, bones, count):
    """Fewer triangles, chosen in the half-bent pose, with each piece blown up by how much it matters. Returns the points at
    rest, triangles, layer of each triangle and bone weights."""
    lab = labels(F, len(V))
    used = np.unique(F)
    size = np.bincount(lab[used], minlength=lab.max() + 1)
    share = lambda names: np.bincount(lab[used], src.W[used][:, [i for n, i in src.bones.items() if n.startswith(names)]].sum(1),
                                      minlength=len(size)) / np.maximum(size, 1)
    head, hand = share(('Head', 'neck')) > .5, share(HAND) > .3
    scale = np.ones(len(size))
    scale[lab[F[:, 0]]] = [FINE.get(src.names[k][len(TMP):], 1) for k in layer]
    skin = np.zeros(len(size), bool)
    skin[lab[F[:, 0]]] = layer == 0
    scale[head] = np.where(skin[head], FINE['face'], FINE['hood'])
    scale[hand & skin] = FINE['hand']
    M = half_bent(bones)
    P = pose(V, src.W, M)
    mid = np.stack([np.bincount(lab[used], P[used, k], minlength=len(size)) for k in range(3)], 1) / np.maximum(size, 1)[:, None]
    cell = np.stack(np.meshgrid(*[np.arange(-4, 4) * 4.] * 3), -1).reshape(-1, 3)
    piece = np.unique(lab[used], return_inverse=True)[1]
    home = np.zeros((len(size), 3))
    home[lab[used]] = cell[piece % len(cell)]                       # every piece gets a place of its own
    Q = (P - mid[lab]) * scale[lab][:, None] + home[lab]
    q, f, i = simplify(Q, F, count)
    big = Surface(Q, F)
    tri, w = big.at(q, point_normals(q, f))
    # In the bent pose a finger may touch the thumb: make sure that every point went back to the surface it came from.
    use = np.maximum(np.bincount(f.ravel(), minlength=len(q)), 1)[:, None]
    came = lambda X: np.stack([np.bincount(f.ravel(), np.repeat(X[F[i]].mean(1)[:, k], 3), len(q)) for k in range(3)], 1) / use
    here, there, big_size = came(Q), came(V), scale[lab[F[tri, 0]]]
    strays = lambda v, t: np.linalg.norm(V[F[t]].mean(-2) - there[v], axis=-1) > \
        1.6 * np.linalg.norm(Q[F[t]].mean(-2) - here[v], axis=-1) / big_size[v] + .003
    for v in np.where(strays(np.arange(len(q)), tri))[0]:
        near = sorted((h[3], h[2]) for h in big.tree.find_nearest_range(q[v].tolist(), .03) if not strays(v, h[2]))
        tri[v] = near[0][1] if near else i[np.where((f == v).any(1))[0][0]]
        w[v] = big.bary(q[v:v + 1], tri[v:v + 1])
    up = ((q - big.take(Q, tri, w)) * big.n[tri]).sum(1) / big_size
    v = big.take(V, tri, w) + normals(V, F)[0][tri] * up[:, None]
    at = np.unique(f)
    f = np.searchsorted(at, f)
    return v[at], f, layer[i], big.take(src.W, tri, w)[at]


def wrap_tubes(src, layer, bones, rings=10, around=20):
    """The forearm wraps as two plain tubes. The turns of the bandage become relief in the picture."""
    F = src.F[src.layer == layer]
    turns = Surface(src.V, F)
    V, T, W = [], [], []
    for s in 'lr':
        elbow, wrist = (np.array(bones[f'{b}_{s}'].head_local) for b in ('lowerarm', 'hand'))
        ax = unit(wrist - elbow)
        e1 = unit(np.cross(ax, (0, 0, 1)))
        e2 = np.cross(ax, e1)
        z = (src.V[np.unique(F)] - elbow) @ ax
        z = z[(z > 0) & (z < .4)]
        a = np.linspace(0, 2 * math.pi, around, endpoint=False)
        out = np.cos(a)[:, None] * e1 + np.sin(a)[:, None] * e2
        z = np.linspace(z.min() + .003, z.max() - .003, rings * 3)
        r = np.array([[.25 - (turns.tree.ray_cast(Vector(elbow + ax * h + d * .25), Vector(-d), .25)[3] or np.nan) for d in out] for h in z])
        r = np.where(np.isnan(r), np.nanmedian(r, 1, keepdims=True), r).reshape(rings, 3, around).mean(1)
        r = (np.roll(r, 1, 1) + 2 * r + np.roll(r, -1, 1)) / 4 + .0006
        z = np.r_[z[0], z.reshape(rings, 3).mean(1)[1:-1], z[-1]]
        r, z = np.r_[r[:1] - .0045, r, r[-1:] - .0045], np.r_[z[:1] + .001, z, z[-1:] - .001]     # ends turned in
        P = (elbow + ax * z[:, None])[:, None] + out * r[..., None]
        i, j = np.meshgrid(np.arange(rings + 1), np.arange(around), indexing='ij')
        c = [(i + di) * around + (j + dj) % around + len(V) * P.shape[0] * around for di, dj in ((0, 0), (0, 1), (1, 1), (1, 0))]
        T += [np.stack([c[0], c[1], c[2]], -1).reshape(-1, 3), np.stack([c[0], c[2], c[3]], -1).reshape(-1, 3)]
        V.append(P.reshape(-1, 3))
    V, T = np.concatenate(V), np.concatenate(T)
    return V, T, turns.take(src.W, *turns.at(V, point_normals(V, T)))


# ---------------------------------------------------------------------------------------------- laying the surface flat

def neighbours(F):
    """Pairs of triangles that share an edge, and the number of that edge."""
    E, n, of = edges(F)
    order = np.argsort(of.ravel(), kind='stable')
    first = np.searchsorted(of.ravel()[order], np.arange(len(E)))
    two = np.where(n == 2)[0]
    return E, two, order[first[two]] // 3, order[first[two] + 1] // 3


def openness(V, F, rays=24):
    """How much of the outside each triangle can see at rest, 0..1."""
    tree = BVHTree.FromPolygons(V.tolist(), F.tolist())
    n, _ = normals(V, F)
    k = np.arange(rays) + .5
    z, a = 1 - 2 * k / rays, k * 2.39996
    out, tot = np.zeros(len(F)), np.zeros(len(F))
    start = V[F].mean(1) + n * .0008
    for d in np.c_[np.cos(a) * np.sqrt(1 - z * z), np.sin(a) * np.sqrt(1 - z * z), z]:
        c = n @ d
        go = np.where(c > .1)[0]
        v = Vector(d)
        out[go] += c[go] * [tree.ray_cast(p, v, .6)[0] is None for p in start[go].tolist()]
        tot[go] += c[go]
    return out / np.maximum(tot, 1e-9)


def flat_size(V, F, uv):
    """The two stretch factors of every triangle between the surface and its flat picture, and which way up it lies."""
    a, b, c = (V[F[:, k]] for k in range(3))
    ex = unit(b - a)
    ey = np.cross(unit(np.cross(b - a, c - a)), ex)
    P = np.stack([np.stack([((b - a) * ex).sum(1), ((c - a) * ex).sum(1)], 1),
                  np.stack([((b - a) * ey).sum(1), ((c - a) * ey).sum(1)], 1)], 1)
    P[np.abs(np.linalg.det(P)) < 1e-12] = np.eye(2) * 1e-3
    U = np.stack([uv[:, 1] - uv[:, 0], uv[:, 2] - uv[:, 0]], 2)
    J = U @ np.linalg.inv(P)
    det = np.linalg.det(J)
    q = (J ** 2).sum((1, 2))
    r = np.sqrt(np.maximum(q * q - 4 * det * det, 0))
    return np.sqrt((q + r) / 2), np.sqrt(np.maximum((q - r) / 2, 1e-16)), det


class Flat:
    """Cuts a surface into pieces like a tailor would, unrolls them and packs them into one square."""

    def __init__(self, V, F, whole):
        self.V, self.F, self.whole = V, F, whole                    # whole: triangles that stay one piece (the face)
        self.n, self.area = normals(V, F)
        self.E, self.two, self.a, self.b = neighbours(F)
        self.long = np.linalg.norm(V[self.E[self.two, 0]] - V[self.E[self.two, 1]], axis=1)
        me = make_mesh(TMP + 'flat', V, F)
        me.uv_layers.new(name='UVMap')
        self.o = bpy.data.objects.new(me.name, me)
        bpy.context.scene.collection.objects.link(self.o)
        for q in bpy.context.scene.objects:                         # edit mode takes every selected object along
            q.select_set(q == self.o)
        bpy.context.view_layer.objects.active = self.o
        self.piece = self.pieces(self.sheets() * 2 + whole)
        soft, same = self.n * self.area[:, None], self.piece[self.a] == self.piece[self.b]
        a, b = self.a[same], self.b[same]
        for _ in range(100):                                        # which way each spot faces if there were no pleats
            t = np.stack([soft[:, c] + np.bincount(a, soft[b, c], len(F)) + np.bincount(b, soft[a, c], len(F)) for c in range(3)], 1)
            soft = t / 4
        self.soft = unit(soft)

    def pieces(self, lab):
        """Number the connected pieces inside each label."""
        same = lab[self.a] == lab[self.b]
        return labels(np.c_[self.a, self.b][same], len(self.F))

    def sheets(self):
        """Cloth has an outer sheet, an inner sheet and a thin rim. Cut at the rim, which stays with the larger sheet."""
        a, b, n = self.a, self.b, self.n
        side = self.V[self.F[:, [1, 2, 0]]] - self.V[self.F]
        thin = 2 * self.area / np.linalg.norm(side, axis=2).max(1) < .0055
        turn = np.zeros(len(self.F), int)
        for x, y in ((a, b), (b, a)):
            np.add.at(turn, x, (n[x] * n[y]).sum(1) < .5)
        rim = thin & (turn > 0)
        flat = ~rim[a] & ~rim[b] & ((n[a] * n[b]).sum(1) > -.4)
        lab = labels(np.c_[a, b][flat], len(self.F))
        for _ in range(12):                                         # rims, then crumbs, join the neighbour they touch most
            size = np.bincount(lab, self.area)
            small = rim & (size[lab] < 4e-4) | (size[lab] < 3e-4)
            if not self.join(lab, small, size):
                break
        return self.pieces(lab)

    def join(self, lab, small, size):
        """Give every small piece to a neighbouring piece: the one with the longest common border, big ones first."""
        x, y, w = np.r_[self.a, self.b], np.r_[self.b, self.a], np.r_[self.long, self.long]
        ok = small[x] & (lab[x] != lab[y]) & (size[lab[y]] > size[lab[x]])
        if not ok.any():
            return False
        pair, at = np.unique(np.c_[lab[x[ok]], lab[y[ok]]], axis=0, return_inverse=True)
        score = np.bincount(at.ravel(), w[ok]) * (1 + 4 * (size[pair[:, 1]] > 4e-4))
        to = np.arange(lab.max() + 1)
        for k in np.argsort(score):
            to[pair[k, 0]] = pair[k, 1]
        lab[:] = np.where(small, to[lab], lab)
        return True

    def unroll(self):
        me = self.o.data
        seam = np.zeros(len(self.E), bool)
        seam[self.two] = self.piece[self.a] != self.piece[self.b]
        e = np.sort(read(me.edges, 'vertices', 2, np.int32), 1)
        key = lambda q: q[:, 0].astype(np.int64) * len(self.V) + q[:, 1]
        me.edges.foreach_set('use_seam', seam[np.searchsorted(key(self.E), key(e))])
        bpy.ops.object.mode_set(mode='EDIT')
        bpy.ops.mesh.select_all(action='SELECT')
        bpy.ops.uv.unwrap(method='ANGLE_BASED', fill_holes=True, correct_aspect=False, margin=0)
        bpy.ops.object.mode_set(mode='OBJECT')
        self.uv = read(self.o.data.uv_layers[0].uv, 'vector', 2).reshape(-1, 3, 2).astype(float)

    def poor(self, longest):
        """Pieces that came out stretched, folded over, too long, or bent like a ring so that they waste space."""
        k, n = self.piece, self.piece.max() + 1
        hi, lo, det = flat_size(self.V, self.F, self.uv)
        area = np.maximum(np.bincount(k, self.area, n), 1e-12)
        flat = np.bincount(k, np.abs(det) * self.area, n)
        self.scale = np.sqrt(flat / area)
        way = np.sign(np.bincount(k, det * self.area, n))
        s = np.sqrt(hi * lo) / np.maximum(self.scale[k], 1e-9)
        bad = (hi > 2.4 * lo) | (s > 2.1) | (s < .5) | (np.sign(det) != way[k])
        share = np.bincount(k, bad * self.area, n) / area
        box, size = np.full(n, 1e9), np.zeros(n)
        for t in np.radians(np.arange(0, 90, 7.5)):
            side = []
            for x in self.uv @ (math.cos(t), math.sin(t)), self.uv @ (-math.sin(t), math.cos(t)):
                top, low = np.full(n, -1e9), np.full(n, 1e9)
                np.maximum.at(top, k, x.max(1))
                np.minimum.at(low, k, x.min(1))
                side.append(top - low)
            box = np.minimum(box, side[0] * side[1])
            size = np.maximum(size, np.maximum(*side))
        size /= np.maximum(self.scale, 1e-9)
        size[(flat < .33 * box) & (size > .25)] = longest * 2
        keep = np.bincount(k, self.whole * self.area, n) > .5 * area
        return np.where(((share > .10) | (size > longest)) & ~keep)[0], share, size

    def cut(self, bad, size, longest):
        lab = self.piece.copy()
        for c in bad:
            f = np.where(self.piece == c)[0]
            n, w = self.soft[f], self.area[f]
            mean = (n * w[:, None]).sum(0) / w.sum()
            val, vec = np.linalg.eigh(np.einsum('i,ij,ik->jk', w, n - mean, n - mean) / w.sum())
            if val[2] < .05 or size[c] > longest * 1.3 and val[2] < .4:            # flat but too long: across its length
                p = self.V[self.F[f]].mean(1)
                p = p - np.average(p, axis=0, weights=w)
                x = p @ np.linalg.eigh((p * w[:, None]).T @ p)[1][:, 2]
                side = x > np.median(x)
            else:                                                   # front and back where that is as good as any other cut
                spread = np.array([(np.average((n - mean)[:, i] ** 2, weights=w)) for i in range(3)])
                axis = np.eye(3)[1] if spread[1] > .7 * val[2] else vec[:, 2]
                side = (n - mean) @ axis > 0
            lab[f] = np.where(side, self.piece.max() + 1 + c, self.piece[f])
        old = self.piece
        for _ in range(8):                                          # straighten the new border
            vote = np.zeros(len(lab))
            for x, y in ((self.a, self.b), (self.b, self.a)):
                np.add.at(vote, x, np.where(old[x] == old[y], np.where(lab[x] == lab[y], 1., -1.), 0) * self.long)
            swap = np.where((vote < 0) & np.isin(old, bad))[0]
            lab[swap] = np.where(lab[swap] == old[swap], self.piece.max() + 1 + old[swap], old[swap])
        lab = self.pieces(np.unique(lab, return_inverse=True)[1])
        for _ in range(4):
            area = np.bincount(lab, self.area)
            if not self.join(lab, (area[lab] < 5e-4) & np.isin(old, bad), area):
                break
        self.piece = self.pieces(lab)

    def pack(self, density, gap):
        k, n = self.piece, self.piece.max() + 1
        want = np.bincount(k, density * self.area, n) / np.maximum(np.bincount(k, self.area, n), 1e-12)
        uv = self.uv * (want / np.maximum(self.scale, 1e-9))[k][:, None, None]
        uv *= math.sqrt(.62 / (want[k] ** 2 * self.area).sum())     # about its final size, so that the gaps come out right
        self.o.data.uv_layers[0].uv.foreach_set('vector', uv.astype(np.float32).ravel())
        bpy.ops.object.mode_set(mode='EDIT')
        bpy.ops.mesh.select_all(action='SELECT')
        bpy.ops.uv.select_all(action='SELECT')
        bpy.ops.uv.pack_islands(rotate=True, scale=True, margin_method='ADD', margin=gap, shape_method='CONCAVE')
        bpy.ops.object.mode_set(mode='OBJECT')
        self.uv = read(self.o.data.uv_layers[0].uv, 'vector', 2).reshape(-1, 3, 2).astype(float)
        return self.uv


def lay_flat(V, F, density, whole, gap, longest=.95, rounds=6):
    """One flat picture position for every triangle corner. density: how large each triangle should appear in the picture."""
    f = Flat(V, F, whole)
    for i in range(rounds):
        f.unroll()
        bad, share, size = f.poor(longest)
        if not len(bad) or i == rounds - 1:
            break
        f.cut(bad, size, longest)
    return f.pack(density, gap), f.piece


# ---------------------------------------------------------------------------------------------- eyes and lashes

def eyeball(c, R, seg, fine=1):
    """The front of an eye: pupil, iris, white, with a slight bulge where the clear cornea would be. The rings lie exactly on
    the borders between them. Returns points, triangles, zone of each triangle (0 white, 1 iris, 2 pupil), the kit's eye
    coordinates."""
    rim, pupil = math.asin(eyes_hair.R_IRIS), math.asin(eyes_hair.R_IRIS * .385)
    marks = [0, pupil, (pupil + rim) / 2, rim, rim * 1.28, 1.0, 1.28]
    a = np.concatenate([np.linspace(x, y, fine, endpoint=False) for x, y in zip(marks, marks[1:])] + [marks[-1:]])
    lift = .045 * np.clip(1 - a / marks[4], 0, 1) ** 2 * (1 + 2 * a / marks[4]) + .002
    t = np.linspace(0, 2 * math.pi, seg, endpoint=False)
    x, z = np.outer(np.sin(a), np.cos(t)), np.outer(np.sin(a), np.sin(t))
    P = np.stack([x, -np.cos(a)[:, None] * np.ones(seg), z], -1) * (R * (1 + lift))[:, None, None] + c
    V = np.r_[P[0, :1], P[1:].reshape(-1, 3)]
    at = np.r_[[0], x[1:].ravel()] / eyes_hair.R_IRIS, np.r_[[0], z[1:].ravel()] / eyes_hair.R_IRIS
    j = np.arange(seg)
    n = lambda i, j: 1 + (i - 1) * seg + j % seg
    F = [np.c_[np.zeros(seg, int), n(1, j), n(1, j + 1)]]
    for i in range(1, len(a) - 1):
        F += [np.c_[n(i, j), n(i + 1, j), n(i + 1, j + 1)], np.c_[n(i, j), n(i + 1, j + 1), n(i, j + 1)]]
    ring = np.concatenate([np.full(len(f), i) for i, f in enumerate([F[0]] + [np.r_[p, q] for p, q in zip(F[1::2], F[2::2])])])
    zone = np.where(ring < fine, 2, np.where(ring < 3 * fine, 1, 0))
    return V, np.concatenate(F), zone, np.c_[at[0], at[1], np.full(len(V), c[0] > 0)]


def lash_blades(lashes, eyes):
    """Lashes as slim opaque blades, three triangles each. Returns points, triangles, corner normals."""
    V, F, N = [], [], []
    for tag, paths in lashes.items():
        c = next(c for c, _ in eyes if (c[0] > 0) == (tag == 'L'))
        upper = paths[:, -1, 2] > paths[:, 0, 2]
        for up, step, half in ((True, 3, .00021), (False, 4, .00013)):
            for p in paths[upper == up][::step]:
                p = p[[0, 3, 6]]
                side = unit(np.cross(p[2] - p[0], (0, -1, 0)))
                b, n = len(V), unit(p[0] - c)
                V += [p[0] - side * half, p[0] + side * half, p[1] - side * half * .7, p[1] + side * half * .7, p[2]]
                F += [(b, b + 1, b + 3), (b, b + 3, b + 2), (b + 2, b + 3, b + 4)]
                N += [n] * 3
    V, F = np.array(V), np.array(F)
    F = np.where((normals(V, F)[0][:, 1] > 0)[:, None], F[:, ::-1], F)
    return V, F, np.repeat(np.array(N)[:, None], 3, 1)


# ---------------------------------------------------------------------------------------------- shading normals

def corner_normals(V, F, wanted=None, angle=42):
    """One smooth normal per point, or several where the surface has a real edge. wanted: the source's normal per corner."""
    n, area = normals(V, F)
    c = (np.repeat(n[:, None], 3, 1) if wanted is None else wanted).reshape(-1, 3)
    weight = np.repeat(area, 3)
    order = np.argsort(F.ravel(), kind='stable')
    point = F.ravel()[order]
    links = []
    for j in range(1, np.bincount(point).max()):
        i = np.where(point[j:] == point[:-j])[0]
        i, k = order[i], order[i + j]
        links.append(np.c_[i, k][(c[i] * c[k]).sum(1) > math.cos(math.radians(angle))])
    lab = labels(np.concatenate(links), len(c))
    m = np.stack([np.bincount(lab, c[:, k] * weight) for k in range(3)], 1)
    return unit(m)[lab].reshape(-1, 3, 3)


# ---------------------------------------------------------------------------------------------- photographing the look

def frames(V, F, uv, tri, N):
    """For points on given triangles with shading normal N: the vectors whose dot product with any normal gives its x and y in
    a normal map, exactly as three.js will read it back (it takes the picture's directions from the triangle itself)."""
    e1, e2 = V[F[tri, 1]] - V[F[tri, 0]], V[F[tri, 2]] - V[F[tri, 0]]
    d1, d2 = uv[tri, 1] - uv[tri, 0], uv[tri, 2] - uv[tri, 0]
    p, q = np.cross(e2, N), np.cross(N, e1)
    T, B = p * d1[:, :1] + q * d2[:, :1], p * d1[:, 1:] + q * d2[:, 1:]
    big = np.sqrt(np.maximum(np.maximum((T * T).sum(1), (B * B).sum(1)), 1e-30))[:, None]
    T, B = T / big, B / big
    tt, bb, tb = (T * T).sum(1), (B * B).sum(1), (T * B).sum(1)
    det = np.maximum(tt * bb - tb * tb, 1e-6)[:, None]
    return (T * bb[:, None] - B * tb[:, None]) / det, (B * tt[:, None] - T * tb[:, None]) / det


def dense(name, low, full, src, detail=.005):
    """A finely divided copy of the game mesh, laid onto the original surface, with the kit's materials on it. This is what
    the textures are taken from."""
    longest = np.linalg.norm(low.V[low.F[:, [1, 2, 0]]] - low.V[low.F], axis=2).max(1)
    steps = np.clip(np.ceil(longest / detail), 1, 4).astype(int)
    pt, corner, small, base = [], [], [], 0
    for k in np.unique(steps):                                      # points spread evenly over each triangle
        f = np.where(steps == k)[0]
        ij = [(i, j) for i in range(k + 1) for j in range(k + 1 - i)]
        at = {q: n for n, q in enumerate(ij)}
        w = np.array([(k - i - j, i, j) for i, j in ij]) / k
        t = [(at[i, j], at[i + 1, j], at[i, j + 1]) for i in range(k) for j in range(k - i)] + \
            [(at[i + 1, j], at[i + 1, j + 1], at[i, j + 1]) for i in range(k) for j in range(k - i - 1)]
        pt.append((np.repeat(f, len(ij)), np.tile(w, (len(f), 1))))
        small.append((np.arange(len(f))[:, None, None] * len(ij) + np.array(t) + base).reshape(-1, 3))
        base += len(f) * len(ij)
    tri, w = (np.concatenate(x) for x in zip(*pt))
    small = np.concatenate(small)
    blend = lambda X: np.einsum('kj,kjc->kc', w, X)
    shift = low.layer[tri][:, None] * np.array((10., 0, 0))
    P, N, uv = blend(low.V[low.F[tri]]) + shift, unit(blend(low.N[tri])), blend(low.uv[tri])
    hit, hw = full.at(P, N)
    real, plain = np.einsum('kj,kjc->kc', hw, src.V[src.F[hit]]), P - shift
    crushed = small[normals(real, small)[1] < .05 * normals(plain, small)[1]]         # Cycles bakes those black
    real[crushed] = plain[crushed]
    me = make_mesh(name, real, small)
    own = full.at(P[small].mean(1), unit(N[small].mean(1)))[0]      # each small triangle reads threads from one source triangle
    on = np.stack([full.bary(P[small[:, k]], own, inside=False) for k in range(3)], 1)
    runs = lambda X: np.einsum('fck,fkd->fcd', on, X[own]).reshape(-1, X.shape[2])
    for key, name in (('weave', robe_materials.WEAVE), ('trim', TMP + 'trim')):
        me.attributes.new(name, 'FLOAT_VECTOR', 'CORNER').data.foreach_set('vector', runs(getattr(src, key)).astype(np.float32).ravel())
    x, y = frames(low.V, low.F, low.uv, tri, N)
    here = lambda X: np.einsum('kj,kjc->kc', hw, X[hit])
    for name, a in ((robe_materials.WEAR, here(src.wear)), (TMP + 'eye', here(src.eye)), (TMP + 'x', x), (TMP + 'y', y), (TMP + 'z', N)):
        me.attributes.new(name, 'FLOAT_VECTOR', 'POINT').data.foreach_set('vector', a.astype(np.float32).ravel())
    for name, a in (('own', runs(src.uv)), ('picture', uv[small].reshape(-1, 2))):
        me.uv_layers.new(name=name).uv.foreach_set('vector', a.astype(np.float32).ravel())
    me.uv_layers['own'].active_render = True
    me.uv_layers.active = me.uv_layers['picture']
    for m in src.mats:
        me.materials.append(m)
    me.polygons.foreach_set('material_index', src.mat[own].astype(np.int32))
    me.polygons.foreach_set('use_smooth', np.ones(len(small), bool))
    me.normals_split_custom_set_from_vertices(unit(here(src.N)).tolist())
    o = bpy.data.objects.new(me.name, me)
    o[TMP + 'shot'] = True
    bpy.context.scene.collection.objects.link(o)
    return o


def give_off(kit, what, image):
    """A copy of a kit material that shines with one of its own properties, to be baked without lamps and without noise."""
    mat = kit.copy()
    N = C.Nodes(mat.node_tree)
    b = next(n for n in N.t.nodes if n.type == 'BSDF_PRINCIPLED')
    get = lambda k: b.inputs[k].links[0].from_socket if b.inputs[k].is_linked else \
        tuple(b.inputs[k].default_value)[:3] if b.inputs[k].type != 'VALUE' else b.inputs[k].default_value
    eye = kit.name[len(TMP):] in ('Sclera', 'Iris', 'Pupil')        # the wet front of the eye is smooth, whatever is behind it
    cloth = kit.name[len(TMP):] in robe_materials.CLOTH             # core glTF always reflects 4 %, the kit's cloth about 1 %:
    if what == 'colour':                                            # measured side by side, this brings both to the same tone
        c = N.v('SCALE', get('Base Color'), scale=.6) if cloth else get('Base Color')
    elif what == 'surface':
        ao = N.new('ShaderNodeAmbientOcclusion', samples=12)
        N.put(ao.inputs['Distance'], .20)
        rough = .10 if eye else N.sub(1, N.mul(N.sub(1, get('Roughness')), .3)) if cloth else get('Roughness')
        c = N.comb(ao.outputs['AO'], rough, get('Metallic'))
    else:
        n = b.inputs['Normal'].links[0].from_socket if b.inputs['Normal'].is_linked and not eye else \
            N.new('ShaderNodeNewGeometry').outputs['Normal']
        if kit.name == TMP + 'Skin':                                # in the kit, light spreading under the skin softens the relief
            n = N.v('ADD', N.v('SCALE', n, scale=.45), N.v('SCALE', N.new('ShaderNodeNewGeometry').outputs['Normal'], scale=.55))
        x, y, z = (N.v('DOT_PRODUCT', n, N.attr(TMP + a)) for a in 'xyz')
        c = N.v('ADD', N.v('SCALE', N.v('NORMALIZE', N.comb(x, y, N.max(z, .08))), scale=.5), (.5, .5, .5))
    for n in [n for n in N.t.nodes if n.type == 'OUTPUT_MATERIAL']:
        N.t.nodes.remove(n)
    e = N.new('ShaderNodeEmission')
    N.put(e.inputs[0], c)
    N.output(e.outputs[0])
    N.t.nodes.active = N.new('ShaderNodeTexImage', image=image)
    return mat


def photograph(o, size, texel, log):
    """The three pictures of an object: colour (linear), surface (occlusion, roughness, metal), normal. And what they cover."""
    scene = bpy.context.scene
    scene.render.engine = 'CYCLES'
    for k, v in dict(device='CPU', use_adaptive_sampling=False, use_denoising=False, max_bounces=0, samples=4).items():
        setattr(scene.cycles, k, v)
    scene.render.bake.margin, scene.render.bake.use_clear = 0, False
    fade = bpy.data.node_groups[TMP + 'DetailFade']                 # finer than the picture can hold: fades out
    for l in [l for l in fade.links if l.from_node.type == 'CAMERA']:
        to = l.to_socket
        fade.links.remove(l)
        to.default_value = 1
    next(n for n in fade.nodes if n.type == 'VALUE').outputs[0].default_value = texel
    for q in scene.objects:                                         # the originals lie on the very same surface: out of the way
        q.hide_render = TMP + 'shot' not in q
        q.select_set(q == o)
    bpy.context.view_layer.objects.active = o
    kit, used = list(o.data.materials), set(read(o.data.polygons, 'material_index', kind=np.int32).tolist())
    out = {}
    for what in ('colour', 'surface', 'normal'):
        img = bpy.data.images.new(TMP + what, size, size, alpha=True, float_buffer=True)
        img.colorspace_settings.name = 'Non-Color'
        img.pixels.foreach_set(np.full(size * size * 4, -9, np.float32))        # what is still -9 afterwards was never lit
        for i, m in enumerate(kit):
            o.data.materials[i] = give_off(m, what, img) if i in used else None
        t = time.time()
        bpy.ops.object.bake(type='EMIT')
        a = np.empty(size * size * 4, np.float32)
        img.pixels.foreach_get(a)
        a = a.reshape(size, size, 4)
        out[what], out['known'] = np.maximum(a[..., :3], 0), (a[..., 0] > -5) & (a[..., :3].max(2) > 0)
        bpy.data.images.remove(img)
        log(f'  {o.name[len(TMP):]} {what}: {time.time() - t:.0f} s')
    for i, m in enumerate(kit):
        o.data.materials[i] = m
    light = out['surface'][..., 0]
    light[:] = np.where(out['known'], .3 + .7 * light, 1)           # some sky light reaches even the deepest fold
    return out


def spread(a, known):
    """Fill the empty parts of a picture with the colours around them, so that nothing bleeds in at the seams."""
    if known.all() or min(known.shape) < 2:
        return a
    h, w = known.shape
    cell = lambda x: x.reshape(h // 2, 2, w // 2, 2, *x.shape[2:]).sum((1, 3))
    n = cell(known.astype(np.float32))
    small = spread(cell(a * known[..., None]) / np.maximum(n, 1)[..., None], n > 0)
    return np.where(known[..., None], a, small.repeat(2, 0).repeat(2, 1))


# ---------------------------------------------------------------------------------------------- hair, drawn into the picture

class Pen:
    """Draws on the skin picture at places given in space."""

    def __init__(self, low, on, size):
        self.s, self.uv, self.size = Surface(low.V, low.F[on]), low.uv[on], size
        hi, lo, _ = flat_size(low.V, low.F[on], low.uv[on])
        self.fine = np.sqrt(hi * lo) * size                         # texels per metre

    def at(self, P):
        """Picture position in texels, and texels per metre there, of the skin nearest to each point."""
        tri = np.array([self.s.tree.find_nearest(p)[2] for p in P.tolist()])
        return np.einsum('kj,kjc->kc', self.s.bary(P, tri), self.uv[tri]) * self.size - .5, self.fine[tri]

    def hairs(self, paths, radius, steps=48):
        """How much of each texel the hairs cover, 0..1. paths: hairs x points x 3, thinning out towards the tip."""
        H, K, _ = paths.shape
        t = np.linspace(0, 1, steps)
        i = np.minimum((t * (K - 1)).astype(int), K - 2)
        P = paths[:, i] + (paths[:, i + 1] - paths[:, i]) * (t * (K - 1) - i)[None, :, None]
        q, fine = self.at(P.reshape(-1, 3))
        length = np.linalg.norm(np.diff(paths, axis=1), axis=2).sum(1) / steps
        ink = (np.broadcast_to(radius, H) * 2 * length)[:, None] * np.clip(1.05 - t ** 2.2, 0, 1) * fine.reshape(H, steps) ** 2
        cover, at = np.zeros((self.size, self.size)), np.floor(q).astype(int)
        f = q - at
        for dx in (0, 1):
            for dy in (0, 1):
                x, y = np.clip(at[:, 0] + dx, 0, self.size - 1), np.clip(at[:, 1] + dy, 0, self.size - 1)
                np.add.at(cover, (y, x), ink.ravel() * np.abs(1 - dx - f[:, 0]) * np.abs(1 - dy - f[:, 1]))
        return 1 - np.exp(-cover)


def draw_face(shots, low, eyes, L, brows, fringe, tex):
    """Brows, hairline, the dark line of the lashes and the shade of the lids, straight into the pictures. Returns the place
    of a dark spot behind the lower lid, which the lash blades take their colour from."""
    pen = Pen(low, low.layer == 0, tex)
    hair = np.array(eyes_hair.HAIR['dark_brown'][2])
    lids = [[eyes_hair._smooth_line([r[k] for r in op], 3) for op in L.get('lids', {}).values()] for k in (3, 4)]
    line = lambda paths, r: pen.hairs(np.array([p[np.linspace(0, len(p) - 1, 9).astype(int)] for p in paths]), r) if paths else 0
    colour, surface = shots['colour'], shots['surface']
    for cover in (.94 * pen.hairs(brows, .00018), .95 * pen.hairs(fringe, .00036), .80 * line(lids[1], .00045), .35 * line(lids[0], .00025)):
        cover = np.asarray(cover)[..., None]
        colour[:] = colour * (1 - cover) + hair * cover
        surface[..., 1:2] = surface[..., 1:2] * (1 - cover) + .85 * cover
    y, x = np.mgrid[:tex, :tex]
    piece = labels(low.F, len(low.V))[low.F[:, 0]]
    spot = None
    for lab in np.unique(piece[low.layer == eyes]):
        uv = low.uv[piece == lab].reshape(-1, 2) * tex - .5
        mid = (uv.max(0) + uv.min(0)) / 2
        ball = np.hypot(x - mid[0], y - mid[1]) < np.linalg.norm(uv - mid, axis=1).max() + 3
        shade = (surface[..., 0] - .3) / .7
        colour[ball] *= (.40 + .60 * np.clip(shade * 1.25, 0, 1))[ball][:, None]        # the lids keep light off the white
        if spot is None:
            p = low.V[low.F[piece == lab]].reshape(-1, 3)
            spot = uv[p[:, 2].argmin()] * .86 + mid * .14
            ink = np.hypot(x - spot[0], y - spot[1]) < 7
            colour[ink], surface[ink], shots['normal'][ink] = hair * .8, (1, .6, 0), (.5, .5, 1)
    return (spot + .5) / tex


# ---------------------------------------------------------------------------------------------- the finished parts

def picture(name, a, srgb, folder, quality=90):
    """An image packed into the file as JPEG, which the glTF exporter passes on byte for byte. a: linear, 0..1."""
    h, w, _ = a.shape
    a = np.clip(a, 0, 1)
    if srgb:
        a = np.where(a <= .0031308, a * 12.92, 1.055 * a ** (1 / 2.4) - .055)
    img = bpy.data.images.new(name, w, h)
    img.pixels.foreach_set(np.dstack([a, np.ones((h, w))]).astype(np.float32).ravel())
    img.file_format, img.filepath_raw = 'JPEG', os.path.join(folder, name + '.jpg')
    img.save(quality=quality)
    bpy.data.images.remove(img)
    img = bpy.data.images.load(os.path.join(folder, name + '.jpg'))
    img.name = name
    img.colorspace_settings.name = 'sRGB' if srgb else 'Non-Color'
    img.pack()
    img.filepath = img.filepath_raw = ''
    return img


def plain_material(name, colour, surface, normal, both_sides):
    """Principled BSDF with three pictures, wired the way Blender's exporter turns into core glTF without extensions."""
    mat = bpy.data.materials.new(name)
    mat.use_nodes, mat.use_backface_culling = True, not both_sides
    mat.node_tree.nodes.clear()
    N = C.Nodes(mat.node_tree)
    tex = {k: N.new('ShaderNodeTexImage', image=i).outputs['Color'] for k, i in (('c', colour), ('s', surface), ('n', normal))}
    part = N.new('ShaderNodeSeparateColor')
    N.put(part.inputs[0], tex['s'])
    bend = N.new('ShaderNodeNormalMap')
    N.put(bend.inputs['Color'], tex['n'])
    b = N.principled(Base_Color=tex['c'], Roughness=part.outputs[1], Metallic=part.outputs[2], Normal=bend.outputs[0])
    N.output(b.outputs[0])
    g = bpy.data.node_groups.get('glTF Material Output') or bpy.data.node_groups.new('glTF Material Output', 'ShaderNodeTree')
    if not g.interface.items_tree:
        g.interface.new_socket('Occlusion', in_out='INPUT', socket_type='NodeSocketFloat')
    N.put(N.new('ShaderNodeGroup', node_tree=g).inputs['Occlusion'], part.outputs[0])
    N.layout()
    return mat, g


def finished(name, arm, V, F, N, uv, W, mat):
    me = make_mesh(name, V, F)
    me.uv_layers.new(name='UVMap').uv.foreach_set('vector', uv.astype(np.float32).ravel())
    me.materials.append(mat)
    me.polygons.foreach_set('use_smooth', np.ones(len(F), bool))
    me.normals_split_custom_set(N.reshape(-1, 3).tolist())
    o = bpy.data.objects.new(name, me)
    o.parent = arm
    set_weights(o, W, arm.data.bones)
    o.modifiers.new('Armature', 'ARMATURE').object = arm
    return o


def dress(arm, body=None, garments=None, tex=1024, log=print):
    """Build the game meshes for the character on this rig. Returns the new objects; everything else stays as it was."""
    t0, step = time.time(), lambda s: log(f'[look] {time.time() - t0:4.0f} s  {s}')
    ch = C.find_character(arm.name, body.name if body else None)
    if garments is not None:
        ch.garments = list(garments)
    ch.garments, ch.extras = ([o for o in x if not o.name.startswith('Game_')] for x in (ch.garments, ch.extras))
    bones, rng = arm.data.bones, np.random.default_rng(1)
    with Stage(ch) as st, tempfile.TemporaryDirectory() as folder:
        gear, L, lashes, brows, fringe = put_on_look(st.ch)
        d = bpy.data.objects
        if TMP + 'Strap' in d:
            cloth = Source(bones.keys())
            for o in st.ch.garments:
                cloth.add(o)
            cloth.close()
            fit_strap(d[TMP + 'Strap'], d[TMP + 'Strap_Buckle'], Surface(cloth.V, cloth.F[cloth.part != robe_materials.PART['hood']]),
                      cloth.W, bones)
        src = Source(bones.keys())
        src.add(st.ch.body, L['eye_faces'].get(st.ch.body.name, ()))
        for o in st.ch.garments + [settled(o, arm) for o in gear] + [eye_pair(st.ch, L, bones)]:
            src.add(o)
        src.close()
        step(f'look applied: {len(src.F)} triangles')

        poses = [bent(bones, {})] + strides(bones) + clip_poses(arm, st.scene, 34)
        V, F, layer = shown_part(src, poses, rng)
        step(f'{len(F)} triangles can show in {len(poses)} poses')
        eyes, wraps = (src.names.index(TMP + n) if TMP + n in src.names else -1 for n in ('Eyes', 'Wraps'))
        extra = [(*eyeball(c, r, 20)[:2], np.eye(len(bones))[np.full(121, bones.find('Head'))], eyes) for c, r in L['eyes']]
        if wraps >= 0:
            extra.append((*wrap_tubes(src, wraps, bones), wraps))
        blades = lash_blades(lashes, L['eyes'])
        ok = ~np.isin(layer, (eyes, wraps))
        v, f, l, w = reduce(src, V, F[ok], layer[ok], bones, TRIANGLES - sum(len(e[1]) for e in extra) - len(blades[1]))
        for ev, ef, ew, el in extra:
            v, f, l, w = np.r_[v, ev], np.r_[f, ef + len(v)], np.r_[l, np.full(len(ef), el)], np.r_[w, ew]
        step(f'reduced to {len(f)} triangles')

        apart = lambda P, k: P + k[:, None] * np.array((10., 0, 0))
        of = np.zeros(len(src.V), np.int64)
        of[src.F] = src.layer[:, None]
        full = Surface(apart(src.V, of), src.F)
        mid, n = v[f].mean(1), normals(v, f)[0]
        near = v[f] * .9 + mid[:, None] * .1
        tri, b = full.at(apart(near.reshape(-1, 3), np.repeat(l, 3)), np.repeat(n, 3, 0))
        want = np.einsum('kj,kjc->kc', b, src.N[tri]).reshape(-1, 3, 3)
        geo = np.isin(l, (eyes, wraps))
        N = np.where(geo[:, None, None], corner_normals(v, f), corner_normals(v, f, want))
        light = openness(v, f)

        lows, out, skin = {}, [], np.isin(l, (0, eyes))
        for name, ok in (('Skin', skin), ('Robe', ~skin)):
            at = np.unique(f[ok])
            low = lows[name] = SimpleNamespace(V=v[at], F=np.searchsorted(at, f[ok]), N=N[ok], layer=l[ok], W=w[at], light=light[ok])
            c = mid[ok]
            if name == 'Skin':
                hand = w[f[ok]].mean(1)[:, [i for i, b in enumerate(bones) if b.name.startswith(HAND)]].sum(1) > .5
                face = (c[:, 2] > L['chin'][2] - .022) & (c[:, 2] < L['hairline'] + .022) & (c[:, 1] < L['ear'][1] - .020) & \
                    (np.abs(c[:, 0]) < L['ear'][0])
                eye = low.layer == eyes
                density = np.select([eye, face, hand], [4., 2.3, 1.], .15 + .5 * light[ok])
                whole = face | eye
            else:
                density, whole = np.clip(.2 + 1.3 * light[ok], .2, 1), np.zeros(ok.sum(), bool)
            low.uv, piece = lay_flat(low.V, low.F, density, whole, 4 / tex)
            hi, lo, _ = flat_size(low.V, low.F, low.uv)
            low.texel = 1 / np.median((np.sqrt(hi * lo) * tex)[density > .95])
            low.shot = dense(TMP + name, low, full, src)
            step(f'{name}: {len(low.F)} triangles in {piece.max() + 1} pieces, {low.texel * 1000:.2f} mm per texel')
        for name, low in lows.items():
            shots = photograph(low.shot, tex, low.texel, log)
            u, r = (np.clip(low.uv.mean(1)[low.light > .8] * tex, 0, tex - 1).astype(int)).T
            shade = shots['surface'][r, u, 0].mean() if len(u) else 1
            step(f'{name}: photographed, occlusion {shade:.2f} where it is open, {shots["surface"][shots["known"]][:, 0].mean():.2f} overall')
            if shade < .75:                                         # three.js multiplies all sky light with it
                raise RuntimeError(f'{name}: the baked occlusion is much too dark, the character would be black in the game')
            if name == 'Skin':
                spot, n = draw_face(shots, low, eyes, L, brows, fringe, tex), len(low.V)
                bv, bf, bn = blades
                low.V, low.F, low.N = np.r_[low.V, bv], np.r_[low.F, bf + n], np.r_[low.N, bn]
                low.uv = np.r_[low.uv, np.tile(spot, (len(bf), 3, 1))]
                low.W = np.r_[low.W, np.eye(len(bones))[np.full(len(bv), bones.find('Head'))]]
            pics = [picture(f'Game_{name}_{k}', spread(shots[k], shots['known']), k == 'colour', folder)
                    for k in ('colour', 'surface', 'normal')]
            mat, group = plain_material('Game_' + name, *pics, both_sides=name == 'Robe')
            o = finished('Game_' + name, arm, low.V, low.F, low.N, low.uv, low.W, mat)
            out.append(o)
            st.keep += [o, o.data, mat, group, *pics]
        for o in out:
            st.was[0].collection.objects.link(o)
    step('done')
    return out
