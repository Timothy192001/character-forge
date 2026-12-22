"""Plays an action in Blender and records what the rig and the meshes really do. All numbers are world metres."""
import numpy as np
from mathutils import Vector
from mathutils.bvhtree import BVHTree

import ws_rig

SUB = 4                                                           # bone samples per frame (4 = 120 Hz)
FACE_CAMS = (-45, -20, 0, 20, 45)                                 # degrees around the head; 0 = straight in front
GARMENT_WORDS = ('robe', 'coat', 'cloak', 'hood', 'tunic', 'sash', 'garment', 'skirt', 'cape', 'mantle')


def unit(v):
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-12)


def cloth_over(p, n, cloth, reach):
    """Does any cloth lie over this skin point? Two tilted rays help out where the first one slips through a seam."""
    tilt = Vector((.05, .03, .04))
    return any(c.ray_cast(p, d, reach)[0] for d in (n, n + tilt, n - tilt) for c in cloth)


def under(p, n, cloth, skin):
    """Is this skin point worn under a garment? Cloth lies right over it and 15 mm around it, with free air behind.

    So points along cuffs and collars, which come and go with every breath, do not count, and neither does a hand
    that hangs beside the coat: it has cloth in front of it as well, but there the body follows right behind.
    """
    a = n.orthogonal().normalized() * .015
    b = n.cross(a)
    return all(cloth_over(p + s - n * .010, n, cloth, .11) for s in (a, -a, b, -b)) and not skin.ray_cast(p + n * .004, n, .25)[0]


class Meshes:
    """The body (largest skinned mesh) and garments, with vertex classes taken from their existing weights."""

    def __init__(self, arm, garments=None):
        objs = [o for o in ws_rig.deform_meshes(arm) if not o.hide_render]
        missing = set(garments or ()) - {o.name for o in objs}
        if missing:
            raise ws_rig.RigError('No visible mesh on this armature is called ' + ', '.join(sorted(missing)))
        is_g = lambda o: (o.name in garments) if garments else any(w in o.name.lower() for w in GARMENT_WORDS)
        self.garments = [o for o in objs if is_g(o)]
        rest = [o for o in objs if not is_g(o)]
        if not rest:
            raise ws_rig.RigError('No body mesh is skinned to this armature.')
        self.arm, self.body = arm, rest[0]
        me = self.body.data
        names = {g.index: g.name for g in self.body.vertex_groups}
        main = []
        for v in me.vertices:
            g = [(x.weight, names.get(x.group, '')) for x in v.groups if names.get(x.group) in ws_rig.PARENT]
            main.append(max(g)[1] if g else '')
        main = np.array(main)
        self.foot = {s: np.isin(main, [f'foot_{s}', f'ball_{s}', f'ball_leaf_{s}']) for s in 'lr'}
        self.fore = {s: np.isin(main, [f'ball_{s}', f'ball_leaf_{s}']) for s in 'lr'}
        self.arms = np.array([n.startswith(('upperarm', 'lowerarm', 'hand', 'thumb', 'index', 'middle', 'ring', 'pinky'))
                              for n in main])
        self.head = main == 'Head'
        self.polys = [tuple(p.vertices) for p in me.polygons if not all(self.head[i] for i in p.vertices)]
        self.gpolys = {}
        self.face = self.covered = None

    def verts(self, o, deps, normals=False):
        e = o.evaluated_get(deps)
        me = e.to_mesh()
        n = len(me.vertices)
        co = np.empty(n * 3, np.float32)
        me.vertices.foreach_get('co', co)
        M = np.array(e.matrix_world)
        out = co = co.reshape(-1, 3) @ M[:3, :3].T + M[:3, 3]
        if normals:
            no = np.empty(n * 3, np.float32)
            me.vertex_normals.foreach_get('vector', no)
            out = co, unit(no.reshape(-1, 3) @ np.linalg.inv(M[:3, :3]))
        if o not in self.gpolys and o is not self.body:
            self.gpolys[o] = [tuple(p.vertices) for p in me.polygons]
        e.to_mesh_clear()
        return out

    def read_rest(self, deps, head_joint):
        """Pick face points, and body points the garments cover, in the rest pose."""
        co, no = self.verts(self.body, deps, True)
        rel = co - head_joint
        # Around the eyes, nose and mouth on the front of the head. V68: eyes sit 10 cm above the Head joint.
        self.face = np.flatnonzero(self.head & (rel[:, 2] > .035) & (rel[:, 2] < .150) & (np.abs(rel[:, 0]) < .055)
                                   & (rel[:, 1] < -.065) & (no[:, 1] < -.45))
        if len(self.face) > 220:
            self.face = self.face[np.linspace(0, len(self.face) - 1, 220).astype(int)]
        if len(self.face) < 12:
            raise ws_rig.RigError('Could not find the face on the body mesh; check the Head vertex group.')
        if self.garments:
            cloth = [BVHTree.FromPolygons(self.verts(g, deps).tolist(), self.gpolys[g]) for g in self.garments]
            skin = BVHTree.FromPolygons(co.tolist(), self.polys)
            self.covered = np.array([i for i in range(0, len(co), max(1, len(co) // 5000))
                                     if not self.head[i] and under(Vector(co[i]), Vector(no[i]), cloth, skin)], int)


def capture(arm, meshes, play, meta, see=True):
    """Play the action once on bones at 120 Hz and once with meshes at 30 Hz. see=False leaves out the face check."""
    N, shift = meta['frames'][1], meta.get('first_frame', 1) - 1
    names = ws_rig.BONES
    rest = {b: np.array((arm.matrix_world @ arm.data.bones[b].matrix_local).to_3x3().normalized()) for b in names}
    t = np.arange((N - 1) * SUB + 1) / SUB + 1
    P = {b: np.empty((len(t), 3)) for b in names}
    D = {b: np.empty((len(t), 3, 3)) for b in names}
    hidden = [(o, o.hide_viewport) for o in ws_rig.deform_meshes(arm)]
    for o, _ in hidden:                                           # bones alone play much faster
        o.hide_viewport = True
    try:
        for i, f in enumerate(t):
            e = arm.evaluated_get(play.frame(f + shift))
            for b in names:
                m = e.matrix_world @ e.pose.bones[b].matrix
                P[b][i] = m.translation
                D[b][i] = np.array(m.to_3x3().normalized()) @ rest[b].T
    finally:
        for o, h in hidden:
            o.hide_viewport = h
    cap = {'t': t, 'P': P, 'D': D, 'N': N, 'parents': ws_rig.PARENT, 'body': [], 'normal': [], 'garment': []}
    for f in range(1, N + 1):
        deps = play.frame(f + shift)
        co, no = meshes.verts(meshes.body, deps, True)
        cap['body'].append(co)
        cap['normal'].append(no)
        cap['garment'].append([meshes.verts(o, deps) for o in meshes.garments])
    if see:
        cap['face'], cap['exposed'] = look(cap, meshes)
    return cap


def look(cap, meshes):
    """Percent of the face each front camera sees, and percent of covered skin outside the garments, per frame."""
    N = cap['N']
    face, exposed = np.zeros((N, len(FACE_CAMS))), np.zeros(N)
    for f in range(N):
        co, no = cap['body'][f], cap['normal'][f]
        gt = [BVHTree.FromPolygons(g.tolist(), meshes.gpolys[o]) for g, o in zip(cap['garment'][f], meshes.garments)]
        trees = [BVHTree.FromPolygons(co.tolist(), meshes.polys)] + gt
        pts, nrm = co[meshes.face], no[meshes.face]
        for j, az in enumerate(FACE_CAMS):
            a = np.radians(az)
            to = unit(pts.mean(0) + np.array([np.sin(a), -np.cos(a), .02]) * 4.5 - pts)
            facing = (to * nrm).sum(1) > .12
            seen = 0
            for p, u in zip(pts[facing], to[facing]):
                o, u = Vector(p + u * .012), Vector(u)
                seen += not any(tr.ray_cast(o, u, 4.3)[0] for tr in trees)
            face[f, j] = 100 * seen / len(meshes.face)
        if gt:
            hit = sum(cloth_over(Vector(co[i] - no[i] * .002), Vector(no[i]), gt, .60) for i in meshes.covered)
            exposed[f] = 100 * (1 - hit / max(len(meshes.covered), 1))
    return face, exposed
