"""Plays an action in Blender and records what the rig and the meshes really do. All numbers are world metres."""
import re
from contextlib import contextmanager

import numpy as np
from mathutils import Vector
from mathutils.bvhtree import BVHTree

import ws_rig
from qa_skin import Skin

SUB = 4                                                           # bone samples per frame (4 = 120 Hz)
FACE_CAMS = (-45, -20, 0, 20, 45)                                 # degrees around the head; 0 = straight in front
ADDS_POINTS = ('ARRAY', 'BEVEL', 'BOOLEAN', 'BUILD', 'DECIMATE', 'EDGE_SPLIT', 'MASK', 'MIRROR', 'MULTIRES', 'NODES', 'REMESH', 'SCREW', 'SKIN',
               'SOLIDIFY', 'SUBSURF', 'TRIANGULATE', 'WELD', 'WIREFRAME')
CLOTHES = re.compile('s1fit|outfit|garment|robe|coat|cloak|cape|mantle|hood|tunic|shirt|jersey|crop|sash|belt|strap|skirt|trouser|pants|shorts|'
                     'boot|shoe|glove', re.I)
OWN_SKIN = {'Head', *(f'{b}_{s}' for s in 'lr' for b in ('foot', 'ball', *(f'{x}_02' for x in ws_rig.FINGERS)))}      # what clothes seldom have


def unit(v):
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-12)


def visible(arm):
    """The visible meshes on the rig, largest first. Hidden ones, such as other clothes or simpler bodies, stay out of it."""
    return [o for o in ws_rig.deform_meshes(arm) if o.visible_get() and not o.hide_render]


def main_bones(o):
    """The bone with the most hold on each vertex; '' if there is none."""
    names = {g.index: g.name for g in o.vertex_groups if g.name in ws_rig.PARENT}
    return np.array([max(((g.weight, names[g.group]) for g in v.groups if g.group in names), default=(0, ''))[1] for v in o.data.vertices])


def looks_worn(o):
    """Clothes tell by their name, by the names of their materials, or by the marks that V68 has on its robe."""
    return 'S1Part' in o.data.attributes or any(CLOTHES.search(x.name) for x in (o, *o.data.materials) if x)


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
    """The body and its garments, with vertex classes taken from their existing weights."""

    def __init__(self, arm, garments=None, body=None):
        """Unless they are named: the body is the mesh called Body, or else the one with a head, feet and fingers of its
        own; garments are the ones that look worn and everything else that is not just on the head, as eyes and hair are."""
        objs = visible(arm)
        missing = {*(garments or ()), *([body] if body else ())} - {o.name for o in objs}
        if missing:
            raise ws_rig.RigError(f"No visible mesh on this armature is called {', '.join(sorted(missing))}. "
                                  f"There is: {', '.join(o.name for o in objs) or 'none'}")
        worn = lambda o: o.name in garments if garments else looks_worn(o)
        bones = {o: main_bones(o) for o in objs}
        able = [o for o in objs if o.name == body or not body and not worn(o)]
        if not able:
            raise ws_rig.RigError('No visible body mesh is skinned to this armature. Show the body, or name it with --body.')
        self.arm = arm
        self.body = b = max(able, key=lambda o: (o.name.lower() == 'body', len(OWN_SKIN & set(bones[o])), len(o.data.vertices)))
        self.garments = [o for o in objs if o is not b and (worn(o) or not garments and np.mean(bones[o] == 'Head') < .9)]
        self.names = {'body': b.name, 'garments': [o.name for o in self.garments],
                      'hidden': [o.name for o in ws_rig.deform_meshes(arm) if o not in objs], 'clothes_below_floor_mm': 0.}
        me = b.data
        self.main = main = bones[b]
        self.foot = {s: np.isin(main, [f'foot_{s}', f'ball_{s}', f'ball_leaf_{s}']) for s in 'lr'}
        self.fore = {s: np.isin(main, [f'ball_{s}', f'ball_leaf_{s}']) for s in 'lr'}
        if not all(x.any() for x in (*self.foot.values(), *self.fore.values())):
            raise ws_rig.RigError(f'The body mesh {b.name!r} has no skin on the feet, so nothing can be said about foot slide. '
                                  'If the real body is hidden, show it; if it is another mesh, name it with --body.')
        self.arms = np.array([n.startswith(('upperarm', 'lowerarm', 'hand', 'thumb', 'index', 'middle', 'ring', 'pinky'))
                              for n in main])
        self.head = main == 'Head'
        self.polys = [tuple(p.vertices) for p in me.polygons if not all(self.head[i] for i in p.vertices)]
        self.gpolys = {}
        self.face = self.covered = self.skin = None

    @contextmanager
    def plain(self):
        """Switch off what adds or removes points of the body, such as masks and subdivision: every point has to keep its bone."""
        off = [m for m in self.body.modifiers if m.show_viewport and m.type in ADDS_POINTS]
        for m in off:
            m.show_viewport = False
        try:
            yield
        finally:
            for m in off:
                m.show_viewport = True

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

    def read_rest(self, deps, joints):
        """Sort the body's skin in the rest pose: parts, face, and points the garments cover. joints: {bone: place}"""
        co, no = self.verts(self.body, deps, True)
        self.skin = Skin([tuple(p.vertices) for p in self.body.data.polygons], self.main, co, joints)
        rel = co - joints['Head']
        # Around the eyes, nose and mouth on the front of the head. V68: eyes sit 10 cm above the Head joint.
        self.face = np.flatnonzero(self.head & (rel[:, 2] > .035) & (rel[:, 2] < .150) & (np.abs(rel[:, 0]) < .055)
                                   & (rel[:, 1] < -.065) & (no[:, 1] < -.45))
        if len(self.face) > 220:
            self.face = self.face[np.linspace(0, len(self.face) - 1, 220).astype(int)]
        if len(self.face) < 12:
            raise ws_rig.RigError('Could not find the face on the body mesh; check the Head vertex group.')
        if self.garments:
            worn = [self.verts(g, deps) for g in self.garments]
            self.names['clothes_below_floor_mm'] = round(max(0., -float(min(v[:, 2].min() for v in worn))) * 1000, 1)
            cloth = [BVHTree.FromPolygons(v.tolist(), self.gpolys[g]) for v, g in zip(worn, self.garments)]
            skin = BVHTree.FromPolygons(co.tolist(), self.polys)
            self.covered = np.array([i for i in range(0, len(co), max(1, len(co) // 5000))
                                     if not self.head[i] and under(Vector(co[i]), Vector(no[i]), cloth, skin)], int)


def capture(arm, meshes, play, meta, see=True):
    """Play the action: bones and body at 120 Hz, the gaps between arms, legs and body every half frame.

    see=False leaves out the slow look at face and garments.
    """
    N, shift = meta['frames'][1], meta.get('first_frame', 1) - 1
    names = ws_rig.BONES
    rest = {b: np.array((arm.matrix_world @ arm.data.bones[b].matrix_local).to_3x3().normalized()) for b in names}
    t = np.arange((N - 1) * SUB + 1) / SUB + 1
    P = {b: np.empty((len(t), 3)) for b in names}
    D = {b: np.empty((len(t), 3, 3)) for b in names}
    low, gaps = np.empty((len(t), 2)), []                         # low: height over what the body stands on, over the world floor
    body, normal = [], []                                         # on whole frames
    feet = {s: np.empty((len(t), k.sum(), 3)) for s, k in meshes.foot.items()}
    root0 = np.array((arm.matrix_world @ arm.data.bones['root'].matrix_local).translation)
    hidden = [(o, o.hide_viewport) for o in ws_rig.deform_meshes(arm) if o is not meshes.body]
    for o, _ in hidden:                                           # plays faster without the garments
        o.hide_viewport = True
    try:
        for i, f in enumerate(t):
            deps = play.frame(f + shift)
            e = arm.evaluated_get(deps)
            for b in names:
                m = e.matrix_world @ e.pose.bones[b].matrix
                P[b][i] = m.translation
                D[b][i] = np.array(m.to_3x3().normalized()) @ rest[b].T
            co = meshes.verts(meshes.body, deps, i % SUB == 0)
            if i % SUB == 0:
                co, no = co
                body.append(co)
                normal.append(no)
            over = (co - P['root'][i]) @ D['root'][i][:, 2] + root0[2] if meta['platform'] else co[:, 2]
            low[i] = over.min(), co[:, 2].min()
            for s, k in meshes.foot.items():
                feet[s][i] = co[k]
            if i % 2 == 0:
                gaps.append(meshes.skin.gaps(co))
    finally:
        for o, h in hidden:
            o.hide_viewport = h
    cap = {'t': t, 'P': P, 'D': D, 'N': N, 'low': low, 'feet': feet, 'gaps': gaps, 'parents': ws_rig.PARENT, 'body': body, 'normal': normal}
    if see:
        cap['garment'] = [[meshes.verts(o, deps) for o in meshes.garments] for f in range(1, N + 1) for deps in [play.frame(f + shift)]]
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
