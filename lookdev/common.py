"""Shared parts of the V68 look-dev kit (Blender 4.3.2).

What this file guarantees for the other scripts:

* The rig, Body mesh, face landmarks and garments are FOUND, not assumed, so the kit follows V68 if it changes.
* Body geometry, UVs, weights, shape keys, bones and actions are never edited. Materials are swapped with
  object-level slot overrides, so the original materials stay on the mesh and `revert()` puts them back.
* Everything the kit creates is called LDK_... and lives in the collection LDK_LookDev.

"Rig space" below means the armature's own space (metres before the armature's 1.0909 object scale):
+Z up, -Y forward, +X = the character's left.
"""
import hashlib
import json
import re

import bpy
import numpy as np
from mathutils import Matrix, Vector
from mathutils.bvhtree import BVHTree
from mathutils.interpolate import poly_3d_calc
from mathutils.kdtree import KDTree

PREFIX = 'LDK_'
COLLECTION = 'LDK_LookDev'
CORE_BONES = {'pelvis', 'spine_01', 'spine_02', 'spine_03', 'neck_01', 'Head'} | {
    f'{b}_{s}' for s in 'lr' for b in ('clavicle', 'upperarm', 'lowerarm', 'hand', 'thigh', 'calf', 'foot', 'ball')}
RE_EYE = re.compile(r'eye(?!brow|lash|lid)|iris|cornea|sclera', re.I)
RE_BROW = re.compile(r'brow', re.I)
RE_LASH = re.compile(r'lash', re.I)
RE_HAIR = re.compile(r'hair|scalp|groom', re.I)
RE_MOUTH = re.compile(r'teeth|tooth|tongue|gum|mouth', re.I)
RE_GARMENT = re.compile(r'outfit|robe|coat|cloak|garment|tunic|hood|cape|mantle|sash|trouser|boot|belt|strap|'
                        r'wrap|bracer|leather|s1fit', re.I)


def log(*a):
    print('[lookdev]', *a, flush=True)


# ---------------------------------------------------------------------------------------------- finding V68

class Character:
    """The rig, its Body and its garments. Build with `find_character()`."""

    def __init__(self, arm, body, garments, extras):
        self.arm, self.body, self.garments, self.extras = arm, body, garments, extras
        self._cache = {}

    def to_rig(self, obj):
        """Matrix from an object's local space to rig space."""
        if obj.parent == self.arm and obj.parent_type == 'OBJECT':
            return obj.matrix_parent_inverse @ obj.matrix_basis
        return self.arm.matrix_world.inverted() @ obj.matrix_world

    def rest(self, obj):
        """Rest-pose vertex positions in rig space (N x 3)."""
        if obj.name not in self._cache:
            me = obj.data
            co = np.empty(len(me.vertices) * 3, np.float32)
            (me.shape_keys.reference_key.data if me.shape_keys else me.vertices).foreach_get('co', co)
            m = np.array(self.to_rig(obj))
            self._cache[obj.name] = co.reshape(-1, 3).astype(float) @ m[:3, :3].T + m[:3, 3]
        return self._cache[obj.name]

    def joint(self, name):
        return np.array(self.arm.data.bones[name].head_local)

    def bvh(self, objs, skip_faces=None):
        """Rest-pose ray-casting tree over some meshes, in rig space."""
        V, F, base = [], [], 0
        for o in objs:
            skip = (skip_faces or {}).get(o.name, ())
            V.append(self.rest(o))
            F += [[i + base for i in p.vertices] for p in o.data.polygons if p.index not in skip]
            base += len(V[-1])
        return BVHTree.FromPolygons(np.concatenate(V).tolist(), F) if F else None


def _shown(o):
    return not o.hide_render and not o.hide_get() and o.name in bpy.context.view_layer.objects


def _deformed_by(o, arm):
    return any(m.type == 'ARMATURE' and m.object == arm for m in o.modifiers)


def find_character(armature=None, body=None):
    arms = [o for o in bpy.data.objects if o.type == 'ARMATURE' and CORE_BONES <= set(o.data.bones.keys())]
    if armature:
        arms = [o for o in arms if o.name == armature]
    if not arms:
        raise SystemExit('[lookdev] No armature with the V68 bone names found' +
                         (f' called {armature!r}.' if armature else '. Open the Athlete V68 .blend first.'))
    if len(arms) > 1:                                   # several copies in the file: take the visible one that has a body
        arms.sort(key=lambda a: -sum(_shown(o) and _deformed_by(o, a) for o in bpy.data.objects if o.type == 'MESH'))
        log('several matching armatures; using', arms[0].name, '(choose with --armature)')
    arm = arms[0]
    if len(arm.data.bones) != 65:
        log(f'note: {len(arm.data.bones)} bones, V68 has 65')
    skinned = [o for o in bpy.data.objects if o.type == 'MESH' and not o.name.startswith(PREFIX)
               and (_deformed_by(o, arm) or o.parent == arm) and len(o.data.vertices)]
    shown = [o for o in skinned if _shown(o)]           # hidden Crop / Jersey / Shorts and LODs are left alone
    if body:
        B = bpy.data.objects[body]
    elif 'Body' in bpy.data.objects and bpy.data.objects['Body'] in skinned:
        B = bpy.data.objects['Body']
    else:
        cand = [o for o in shown if 'Head' in o.vertex_groups and not RE_GARMENT.search(o.name)
                and not re.search(r'lod[1-9]', o.name, re.I)]
        if not cand:
            raise SystemExit('[lookdev] No visible Body mesh found on ' + arm.name + ' (choose with --body).')
        B = max(cand, key=lambda o: len(o.data.vertices))
    garments, extras = [], []
    for o in shown:
        if o is B or re.search(r'lod[1-9]', o.name, re.I):
            continue
        names = [o.name] + [s.material.name for s in o.material_slots if s.material]
        head_part = any(r.search(n) for r in (RE_EYE, RE_BROW, RE_LASH, RE_HAIR, RE_MOUTH) for n in names)
        garment = 'S1Part' in o.data.attributes or any(RE_GARMENT.search(n) for n in names)
        (garments if garment else extras if head_part else garments).append(o)
    log(f'rig {arm.name!r}, body {B.name!r} ({len(B.data.vertices)} verts), garments {[o.name for o in garments]}, '
        f'head parts {[o.name for o in extras]}')
    return Character(arm, B, garments, extras)


# ---------------------------------------------------------------------------------------------- face landmarks

def _components(me):
    """Connected-component label of every vertex."""
    lab = np.arange(len(me.vertices))
    e = np.empty(len(me.edges) * 2, np.int32)
    me.edges.foreach_get('vertices', e)
    e = e.reshape(-1, 2)
    while True:
        m = np.minimum(lab[e[:, 0]], lab[e[:, 1]])
        new = lab.copy()
        np.minimum.at(new, e[:, 0], m)
        np.minimum.at(new, e[:, 1], m)
        new = new[new]
        if (new == lab).all():
            return lab
        lab = new


def fit_sphere(q):
    s = np.linalg.lstsq(np.c_[2 * q, np.ones(len(q))], (q ** 2).sum(1), rcond=None)[0]
    c, r = s[:3], float(np.sqrt(max(s[3] + (s[:3] ** 2).sum(), 0)))
    return c, r, float(np.abs(np.linalg.norm(q - c, axis=1) - r).mean())


def landmarks(ch):
    """Measured face landmarks in rig space. Cached on the character."""
    if 'landmarks' in ch._cache:
        return ch._cache['landmarks']
    P, head = ch.rest(ch.body), ch.joint('Head')
    crown = P[np.abs(P[:, 0]) < .1][:, 2].max()
    guess = head[2] + .4595 * (crown - head[2])                    # V68: eyes 1.6964, head base 1.6001, crown 1.810
    L = {'crown': crown, 'eyes': [], 'eye_src': []}

    # Eyeballs: a round, separate piece of mesh near where the eyes should be, in the Body or in its own object.
    for side in (1, -1):
        best = None
        for o in [ch.body] + [e for e in ch.extras if not (RE_BROW.search(e.name) or RE_LASH.search(e.name))]:
            Q = ch.rest(o)
            near = np.where((np.linalg.norm(Q - (side * .032, -.066, guess), axis=1) < .034) & (Q[:, 0] * side > 0))[0]
            if len(near) < 12:
                continue
            key = 'comp:' + o.name
            if key not in ch._cache:
                ch._cache[key] = _components(o.data)
            lab = ch._cache[key]
            for c in np.unique(lab[near]):
                idx = np.where(lab == c)[0]
                q = Q[idx]
                if len(idx) < 12 or np.ptp(q, 0).max() > .04 or (q[:, 0] * side < 0).any():
                    continue
                ctr, r, err = fit_sphere(q)
                if .008 < r < .02 and err < .0009 and (best is None or len(idx) > len(best[3])):
                    best = (ctr, r, o, idx)
        if best:
            L['eyes'].append((best[0], best[1]))
            # every piece that sits inside this eyeball (iris, cornea shells) belongs to the same source
            lab, Q = ch._cache['comp:' + best[2].name], ch.rest(best[2])
            near = np.linalg.norm(Q - best[0], axis=1) < best[1] * 1.3
            idx = np.concatenate([np.where(lab == c)[0] for c in np.unique(lab[near]) if near[lab == c].all()])
            L['eye_src'].append((best[2], np.sort(idx)))
    skip = {}
    for o, idx in L['eye_src']:
        s = set(idx.tolist())
        skip.setdefault(o.name, set()).update(p.index for p in o.data.polygons if p.vertices[0] in s)
    L['eye_faces'] = skip
    tree = L['tree'] = ch.bvh([ch.body], skip)
    L['tree_faces'] = [p.index for p in ch.body.data.polygons if p.index not in skip.get(ch.body.name, ())]

    def front(x, z):
        h = tree.ray_cast(Vector((x, -.6, z)), Vector((0, 1, 0)))[0]
        return np.array(h) if h else None

    if len(L['eyes']) < 2:                                         # no eyeball mesh: use the V68 numbers + the face surface
        log('no separate eyeball geometry found; placing new eyes at the V68 eye landmarks')
        L['eyes'], L['eye_src'] = [], []
        # The eyelid rim is where the surface seen from the front suddenly drops into the socket. An eyeball lies
        # against that rim, so fit a ball to it (radius kept in the human-to-stylised range).
        rim = []
        for x in np.arange(.014, .052, .0015):
            for up in (1, -1):
                col = [front(x, guess + up * k) for k in np.arange(0, .016, .0004)]
                col = [h for h in col if h is not None]
                rise = [h0[1] - h1[1] for h0, h1 in zip(col, col[1:])]
                if rise and max(rise) > .0020:                      # the wall of the socket: follow it out to its lip
                    k = int(np.argmax(rise)) + 1
                    while k < len(rise) and rise[k] > .0004:
                        k += 1
                    rim.append(col[k])
        x, y, r = .03025, -.0586, .012
        if len(rim) >= 12:
            rim = np.array(rim)
            # Height comes from the V68 landmark, size from the width of the opening (V68's face is built on the same
            # base head as this kit's stand-in, where that ratio is 1.1), depth from the thin lower lid resting on it.
            x = float(np.median(rim[:, 0]))
            r = float(np.clip(np.ptp(rim[:, 0]) / 2 * 1.1, .011, .0155))
            low = rim[rim[:, 2] < guess]
            low = low if len(low) > 4 else rim
            y = min(np.arange(-.078, -.040, .0002),
                    key=lambda y_: abs(np.linalg.norm(low - (x, y_, guess), axis=1).mean() - r - .0004))
            log(f'eyeballs fitted to the eyelid rim ({len(rim)} points)')
        else:
            h = front(x, guess)
            y = (h[1] if h is not None else -.0706) + r - .0004
            log('no eyelid opening found either: check the eyes by hand')
        for side in (1, -1):
            L['eyes'].append((np.array((side * x, y, guess)), float(r)))
    eye = np.mean([c * (np.sign(c[0]), 1, 1) for c, _ in L['eyes']], 0)
    L['eye'] = eye                                                 # the left eye centre; mirror X for the right
    ez = eye[2]

    # Profile down the middle of the face: nose tip, then the mouth slit as the deepest notch under it.
    zs = np.arange(ez - .012, head[2] - .03, -.0005)
    pro = np.array([(z, h[1]) for z in zs for h in [front(.0004, z)] if h is not None])
    up = pro[(pro[:, 0] > ez - .062)]
    nose = up[up[:, 1].argmin()]
    L['nose'] = np.array((0, nose[1], nose[0]))
    m = pro[(pro[:, 0] < nose[0] - .014) & (pro[:, 0] > nose[0] - .046)]
    base = np.interp(m[:, 0][::-1], [m[-1, 0], m[0, 0]], [m[-1, 1], m[0, 1]])[::-1]
    notch = m[(m[:, 1] - base).argmax()]
    lip_y = pro[np.abs(pro[:, 0] - notch[0]) < .009][:, 1].min()
    L['mouth'] = np.array((0, lip_y, notch[0]))
    low = pro[(pro[:, 0] < notch[0] - .022) & (pro[:, 0] > notch[0] - .05)]
    L['chin'] = np.array((0, *low[low[:, 1].argmin()][::-1])) if len(low) else L['mouth'] - (0, 0, .03)
    e = P[(np.abs(P[:, 2] - ez + .012) < .03) & (P[:, 0] > 0) & (P[:, 0] < .12)]
    L['ear'] = e[e[:, 0].argmax()]
    ck = front(eye[0] * 1.25, nose[0] + .004)
    L['cheek'] = ck if ck is not None else np.array((eye[0] * 1.25, eye[1], nose[0]))
    L['hairline'] = ez + .66 * (crown - ez)
    hd = P[(P[:, 2] > ez) & (np.abs(P[:, 0]) < .12)]
    L['skull'] = np.array((0, (hd[:, 1].min() + hd[:, 1].max()) / 2, ez))
    ch._cache['landmarks'] = L
    f = lambda v: tuple(round(float(x), 4) for x in v)
    log('landmarks: eye', f(eye), 'r', round(L['eyes'][0][1], 4), 'nose', f(L['nose']), 'mouth', f(L['mouth']),
        'chin', f(L['chin']), 'ear', f(L['ear']), 'crown', round(float(crown), 4))
    return L


# ---------------------------------------------------------------------------------------------- objects that follow Body

def collection():
    c = bpy.data.collections.get(COLLECTION) or bpy.data.collections.new(COLLECTION)
    if c.name not in bpy.context.scene.collection.children:
        bpy.context.scene.collection.children.link(c)
    return c


def remove(name):
    o = bpy.data.objects.get(name)
    if o:
        d = o.data
        bpy.data.objects.remove(o)
        if d and d.users == 0:
            bpy.data.batch_remove([d])


def new_mesh(ch, name, V, F, materials=(), face_mat=None, attrs=None, smooth=True):
    """A kit mesh in rig space, parented to the armature. attrs: {name: N x 3 per-vertex array}."""
    remove(name)
    me = bpy.data.meshes.new(name)
    me.from_pydata(np.asarray(V, float).tolist(), [], [list(map(int, f)) for f in F])
    for m in materials:
        me.materials.append(m)
    if face_mat is not None:
        me.polygons.foreach_set('material_index', np.asarray(face_mat, np.int32))
    me.polygons.foreach_set('use_smooth', np.full(len(me.polygons), smooth))
    for k, a in (attrs or {}).items():
        me.attributes.new(k, 'FLOAT_VECTOR', 'POINT').data.foreach_set('vector', np.asarray(a, np.float32).ravel())
    me.update()
    o = bpy.data.objects.new(name, me)
    collection().objects.link(o)
    o.parent = ch.arm
    return o


def _nearest(ch, src, anchors, k, subset=None):
    P = ch.rest(src)
    ids = np.arange(len(P)) if subset is None else np.asarray(subset)
    kd = KDTree(len(ids))
    for j, i in enumerate(ids):
        kd.insert(P[i], int(i))
    kd.balance()
    out = []
    for a in anchors:
        hit = kd.find_n(Vector(a), k)
        w = np.array([1 / (h[2] + 1e-4) for h in hit])
        out.append(([h[1] for h in hit], w / w.sum()))
    return out


def _under(ch, anchors):
    """The spot of the Body's skin under each anchor: (positions, its polygon's corners and their exact shares)."""
    L, P, me = landmarks(ch), ch.rest(ch.body), ch.body.data
    at, near = np.empty((len(anchors), 3)), []
    for u, a in enumerate(anchors):
        p, _, f, _ = L['tree'].find_nearest(Vector(a))
        ids = list(me.polygons[L['tree_faces'][f]].vertices)
        near.append((ids, poly_3d_calc([Vector(P[j]) for j in ids], p)))
        at[u] = p
    k = max(len(i) for i, _ in near)
    return at, [(i + i[:1] * (k - len(i)), np.array(list(w) + [0.] * (k - len(i)))) for i, w in near]


def _patches(ch, at, near, count=16):
    """The skin points round each spot (indices, weights) that show how the skin there turns when a face moves."""
    me, P = ch.body.data, ch.rest(ch.body)
    N = np.empty(len(me.vertices) * 3, np.float32)
    me.vertices.foreach_get('normal', N)
    N = N.reshape(-1, 3)
    skin = np.setdiff1d(np.arange(len(P)), [i for o, ids in landmarks(ch)['eye_src'] if o == ch.body for i in ids])
    kd = KDTree(len(skin))
    for i in skin:
        kd.insert(P[i], int(i))
    kd.balance()
    ids, w = np.zeros((len(at), count), int), np.zeros((len(at), count))
    for u, (p, (corner, share)) in enumerate(zip(at, near)):
        hit = kd.find_n(Vector(p), count * 2)
        n = sum(N[i] * x for i, x in zip(corner, share))
        hit = [h for h in hit if N[h[1]].dot(n) > .3 * np.linalg.norm(n)][:count] or hit[:count]   # not the other lid
        d = np.array([h[2] for h in hit])
        ids[u, :len(hit)], w[u, :len(hit)] = [h[1] for h in hit], np.exp(-(d / max(d.mean(), 1e-6)) ** 2)
    return ids, w / w.sum(1, keepdims=True)


def _turns(P, moved, ids, w):
    """The rotation of every patch between two shapes of the skin (N x 3 x 3)."""
    a, b = P[ids], moved[ids]
    a, b = a - (a * w[..., None]).sum(1, keepdims=True), b - (b * w[..., None]).sum(1, keepdims=True)
    u, _, vt = np.linalg.svd(np.einsum('nki,nkj,nk->nij', a, b, w))
    flip = np.sign(np.linalg.det(np.einsum('nji,nkj->nik', vt, u)))
    vt[:, 2] *= np.where(flip == 0, 1, flip)[:, None]
    return np.einsum('nji,nkj->nik', vt, u)


def _swing(at, move, centre, share=1.):
    """The rotation round `centre` that carries each spot to its new place, or `share` times as far (N x 3 x 3)."""
    a, b = at - centre, at + move - centre
    a, b = (v / np.linalg.norm(v, axis=1, keepdims=True) for v in (a, b))
    x = np.cross(a, b)
    s = np.linalg.norm(x, axis=1)
    x, t = x / np.maximum(s, 1e-12)[:, None], np.arctan2(s, (a * b).sum(1)) * share
    K = np.zeros((len(a), 3, 3))
    K[:, 0, 1], K[:, 0, 2], K[:, 1, 2] = -x[:, 2], x[:, 1], -x[:, 0]
    K -= K.transpose(0, 2, 1)
    return np.eye(3) + np.sin(t)[:, None, None] * K + (1 - np.cos(t))[:, None, None] * K @ K


def key_deltas(ch, src):
    """Yields (shape key, how far it moves every vertex of `src`, in rig space) for each key in use."""
    sk = src.data.shape_keys
    if not sk:
        return
    n, rot = len(src.data.vertices), np.array(ch.to_rig(src))[:3, :3]
    buf, ref = np.empty(n * 3, np.float32), np.empty(n * 3, np.float32)
    for kb in sk.key_blocks:
        if kb != sk.reference_key and not kb.mute:
            kb.data.foreach_get('co', buf)
            kb.relative_key.data.foreach_get('co', ref)
            yield kb, (buf - ref).reshape(-1, 3).astype(float) @ rot.T


def driven_key(obj, kb, co, halfway=False):
    """Set the shape key on `obj` that copies the slider of `kb`, the original character's key.
    halfway: a second key for the same slider, strongest at 0.5 and gone at 0 and 1, because lids move in an arc."""
    if not obj.data.shape_keys:
        obj.shape_key_add(name='Basis', from_mix=False)
    name = kb.name + (' halfway' if halfway else '')
    nk = obj.data.shape_keys.key_blocks.get(name)
    if not nk:
        nk = obj.shape_key_add(name=name, from_mix=False)
        nk.slider_min, nk.slider_max = kb.slider_min, kb.slider_max
        dr = nk.driver_add('value').driver
        dr.type = 'SCRIPTED' if halfway else 'SUM'
        var = dr.variables.new()
        var.name, var.type = 'v', 'SINGLE_PROP'
        t = var.targets[0]
        t.id_type, t.id = 'KEY', kb.id_data
        t.data_path = f'key_blocks["{bpy.utils.escape_identifier(kb.name)}"].value'
        if halfway:
            dr.expression = '4 * v * (1 - v)'                       # simple enough to run without allowing scripts
    nk.data.foreach_set('co', np.asarray(co, np.float32).ravel())
    return nk


def follow(ch, obj, anchors, src=None, k=4, subset=None, keys=True, rigid=None, skin=False, turn=True):
    """Make a kit mesh move exactly like the skin it sits on.

    anchors: one rest position per vertex (all vertices of a hair share its root, so hairs stay straight).
    Copies blended bone weights, and mirrors any shape key that moves those spots (brow raise, blink, gaze...)
    with a driver that reads the original key. rigid=(point indices) fits a rotation instead: used for eyeballs.
    skin=True, for things on the face: uses the exact spot of the Body under each anchor instead of its nearest points
    (a 0.6 mm hair would otherwise sink or float), and turns each hair with the skin it grows from. turn=False: only
    shift it. turn=(centre, share): swing it round a point, as eyelids do round the eyeball.
    """
    src = src or ch.body
    anchors = np.asarray(anchors, float)
    uniq, inv = np.unique(anchors.round(6), axis=0, return_inverse=True)
    inv = inv.ravel()
    if subset is None and src == ch.body and ch._cache.get('landmarks', {}).get('eye_src'):
        eyes = [i for o, i in ch._cache['landmarks']['eye_src'] if o == src]
        if eyes:                                                    # lids, not the eyeballs behind them, carry the hairs
            subset = np.setdiff1d(np.arange(len(src.data.vertices)), np.concatenate(eyes))
    at, near = _under(ch, uniq) if skin else (uniq, _nearest(ch, src, uniq, k, subset))
    if not _deformed_by(src, ch.arm):                              # a rigid source object: ride on it instead
        m = ch.to_rig(src)
        obj.parent, obj.matrix_parent_inverse = src, m.inverted()
    else:
        gname = [g.name for g in src.vertex_groups]
        bones = ch.arm.data.bones
        table = []
        for ids, w in near:
            acc = {}
            for i, x in zip(ids, w):
                for g in src.data.vertices[i].groups:
                    if gname[g.group] in bones and g.weight > 0:
                        acc[gname[g.group]] = acc.get(gname[g.group], 0) + g.weight * x
            top = sorted(acc.items(), key=lambda t: -t[1])[:4] or [('Head', 1.)]
            s = sum(x for _, x in top)
            table.append([(n, x / s) for n, x in top])
        members = [[] for _ in uniq]
        for v, u in enumerate(inv):
            members[u].append(v)
        for u, t in enumerate(table):
            for n, x in t:
                (obj.vertex_groups.get(n) or obj.vertex_groups.new(name=n)).add(members[u], x, 'REPLACE')
        if not any(m.type == 'ARMATURE' for m in obj.modifiers):
            obj.modifiers.new('Armature', 'ARMATURE').object = ch.arm
    if not (keys and src.data.shape_keys):
        return obj
    V = np.empty(len(obj.data.vertices) * 3, np.float32)
    obj.data.vertices.foreach_get('co', V)
    V = V.reshape(-1, 3).astype(float)
    P = ch.rest(src)
    ids = np.array([i for i, _ in near])
    w = np.array([x for _, x in near])[..., None]
    patch, made = None, 0
    for kb, d in key_deltas(ch, src):
        if rigid is not None:
            a = P[rigid]
            b = a + d[rigid]
            if np.abs(d[rigid]).max() < 5e-5:
                continue
            R = _turns(P, P + d, np.asarray(rigid)[None], np.full((1, len(a)), 1 / len(a)))[0]
            delta = (V - a.mean(0)) @ R.T + b.mean(0) - V
        else:
            move = (d[ids] * w).sum(1)
            if np.abs(move).max() < 5e-5:
                continue
            delta = move[inv]
            if skin and turn:
                if turn is True:
                    patch = patch or _patches(ch, at, near)
                R = _turns(P, P + d, *patch) if patch else _swing(at, move, *turn)
                arm_ = V - at[inv]
                delta = delta + np.einsum('nij,nj->ni', R[inv], arm_) - arm_
        driven_key(obj, kb, V + delta)
        made += 1
    if made:
        log(f'{obj.name}: follows {made} expression / gaze shape keys of {src.name}')
    return obj


def parent_to_bone(ch, obj, bone):
    """Attach a rest-space object rigidly to one bone (correct whatever pose the rig is in now)."""
    b = ch.arm.data.bones[bone]
    obj.parent, obj.parent_type, obj.parent_bone = ch.arm, 'BONE', bone
    obj.matrix_parent_inverse = (b.matrix_local @ Matrix.Translation((0, b.length, 0))).inverted()
    obj.matrix_basis = Matrix()


# ---------------------------------------------------------------------------------------------- reversible materials

def override(obj, slot, mat):
    """Show `mat` in a slot at object level. The mesh keeps its own material."""
    rec = json.loads(obj.get('ldk_slots', '{}'))
    if not obj.material_slots:
        obj.data.materials.append(None)
        rec['added'] = True
        slot = 0
    s = obj.material_slots[slot]
    if str(slot) not in rec:
        rec[str(slot)] = [s.link, s.material.name if s.link == 'OBJECT' and s.material else None]
    s.link = 'OBJECT'
    s.material = mat
    obj['ldk_slots'] = json.dumps(rec)


def assign_faces(obj, faces, mat):
    """Give some faces of a mesh their own slot (used only when eyeballs share the skin's slot)."""
    me = obj.data
    if 'ldk_faces' in obj:
        idx = len(me.materials) - 1
    else:
        while not me.materials:
            override(obj, 0, None)
        old = {}
        for f in faces:
            old.setdefault(me.polygons[f].material_index, []).append(f)
        me.materials.append(None)
        idx = len(me.materials) - 1
        obj['ldk_faces'] = json.dumps({str(k): v for k, v in old.items()})
        for f in faces:
            me.polygons[f].material_index = idx
    obj.material_slots[idx].link = 'OBJECT'
    obj.material_slots[idx].material = mat


SCENE_KEEP = ('render.engine', 'render.resolution_x', 'render.resolution_y', 'render.resolution_percentage', 'render.fps',
              'render.fps_base', 'render.film_transparent', 'render.use_compositing', 'render.use_sequencer', 'render.use_border',
              'render.use_simplify', 'render.filepath', 'view_settings.view_transform', 'view_settings.look',
              'view_settings.exposure', 'view_settings.gamma')


def remember_scene():
    """Note the scene's own camera, world and main render settings before the kit changes them, so revert() can put them
    back. Called again it does nothing."""
    sc = bpy.context.scene
    if 'ldk_scene' not in sc:
        keep = {k: getattr(getattr(sc, k.split('.')[0]), k.split('.')[1]) for k in SCENE_KEEP}
        own = lambda d: d.name if d and not d.name.startswith(PREFIX) else None
        sc['ldk_scene'] = json.dumps(dict(keep, world=own(sc.world), camera=own(sc.camera)))


def _restore_scene():
    for sc in bpy.data.scenes:
        if 'ldk_scene' in sc:
            keep = json.loads(sc['ldk_scene'])
            sc.world = bpy.data.worlds.get(keep.pop('world') or '')
            sc.camera = bpy.data.objects.get(keep.pop('camera') or '')
            for k, v in keep.items():
                try:
                    setattr(getattr(sc, k.split('.')[0]), k.split('.')[1], v)
                except TypeError:                                   # e.g. a look that this Blender does not have
                    pass
            del sc['ldk_scene']


def made_by_kit():
    """Everything in the file whose name starts with LDK_, of any type: [(type, datablock)]."""
    skip = ('screens', 'window_managers', 'workspaces', 'libraries')
    return [(p.identifier, d) for p in bpy.data.bl_rna.properties if p.type == 'COLLECTION' and p.identifier not in skip
            for d in getattr(bpy.data, p.identifier) if d.name.startswith(PREFIX)]


def revert():
    """Remove everything the kit added, restore every original material, and give the scene its own camera, world and
    render settings back."""
    for o in list(bpy.data.objects):
        if o.type != 'MESH' or o.name.startswith(PREFIX):
            continue
        if 'ldk_faces' in o:
            for k, fs in json.loads(o['ldk_faces']).items():
                for f in fs:
                    o.data.polygons[f].material_index = int(k)
            o.data.materials.pop(index=len(o.data.materials) - 1)
            del o['ldk_faces']
        if 'ldk_slots' in o:
            rec = json.loads(o['ldk_slots'])
            added = rec.pop('added', False)
            for k, (link, name) in rec.items():
                s = o.material_slots[int(k)]
                s.link = 'OBJECT'
                s.material = bpy.data.materials.get(name) if name else None
                s.link = link
            if added:
                o.data.materials.clear()
            del o['ldk_slots']
        for a in [a.name for a in o.data.attributes if a.name.startswith(PREFIX)]:
            o.data.attributes.remove(o.data.attributes[a])
    _restore_scene()
    bpy.data.batch_remove([o for o in bpy.data.objects if o.name.startswith(PREFIX)])
    for sc in [x for x in bpy.data.scenes if x.name.startswith(PREFIX)]:
        if len(bpy.data.scenes) > 1:
            bpy.data.scenes.remove(sc)
    bpy.data.batch_remove([d for kind, d in made_by_kit() if kind != 'scenes'])
    log('reverted: kit objects removed, original materials restored')


def fingerprint(ch):
    """Hashes of what must never change: Body shape, UVs, weights, shape keys, bones, set-up and every action."""
    def h(*parts):
        m = hashlib.sha256()
        for p in parts:
            m.update(p.tobytes() if isinstance(p, np.ndarray) else repr(p).encode())
        return m.hexdigest()[:12]

    def grab(coll, attr, n):
        a = np.empty(len(coll) * n, np.float32)
        coll.foreach_get(attr, a)
        return a
    out = {'bones': h([(b.name, b.parent.name if b.parent else '', [round(x, 6) for r in b.matrix_local for x in r])
                       for b in ch.arm.data.bones])}
    for o in [ch.body] + ch.garments + ch.extras:
        me = o.data
        loops = np.empty(len(me.loops), np.int32)
        me.loops.foreach_get('vertex_index', loops)
        out['shape:' + o.name] = h(grab(me.vertices, 'co', 3), loops)
        place = () if o.animation_data else (o.matrix_basis, o.matrix_parent_inverse)
        out['setup:' + o.name] = h([round(x, 6) for m in place for r in m for x in r], o.parent.name if o.parent else '',
                                   [(m.name, m.type, m.show_render) for m in o.modifiers], [g.name for g in o.vertex_groups])
        out['uv:' + o.name] = h(*[grab(u.data, 'uv', 2) for u in me.uv_layers])
        out['weights:' + o.name] = h([(g.group, round(g.weight, 6)) for v in me.vertices for g in v.groups])
        out['keys:' + o.name] = h(*[x for k in (me.shape_keys.key_blocks if me.shape_keys else [])
                                    for x in (k.name, grab(k.data, 'co', 3))])
    for a in bpy.data.actions:
        if not a.name.startswith(PREFIX):
            out['action:' + a.name] = h(*[x for c in a.fcurves
                                          for x in (c.data_path, c.array_index, grab(c.keyframe_points, 'co', 2))])
    return out


def compare(before, after):
    bad = sorted(k for k in before if after.get(k) != before[k]) + sorted(set(after) - set(before))
    log('safety check:', f'{len(before)} items unchanged (bones, shape, UVs, weights, shape keys, set-up, actions)' if not bad
        else 'CHANGED ' + ', '.join(bad))
    return bad


# ---------------------------------------------------------------------------------------------- writing node graphs

class Nodes:
    """Small helper so a shader reads like arithmetic. Every argument can be a number, a colour or a socket."""

    def __init__(self, tree):
        self.t = tree

    def new(self, kind, **props):
        n = self.t.nodes.new(kind)
        for k, v in props.items():
            setattr(n, k, v)
        return n

    def put(self, sock, val):
        if val is None:
            return
        if isinstance(val, bpy.types.NodeSocket):
            self.t.links.new(val, sock)
        elif hasattr(sock.default_value, '__len__'):
            n = len(sock.default_value)
            v = [val] * n if isinstance(val, (int, float)) else [float(x) for x in val]
            sock.default_value = (v + [1.])[:n]
        else:
            sock.default_value = float(val)

    def m(self, op, a, b=None, c=None, clamp=False):
        n = self.new('ShaderNodeMath', operation=op, use_clamp=clamp)
        for s, v in zip(n.inputs, (a, b, c)):
            self.put(s, v)
        return n.outputs[0]

    def add(self, *a):
        r = a[0]
        for x in a[1:]:
            r = self.m('ADD', r, x)
        return r

    def mul(self, *a):
        r = a[0]
        for x in a[1:]:
            r = self.m('MULTIPLY', r, x)
        return r

    def sub(self, a, b):
        return self.m('SUBTRACT', a, b)

    def inv(self, a):
        return self.m('SUBTRACT', 1, a)

    def max(self, *a):
        r = a[0]
        for x in a[1:]:
            r = self.m('MAXIMUM', r, x)
        return r

    def sat(self, a):
        return self.m('ADD', a, 0, clamp=True)

    def v(self, op, a, b=None, scale=None):
        n = self.new('ShaderNodeVectorMath', operation=op)
        self.put(n.inputs[0], a)
        self.put(n.inputs[1], b)
        if scale is not None:
            self.put(n.inputs['Scale'], scale)
        return n.outputs[1 if op in ('LENGTH', 'DISTANCE', 'DOT_PRODUCT') else 0]

    def sep(self, v):
        n = self.new('ShaderNodeSeparateXYZ')
        self.put(n.inputs[0], v)
        return n.outputs[0], n.outputs[1], n.outputs[2]

    def comb(self, x=0, y=0, z=0):
        n = self.new('ShaderNodeCombineXYZ')
        for s, v in zip(n.inputs, (x, y, z)):
            self.put(s, v)
        return n.outputs[0]

    def smooth(self, x, lo, hi):
        """0 at lo, 1 at hi, eased (lo may be larger than hi)."""
        n = self.new('ShaderNodeMapRange', interpolation_type='SMOOTHSTEP')
        for s, v in zip(n.inputs, (x, lo, hi, 0, 1)):
            self.put(s, v)
        return n.outputs[0]

    def mix(self, f, a, b, blend='MIX'):
        n = self.new('ShaderNodeMix', data_type='RGBA', blend_type=blend)
        for i, v in ((0, f), (6, a), (7, b)):
            self.put(n.inputs[i], v)
        return n.outputs[2]

    def mixf(self, f, a, b):
        n = self.new('ShaderNodeMix', data_type='FLOAT')
        for i, v in ((0, f), (2, a), (3, b)):
            self.put(n.inputs[i], v)
        return n.outputs[0]

    def noise(self, vec, scale, detail=2, rough=.5, distort=0):
        n = self.new('ShaderNodeTexNoise')
        for k, v in (('Vector', vec), ('Scale', scale), ('Detail', detail), ('Roughness', rough), ('Distortion', distort)):
            self.put(n.inputs[k], v)
        return n.outputs['Fac']

    def voronoi(self, vec, scale, feature='F1', random=1, out='Distance'):
        n = self.new('ShaderNodeTexVoronoi', feature=feature)
        for k, v in (('Vector', vec), ('Scale', scale), ('Randomness', random)):
            self.put(n.inputs[k], v)
        return n.outputs[out]

    def blob(self, p, centre, radius):
        """Soft ellipsoid mask: 1 at the centre, 0 at `radius` (number or xyz)."""
        r = (radius,) * 3 if isinstance(radius, (int, float)) else radius
        return self.smooth(self.v('LENGTH', self.v('DIVIDE', self.v('SUBTRACT', p, centre), r)), 1, .15)

    def attr(self, name, out='Vector'):
        return self.new('ShaderNodeAttribute', attribute_name=name).outputs[out]

    def tint(self, colour, factor, ratio):
        """Multiply a colour by `ratio` where factor = 1: keeps the underlying tone and only shifts it."""
        return self.mix(factor, colour, self.v('MULTIPLY', colour, ratio))

    def bump(self, height, metres, strength=1, normal=None):
        """height 0..1 -> a real depth in metres."""
        n = self.new('ShaderNodeBump')
        for k, v in (('Height', height), ('Distance', metres), ('Strength', strength), ('Normal', normal)):
            self.put(n.inputs[k], v)
        return n.outputs[0]

    def principled(self, **inp):
        n = self.new('ShaderNodeBsdfPrincipled')
        for k, v in inp.items():
            self.put(n.inputs[k.replace('_', ' ')], v)
        return n

    def output(self, shader, target='ALL'):
        n = self.new('ShaderNodeOutputMaterial', target=target)
        self.t.links.new(shader, n.inputs['Surface'])
        return n

    def layout(self):
        """Place nodes in columns by distance from the output so the graph is readable in Blender."""
        depth = {n: 0 for n in self.t.nodes}
        for _ in range(len(depth)):
            moved = False
            for l in self.t.links:
                d = depth[l.to_node] + 1
                if d > depth[l.from_node]:
                    depth[l.from_node] = d
                    moved = True
            if not moved:
                break
        row = {}
        for n, d in depth.items():
            n.location = (-230 * d, -row.get(d, 0))
            n.hide = n.bl_idname in ('ShaderNodeMath', 'ShaderNodeVectorMath', 'ShaderNodeMix', 'ShaderNodeMapRange')
            row[d] = row.get(d, 0) + (50 if n.hide else 330)


def material(name):
    """A fresh, empty node material (rebuilt in place, so re-running never leaves copies)."""
    m = bpy.data.materials.get(name) or bpy.data.materials.new(name)
    m.use_nodes = True
    m.node_tree.nodes.clear()
    return m, Nodes(m.node_tree)


def rest_position(N, obj):
    """Shader socket with the undeformed local position in metres. It does not swim when the body moves."""
    me = obj.data
    loc, size = np.array(me.texspace_location), np.array(me.texspace_size)
    g = N.new('ShaderNodeTexCoord').outputs['Generated']
    return N.v('ADD', N.v('MULTIPLY', g, 2 * size), loc - size)


PIXEL = PREFIX + 'PixelAngle'


def detail_fade(N, period):
    """1 while a pattern of this size (metres) is resolvable by the camera, easing to 0 when it is finer than a
    pixel. Stops weave and pores from shimmering in wide shots. The render script sets the pixel size per shot."""
    g = bpy.data.node_groups.get(PREFIX + 'DetailFade')
    if not g:
        g = bpy.data.node_groups.new(PREFIX + 'DetailFade', 'ShaderNodeTree')
        g.interface.new_socket('Period', in_out='INPUT', socket_type='NodeSocketFloat')
        g.interface.new_socket('Fade', in_out='OUTPUT', socket_type='NodeSocketFloat')
        G = Nodes(g)
        px = G.new('ShaderNodeValue', name=PIXEL, label='size of one pixel at 1 m')
        px.outputs[0].default_value = .00025
        pixel = G.mul(px.outputs[0], G.new('ShaderNodeCameraData').outputs['View Distance'])
        fade = G.smooth(G.m('DIVIDE', G.new('NodeGroupInput').outputs[0], pixel), 1.1, 2.8)
        G.t.links.new(fade, G.new('NodeGroupOutput').inputs[0])
        G.layout()
    n = N.new('ShaderNodeGroup')
    n.node_tree = g
    N.put(n.inputs[0], period)
    return n.outputs[0]


def set_detail_for_camera(cam, width):
    g = bpy.data.node_groups.get(PREFIX + 'DetailFade')
    if g:
        g.nodes[PIXEL].outputs[0].default_value = cam.data.sensor_width / (cam.data.lens * width)
