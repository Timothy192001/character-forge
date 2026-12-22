"""Test double for Athlete V68, so the kit can be run and rendered without the private V68 file.

It is this repository's CC0 body (assets/ubc, by Quaternius), which has the same 65 bones and joint positions as V68,
set up the way V68 is: armature scaled 1.090907 and lifted 0.0104 m, one grey mesh called "Body" (eyes included) with
blink / brow / gaze shape keys, and a layered hooded robe that uses V68's material names and S1Part numbers.
It is only for testing the look; it does not replace any V68 asset.

    blender -b -P lookdev/standin.py -- --save standin.blend
"""
import json
import math
import os
import sys
from types import SimpleNamespace

import bpy
import bmesh
import numpy as np
from mathutils import Matrix, Vector, noise

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)
import common as C  # noqa: E402

UBC = os.path.join(HERE, '..', 'assets', 'ubc', 'Base Characters', 'Godot - UE', 'Superhero_Male_FullBody.gltf')
ANIMS = os.path.join(HERE, '..', 'assets', 'animations.glb')
SCALE, LIFT = 1.090907, .0104


def _body(separate_eyes):
    bpy.ops.import_scene.gltf(filepath=os.path.normpath(UBC))
    arm = next(o for o in bpy.data.objects if o.type == 'ARMATURE')
    arm.name = 'Armature'
    for n in ('Eyebrows', 'Icosphere'):
        if n in bpy.data.objects:
            bpy.data.objects.remove(bpy.data.objects[n])
    body, eyes = bpy.data.objects['SuperHero_Male'], bpy.data.objects['Eyes']
    body.name = body.data.name = 'Body'
    for o in (body, eyes):
        bm = bmesh.new()
        bm.from_mesh(o.data)
        bmesh.ops.remove_doubles(bm, verts=bm.verts, dist=1e-5)
        bm.to_mesh(o.data)
        bm.free()
    s = body.modifiers.new('sub', 'SUBSURF')
    s.levels = 1
    with bpy.context.temp_override(object=body, active_object=body, selected_objects=[body]):
        bpy.ops.object.modifier_move_to_index(modifier='sub', index=0)
        bpy.ops.object.modifier_apply(modifier='sub')
    E = np.array([v.co[:] for v in eyes.data.vertices])
    nb = len(body.data.vertices)
    if not separate_eyes:
        with bpy.context.temp_override(object=body, active_object=body, selected_objects=[body, eyes],
                                       selected_editable_objects=[body, eyes]):
            bpy.ops.object.join()
    grey = bpy.data.materials.new('Gray')
    grey.use_nodes = True
    grey.node_tree.nodes['Principled BSDF'].inputs['Base Color'].default_value = (.35, .35, .35, 1)
    for o in [body] + ([eyes] if separate_eyes else []):
        while len(o.data.materials) > 1:
            o.data.materials.pop()
        o.data.materials[0] = grey if o is body else bpy.data.materials.new('Eyes')
        o.data.polygons.foreach_set('material_index', np.zeros(len(o.data.polygons), np.int32))
        if o.data.has_custom_normals:
            o.data.normals_split_custom_set([(0, 0, 0)] * len(o.data.loops))
        o.data.shade_smooth()

    # expression keys, to prove that the new brows, lids, lashes, beard and eyes follow them
    left = E[E[:, 0] > 0]
    c, r, _ = C.fit_sphere(left)

    def key(o, name, fn):
        if not o.data.shape_keys:
            o.shape_key_add(name='Basis')
        k = o.shape_key_add(name=name, from_mix=False)
        Q = np.array([v.co[:] for v in o.data.vertices])
        k.data.foreach_set('co', fn(Q).astype(np.float32).ravel())
    mirror = lambda Q: np.c_[np.abs(Q[:, 0]), Q[:, 1], Q[:, 2]]

    def brow(Q):
        d = np.linalg.norm((mirror(Q) - (c[0], c[1] - r, c[2] + .022)) / (.032, .03, .014), axis=1)
        w = np.clip(1 - d, 0, 1) ** .7
        return Q + np.c_[0 * w, 0 * w, .006 * w]

    def gaze(Q):
        out = Q.copy()
        a = math.radians(18)
        R = np.array(((math.cos(a), -math.sin(a), 0), (math.sin(a), math.cos(a), 0), (0, 0, 1)))
        for s in (1, -1):
            cc = c * (s, 1, 1)
            near = np.abs(np.linalg.norm(Q - cc, axis=1) - r) < 4e-4
            near[:0 if separate_eyes else nb] = False
            out[near] = (Q[near] - cc) @ R.T + cc
        return out

    # edges of this head's eye opening, in degrees seen from the middle of the eyeball: outward, lower lid, upper lid
    rim = np.radians(((-62, -12.5, -12.5), (-58, -14.6, -10.4), (-46, -23, -1.4), (-34, -27.5, 3.7), (-22, -30.5, 8.5), (-10, -32.3, 11.5), (2, -32.3, 13.9),
                      (14, -30.5, 14.5), (26, -28.4, 14.2), (38, -23.9, 13.9), (50, -18.8, 12.4), (62, -7.7, 10.3), (72, 2.2, 7.6), (76, 5, 5))).T

    def blink(side):
        def close(Q):
            """The upper lid rolls down over the ball and the lower one lifts a little, until they meet."""
            v = (Q - c * (side, 1, 1)) * (side, 1, 1)
            d = np.linalg.norm(v, axis=1)
            az, el = np.arctan2(v[:, 0], -v[:, 1]), np.arcsin(v[:, 2] / np.maximum(d, 1e-9))
            low, top = (np.interp(az, rim[0], y) for y in rim[1:])
            up = el > (low + top) / 2
            w = 1 - ease(np.where(up, el - top, low - el), 0, np.radians(33))
            w = w * ease(az, rim[0, 0] - .14, rim[0, 0]) * ease(-az, -rim[0, -1] - .14, -rim[0, -1])
            w = w * (d > r - .0016) * ease(-d, -r - .014, -r - .005)
            w[nb if not separate_eyes else len(Q):] = 0             # not the eyeballs
            el = el + (low + .12 * (top - low) - np.where(up, top, low)) * w
            d = d + (np.minimum(d, r + .0010) - d) * w * (d > r)    # and lies close over the ball
            n = np.c_[np.sin(az) * np.cos(el), -np.cos(az) * np.cos(el), np.sin(el)] * d[:, None]
            return np.where((w > 0)[:, None], (n + c) * (side, 1, 1), Q)
        return close

    def jaw(Q):
        hinge, a = np.array((0., .012, c[2] - .020)), math.radians(14)
        v = Q - hinge
        turned = np.c_[v[:, 0], v[:, 1] * math.cos(a) - v[:, 2] * math.sin(a), v[:, 1] * math.sin(a) + v[:, 2] * math.cos(a)] + hinge
        below = ease(-Q[:, 2], -(c[2] - .0745), -(c[2] - .0775)) * ease(-Q[:, 1], .0, .05)
        neck = ease(Q[:, 2], c[2] - .150, c[2] - .105)
        return Q + (turned - Q) * (below * neck)[:, None]
    ease = lambda x, lo, hi: (lambda t: t * t * (3 - 2 * t))(np.clip((x - lo) / (hi - lo), 0, 1))
    key(body, 'BrowsUp', brow)
    key(body if not separate_eyes else eyes, 'GazeLeft', gaze)
    key(body, 'Blink_L', blink(1))
    key(body, 'Blink_R', blink(-1))
    key(body, 'JawOpen', jaw)
    return arm, body


def _shell(P, N, faces, keep, ease, smooth, floor=None, fold=0., drape=None):
    """A layer of cloth grown off the body: offset, relaxed, kept outside the skin. Returns verts, faces, source ids."""
    ids = np.where(keep)[0]
    new = -np.ones(len(P), int)
    new[ids] = np.arange(len(ids))
    F = [[new[i] for i in f] for f in faces if all(new[i] >= 0 for i in f)]
    p, n, e = P[ids], N[ids], (ease(P[ids]) if callable(ease) else np.full(len(ids), ease))
    E = np.unique(np.sort(np.array([(f[i], f[(i + 1) % len(f)]) for f in F for i in range(len(f))]), 1),
                  axis=0, return_counts=True)
    ed, cnt = E
    rim = np.zeros(len(ids), bool)
    rim[ed[cnt == 1].ravel()] = True
    inner = ed[~(rim[ed[:, 0]] ^ rim[ed[:, 1]])]                    # rims relax along themselves, so edges stay tidy
    deg = np.zeros(len(ids))
    np.add.at(deg, inner.ravel(), 1)
    V = p + n * e[:, None]

    def relax(V, k):
        for _ in range(k):
            s = np.zeros_like(V)
            np.add.at(s, inner[:, 0], V[inner[:, 1]])
            np.add.at(s, inner[:, 1], V[inner[:, 0]])
            V = np.where(deg[:, None] > 0, (V + s / np.maximum(deg, 1)[:, None]) / 2, V)
        return V
    for _ in range(5):
        V = relax(V, smooth)
        d = ((V - p) * n).sum(1)
        V = V + n * np.maximum(e - d, 0)[:, None]
    if drape:
        V = drape(V, p, n)
        V = relax(V, 6)
    if fold:
        f = np.array([noise.noise(Vector((x[0] * 16, x[1] * 16, x[2] * 5))) for x in p])
        V = relax(V + n * (fold * np.abs(f))[:, None], 1)
    if floor is not None:
        V[:, 2] = np.maximum(V[:, 2], floor)
    return V, F, ids


def _robe(ch):
    arm, B = ch.arm, ch.body
    P = ch.rest(B)
    lab = C._components(B.data)
    main = lab == np.bincount(lab).argmax()
    # weld-free body copy without the eyes
    faces = [tuple(f.vertices) for f in B.data.polygons if main[f.vertices[0]]]
    N = np.array([v.normal[:] for v in B.data.vertices])
    J = ch.joint
    hip, knee, ank, neck, sh, wrist = J('thigh_l')[2], J('calf_l')[2], J('foot_l')[2], J('neck_01'), J('upperarm_l'), J('hand_l')
    names = [g.name for g in B.vertex_groups]
    dom = np.array([names[max(v.groups, key=lambda g: g.weight).group] if v.groups else '' for v in B.data.vertices])
    head = (dom == 'Head') | ~main
    arm_ = np.char.find(dom.astype(str), 'arm_') >= 0
    hand = (np.abs(P[:, 0]) > wrist[0] - .012) & (P[:, 2] > 1.2)
    x = np.abs(P[:, 0])
    waist = hip + .10
    V, F, part, mat = [], [], [], []       # part = V68's S1Part: 1 torso, 4 boot, 5 cape, 6 coat, 7 belt, 8 hood

    def add(v, f, prt, m):
        b = sum(map(len, V))
        V.append(v)
        F.extend([[i + b for i in q] for q in f])
        part.extend([prt] * len(f))
        mat.extend([m] * len(f))

    # inner tunic + trousers, boots, short outer mantle with wide sleeves
    ease = lambda p: .013 + .010 * np.clip((np.abs(p[:, 0]) - .30) / .25, 0, 1) + .006 * (p[:, 2] < hip)
    v, f, i = _shell(P, N, faces, ~head & ~hand & (P[:, 2] > ank + .16) & (dom != 'neck_01'), ease, 5, fold=.007)
    add(v, f, 1, 0)
    v, f, i = _shell(P, N, faces, ~head & (P[:, 2] < knee - .11) & (P[:, 2] > ank - .035),
                     lambda p: .016 + .008 * (p[:, 2] > ank + .1), 12)
    add(v, f, 4, 1)
    for sd in (-1, 1):                                              # boot foot: one rounded form from heel to toe
        q = P[(P[:, 2] < ank + .005) & (P[:, 0] * sd > 0) & main]
        y0, y1 = q[:, 1].max() + .014, q[:, 1].min() - .018
        rows, m = [], 28
        ys = y0 + (y1 - y0) * (1 - np.cos(np.linspace(0, math.pi, 34))) / 2
        cx = np.array([(q[np.abs(q[:, 1] - y) < .022][:, 0].min() + q[np.abs(q[:, 1] - y) < .022][:, 0].max()) / 2 for y in ys])
        hw = np.array([np.ptp(q[np.abs(q[:, 1] - y) < .022][:, 0]) / 2 + .012 for y in ys])
        ht = np.array([q[np.abs(q[:, 1] - y) < .022][:, 2].max() + .014 for y in ys])
        blur = lambda a: np.convolve(np.r_[[a[0]] * 4, a, [a[-1]] * 4], np.ones(9) / 9, 'valid')
        cx, hw, ht = blur(cx), blur(hw), blur(ht)
        for y, c_, w, h_ in zip(ys, cx, hw, ht):
            e = min((y0 - y) / .045, (y - y1) / .055, 1)
            e = math.sqrt(max(1 - (1 - max(e, 0)) ** 2, 1e-4))
            for a in np.linspace(0, 2 * math.pi, m, endpoint=False):
                sx, sz = math.cos(a), math.sin(a)
                sx, sz = math.copysign(abs(sx) ** .75, sx), math.copysign(abs(sz) ** (.9 if sz > 0 else .35), sz)
                mid = .030
                rows.append((c_ + w * e * sx, y, mid + ((h_ - mid) * (.55 + .45 * e) * sz if sz > 0 else (mid + .008) * sz * e)))
        quads = [(j * m + k, (j + 1) * m + k, (j + 1) * m + (k + 1) % m, j * m + (k + 1) % m)[::sd] for j in range(33) for k in range(m)]
        add(np.array(rows), quads, 4, 1)

    def hang(V, p, n):                                              # chest cloth falls straight instead of tracing muscle
        t = np.abs(p[:, 0]) < .20
        for s in (-1, 1):
            m = t & (n[:, 1] * s > .15) & (p[:, 2] < sh[2] - .03)
            for z in np.unique((V[m, 2] / .02).round()):
                r = m & ((V[:, 2] / .02).round() >= z)
                q = m & ((V[:, 2] / .02).round() == z)
                V[q, 1] = V[q, 1] * .25 + .75 * s * (s * V[r, 1]).max()
        return V
    top = ~head & (P[:, 2] > waist + .060) & (x < .43) & (dom != 'neck_01')
    sleeve = lambda p: .030 + .030 * np.clip((np.abs(p[:, 0]) - .20) / .2, 0, 1)
    v, f, i = _shell(P, N, faces, top, sleeve, 7, fold=.010, drape=hang)
    add(v, f, 5, 2)

    # long coat: a lofted skirt with folds that deepen toward the hem, open at the front
    core = main & ~arm_ & ~hand & (x < .30)
    cy = J('pelvis')[1]

    def reach(z, a, wide=.35):
        s = P[core & (np.abs(P[:, 2] - z) < .03)]
        q = np.arctan2(s[:, 0], -(s[:, 1] - cy))
        d = np.abs((q - a + math.pi) % (2 * math.pi) - math.pi) < wide
        return np.hypot(s[d, 0], s[d, 1] - cy).max() if d.any() else .12
    na, nz = 121, 56
    ztop, zbot = waist + .045, knee - .20
    A = np.linspace(.16, 2 * math.pi - .16, na)
    r0 = np.array([max(reach(z, a) for z in (waist, hip + .03, hip - .05)) for a in A])
    r0 = np.convolve(np.r_[r0[:6][::-1], r0, r0[-6:][::-1]], np.ones(13) / 13, 'valid')
    rt = np.array([reach(waist + .02, a) for a in A])
    rt = np.convolve(np.r_[rt[:6][::-1], rt, rt[-6:][::-1]], np.ones(13) / 13, 'valid')
    grid = []

    def skirt(t, fold):
        k = min(1, t * 5) ** .8
        return rt * (1 - k) + r0 * k + .040 + .075 * t ** .9 + fold * (.004 + .016 * t ** .8)
    for j in range(nz):
        t = j / (nz - 1)
        z = ztop + (zbot - ztop) * t
        r = skirt(t, np.array([math.sin(11 * a + 1.3 * math.sin(3 * a)) + .5 * math.sin(23 * a + 2) for a in A]))
        a = A + (.10 * t) * np.cos(A / 2)
        zz = z + .012 * np.sin(5 * A) * t + .010 * np.array([noise.noise(Vector((q * 9, 1, 0))) for q in A]) * t
        grid.append(np.c_[r * np.sin(a), cy - r * np.cos(a), zz])
    G = np.concatenate(grid)
    quads = [(j * na + i, (j + 1) * na + i, (j + 1) * na + i + 1, j * na + i + 1) for j in range(nz - 1) for i in range(na - 1)]
    add(G, quads, 6, 2)
    coat_at = (sum(map(len, V[:-1])), len(G), nz, na)

    # belt
    nb = 97
    bv = []
    for h, o in ((.026, .0), (.024, .005), (-.024, .005), (-.026, .0)):
        for a in np.linspace(0, 2 * math.pi, nb):
            r = np.interp(a, A, skirt(max(0, ztop - waist - .02 - h) / (ztop - zbot), 1.5)) + .003 + o     # over the skirt's folds
            bv.append((r * math.sin(a), cy - r * math.cos(a), waist + .02 + h))
    add(np.array(bv), [(j * nb + i, (j + 1) * nb + i, (j + 1) * nb + i + 1, j * nb + i + 1) for j in range(3) for i in range(nb - 1)],
        7, 1)

    # hood, up, with a cowl that lies on the shoulders
    L = C.landmarks(ch)
    H = P[head & main]
    W = np.abs(H[:, 0]).max()
    yb, yf = H[:, 1].max(), H[H[:, 2] > L['eye'][2]][:, 1].min()
    ez, ztop = L['eye'][2], L['crown'] + .040
    nk, nj = 46, 89
    grid = []
    for k in range(nk):
        t = k / (nk - 1)
        z = neck[2] - .055 + (ztop - neck[2] + .055) * t
        u = np.clip((z - neck[2] + .01) / (ez - .10 - neck[2]), 0, 1)
        u = u * u * (3 - 2 * u)
        e = np.clip((z - ez - .01) / (ztop - ez - .01), 0, 1)
        dome = math.sqrt(max(1 - e ** 2.3, 0))
        flare = max(0, neck[2] + .02 - z)
        rx = ((W - .004) * (1 - u) + (W + .034) * u) * dome + flare * 1.15
        back = (yb + .030) * (1 - u) + (yb + .052) * u
        face = (-.105) * (1 - u) + (yf - .018) * u
        yc = (back + face) / 2 + .030 * e * e
        ry = (back - face) / 2 * dome + flare * .65
        op = max(0, 1 - ((z - ez + .012) / .098) ** 2)
        gap = 1.02 * op ** .42
        row = []
        for a in np.linspace(gap, 2 * math.pi - gap, nj):
            f_ = 1 + .020 * math.sin(7 * a + 5 * z * 10) * (1 - .6 * u) + .012 * math.sin(13 * a + 1) * (1 - e)
            row.append((rx * math.sin(a) * f_, yc - ry * math.cos(a) * f_, z + .006 * math.sin(3 * a) * (1 - u)))
        grid.append(row)
    G = np.array(grid).reshape(-1, 3)
    quads = [(j * nj + i, j * nj + i + 1, (j + 1) * nj + i + 1, (j + 1) * nj + i) for j in range(nk - 1) for i in range(nj - 1)]
    add(G, quads, 8, 2)
    hood_at = (sum(map(len, V[:-1])), len(G))

    V = np.concatenate(V)
    me = bpy.data.meshes.new('S1Fit')
    me.from_pydata(V.tolist(), [], [list(map(int, q)) for q in F])
    for nme, col, ro in (('S1Fit_Tunic', (.014, .013, .013, 1), .9), ('S1Fit_Leather', (.03, .019, .012, 1), .5),
                         ('S1Fit_Outer', (.024, .02, .017, 1), .8)):
        m = bpy.data.materials.get(nme) or bpy.data.materials.new(nme)
        m.use_nodes = True
        b = m.node_tree.nodes['Principled BSDF']
        b.inputs['Base Color'].default_value, b.inputs['Roughness'].default_value = col, ro
        me.materials.append(m)
    me.polygons.foreach_set('material_index', np.array(mat, np.int32))
    me.attributes.new('S1Part', 'INT', 'FACE').data.foreach_set('value', np.array(part, np.int32))
    o = bpy.data.objects.new('S1Fit_Outfit', me)
    B.users_collection[0].objects.link(o)
    o.parent = arm
    # weights: from the skin below, except coat (pelvis -> thighs) and hood (spine -> neck -> head)
    C.follow(ch, o, V, k=6, subset=np.where(main & ~hand & ~(np.char.find(dom.astype(str), 'leaf') >= 0))[0], keys=False)
    vg = lambda n: o.vertex_groups.get(n) or o.vertex_groups.new(name=n)

    def setw(i, w):
        for g in o.vertex_groups:
            g.remove([i])
        s = sum(w.values())
        for n, xx in w.items():
            if xx > 1e-4:
                vg(n).add([i], xx / s, 'REPLACE')
    s0, n, nz, na = coat_at
    for q in range(n):
        t = (q // na) / (nz - 1)
        s = V[s0 + q, 0]
        l = np.clip(.5 + s / .16, 0, 1)
        w = .75 * min(1, 1.5 * t) ** 1.2
        setw(s0 + q, {'pelvis': 1 - w, 'thigh_l': w * l, 'thigh_r': w * (1 - l)})
    s0, n = hood_at
    for q in range(n):
        z = V[s0 + q, 2]
        u = np.clip((z - neck[2] - .01) / .10, 0, 1)
        d = np.clip((neck[2] + .005 - z) / .04, 0, 1)
        setw(s0 + q, {'Head': u, 'neck_01': (1 - u) * (1 - d), 'spine_03': (1 - u) * d})
    # cloth thickness, so rims read as folded edges
    sol = o.modifiers.new('Thickness', 'SOLIDIFY')
    sol.thickness, sol.offset = .0035, -1
    with bpy.context.temp_override(object=o, active_object=o, selected_objects=[o]):
        bpy.ops.object.modifier_move_to_index(modifier='Thickness', index=0)
        bpy.ops.object.modifier_apply(modifier='Thickness')
    me.shade_smooth()
    return o


def _clip(arm, name, fps=30):
    """Bake one clip of assets/animations.glb onto the armature (that file holds bare joints, no skin)."""
    sys.path.append(os.path.join(HERE, '..', 'builder'))
    import gltf
    base = json.load(open(UBC))
    W0, _ = gltf.world_mats(SimpleNamespace(json=base))
    W0 = {n['name']: W0[i] for i, n in enumerate(base['nodes'])}
    g = gltf.GLB(ANIMS)
    nodes = g.json['nodes']
    clip = next(a for a in g.json['animations'] if a['name'] == name)
    tracks = [(c['target']['node'], c['target']['path'], g.acc(clip['samplers'][c['sampler']]['input'])[:, 0],
               g.acc(clip['samplers'][c['sampler']]['output'])) for c in clip['channels']]
    end = max(t[2][-1] for t in tracks)
    turn = np.array(((1, 0, 0, 0), (0, 0, -1, 0), (0, 1, 0, 0), (0, 0, 0, 1)), float)      # glTF Y-up -> Blender Z-up
    act = bpy.data.actions.new(name)
    (arm.animation_data or arm.animation_data_create()).action = act
    last = int(round(end * fps))
    for f in range(0, last + 1, 2):
        for i, path, t, out in tracks:
            k = min(np.searchsorted(t, f / fps), len(t) - 1)
            nodes[i].pop('matrix', None)
            nodes[i][path] = out[k].tolist()
        W, _ = gltf.world_mats(g)
        W = {n.get('name'): W[i] for i, n in enumerate(nodes)}
        pose = {}
        for pb in arm.pose.bones:                                   # parents come first
            b = pb.bone
            rest = np.array(b.matrix_local)
            pose[b.name] = turn @ W[b.name] @ np.linalg.inv(W0[b.name]) @ turn.T @ rest if b.name in W else rest
            up = pose[b.parent.name] @ np.linalg.inv(np.array(b.parent.matrix_local)) if b.parent else np.eye(4)
            loc, rot, _ = Matrix(np.linalg.inv(up @ rest) @ pose[b.name]).decompose()
            pb.rotation_mode = 'QUATERNION'
            pb.location, pb.rotation_quaternion = loc, rot
            pb.keyframe_insert('rotation_quaternion', frame=f + 1)
            if b.name in ('root', 'pelvis'):
                pb.keyframe_insert('location', frame=f + 1)
            else:
                pb.location = (0, 0, 0)
    return act


def build(separate_eyes=False, robe=True, idle=True):
    bpy.ops.wm.read_factory_settings(use_empty=True)
    arm, body = _body(separate_eyes)
    arm.scale, arm.location = (SCALE,) * 3, (0, 0, LIFT)
    bpy.context.view_layer.update()
    if robe:
        _robe(C.find_character())
    if idle:
        C.log('stand-in pose:', _clip(arm, 'Idle_Loop').name)
    C.log('stand-in ready (CC0 test body, not V68)')
    return arm, body


if __name__ == '__main__':
    argv = sys.argv[sys.argv.index('--') + 1:] if '--' in sys.argv else []
    build('--separate-eyes' in argv, '--no-robe' not in argv)
    if '--save' in argv:
        bpy.ops.wm.save_as_mainfile(filepath=os.path.abspath(argv[argv.index('--save') + 1]))
