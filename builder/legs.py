# Fire Samurai, round 4: legs and feet. Runs last in build_fire.sh (after head.py).
# Replaces the old legs and boots (body triangles mainly on thigh / calf / foot / ball bones; the
# two swords are kept) with skinned parts on the SAME skeleton:
#   fabric  - athletic legs in dark fabric: quads, vastus medialis, hamstrings, kneecap, two-headed
#             calf, tibia, slim ankle; pelvis -> thigh -> calf -> foot weights blended at each joint
#   lacquer - layered thigh plates (haidate), domed knee guards with lames, three shin splints
#             (suneate), instep plates (worn red lacquer, scratches, chipped edges; engraved flames)
#   gold    - worn edges and rims
#   leather - charcoal shin straps, boots (shaft, foot, toe cap), instep strap
#   sole    - thick dark soles flat on the ground at rest, flexing at the toe with the ball bone
# usage: legs.py <toolsdir> <in.glb> <out.glb>
import sys, io, math, numpy as np
sys.path.insert(0, sys.argv[1])
from gltf import GLB, world_mats
from hands import Part, unit, smooth, srgb_lin
from arms import lacquer_atlas, gold_tex, fabric_tex, write_glb, bell
from torso_select import sword_mask

LEG_BONES = ['thigh_l', 'thigh_r', 'calf_l', 'calf_r', 'foot_l', 'foot_r', 'ball_l', 'ball_r']
TILE = {0: (0, 0), 1: (0.5, 0), 2: (0, 0.5), 3: (0.5, 0.5)}
def tuv(tile, u, v):
    ox, oy = TILE[tile]; return (ox + 0.5 * min(max(u, 0.005), 0.995), oy + 0.5 * min(max(v, 0.005), 0.995))


def build_side(sk, side, parts, jidx):
    def P(n): return sk[f'{n}_{side}']
    def J(n): return jidx[f'{n}_{side}']
    fab, lac, gold, lea, sole = (parts[k] for k in ('fabric', 'lacquer', 'gold', 'leather', 'sole'))
    k = 1 if side == 'l' else -1
    Hp, K, A = P('thigh'), P('calf'), P('foot')
    tt, tc = unit(K - Hp), unit(A - K)
    H0 = Hp - tt * 0.06 + np.array([-k * 0.012, 0, 0])
    A1 = A + tc * 0.01
    pts = [H0, Hp, K, A1]
    seg = np.linalg.norm(np.diff(pts, axis=0), axis=1); Sa = np.r_[0, np.cumsum(seg)]
    sH, sK, sA = Sa[1], Sa[2], Sa[3]

    def frame(s):
        i = min(2, int(np.searchsorted(Sa, s, side='right') - 1)); u = (s - Sa[i]) / max(seg[i], 1e-9)
        c = pts[i] + (pts[i + 1] - pts[i]) * u
        t = unit(pts[i + 1] - pts[i])
        if i == 1 and u > 0.9: t = unit(t * (1 - (u - 0.9) / 0.2) + tc * ((u - 0.9) / 0.2))
        if i == 2 and u < 0.1: t = unit(tc * (0.5 + u / 0.2) + tt * (0.5 - u / 0.2))
        front = unit(np.array([0, 0, 1.0]) - t * t[2])
        lat = unit(np.cross(t, front))
        if lat[0] * k < 0: lat = -lat
        return c, t, lat, front

    def radius(s, ph):
        """Leg cross-section at arc length s, angle ph (0 = outer side, +90 deg = front)."""
        cl, cf = math.cos(ph), math.sin(ph)
        front, back = max(0, cf), max(0, -cf)
        if s < sK:
            u = (s - sH) / (sK - sH)
            r = 0.084 - 0.028 * smooth(0, 0.95, u)
            r += 0.010 * bell(u, 0.45, 0.3) * front ** 2                                 # quadriceps
            r += 0.008 * bell(u, 0.82, 0.1) * max(0, math.cos(ph - 2.3)) ** 2             # vastus medialis
            r += 0.008 * bell(u, 0.4, 0.3) * back ** 2                                    # hamstrings
            r -= 0.004 * bell(u, 0.5, 0.35) * max(0, cl) ** 4                             # flat iliotibial band
        else:
            v = (s - sK) / (sA - sK)
            r = 0.050 - 0.017 * smooth(0, 0.92, v)
            r += 0.017 * bell(v, 0.27, 0.17) * back ** 1.5                                 # calf (gastrocnemius)
            r += 0.004 * bell(v, 0.36, 0.12) * max(0, math.cos(ph + 2.3)) ** 2             # lower inner calf head
            r -= 0.004 * smooth(0.15, 0.4, v) * front ** 4                                 # flat shin (tibia)
        r += 0.007 * bell(s, sK, 0.018) * front ** 4                                       # kneecap
        r -= 0.004 * bell(s, sK, 0.02) * back ** 2                                         # hollow behind the knee
        if s < sH: r *= 1.0 + 0.1 * (sH - s) / sH
        return r

    def weights(s):
        a = smooth(sH - 0.03, sH + 0.05, s); b = smooth(sK - 0.04, sK + 0.04, s); c = smooth(sA - 0.03, sA + 0.005, s)
        w = {J('thigh'): a * (1 - b), J('calf'): b * (1 - c), J('foot'): c}
        if a < 1: w[jidx['pelvis']] = 1 - a
        return {kk: vv for kk, vv in w.items() if vv > 1e-4}

    def at(s, ph, extra=0.0):
        c, t, lat, front = frame(s)
        return c + (lat * math.cos(ph) + front * math.sin(ph)) * (radius(s, ph) + extra)

    # ---- fabric leg ----
    NA = 18; nr = int(sA / 0.014) + 1
    rows = []
    for i in range(nr):
        s = sA * i / (nr - 1)
        rows.append([fab.v(at(s, 2 * math.pi * jj / NA), weights(s), (jj / NA * 3, s * 8)) for jj in range(NA + 1)])
    fab.grid(rows)

    def shell(part, s0, s1, ph0, ph1, off0, off1, wfun, tile, nu=7, nv=4, thick=0.003):
        outer, inner = [], []
        for i in range(nv + 1):
            v = i / nv; s = s0 + (s1 - s0) * v; ro, ri = [], []
            for jj in range(nu + 1):
                u = jj / nu; ph = ph0 + (ph1 - ph0) * u; off = off0 + (off1 - off0) * v
                ro.append(part.v(at(s, ph, off + thick), wfun(s), tuv(tile, u, v)))
                ri.append(part.v(at(s, ph, off), wfun(s), tuv(3, u, v)))
            outer.append(ro); inner.append(ri)
        part.grid(outer); part.grid([r[::-1] for r in inner])
        part.grid([outer[0], inner[0]]); part.grid([inner[-1], outer[-1]])
        part.grid([[r[0] for r in inner], [r[0] for r in outer]]); part.grid([[r[-1] for r in outer], [r[-1] for r in inner]])

    def band(part, s, ph0, ph1, off, width, wfun, nu=12):
        rows = []
        for h in (-width / 2, width / 2):
            rows.append([part.v(at(s + h, ph0 + (ph1 - ph0) * jj / nu, off), wfun(s), (jj / nu, 0.5)) for jj in range(nu + 1)])
        part.grid(rows)

    th_w = lambda s: {J('thigh'): 1.0}
    ca_w = lambda s: {J('calf'): 1.0}

    # ---- thigh plates (haidate): four layered rows over the front and outside of the thigh ----
    p0, p1 = -0.75, 2.25
    for li in range(4):
        s0 = sH + (sK - sH) * (0.2 + 0.165 * li); s1 = s0 + (sK - sH) * 0.2
        off = 0.010 + 0.0025 * li
        shell(lac, s0, s1, p0, p1, off, off + 0.004, th_w, 1 if li == 0 else 0, nu=10, nv=2)
        band(gold, s1 - 0.003, p0, p1, off + 0.004 + 0.0034, 0.005, th_w, nu=14)

    # ---- knee guard: domed cap with a flame emblem, gold rim, lames above and below ----
    c, t, lat, front = frame(sK)
    axo = unit(front * 0.93 + lat * 0.2 * 1)
    rk = radius(sK, 1.57) + 0.007
    centre = c + axo * rk
    a1 = unit(np.cross(axo, t)); a2 = unit(np.cross(axo, a1))
    kw = lambda s: {J('thigh'): 0.5, J('calf'): 0.5}
    R = 0.042; ang = math.radians(64)
    dome = [[lac.v(centre + axo * ((math.cos(th) - 1) * R + 0.014) + (a1 * math.cos(p) + a2 * math.sin(p)) * math.sin(th) * R, kw(0),
                   tuv(1, 0.5 + 0.48 * math.sin(th) / math.sin(ang) * math.cos(p), 0.62 - 0.48 * math.sin(th) / math.sin(ang) * math.sin(p)))
             for p in np.linspace(0, 2 * math.pi, 17)] for th in np.linspace(0, ang, 7)]
    lac.grid(dome[::-1])
    gold.grid([[gold.v(centre + axo * ((math.cos(ang) - 1) * R + 0.014 + hh) + (a1 * math.cos(p) + a2 * math.sin(p)) * math.sin(ang) * R * sc, kw(0), (0, 0))
                for p in np.linspace(0, 2 * math.pi, 17)] for sc, hh in ((1.0, 0.0014), (1.13, 0.0))])
    shell(lac, sK - 0.075, sK - 0.032, 0.25, 2.9, 0.012, 0.014, th_w, 0, nu=8, nv=2)
    band(gold, sK - 0.034, 0.25, 2.9, 0.014 + 0.003 + 0.0034, 0.005, th_w)
    shell(lac, sK + 0.03, sK + 0.07, 0.25, 2.9, 0.011, 0.010, ca_w, 0, nu=8, nv=2)

    # ---- shin guard (suneate): three splints, gold edges, two charcoal straps ----
    b0, b1 = sK + 0.075, sA - 0.035
    for (q0, q1) in ((0.3, 1.12), (1.18, 1.96), (2.02, 2.84)):
        shell(lac, b0, b1, q0, q1, 0.009, 0.011, ca_w, 0, nu=5, nv=7)
        for e in (q0, q1):
            rows = []
            for h in (-0.012, 0.012):
                rows.append([gold.v(at(b0 + (b1 - b0) * q / 7, e + h, 0.009 + 0.002 * q / 7 + 0.0033), ca_w(0), (0, 0)) for q in range(8)])
            gold.grid(rows)
    band(gold, b0 + 0.003, 0.25, 2.9, 0.0125, 0.007, ca_w, nu=14)
    band(gold, b1 - 0.004, 0.25, 2.9, 0.0145, 0.007, ca_w, nu=14)
    for v in (0.3, 0.78):
        band(lea, b0 + (b1 - b0) * v, -math.pi, math.pi, 0.009 + 0.002 * v + 0.0052, 0.012, ca_w, nu=20)

    # ---- boot: leather shaft from the lower calf down, foot body with a toe cap, thick sole ----
    F, B, BL = P('foot'), P('ball'), sk[f'ball_leaf_{side}']
    fwd = unit(np.array([BL[0] - F[0], 0, BL[2] - F[2]]))
    rgt = unit(np.cross(fwd, [0, 1, 0]))  # points to the foot's outside for the left foot... sign below
    if rgt[0] * k < 0: rgt = -rgt
    ground = 0.0; sole_t = 0.016
    heel_z = -0.062; toe_z = (BL - F) @ fwd + 0.012
    def foot_w(z):
        bz = (B - F) @ fwd
        b = smooth(bz - 0.02, bz + 0.015, z)
        a = 1 - smooth(-0.06, 0.02, z) * 0.0
        w = {J('foot'): 1 - b, J('ball'): b}
        return {kk: vv for kk, vv in w.items() if vv > 1e-4}
    def foot_section(z):
        """half-width, top height (above the sole), and outer bulge for a station z along the foot."""
        u = (z - heel_z) / (toe_z - heel_z)
        hw = 0.036 + 0.016 * smooth(0.0, 0.62, u) - 0.022 * smooth(0.78, 1.0, u)
        top = 0.125 - 0.075 * smooth(0.18, 0.7, u) - 0.025 * smooth(0.75, 1.0, u)
        return max(hw, 0.006), max(top, 0.012), u
    # shaft: rings from mid-shin down to the ankle, then the foot loft continues from the heel
    rows = []
    for i in range(7):
        s = sA - 0.13 + 0.12 * (i / 6)
        rows.append([lea.v(at(s, 2 * math.pi * jj / 20, 0.006 if s > sA - 0.07 else 0.004), (lambda w: w)({J('calf'): 1 - smooth(sA - 0.06, sA, s), J('foot'): smooth(sA - 0.06, sA, s)}),
                           (jj / 20, s * 5)) for jj in range(21)])
    lea.grid(rows)
    # foot loft: closed cross-sections from heel to toe (U shape over a flat sole)
    NS = 14; NU = 16
    loft = []
    for i in range(NS + 1):
        z = heel_z + (toe_z - heel_z) * i / NS
        hw, top, u = foot_section(z)
        c0 = F + fwd * z; c0 = np.array([c0[0], ground + sole_t, c0[2]])
        ring = []
        for jj in range(NU + 1):
            a = math.pi * jj / NU  # 0 = outside bottom edge, pi = inside bottom edge, over the top
            x = math.cos(a); y = math.sin(a)
            yy = top * (y ** 0.75) * (1 - 0.15 * (1 - abs(x)) * 0)
            p = c0 + rgt * x * hw * (1.04 if x > 0 else 1.0) + np.array([0, 1.0, 0]) * yy
            ring.append(lea.v(p, foot_w(z) if u > 0.05 else {J('foot'): 1.0}, (jj / NU, u)))
        loft.append(ring)
    lea.grid(loft)
    # close the heel and toe ends
    for ring, flip in ((loft[0], True), (loft[-1], False)):
        c = np.mean([lea.P[x] for x in ring], 0)
        ci = lea.v(c, {J('foot'): 1.0} if flip else {J('ball'): 1.0})
        for jj in range(NU):
            a, b = ring[jj], ring[jj + 1]
            lea.tri(a, b, ci) if flip else lea.tri(b, a, ci)
    # instep plate (lacquer) with gold edge and a leather strap across it
    rows_o, rows_i = [], []
    for i in range(5):
        z = -0.01 + (0.105 * i / 4)
        hw, top, u = foot_section(z)
        c0 = F + fwd * z; c0 = np.array([c0[0], ground + sole_t, c0[2]])
        ro, ri = [], []
        for jj in range(9):
            a = math.pi * (0.18 + 0.64 * jj / 8); x = math.cos(a); y = math.sin(a)
            base = c0 + rgt * x * hw * 1.04 + np.array([0, 1.0, 0]) * top * (y ** 0.75)
            nrm = unit(rgt * x * 0.8 + np.array([0, 1.0, 0]) * y)
            ro.append(lac.v(base + nrm * 0.0055, {J('foot'): 1.0}, tuv(0, jj / 8, i / 4)))
            ri.append(lac.v(base + nrm * 0.0025, {J('foot'): 1.0}, tuv(3, jj / 8, i / 4)))
        rows_o.append(ro); rows_i.append(ri)
    lac.grid(rows_o); lac.grid([r[::-1] for r in rows_i]); lac.grid([rows_o[0], rows_i[0]]); lac.grid([rows_i[-1], rows_o[-1]])
    # worn gold edge along the front of the instep plate
    gold.grid([[gold.v(lac.P[x] + np.array([0, 0.0012, 0]) + fwd * dz, {J('foot'): 1.0}) for x in rows_o[-1]] for dz in (-0.004, 0.0015)])
    zs = 0.035; hw, top, _ = foot_section(zs)
    c0 = F + fwd * zs; c0 = np.array([c0[0], ground + sole_t, c0[2]])
    lea.grid([[lea.v(c0 + fwd * h + rgt * math.cos(a) * hw * 1.1 + np.array([0, 1.0, 0]) * top * (math.sin(a) ** 0.75) * 1.07, {J('foot'): 1.0})
               for a in np.linspace(0.02, math.pi - 0.02, 13)] for h in (-0.007, 0.007)])
    # sole: a slab from heel to toe, flat on the ground, rounded at both ends
    outline = []
    for i in range(NS + 1):
        z = heel_z - 0.004 + (toe_z + 0.006 - heel_z + 0.004) * i / NS
        hw, _, u = foot_section(min(max(z, heel_z), toe_z))
        outline.append((z, hw + 0.005, u))
    top_ids, bot_ids = [], []
    for z, hw, u in outline:
        c0 = F + fwd * z
        tr, br = [], []
        for x in np.linspace(-1, 1, 7):
            p = np.array([c0[0], 0, c0[2]]) + rgt * x * hw
            w = foot_w(z)
            tr.append(sole.v(p + np.array([0, sole_t, 0]), w, (x * 0.5 + 0.5, u)))
            br.append(sole.v(p + np.array([0, 0.0005, 0]), w, (x * 0.5 + 0.5, u)))
        top_ids.append(tr); bot_ids.append(br)
    sole.grid(top_ids); sole.grid([r[::-1] for r in bot_ids])
    sole.grid([[r[0] for r in bot_ids], [r[0] for r in top_ids]]); sole.grid([[r[-1] for r in top_ids], [r[-1] for r in bot_ids]])
    sole.grid([bot_ids[0], top_ids[0]]); sole.grid([top_ids[-1], bot_ids[-1]])


def build(src, out):
    g = GLB(src); j = g.json; nodes = j['nodes']
    Wm, _ = world_mats(g)
    sk = {nd.get('name'): Wm[i][:3, 3] for i, nd in enumerate(nodes)}
    joints = j['skins'][0]['joints']
    jidx = {nodes[jn]['name']: k for k, jn in enumerate(joints)}
    names = [nodes[jn]['name'] for jn in joints]
    mesh = j['meshes'][0]; prim = mesh['primitives'][0]
    V = g.acc(prim['attributes']['POSITION']).astype(float)
    J = g.acc(prim['attributes']['JOINTS_0']).astype(int); Wt = g.acc(prim['attributes']['WEIGHTS_0']).astype(float)
    T = g.acc(prim['indices']).astype(np.int64).reshape(-1, 3)
    dom = np.array([names[d] for d in J[np.arange(len(J)), Wt.argmax(1)]])
    sword, _ = sword_mask(V, dom, sk['pelvis'][1])
    legs = np.isin(dom, LEG_BONES) & ~sword
    rem = legs[T].all(1)
    print('body triangles', len(T), '-> removed', rem.sum(), 'old leg / boot triangles')
    # With legs done, every part of the old sculpt has been replaced except the two swords. Earlier
    # rounds each removed triangles lying wholly in their own area, so a few hundred "seam" triangles
    # spanning two areas (hip-thigh, shoulder-arm, wrist) survived and stretch in big poses: keep only
    # the swords now.
    seam = ~rem & ~sword[T].all(1)
    rem |= seam
    print('  + removed', seam.sum(), 'leftover seam triangles; kept', (~rem).sum(), '(the swords)')

    parts = {k: Part(k) for k in ('fabric', 'lacquer', 'gold', 'leather', 'sole')}
    for side in ('l', 'r'): build_side(sk, side, parts, jidx)

    binb = bytearray(g.bin)
    def add(arr, typ, comp, target=None, mm=False):
        arr = np.ascontiguousarray(arr)
        while len(binb) % 4: binb.append(0)
        off = len(binb); binb.extend(arr.tobytes())
        v = {'buffer': 0, 'byteOffset': off, 'byteLength': arr.nbytes}
        if target: v['target'] = target
        j['bufferViews'].append(v)
        a = {'bufferView': len(j['bufferViews']) - 1, 'componentType': comp, 'count': int(arr.shape[0]), 'type': typ}
        if mm: a['min'] = arr.min(0).tolist(); a['max'] = arr.max(0).tolist()
        j['accessors'].append(a); return len(j['accessors']) - 1
    prim['indices'] = add(T[~rem].astype(np.uint16).ravel(), 'SCALAR', 5123, 34963)
    def tex(im, q=88):
        b = io.BytesIO(); im.save(b, 'JPEG', quality=q, optimize=True); data = b.getvalue()
        while len(binb) % 4: binb.append(0)
        off = len(binb); binb.extend(data); j['bufferViews'].append({'buffer': 0, 'byteOffset': off, 'byteLength': len(data)})
        j['images'].append({'bufferView': len(j['bufferViews']) - 1, 'mimeType': 'image/jpeg'})
        j['textures'].append({'source': len(j['images']) - 1, 'sampler': 0}); return len(j['textures']) - 1
    # Reuse the arm textures already in the file (same look, no extra download size) when present.
    def find_tex_by_material(name, slot):
        for m in j['materials']:
            if m.get('name') == name:
                pb = m.get('pbrMetallicRoughness', {})
                if slot in pb: return pb[slot]['index']
                if slot == 'normalTexture' and 'normalTexture' in m: return m['normalTexture']['index']
        return None
    t_lc = find_tex_by_material('fire_arm_lacquer', 'baseColorTexture'); t_lmr = find_tex_by_material('fire_arm_lacquer', 'metallicRoughnessTexture')
    t_gc = find_tex_by_material('fire_arm_gold', 'baseColorTexture'); t_gmr = find_tex_by_material('fire_arm_gold', 'metallicRoughnessTexture')
    t_fc = find_tex_by_material('fire_arm_fabric', 'baseColorTexture'); t_fn = find_tex_by_material('fire_arm_fabric', 'normalTexture')
    if None in (t_lc, t_lmr, t_gc, t_gmr, t_fc, t_fn):
        lc, lmr = lacquer_atlas(); gc, gmr = gold_tex(); fc, fn = fabric_tex()
        t_lc, t_lmr, t_gc, t_gmr, t_fc, t_fn = tex(lc), tex(lmr, 92), tex(gc), tex(gmr, 92), tex(fc), tex(fn, 92)
    mats = {
        'fabric': {'name': 'fire_leg_fabric', 'pbrMetallicRoughness': {'baseColorTexture': {'index': t_fc}, 'metallicFactor': 0, 'roughnessFactor': 0.92}, 'normalTexture': {'index': t_fn, 'scale': 0.8}},
        'lacquer': {'name': 'fire_leg_lacquer', 'pbrMetallicRoughness': {'baseColorTexture': {'index': t_lc}, 'metallicRoughnessTexture': {'index': t_lmr}, 'metallicFactor': 1, 'roughnessFactor': 1},
                    'extensions': {'KHR_materials_clearcoat': {'clearcoatFactor': 0.6, 'clearcoatRoughnessFactor': 0.18}}},
        'gold': {'name': 'fire_leg_gold', 'pbrMetallicRoughness': {'baseColorTexture': {'index': t_gc}, 'metallicRoughnessTexture': {'index': t_gmr}, 'metallicFactor': 1, 'roughnessFactor': 1}, 'doubleSided': True},
        'leather': {'name': 'fire_leg_leather', 'pbrMetallicRoughness': {'baseColorFactor': list(srgb_lin([40, 32, 29])) + [1], 'metallicFactor': 0, 'roughnessFactor': 0.68}, 'doubleSided': True},
        'sole': {'name': 'fire_leg_sole', 'pbrMetallicRoughness': {'baseColorFactor': list(srgb_lin([24, 20, 18])) + [1], 'metallicFactor': 0, 'roughnessFactor': 0.9}},
    }
    for key, part in parts.items():
        Pp = np.array(part.P, np.float32); Tt = np.array(part.T, np.int64)
        fnrm = np.cross(Pp[Tt[:, 1]] - Pp[Tt[:, 0]], Pp[Tt[:, 2]] - Pp[Tt[:, 0]])
        Nn = np.zeros_like(Pp)
        for kk in range(3): np.add.at(Nn, Tt[:, kk], fnrm)
        Nn /= np.linalg.norm(Nn, axis=1, keepdims=True) + 1e-12
        j['materials'].append(mats[key])
        attrs = {'POSITION': add(Pp, 'VEC3', 5126, 34962, mm=True), 'NORMAL': add(Nn.astype(np.float32), 'VEC3', 5126, 34962),
                 'TEXCOORD_0': add(np.array(part.UV, np.float32), 'VEC2', 5126, 34962),
                 'JOINTS_0': add(np.array(part.J, np.uint8), 'VEC4', 5121, 34962), 'WEIGHTS_0': add(np.array(part.W, np.float32), 'VEC4', 5126, 34962)}
        mesh['primitives'].append({'attributes': attrs, 'indices': add(Tt.astype(np.uint16).ravel(), 'SCALAR', 5123, 34963), 'material': len(j['materials']) - 1})
        print(f'  {key}: {len(Pp)} vertices, {len(Tt)} triangles')
    write_glb(j, binb, out)


if __name__ == '__main__':
    build(sys.argv[2], sys.argv[3])
