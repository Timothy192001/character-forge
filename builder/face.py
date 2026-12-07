# Fire Samurai, round 5: face, expression, skin and a tied-back warrior hairstyle.
# Runs right after head.py in build_fire.sh (head.py is called with Hair_Buzzed, which becomes the
# scalp layer and hairline here). Changes only the head parts head.py added:
#   expression  - inner brows lowered and drawn together, upper lids lowered (a focused squint),
#                 lower lids raised a touch, fuller cheekbones, a wider jaw, slight asymmetry
#   skin        - pores and fine bumps added to the normal map, varied roughness, a red sheen for the
#                 look of light under the skin, colour variation (warm cheeks, nose and ears; a faint
#                 stubble shadow on the jaw, chin and upper lip; lips left clear)
#   hair        - black scalp layer + strand cards (alpha-cut ribbons painted with strands) running
#                 from the real hairline back over the skull to a topknot, a short tail, a crimson
#                 cord at the tie, and a few loose strands framing the face. All on the Head bone.
# Bones, weights and animations are unchanged; the eyes and their placement are untouched.
# usage: face.py <toolsdir> <in.glb> <out.glb>
import sys, io, math, numpy as np
from PIL import Image, ImageDraw, ImageFilter
sys.path.insert(0, sys.argv[1])
from gltf import GLB, world_mats
from hands import Part, unit, smooth
from arms import write_glb

rng = np.random.default_rng(55)
HAIR_COL = (16, 13, 12)


def gauss(d, r): return np.exp(-(d / r) ** 2)


def strand_texture(S=512):
    """RGBA strip of hair: many fine strands, root at v=0, thinning tips at v=1."""
    img = np.zeros((S, S, 4), float)
    for _ in range(900):
        x = rng.random() * S; w = 0.6 + rng.random() * 1.4
        L = S * (0.55 + 0.45 * rng.random()); sway = (rng.random() - 0.5) * 10
        shade = 0.45 + 1.3 * rng.random() ** 2
        for yy in range(0, int(L)):
            t = yy / S
            xx = x + sway * t * t
            x0 = int(xx - w); x1 = int(xx + w) + 1
            a = (1 - (yy / L) ** 3) * (0.75 + 0.25 * rng.random())
            for xi in range(max(0, x0), min(S, x1)):
                f = max(0.0, 1 - abs(xi - xx) / (w + 0.5))
                img[yy, xi, 3] = max(img[yy, xi, 3], a * f)
                img[yy, xi, :3] = np.maximum(img[yy, xi, :3], np.array(HAIR_COL) * shade * (0.9 + 0.5 * f))
    img[..., :3] = np.where(img[..., 3:] > 0, img[..., :3], np.array(HAIR_COL))
    ramp = np.clip(np.arange(S) / (S * 0.07), 0, 1) ** 0.7
    img[..., 3] *= ramp[:, None]
    img[..., 3] *= 255   # alpha was built 0..1
    # soften the very edges of the card so it blends
    img[:, :8, 3] *= np.linspace(0.2, 1, 8)[None, :]; img[:, -8:, 3] *= np.linspace(1, 0.2, 8)[None, :]
    return Image.fromarray(np.clip(img, 0, 255).astype(np.uint8), 'RGBA')


def build(src, out):
    g = GLB(src); j = g.json; nodes = j['nodes']
    Wm, _ = world_mats(g)
    sk = {nd.get('name'): Wm[i][:3, 3] for i, nd in enumerate(nodes)}
    joints = j['skins'][0]['joints']
    jidx = {nodes[jn]['name']: k for k, jn in enumerate(joints)}
    mesh = j['meshes'][0]
    prims = {j['materials'][p['material']].get('name'): p for p in mesh['primitives']}
    face, eyes, brows, cap = prims['fire_face_skin'], prims['fire_eyes'], prims['fire_brows'], prims['fire_hair']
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
    def img_of(tex_index):
        v = j['bufferViews'][j['images'][j['textures'][tex_index]['source']]['bufferView']]
        return Image.open(io.BytesIO(bytes(binb[v.get('byteOffset', 0):v.get('byteOffset', 0) + v['byteLength']])))
    def tex(im, fmt='JPEG', q=90):
        b = io.BytesIO()
        if fmt == 'JPEG': im.convert('RGB').save(b, 'JPEG', quality=q, optimize=True); mime = 'image/jpeg'
        else: im.save(b, 'PNG', optimize=True); mime = 'image/png'
        data = b.getvalue()
        while len(binb) % 4: binb.append(0)
        off = len(binb); binb.extend(data); j['bufferViews'].append({'buffer': 0, 'byteOffset': off, 'byteLength': len(data)})
        j['images'].append({'bufferView': len(j['bufferViews']) - 1, 'mimeType': mime})
        j['textures'].append({'source': len(j['images']) - 1, 'sampler': 0}); return len(j['textures']) - 1

    F = g.acc(face['attributes']['POSITION']).astype(float)
    Fn = g.acc(face['attributes']['NORMAL']).astype(float)
    E = g.acc(eyes['attributes']['POSITION']).astype(float)
    Bv = g.acc(brows['attributes']['POSITION']).astype(float)
    C = g.acc(cap['attributes']['POSITION']).astype(float)
    Ct = g.acc(cap['indices']).astype(np.int64).reshape(-1, 3)

    # ---- landmarks (model space: +y up, +z forward, +x the character's left) ----
    eL = E[E[:, 0] > 0].mean(0); eR = E[E[:, 0] < 0].mean(0)
    ey = (eL[1] + eR[1]) / 2; ez = max(E[:, 2].max(), 0)
    mid = np.abs(F[:, 0]) < 0.006
    cand = F[mid & (F[:, 1] < ey) & (F[:, 1] > ey - 0.08)]
    nose = cand[np.argmax(cand[:, 2])]
    chin_c = F[mid & (F[:, 1] < nose[1] - 0.04) & (F[:, 2] > nose[2] - 0.06)]
    chin = chin_c[np.argmin(chin_c[:, 1])] if len(chin_c) else nose - [0, 0.08, 0.02]
    mouth_y = nose[1] - 0.026
    print('landmarks: eyes y %.3f, nose tip %s, chin %s' % (ey, nose.round(3), chin.round(3)))

    # ---- expression and structure: small, smooth displacements of the face surface ----
    D = np.zeros_like(F)
    for s in (-1, 1):
        ec = eL if s > 0 else eR
        # inner brows down and together (frown), outer brows level; a touch higher on his left
        p = np.array([s * 0.017, ey + 0.021, ec[2] + 0.012])
        w = gauss(np.linalg.norm(F - p, axis=1), 0.013)
        D[:, 1] += -0.0019 * w; D[:, 0] += -s * 0.0008 * w
        if s > 0: D[:, 1] += 0.0006 * gauss(np.linalg.norm(F - np.array([0.035, ey + 0.02, ec[2]]), axis=1), 0.02)
        # upper lid lowered (focused), lower lid raised slightly
        dx = np.abs(F[:, 0] - ec[0]); front = F[:, 2] > ec[2] - 0.004
        up = (F[:, 1] > ec[1]) & (F[:, 1] < ec[1] + 0.013) & (dx < 0.017) & front
        lo = (F[:, 1] < ec[1]) & (F[:, 1] > ec[1] - 0.012) & (dx < 0.016) & front
        D[up, 1] += -0.0011 * (1 - dx[up] / 0.017)
        D[lo, 1] += 0.0005 * (1 - dx[lo] / 0.016)
        # cheekbones fuller (along the surface normal), a little more on his right
        cb = np.array([s * 0.043, ey - 0.026, ec[2] - 0.012])
        D += Fn * (0.0016 * (1.15 if s < 0 else 1.0) * gauss(np.linalg.norm(F - cb, axis=1), 0.018))[:, None]
    # jaw: wider at the angle, chin a touch forward
    jaw = (F[:, 1] > chin[1] - 0.005) & (F[:, 1] < chin[1] + 0.045)
    D[jaw, 0] += np.sign(F[jaw, 0]) * 0.0016 * smooth(0.02, 0.045, np.abs(F[jaw, 0]))
    D[:, 2] += 0.0009 * gauss(np.linalg.norm(F - chin, axis=1), 0.015)
    F2 = F + D
    # brows follow: inner end down and in, outer end slightly up
    Bd = np.zeros_like(Bv)
    t = np.clip((np.abs(Bv[:, 0]) - 0.01) / 0.04, 0, 1)
    Bd[:, 1] = -0.0019 * (1 - t) + 0.0006 * t + np.where(Bv[:, 0] > 0, 0.0005 * t, 0)
    Bd[:, 0] = -np.sign(Bv[:, 0]) * 0.0007 * (1 - t)
    B2 = Bv + Bd

    # ---- skin colour variation (vertex colour multiplies the face texture) ----
    col = np.ones((len(F), 3))
    def tint(mask_w, rgb):
        nonlocal col
        col = col * (1 - mask_w[:, None]) + col * np.array(rgb)[None, :] * mask_w[:, None]
    for s in (-1, 1):
        tint(gauss(np.linalg.norm(F - np.array([s * 0.036, ey - 0.032, nose[2] - 0.03]), axis=1), 0.02) * 0.9, (1.06, 0.93, 0.92))
    tint(gauss(np.linalg.norm(F - nose, axis=1), 0.012), (1.06, 0.94, 0.93))
    tint(smooth(0.062, 0.075, np.abs(F[:, 0])) * (F[:, 1] > ey - 0.05), (1.07, 0.93, 0.91))     # ears
    lips = gauss(np.abs(F[:, 1] - mouth_y), 0.007) * gauss(np.abs(F[:, 0]), 0.024) * (F[:, 2] > nose[2] - 0.04)
    stub = ((F[:, 1] < nose[1] - 0.008) & (F[:, 2] > nose[2] - 0.09)).astype(float) * (1 - np.clip(lips * 1.6, 0, 1))
    stub *= 0.75 + 0.25 * rng.random(len(F))
    tint(stub * 0.85, (0.86, 0.86, 0.88))
    face['attributes']['COLOR_0'] = add(np.clip(col, 0, 1).astype(np.float32), 'VEC3', 5126, 34962)
    face['attributes']['POSITION'] = add(F2.astype(np.float32), 'VEC3', 5126, 34962, mm=True)
    brows['attributes']['POSITION'] = add(B2.astype(np.float32), 'VEC3', 5126, 34962, mm=True)

    # ---- skin material: pores in the normal map, varied roughness, sheen ----
    fm = j['materials'][face['material']]
    nimg = np.asarray(img_of(fm['normalTexture']['index']).convert('RGB'), float) / 255 * 2 - 1
    S = nimg.shape[0]
    pores = rng.normal(0, 1, (S, S)); pores = np.asarray(Image.fromarray(((pores - pores.min()) / np.ptp(pores) * 255).astype(np.uint8)).filter(ImageFilter.GaussianBlur(0.8)), float) / 255
    gy, gx = np.gradient(pores)
    nimg[..., 0] += -gx * 2.2; nimg[..., 1] += gy * 2.2
    nimg /= np.linalg.norm(nimg, axis=-1, keepdims=True) + 1e-9
    fm['normalTexture'] = {'index': tex(Image.fromarray(((nimg * 0.5 + 0.5) * 255).astype(np.uint8)), q=92), 'scale': 1.0}
    mri = fm['pbrMetallicRoughness'].get('metallicRoughnessTexture')
    if mri:
        mr = np.asarray(img_of(mri['index']).convert('RGB'), float)
        n2 = np.asarray(Image.fromarray((rng.random(mr.shape[:2]) * 255).astype(np.uint8)).filter(ImageFilter.GaussianBlur(1.5)), float) / 255
        mr[..., 1] = np.clip(mr[..., 1] * (0.92 + 0.16 * n2), 40, 255)
        mr[..., 2] = 0
        fm['pbrMetallicRoughness']['metallicRoughnessTexture'] = {'index': tex(Image.fromarray(mr.astype(np.uint8)), q=92)}
    fm.setdefault('extensions', {})['KHR_materials_sheen'] = {'sheenColorFactor': [0.32, 0.1, 0.08], 'sheenRoughnessFactor': 0.55}
    if 'KHR_materials_sheen' not in j.setdefault('extensionsUsed', []): j['extensionsUsed'].append('KHR_materials_sheen')

    # ---- hair: black scalp layer (the buzzed cap) + strand cards to a topknot ----
    from recipe import R
    if R['hair']['style'] != 'topknot':
        write_glb(j, binb, out); return
    hm = j['materials'][cap['material']]
    hm['pbrMetallicRoughness']['baseColorFactor'] = [0.012, 0.010, 0.009, 1]
    hm['pbrMetallicRoughness']['roughnessFactor'] = 0.75
    c0 = C.mean(0); dirs = C - c0; rad = np.linalg.norm(dirs, axis=1); dirs /= rad[:, None]
    def surf(d):
        d = unit(d); dots = dirs @ d; k = np.argsort(-dots)[:8]
        w = np.clip(dots[k] - dots[k].min() + 1e-3, 0, None); return c0 + d * float((rad[k] * w).sum() / w.sum())
    # hairline: the cap's open boundary (edges used by a single triangle)
    edges = {}
    for a, b, c in Ct:
        for e in ((a, b), (b, c), (c, a)):
            k2 = (min(e), max(e)); edges[k2] = edges.get(k2, 0) + 1
    bverts = np.unique([v for e, n in edges.items() if n == 1 for v in e])
    bpos = C[bverts]
    hairline = bpos[bpos[:, 1] > ey - 0.06]
    # smooth the hairline: the border is a coarse zig-zag; average its height around the head
    hv = hairline - c0; az = np.arctan2(hv[:, 0], hv[:, 2]); el = np.arcsin(np.clip(hv[:, 1] / np.linalg.norm(hv, axis=1), -1, 1))
    o = np.argsort(az); az, el = az[o], el[o]; n_ = len(az); el_s = np.empty(n_)
    for i in range(n_):
        d = np.abs((az - az[i] + np.pi) % (2 * np.pi) - np.pi)
        w = np.exp(-(d / 0.16) ** 2); el_s[i] = (el * w).sum() / w.sum()
    az_f = np.linspace(az.min(), az.max(), 120)
    el_f = np.interp(az_f, az, el_s)
    hairline = np.array([surf(np.array([math.cos(e) * math.sin(a), math.sin(e), math.cos(e) * math.cos(a)])) for a, e in zip(az_f, el_f)])
    tie = surf(np.array([0, 0.62, -0.78])) + np.array([0, 0.006, -0.006])
    # tuck the scalp layer's low-detail zig-zag border just under the skin, so the visible hairline
    # is where the scalp meets the skull (a smooth line) and the soft strand roots sit on top of it
    near = np.zeros(len(C), bool); near[bverts] = True
    ring = np.zeros(len(C), bool)
    for a, b, c in Ct:
        if near[a] or near[b] or near[c]: ring[[a, b, c]] = True
    Cn = np.zeros_like(C); Cn[:] = (C - c0) / rad[:, None]
    sink = np.where(near, 0.0032, np.where(ring, 0.0014, 0.0))
    C2 = C - Cn * sink[:, None]
    cap['attributes']['POSITION'] = add(C2.astype(np.float32), 'VEC3', 5126, 34962, mm=True)
    print('hairline points', len(hairline), 'tie point', tie.round(3))
    hair = Part('hair'); cord = Part('cord'); HW = {jidx['Head']: 1.0}

    def card(path, width0, width1, lift_dirs=None, u_span=(0.0, 1.0)):
        n = len(path); rows = []
        for i, p in enumerate(path):
            t = unit(path[min(i + 1, n - 1)] - path[max(i - 1, 0)])
            out = unit(p - c0) if lift_dirs is None else lift_dirs[i]
            side = unit(np.cross(t, out)); w = width0 + (width1 - width0) * i / (n - 1)
            rows.append([hair.v(p - side * w / 2, HW, (u_span[0], i / (n - 1))), hair.v(p + side * w / 2, HW, (u_span[1], i / (n - 1)))])
        hair.grid(rows)

    def sweep(start, lift0, lift1, steps=11, wobble=0.004):
        """Path over the skull from a start point to the tie, lifting off the scalp for volume."""
        d0 = unit(start - c0); d1 = unit(tie - c0)
        om = math.acos(max(-1, min(1, d0 @ d1))); pts = []
        jit = rng.normal(0, wobble, 3)
        for i in range(steps):
            u = i / (steps - 1)
            d = (math.sin((1 - u) * om) * d0 + math.sin(u * om) * d1) / max(math.sin(om), 1e-6)
            lift = lift0 + (lift1 - lift0) * u + 0.004 * math.sin(math.pi * u)
            pts.append(surf(d) + unit(d) * lift + jit * math.sin(math.pi * u))
        return pts
    # 1) strands from every part of the hairline, swept back to the tie (the visible top layer)
    for k in range(len(hairline)):
        card(sweep(hairline[k] - unit(hairline[k] - c0) * 0.0015, 0.0018, 0.007), 0.011, 0.007)
        if k % 2 == 0:
            card(sweep(hairline[k] + (c0 - hairline[k]) * 0.04, 0.0035, 0.011, wobble=0.005), 0.012, 0.008)
    # 2) fill strands from inside the scalp, for volume
    for _ in range(220):
        d = unit(np.array([rng.uniform(-1, 1), rng.uniform(0.0, 1.0), rng.uniform(-0.6, 1.0)]))
        if d @ unit(tie - c0) > 0.9: continue
        a_d = math.atan2(d[0], d[2]); e_d = math.asin(d[1])
        if az.min() <= a_d <= az.max() and e_d < np.interp(a_d, az_f, el_f) + 0.12: continue   # stay inside the hairline
        card(sweep(surf(d), 0.005, 0.012, wobble=0.003), 0.016, 0.009)
    # 3) the topknot: a wrapped knot of hair at the tie, and a short tail out and down the back
    ax = unit(tie - c0); a1 = unit(np.cross(ax, [1.0, 0, 0])); a2 = unit(np.cross(ax, a1))
    for ring_i in range(10):
        ph0 = 2 * math.pi * ring_i / 10; pts = []; lifts = []
        for i in range(9):
            ph = ph0 + 1.6 * i / 8; r = 0.017 + 0.003 * math.sin(i)
            p = tie + ax * (0.012 + 0.008 * math.sin(math.pi * i / 8)) + (a1 * math.cos(ph) + a2 * math.sin(ph)) * r
            pts.append(p); lifts.append(unit(p - tie - ax * 0.012))
        card(pts, 0.016, 0.014, lifts)
    for _ in range(12):
        off = (a1 * rng.normal(0, 0.004) + a2 * rng.normal(0, 0.004))
        pts = []; L = 0.075 + rng.random() * 0.035
        for i in range(9):
            u = i / 8
            p = tie + ax * 0.014 + off * (1 + 0.5 * u) + np.array([0, -1.0, -0.12]) * L * u ** 1.2 + np.array([0, 0.004, -0.018]) * math.sin(math.pi * u)
            pts.append(p)
        card(pts, 0.014, 0.006, [unit(np.array([0, 0.2, -1.0]) + off * 20) for _ in pts])
    # crimson cord wrapped at the tie
    rows = []
    for h in (0.0, 0.009):
        rows.append([cord.v(tie + ax * (0.008 + h) + (a1 * math.cos(p) + a2 * math.sin(p)) * 0.0125, HW, (p, h)) for p in np.linspace(0, 2 * math.pi, 17)])
    cord.grid(rows)
    # 4) loose strands framing the face: from the temples down past the cheeks
    for s in (-1, 1):
        ax_ = np.abs(hairline[:, 0])
        temples = hairline[(np.sign(hairline[:, 0]) == s) & (ax_ > 0.042) & (ax_ < 0.07)
                           & (hairline[:, 2] > ez - 0.045) & (hairline[:, 1] < ey + 0.06)]
        if len(temples) == 0:   # fall back to the most outward front hairline points
            side = hairline[np.sign(hairline[:, 0]) == s]
            temples = side[np.argsort(-np.abs(side[:, 0]))[:4]]
        if len(temples) == 0: continue
        for k in range(3):
            st = temples[rng.integers(len(temples))]
            # start just under the hairline, behind the outer eye corner; hang close to the face
            pts = []; L = 0.045 + 0.012 * k; u0 = rng.random() * 0.8
            nrm = unit(st - c0)
            for i in range(8):
                u = i / 7
                pts.append(st + nrm * (0.0025 + 0.004 * u) + np.array([s * 0.003 * u, -L * u, -0.006 * u + 0.004 * math.sin(math.pi * u)]))
            card(pts, 0.006, 0.0025, [nrm for _ in pts], (u0, u0 + 0.12))
    # write hair + cord primitives
    hair_tex = tex(strand_texture(), 'PNG')
    j['materials'].append({'name': 'fire_hair_strands', 'pbrMetallicRoughness': {'baseColorTexture': {'index': hair_tex}, 'metallicFactor': 0, 'roughnessFactor': 0.6},
                           'alphaMode': 'MASK', 'alphaCutoff': 0.35, 'doubleSided': True,
                           'extensions': {'KHR_materials_sheen': {'sheenColorFactor': [0.12, 0.1, 0.09], 'sheenRoughnessFactor': 0.5}}})
    hair_mat = len(j['materials']) - 1
    cord_mat = next((i for i, m in enumerate(j['materials']) if m.get('name') == 'fire_torso_cloth'), hair_mat)
    for part, mat in ((hair, hair_mat), (cord, cord_mat)):
        Pp = np.array(part.P, np.float32); Tt = np.array(part.T, np.int64)
        fnrm = np.cross(Pp[Tt[:, 1]] - Pp[Tt[:, 0]], Pp[Tt[:, 2]] - Pp[Tt[:, 0]])
        Nn = np.zeros_like(Pp)
        for kk in range(3): np.add.at(Nn, Tt[:, kk], fnrm)
        Nn /= np.linalg.norm(Nn, axis=1, keepdims=True) + 1e-12
        attrs = {'POSITION': add(Pp, 'VEC3', 5126, 34962, mm=True), 'NORMAL': add(Nn.astype(np.float32), 'VEC3', 5126, 34962),
                 'TEXCOORD_0': add(np.array(part.UV, np.float32), 'VEC2', 5126, 34962),
                 'JOINTS_0': add(np.array(part.J, np.uint8), 'VEC4', 5121, 34962), 'WEIGHTS_0': add(np.array(part.W, np.float32), 'VEC4', 5126, 34962)}
        mesh['primitives'].append({'attributes': attrs, 'indices': add(Tt.astype(np.uint16).ravel(), 'SCALAR', 5123, 34963), 'material': mat})
        print(f'  {part.mat}: {len(Pp)} vertices, {len(Tt)} triangles')
    write_glb(j, binb, out)


if __name__ == '__main__':
    build(sys.argv[2], sys.argv[3])
