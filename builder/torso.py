# Fire Samurai, round 3: torso, back and waist. Runs after arms.py (see build_fire.sh).
# Replaces the old cuirass, belt, front skirt and hip panels (torso_select.py; the swords are kept)
# with new skinned parts on the SAME skeleton:
#   lacquer - nio-do breastplate shaped as a muscular torso (pectorals, sternum, abdominals, ribs),
#             back plate with shoulder-blade forms and an engraved flame insignia, layered lower back
#             and waist lames, shoulder straps (watagami), six laced waist guards (kusazuri)
#   gold    - worn edges, rivets, belt plaque, Fire Clan emblem (engraved flame crest)
#   cloth   - crimson belt (obi) and pleated front / back cloth panels
#   fabric  - charcoal padded collar and the under-layer at the hips
#   leather - lacing and side ties
# usage: torso.py <toolsdir> <in.glb> <out.glb>
import sys, io, json, math, numpy as np
from PIL import Image, ImageDraw, ImageFilter
sys.path.insert(0, sys.argv[1])
from gltf import GLB, world_mats
from hands import Part, unit, smooth, srgb_lin
from arms import noise_img, flame_path, gold_tex, fabric_tex, write_glb, bell, enamel
from torso_select import select

rng = np.random.default_rng(21)


# ---------------- textures ----------------
def plate_tile(T, big, fine, k, emblem=None):
    yy, xx = np.mgrid[0:T, 0:T] / T
    edge = np.minimum.reduce([xx, 1 - xx, yy, 1 - yy])
    lac = np.array([112, 14, 18], float) * (0.82 + 0.28 * big)[..., None]
    r = 0.2 + 0.06 * fine
    if k != 3:
        chip = (edge < 0.02 + 0.03 * (fine ** 3)) & (fine > 0.5)
        rub = smooth(0.05, 0.0, edge) * 0.3
        lac = lac * (1 - rub[..., None]) + np.array([30, 16, 16]) * rub[..., None]
        lac[chip] = np.array([22, 18, 18]); r = np.where(chip, 0.6, r + rub * 0.4)
        sc = Image.new('L', (T, T), 0); d = ImageDraw.Draw(sc)
        for _ in range(110):
            x0, y0 = rng.random(2) * T; a = rng.random() * math.pi; L = 20 + rng.random() * 120
            d.line([(x0, y0), (x0 + math.cos(a) * L, y0 + math.sin(a) * L)], fill=int(80 + rng.random() * 120), width=1)
        s = np.array(sc, float) / 255
        lac = lac * (1 - 0.3 * s[..., None]) + np.array([190, 120, 110]) * 0.3 * s[..., None]; r = r + 0.3 * s
    gold = np.zeros((T, T))
    if emblem is not None:
        m = Image.new('L', (T, T), 0); d = ImageDraw.Draw(m); emblem(d, T)
        m = m.filter(ImageFilter.GaussianBlur(1.0)); gold = np.array(m, float) / 255
        engr = np.clip(np.array(m.filter(ImageFilter.MaxFilter(5)), float) / 255 - gold, 0, 1)
        lac = lac * (1 - 0.5 * engr[..., None])
        en = enamel(lambda d2: emblem(d2, T, fill=True), T, fine)
        if en is not None:
            w_en = en[0] * (1 - gold); lac = lac * (1 - w_en[..., None]) + en[1] * w_en[..., None]; r = r * (1 - w_en) + 0.28 * w_en
    gcol = np.array([168, 124, 60], float) * (0.75 + 0.35 * fine)[..., None]
    col = lac * (1 - gold[..., None]) + gcol * gold[..., None]
    rough = r * (1 - gold) + (0.32 + 0.2 * fine) * gold
    return col, rough, gold


def torso_atlas():
    """Tiles: 0 plain worn plate, 1 breastplate (flame border along the top), 2 back plate (large flame
    insignia in a ring), 3 plain (plate backs)."""
    S, T = 1024, 512
    big = noise_img(S, 64, 31); fine = noise_img(S, 8, 32)
    col = np.zeros((S, S, 3)); rough = np.zeros((S, S)); metal = np.zeros((S, S))
    def front(d, T, fill=False):
        for i in range(7): flame_path(d, T * (0.08 + 0.14 * i), T * 0.14, T * 0.1, 4, fill=fill)
        if not fill: d.line([(10, T * 0.17), (T - 10, T * 0.17)], fill=255, width=4)
    def back(d, T, fill=False):
        cx, cy = T / 2, T * 0.5
        if not fill: d.ellipse([cx - T * 0.3, cy - T * 0.36, cx + T * 0.3, cy + T * 0.24], outline=255, width=8)
        flame_path(d, cx, cy + T * 0.18, T * 0.44, 10, fill=fill)
    for k, (ty, tx, emb) in enumerate([(0, 0, None), (0, 1, front), (1, 0, back), (1, 1, None)]):
        ys, xs = slice(ty * T, ty * T + T), slice(tx * T, tx * T + T)
        c, r, g = plate_tile(T, big[ys, xs], fine[ys, xs], k, emb)
        col[ys, xs] = c; rough[ys, xs] = r; metal[ys, xs] = g
    return (Image.fromarray(np.clip(col, 0, 255).astype(np.uint8)),
            Image.fromarray(np.stack([np.full((S, S), 255.0), np.clip(rough, 0, 1) * 255, metal * 255], -1).astype(np.uint8)))


def emblem_tex():
    """The Fire Clan crest: three flames rising inside a double ring, engraved into worn gold."""
    S = 256
    f = noise_img(S, 8, 41)
    base = np.array([186, 142, 72], float) * (0.82 + 0.25 * f)[..., None]
    m = Image.new('L', (S, S), 0); d = ImageDraw.Draw(m)
    d.ellipse([10, 10, S - 10, S - 10], outline=255, width=6); d.ellipse([26, 26, S - 26, S - 26], outline=255, width=3)
    flame_path(d, S / 2, S * 0.78, S * 0.5, 6)
    m = np.array(m.filter(ImageFilter.GaussianBlur(0.8)), float) / 255
    col = base * (1 - 0.6 * m[..., None])
    rough = 0.3 + 0.15 * f + 0.25 * m
    metal = np.full((S, S), 1.0)
    en = enamel(lambda d2: flame_path(d2, S / 2, S * 0.78, S * 0.5, 6, fill=True), S, f)
    if en is not None:   # ember enamel inside the engraved flames (not metal, a little glossy)
        w = en[0] * (1 - m); col = col * (1 - w[..., None]) + en[1] * w[..., None]; rough = rough * (1 - w) + 0.25 * w; metal = 1 - w
    return (Image.fromarray(np.clip(col, 0, 255).astype(np.uint8)),
            Image.fromarray(np.stack([np.full((S, S), 255.0), rough * 255, metal * 255], -1).astype(np.uint8)))


def crimson_cloth():
    c, n = fabric_tex()
    a = np.array(c, float); lum = a.mean(-1, keepdims=True) / 34
    col = np.array([120, 18, 22], float) * lum * 0.9
    return Image.fromarray(np.clip(col, 0, 255).astype(np.uint8)), n


TILE = {0: (0, 0), 1: (0.5, 0), 2: (0, 0.5), 3: (0.5, 0.5)}
def tuv(tile, u, v):
    ox, oy = TILE[tile]; return (ox + 0.5 * min(max(u, 0.005), 0.995), oy + 0.5 * min(max(v, 0.005), 0.995))


# ---------------- build ----------------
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
    rem, info = select(V, J, Wt, T, names, sk, with_head=False)
    print('body triangles', len(T), '-> kept', (~rem).sum(), '(removed', rem.sum(), 'old cuirass / belt / skirt triangles; swords kept)')

    # ---- the old cuirass's shape: radius by height and angle, so the new armour sits where it was ----
    tv = V[info['torso'] & (np.abs(V[:, 0]) < 0.24)]
    YS = np.linspace(0.96, 1.48, 27); NT = 36
    TH = np.linspace(-math.pi, math.pi, NT, endpoint=False)
    cz = np.interp(YS, *zip(*[(y, np.median(tv[np.abs(tv[:, 1] - y) < 0.02, 2]) if (np.abs(tv[:, 1] - y) < 0.02).sum() > 10 else np.nan) for y in YS]))
    cz = np.where(np.isnan(cz), np.nanmedian(cz), cz)
    R = np.zeros((len(YS), NT))
    for a, y in enumerate(YS):
        m = np.abs(tv[:, 1] - y) < 0.025
        p = tv[m] - np.array([0, 0, cz[a]]); th = np.arctan2(p[:, 0], p[:, 2]); rr = np.hypot(p[:, 0], p[:, 2])
        for b, t0 in enumerate(TH):
            d = np.abs(np.angle(np.exp(1j * (th - t0))))
            sel = rr[d < 0.2]
            R[a, b] = np.percentile(sel, 85) if len(sel) > 3 else np.nan
    # fill gaps and smooth
    for a in range(len(YS)):
        row = R[a]; ok = ~np.isnan(row)
        if ok.sum() < 4: R[a] = np.nan; continue
        R[a] = np.interp(TH, np.r_[TH[ok] - 2 * math.pi, TH[ok], TH[ok] + 2 * math.pi], np.r_[row[ok], row[ok], row[ok]])
    good = ~np.isnan(R[:, 0])
    for b in range(NT): R[:, b] = np.interp(YS, YS[good], R[good, b])
    for _ in range(3): R = (np.roll(R, 1, 1) + 2 * R + np.roll(R, -1, 1)) / 4
    R = np.clip(R, 0.09, 0.24)
    # athletic waist: the old cuirass fit is barrel-shaped and shifted forward at the belly, so below the
    # chest the shape is replaced by a clean, slimmer cross-section (front / back / side half-depths in
    # metres, centred near the spine) that blends into the fitted chest between y 1.20 and 1.30
    WAIST = [(0.96, 0.006, 0.135, 0.120, 0.170), (1.05, 0.010, 0.130, 0.112, 0.152),
             (1.15, 0.014, 0.135, 0.110, 0.150), (1.25, 0.030, 0.155, 0.118, 0.165)]
    from recipe import R as _R
    _wm = float(_R['build'].get('waist', 1.0))
    WAIST = [(y, c, af * _wm, ab * _wm, s * _wm) for (y, c, af, ab, s) in WAIST]
    wy = [w[0] for w in WAIST]
    for a, y in enumerate(YS):
        k = 1 - smooth(1.20, 1.30, y)
        if k <= 0: continue
        c0, af, ab, aS = (float(np.interp(y, wy, [w[q] for w in WAIST])) for q in (1, 2, 3, 4))
        aa = np.where(np.cos(TH) > 0, af, ab)
        cz[a] = cz[a] * (1 - k) + c0 * k
        tgt = 1 / np.sqrt((np.cos(TH) / aa) ** 2 + (np.sin(TH) / aS) ** 2)
        # the fitted row is around cz[a]; express the target around the same centre line
        tz = c0 + tgt * np.cos(TH) - cz[a]; tx = tgt * np.sin(TH)
        th2 = np.arctan2(tx, tz); r2 = np.hypot(tx, tz)
        order = np.argsort(th2)
        tr = np.interp(TH, np.r_[th2[order] - 2 * math.pi, th2[order], th2[order] + 2 * math.pi], np.r_[r2[order], r2[order], r2[order]])
        R[a] = R[a] * (1 - k) + tr * k
    R = np.clip(R, 0.02, 0.26)
    def base_r(y, th):
        a = np.clip((y - YS[0]) / (YS[1] - YS[0]), 0, len(YS) - 1.001); a0 = int(a); fa = a - a0
        b = ((th + math.pi) / (2 * math.pi) * NT) % NT; b0 = int(b) % NT; fb = b - int(b); b1 = (b0 + 1) % NT
        top = R[a0, b0] * (1 - fb) + R[a0, b1] * fb; bot = R[min(a0 + 1, len(YS) - 1), b0] * (1 - fb) + R[min(a0 + 1, len(YS) - 1), b1] * fb
        return top * (1 - fa) + bot * fa
    def czf(y): return float(np.interp(y, YS, cz))
    print('fitted torso: chest r front %.3f side %.3f, waist r front %.3f side %.3f' % (base_r(1.33, 0), base_r(1.33, math.pi / 2), base_r(1.02, 0), base_r(1.02, math.pi / 2)))

    def P(y, th, r): return np.array([r * math.sin(th), y, czf(y) + r * math.cos(th)])
    BH = [('pelvis', sk['pelvis'][1]), ('spine_01', sk['spine_01'][1]), ('spine_02', sk['spine_02'][1]), ('spine_03', sk['spine_03'][1])]
    def wts(y, th=0.0, clav=True):
        w = {}
        if y <= BH[0][1]: w[jidx['pelvis']] = 1.0
        elif y >= BH[-1][1]: w[jidx['spine_03']] = 1.0
        else:
            for (b0, y0), (b1, y1) in zip(BH, BH[1:]):
                if y0 <= y <= y1:
                    t = (y - y0) / (y1 - y0); w[jidx[b0]] = 1 - t; w[jidx[b1]] = t
        x = math.sin(th)
        if clav and y > 1.40 and abs(x) > 0.35:
            c = 0.35 * smooth(1.40, 1.47, y) * smooth(0.35, 0.8, abs(x))
            w = {k: v * (1 - c) for k, v in w.items()}; w[jidx['clavicle_l' if x > 0 else 'clavicle_r']] = c
        return {k: v for k, v in w.items() if v > 1e-4}

    # anatomy of the breastplate / back plate (metres added to the radius)
    def anatomy(y, th):
        a = 0.0
        thf = math.atan2(math.sin(th), math.cos(th))
        if abs(thf) < math.pi / 2:  # front
            for s in (-1, 1):
                tc = s * 0.42
                a += 0.017 * math.exp(-((thf - tc) / 0.34) ** 2 - ((y - 1.335) / 0.06) ** 2)          # pectorals
                a -= 0.006 * math.exp(-((y - 1.268) / 0.013) ** 2) * math.exp(-((thf - tc) / 0.42) ** 2)  # under-pec line
                for yr in (1.205, 1.145, 1.085):
                    a += 0.0055 * math.exp(-((thf - s * 0.17) / 0.11) ** 2 - ((y - yr) / 0.022) ** 2)   # abdominals
                for k2 in range(3):  # serratus / ribs on the flanks
                    a += 0.0028 * math.exp(-((thf - s * (0.95 + 0.07 * k2)) / 0.06) ** 2 - ((y - (1.27 - 0.04 * k2)) / 0.018) ** 2)
            a -= 0.0045 * math.exp(-(thf / 0.065) ** 2) * smooth(1.06, 1.12, y)                        # sternum / linea alba
        else:  # back
            tb = math.atan2(math.sin(th - math.pi), math.cos(th - math.pi))
            for s in (-1, 1):
                a += 0.013 * math.exp(-((tb - s * 0.46) / 0.34) ** 2 - ((y - 1.36) / 0.07) ** 2)           # shoulder blades
                a += 0.006 * math.exp(-((tb - s * 0.2) / 0.16) ** 2 - ((y - 1.18) / 0.09) ** 2)            # spinal erectors
            a -= 0.005 * math.exp(-(tb / 0.06) ** 2)                                                       # spine groove
        return a

    parts = {k: Part(k) for k in ('lacquer', 'gold', 'cloth', 'fabric', 'leather', 'emblem')}
    lac, gold, cloth, fab, lea, emb = (parts[k] for k in ('lacquer', 'gold', 'cloth', 'fabric', 'leather', 'emblem'))

    def top_y(th):
        """Upper edge of the breast / back plate: low at the neck in front, cut away under the arms."""
        thf = math.atan2(math.sin(th), math.cos(th)); x = abs(math.sin(thf))
        y = 1.455 - 0.045 * math.exp(-(thf / 0.32) ** 2)              # neckline dip in front
        y -= 0.025 * math.exp(-((abs(thf) - math.pi) / 0.3) ** 2)       # and behind
        y -= 0.17 * smooth(0.55, 0.92, x)                               # armholes
        return y

    def shell(part, th0, th1, ybot, ytop_fn, off, tile, nu, nv, anat=True, thick=0.004, uv_u=(0, 1), clav=True):
        outer, inner = [], []
        for i in range(nv + 1):
            v = i / nv; ro, ri = [], []
            for jj in range(nu + 1):
                u = jj / nu; th = th0 + (th1 - th0) * u
                y = ybot + (ytop_fn(th) - ybot) * v
                r = base_r(y, th) + off + (anatomy(y, th) if anat else 0)
                w = wts(y, th, clav)
                ro.append(part.v(P(y, th, r + thick), w, tuv(tile, uv_u[0] + (uv_u[1] - uv_u[0]) * u, 1 - v)))
                ri.append(part.v(P(y, th, r), w, tuv(3, u, 1 - v)))
            outer.append(ro); inner.append(ri)
        part.grid(outer); part.grid([r[::-1] for r in inner])
        part.grid([outer[-1], inner[-1]]); part.grid([inner[0], outer[0]])
        part.grid([[r[0] for r in inner], [r[0] for r in outer]]); part.grid([[r[-1] for r in outer], [r[-1] for r in inner]])
        return outer

    def ring_band(part, y, th0, th1, off, width, n=48, wfun=None, radial=False):
        rows = []
        for h in (-width / 2, width / 2):
            row = []
            for jj in range(n + 1):
                th = th0 + (th1 - th0) * jj / n
                yy = y + (0 if radial else h)
                rr = base_r(y, th) + off + (h + width / 2 if radial else 0)
                row.append(part.v(P(yy, th, rr), (wfun or wts)(yy, th), (jj / n * 6, 0.5 + h * 30)))
            rows.append(row)
        part.grid(rows)

    # ---- breastplate (front) and back plate: anatomical lacquer shells, gold top edges ----
    FR = (-math.pi / 2 - 0.12, math.pi / 2 + 0.12)
    shell(lac, FR[0], FR[1], 1.07, top_y, 0.012, 1, 40, 18)
    shell(lac, math.pi / 2 - 0.12, 3 * math.pi / 2 + 0.12, 1.20, top_y, 0.010, 2, 40, 14)
    # gold edge along the top of both plates (follows the neckline and the armholes)
    for (a0, a1, off) in ((FR[0], FR[1], 0.012), (math.pi / 2 - 0.12, 3 * math.pi / 2 + 0.12, 0.010)):
        rows = []
        for dv, doff in ((0.0, 0.0045), (-0.012, 0.0052)):
            row = []
            for jj in range(49):
                th = a0 + (a1 - a0) * jj / 48; y = top_y(th) + dv
                row.append(gold.v(P(y, th, base_r(y, th) + off + anatomy(y, th) + doff), wts(y, th), (jj / 48 * 8, dv * 40)))
            rows.append(row)
        gold.grid(rows)
    # rivets along the breastplate top edge
    for jj in range(1, 12):
        th = FR[0] + (FR[1] - FR[0]) * jj / 12
        if abs(math.sin(th)) > 0.6: continue
        y = top_y(th) - 0.022; c = P(y, th, base_r(y, th) + 0.012 + anatomy(y, th) + 0.004)
        nrm = unit(np.array([math.sin(th), 0, math.cos(th)]))
        a1 = unit(np.cross(nrm, [0, 1, 0])); a2 = np.cross(nrm, a1)
        rows = [[gold.v(c + nrm * 0.004 * math.cos(t) + (a1 * math.cos(p) + a2 * math.sin(p)) * 0.0045 * math.sin(t), wts(y, th), (0, 0))
                 for p in np.linspace(0, 2 * math.pi, 9)] for t in np.linspace(0, math.pi / 2, 4)]
        gold.grid(rows[::-1])

    # ---- the Fire Clan emblem: a raised, engraved gold medallion on the chest ----
    ye, the = 1.30, 0.0
    c0 = P(ye, the, base_r(ye, the) + 0.012 + anatomy(ye, the) + 0.004)
    nrm = np.array([0, 0.08, 1.0]); nrm = unit(nrm); a1 = np.array([1.0, 0, 0]); a2 = unit(np.cross(nrm, a1))
    RE = 0.045
    rows = []
    for t in np.linspace(0, 1, 5):
        rows.append([emb.v(c0 + nrm * (0.006 * (1 - t * t)) + (a1 * math.cos(p) + a2 * math.sin(p)) * RE * t, wts(ye, the),
                           (0.5 + 0.5 * t * math.cos(p), 0.5 - 0.5 * t * math.sin(p))) for p in np.linspace(0, 2 * math.pi, 33)])
    emb.grid(rows)
    rows = [[gold.v(c0 + nrm * dz + (a1 * math.cos(p) + a2 * math.sin(p)) * rr, wts(ye, the), (0, 0)) for p in np.linspace(0, 2 * math.pi, 33)]
            for rr, dz in ((RE, 0.0), (RE + 0.006, 0.002), (RE + 0.007, -0.002))]
    gold.grid(rows)

    # ---- layered lames: lower back (3) and all-round waist (2), each with a worn gold bottom edge ----
    def lame_ring(y0, y1, off, th0, th1, nu=40, tile=0):
        shell(lac, th0, th1, y0, lambda th: y1, off, tile, nu, 2, anat=False, thick=0.0035)
        ring_band(gold, y0 + 0.003, th0, th1, off + 0.0042, 0.006, n=nu)
    for k2, (y0, y1) in enumerate(((1.145, 1.215), (1.09, 1.16), (1.035, 1.105))):
        lame_ring(y0, y1, 0.016 + 0.004 * k2, math.pi / 2 + 0.25, 3 * math.pi / 2 - 0.25)
    for k2, (y0, y1) in enumerate(((1.005, 1.08), (0.975, 1.04))):
        lame_ring(y0, y1, 0.024 + 0.004 * k2, -math.pi, math.pi, nu=56)

    # ---- side ties: leather cords crossing the seams under the arms ----
    for s in (-1, 1):
        for y in (1.13, 1.2, 1.27):
            th = s * math.pi / 2
            rows = []
            for h in (-0.004, 0.004):
                rows.append([lea.v(P(y + h + 0.012 * (q - 2) * 0.3, th + (q - 2) * 0.09, base_r(y, th) + 0.019), wts(y, th), (0, 0)) for q in range(5)])
            lea.grid(rows)

    # ---- shoulder straps (watagami) from the back plate over the shoulders to the breastplate ----
    for s in (-1, 1):
        x0 = s * 0.105
        path = []
        for q in np.linspace(0, 1, 11):
            ang = math.pi * q  # 0 = back, pi = front
            z = czf(1.44) - math.cos(ang) * 0.115
            y = 1.425 + 0.075 * math.sin(ang)
            path.append(np.array([x0 + s * 0.012 * math.sin(ang), y, z]))
        outer, inner = [], []
        for i, c in enumerate(path):
            t = unit(path[min(i + 1, 10)] - path[max(i - 1, 0)]); side = np.array([1.0, 0, 0]); up = unit(np.cross(t, side))
            if up[1] < 0: up = -up
            w = {jidx['spine_03']: 0.65, jidx['clavicle_l' if s > 0 else 'clavicle_r']: 0.35}
            outer.append([lac.v(c + side * h + up * 0.007, w, tuv(0, 0.5 + h * 10, i / 10)) for h in (-0.026, 0.0, 0.026)])
            inner.append([lac.v(c + side * h, w, tuv(3, 0.5, 0.5)) for h in (-0.026, 0.0, 0.026)])
            if i in (2, 5, 8):
                for h in (-0.017, 0.017):
                    cc = c + side * h + up * 0.0085
                    rows = [[gold.v(cc + up * 0.003 * math.cos(tt) + (side * math.cos(p) + t * math.sin(p)) * 0.004 * math.sin(tt), w, (0, 0))
                             for p in np.linspace(0, 2 * math.pi, 8)] for tt in np.linspace(0, math.pi / 2, 3)]
                    gold.grid(rows[::-1])
        lac.grid(outer); lac.grid([r[::-1] for r in inner])
        lac.grid([[r[0] for r in inner], [r[0] for r in outer]]); lac.grid([[r[-1] for r in outer], [r[-1] for r in inner]])
        rows = [[gold.v(path[i] + np.array([1.0, 0, 0]) * hh + unit(np.cross(unit(path[min(i + 1, 10)] - path[max(i - 1, 0)]), [1.0, 0, 0])) * (0.0072 if (np.cross(unit(path[min(i + 1, 10)] - path[max(i - 1, 0)]), [1.0, 0, 0]))[1] >= 0 else -0.0072),
                            {jidx['spine_03']: 0.65, jidx['clavicle_l' if s > 0 else 'clavicle_r']: 0.35}, (0, 0)) for i in range(11)] for hh in (-0.027, -0.022, 0.022, 0.027)]
        gold.grid(rows[:2]); gold.grid(rows[2:])

    # ---- padded collar around the base of the neck ----
    nk = sk['neck_01']
    rows = []
    for i, (y, rr) in enumerate(((1.425, 0.088), (1.455, 0.084), (1.485, 0.078), (1.505, 0.072))):
        rows.append([fab.v(np.array([rr * 1.08 * math.sin(t), y, nk[2] + rr * math.cos(t)]), {jidx['spine_03']: 0.7, jidx['neck_01']: 0.3} if i > 1 else {jidx['spine_03']: 1.0},
                           (t / math.pi * 3, y * 20)) for t in np.linspace(-math.pi, math.pi, 37)])
    fab.grid(rows)

    # ---- belt (obi): crimson cloth band with a gold plaque at the front ----
    for (y0, y1, off) in ((0.955, 1.0, 0.036),):
        rows = []
        for y in np.linspace(y0, y1, 4):
            rows.append([cloth.v(P(y, th, base_r(min(max(y, YS[0]), YS[-1]), th) + off + 0.003 * math.sin(th * 9 + y * 90)), wts(y, th), (th / math.pi * 6, y * 30))
                         for th in np.linspace(-math.pi, math.pi, 65)])
        cloth.grid(rows)
    cpl = P(0.978, 0.0, base_r(0.978, 0.0) + 0.042)
    rows = [[emb.v(cpl + np.array([x, y, 0.004 * (1 - (x / 0.05) ** 2)]), {jidx['pelvis']: 1.0}, (0.5 + x / 0.07, 0.5 - y / 0.07)) for x in np.linspace(-0.035, 0.035, 6)]
            for y in np.linspace(-0.022, 0.022, 4)]
    emb.grid(rows[::-1])

    # ---- waist guards (kusazuri): six laced panels of four lames, flaring over the hips ----
    def pw(y, th, frac):
        x = math.sin(th); w = {jidx['pelvis']: 1.0}
        if abs(math.cos(th)) > 0.1 or abs(x) > 0.3:
            side = 'thigh_l' if x > 0 else 'thigh_r'
            tf = 0.35 * frac * smooth(0.1, 0.5, abs(x)) * (1 if math.cos(th) > -0.6 else 0.5)
            if tf > 0.01: w = {jidx['pelvis']: 1 - tf, jidx[side]: tf}
        return w
    hip_r = lambda th: base_r(0.975, th) + 0.03
    for tc in (-2.55, -1.55, -0.62, 0.62, 1.55, 2.55):
        half = 0.36
        for li in range(4):
            y1 = 0.96 - li * 0.058; y0 = y1 - 0.072
            outer, inner = [], []
            for i in range(3):
                v = i / 2; y = y1 + (y0 - y1) * v; frac = (0.96 - y) / 0.26
                ro, ri = [], []
                for jj in range(9):
                    th = tc - half + 2 * half * jj / 8
                    rr = hip_r(th) + 0.012 + 0.018 * li + 0.02 * v + 0.004 * li
                    ro.append(lac.v(P(y, th, rr + 0.0035), pw(y, th, frac), tuv(0, jj / 8, li / 4 + v / 4)))
                    ri.append(lac.v(P(y, th, rr), pw(y, th, frac), tuv(3, jj / 8, v)))
                outer.append(ro); inner.append(ri)
            lac.grid(outer); lac.grid([r[::-1] for r in inner])
            lac.grid([outer[-1], inner[-1]]); lac.grid([inner[0], outer[0]])
            lac.grid([[r[0] for r in inner], [r[0] for r in outer]]); lac.grid([[r[-1] for r in outer], [r[-1] for r in inner]])
            # worn gold bottom edge
            rows = []
            for dy in (0.0, 0.006):
                y = y0 + dy; frac = (0.96 - y) / 0.26
                rows.append([gold.v(P(y, tc - half + 2 * half * jj / 10, hip_r(tc - half + 2 * half * jj / 10) + 0.012 + 0.018 * li + 0.02 + 0.004 * li + 0.004), pw(y, tc, frac), (0, 0)) for jj in range(11)])
            gold.grid(rows)
        # lacing cords down each panel
        for dth in (-0.2, 0.0, 0.2):
            th = tc + dth
            rows = []
            for h in (-0.0022, 0.0022):
                pts = []
                for q in range(9):
                    y = 0.96 - q * 0.027; frac = (0.96 - y) / 0.26; li = min(3, q // 2)
                    pts.append(lea.v(P(y, th + h * 6, hip_r(th) + 0.012 + 0.022 * li + 0.012 + 0.0045), pw(y, th, frac), (0, 0)))
                rows.append(pts)
            lea.grid(rows)

    # ---- crimson cloth panels front and back, pleated, under the waist guards ----
    for tc, wid in ((0.0, 0.42), (math.pi, 0.4)):
        rows = []
        for i in range(10):
            v = i / 9; y = 0.965 - 0.33 * v
            row = []
            for jj in range(17):
                u = jj / 16; th = tc - wid + 2 * wid * u
                pleat = 0.007 * math.sin(u * math.pi * 7) * (0.4 + 0.6 * v) + 0.004 * math.sin(u * 9 + v * 4)
                rr = hip_r(th) + 0.004 + 0.035 * v * v + pleat
                x = math.sin(th)
                w = {jidx['pelvis']: 1 - 0.3 * v}
                w[jidx['thigh_l']] = 0.15 * v * (1 + x * 2); w[jidx['thigh_r']] = 0.15 * v * (1 - x * 2)
                w = {k: max(0.0, vv) for k, vv in w.items()}
                row.append(cloth.v(P(y, th, rr), w, (u * 2, v * 3)))
            rows.append(row)
        cloth.grid(rows)
    # ---- write ----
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
    lc, lmr = torso_atlas(); gc, gmr = gold_tex(); ec, emr = emblem_tex(); fc, fn = fabric_tex(); cc, cn = crimson_cloth()
    t = dict(lc=tex(lc), lmr=tex(lmr, 92), gc=tex(gc), gmr=tex(gmr, 92), ec=tex(ec), emr=tex(emr, 92), fc=tex(fc), fn=tex(fn, 92), cc=tex(cc), cn=tex(cn, 92))
    mats = {
        'lacquer': {'name': 'fire_torso_lacquer', 'pbrMetallicRoughness': {'baseColorTexture': {'index': t['lc']}, 'metallicRoughnessTexture': {'index': t['lmr']}, 'metallicFactor': 1, 'roughnessFactor': 1},
                    'extensions': {'KHR_materials_clearcoat': {'clearcoatFactor': 0.65, 'clearcoatRoughnessFactor': 0.16}}},
        'gold': {'name': 'fire_torso_gold', 'pbrMetallicRoughness': {'baseColorTexture': {'index': t['gc']}, 'metallicRoughnessTexture': {'index': t['gmr']}, 'metallicFactor': 1, 'roughnessFactor': 1}},
        'emblem': {'name': 'fire_torso_emblem', 'pbrMetallicRoughness': {'baseColorTexture': {'index': t['ec']}, 'metallicRoughnessTexture': {'index': t['emr']}, 'metallicFactor': 1, 'roughnessFactor': 1}},
        'cloth': {'name': 'fire_torso_cloth', 'pbrMetallicRoughness': {'baseColorTexture': {'index': t['cc']}, 'metallicFactor': 0, 'roughnessFactor': 0.88}, 'normalTexture': {'index': t['cn'], 'scale': 0.8}, 'doubleSided': True},
        'fabric': {'name': 'fire_torso_fabric', 'pbrMetallicRoughness': {'baseColorTexture': {'index': t['fc']}, 'metallicFactor': 0, 'roughnessFactor': 0.92}, 'normalTexture': {'index': t['fn'], 'scale': 0.8}, 'doubleSided': True},
        'leather': {'name': 'fire_torso_leather', 'pbrMetallicRoughness': {'baseColorFactor': list(srgb_lin([46, 36, 32])) + [1], 'metallicFactor': 0, 'roughnessFactor': 0.72}, 'doubleSided': True},
    }
    for m in mats.values():
        if m['name'] in ('fire_torso_gold', 'fire_torso_emblem'): m['doubleSided'] = True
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
