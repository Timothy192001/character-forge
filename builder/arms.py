# Fire Samurai, round 2: arms and shoulders. Runs after hands.py on its output:
#   hands.py base/Fire.base.glb tmp.glb  ->  arms.py tmp.glb public/models/rigged/Fire.glb
# Removes the old sleeves and shoulder guards from the body mesh (triangles whose vertices all belong
# mainly to an upper-arm or forearm bone) and adds new skinned parts on the SAME skeleton:
#   fabric  - a tight charcoal sleeve shaped by deltoid, biceps, triceps, elbow and forearm muscles
#   lacquer - layered shoulder plates (sode), elbow guard, splinted forearm bracers (worn red lacquer
#             with scratches and chipped edges, engraved gold flames), clear-coated
#   gold    - worn antique-gold edging and bands
#   leather - bracer straps and sode lacing
# No bone is added, moved or renamed; no animation changes.
#
# usage: arms.py <toolsdir> <in.glb> <out.glb>
import sys, io, json, struct, math, numpy as np
from PIL import Image, ImageDraw, ImageFilter
sys.path.insert(0, sys.argv[1])
from gltf import GLB, world_mats
from hands import Part, unit, smooth, srgb_lin

ARM_BONES = {'upperarm_l', 'upperarm_r', 'lowerarm_l', 'lowerarm_r'}
rng = np.random.default_rng(11)


def bell(x, c, w): return math.exp(-((x - c) / w) ** 2)


# ---------------- textures ----------------
def noise_img(S, cell, seed):
    r = np.random.default_rng(seed).random((S // cell + 2, S // cell + 2))
    return np.array(Image.fromarray((r * 255).astype(np.uint8)).resize((S, S), Image.BICUBIC), float) / 255


def _flame_shape(d, cx, by, scale, width, fill=False):
    def tongue(off, h, w, lean):
        a, b = [], []
        for i in range(41):
            t = i / 40; y = by - h * t
            a.append((cx + off + lean * t * t * h + w * (1 - t) ** 1.3 * math.sin(math.pi * t * 1.1 + 0.2), y))
            b.append((cx + off + lean * t * t * h - w * (1 - t) ** 1.3 * math.sin(math.pi * t * 0.9 + 0.5), y))
        return a + b[::-1] + [a[0]]
    for off, h, w, lean in [(0, 1.0, 0.24, 0.12), (-0.33, 0.62, 0.16, -0.35), (0.33, 0.66, 0.16, 0.33)]:
        pts = tongue(off * scale, h * scale, w * scale, lean)
        if fill: d.polygon(pts, fill=255)
        else: d.line(pts, fill=255, width=width, joint='curve')


def _wave_shape(d, cx, by, scale, width, fill=False):
    if fill: return  # enamel only inside flames
    # a curling wave crest: two rising swells and a spiral at the top
    pts = []
    for i in range(61):
        t = i / 60
        pts.append((cx + scale * (-0.5 + t), by - scale * (0.18 + 0.12 * math.sin(t * math.pi * 2.2))))
    d.line(pts, fill=255, width=width, joint='curve')
    sp = []
    for i in range(70):
        a = i / 69 * math.pi * 3.2; r = scale * 0.32 * (1 - i / 80)
        sp.append((cx + scale * 0.05 + r * math.cos(a + math.pi), by - scale * 0.62 + r * math.sin(a + math.pi)))
    d.line([(cx - scale * 0.42, by - scale * 0.22)] + sp, fill=255, width=width, joint='curve')
    for k in range(3):
        y = by - scale * (0.02 + 0.07 * k)
        d.line([(cx - scale * (0.45 - 0.05 * k), y), (cx + scale * (0.45 - 0.05 * k), y)], fill=255, width=max(1, width - 2))


def _mountain_shape(d, cx, by, scale, width, fill=False):
    if fill: return  # enamel only inside flames
    # three peaks with ridge lines and a sun disc
    s = scale
    outline = [(cx - 0.5 * s, by), (cx - 0.28 * s, by - 0.55 * s), (cx - 0.12 * s, by - 0.38 * s), (cx + 0.05 * s, by - 0.95 * s),
               (cx + 0.24 * s, by - 0.5 * s), (cx + 0.34 * s, by - 0.62 * s), (cx + 0.5 * s, by)]
    d.line(outline + [outline[0]], fill=255, width=width, joint='curve')
    d.line([(cx + 0.05 * s, by - 0.95 * s), (cx - 0.02 * s, by - 0.55 * s), (cx + 0.08 * s, by - 0.3 * s)], fill=255, width=max(1, width - 2))
    d.line([(cx - 0.28 * s, by - 0.55 * s), (cx - 0.3 * s, by - 0.25 * s)], fill=255, width=max(1, width - 2))
    r = 0.11 * s; d.ellipse([cx - 0.32 * s - r, by - 0.88 * s - r, cx - 0.32 * s + r, by - 0.88 * s + r], outline=255, width=max(1, width - 1))


def _wind_shape(d, cx, by, scale, width, fill=False):
    if fill: return  # enamel only inside flames
    # three swirling gusts
    for k, (ox, oy, rs) in enumerate(((-0.12, 0.55, 0.3), (0.18, 0.4, 0.22), (0.0, 0.2, 0.16))):
        pts = []
        for i in range(60):
            a = i / 59 * math.pi * 2.4; r = scale * rs * (1 - i / 75)
            pts.append((cx + ox * scale + r * math.cos(a), by - oy * scale + r * math.sin(a)))
        tail = (cx + ox * scale + scale * rs + scale * 0.35, by - oy * scale)
        d.line([tail] + pts, fill=255, width=width, joint='curve')


def flame_path(d, cx, by, scale, width, fill=False):
    """The engraved emblem (name kept from the Fire Samurai): the recipe picks the shape. fill=True draws
    the inside of the shape (for the enamel inlay) instead of its outline."""
    from recipe import R
    kind = R.get('emblem', 'flame')
    if kind == 'none': return
    {'flame': _flame_shape, 'wave': _wave_shape, 'mountain': _mountain_shape, 'wind': _wind_shape}.get(kind, _flame_shape)(d, cx, by, scale, width, fill=fill)


def enamel(mask_draw_fn, size, fine):
    """Accent-coloured enamel inside engraved shapes (recipe "accent", e.g. ember orange for Fire).
    Returns (weight 0..1, colour) or None when the recipe has no accent."""
    from recipe import R, hex_rgb
    acc = R.get('accent')
    if not acc: return None
    m = Image.new('L', (size, size), 0); mask_draw_fn(ImageDraw.Draw(m))
    m = m.filter(ImageFilter.MinFilter(5)).filter(ImageFilter.GaussianBlur(1.2))   # sits inside the gold lines
    w = np.array(m, float) / 255
    col = np.array(hex_rgb(acc), float) * (0.78 + 0.32 * fine)[..., None]
    return w, col


def lacquer_atlas():
    """1024 atlas, four tiles: [0] worn plate, [1] plate with engraved flame, [2] plate with a row of
    small flame ornaments, [3] plain (plate backs). Every plate tile has chipped edges (black undercoat
    showing) and fine scratches. Returns colour and metal/rough (G rough, B metal)."""
    S, T = 1024, 512
    col = np.zeros((S, S, 3)); rough = np.zeros((S, S)); metal = np.zeros((S, S))
    big = noise_img(S, 64, 1); fine = noise_img(S, 8, 2)
    for ty in range(2):
        for tx in range(2):
            k = ty * 2 + tx
            ys, xs = slice(ty * T, ty * T + T), slice(tx * T, tx * T + T)
            yy, xx = np.mgrid[0:T, 0:T] / T
            edge = np.minimum.reduce([xx, 1 - xx, yy, 1 - yy])
            lac = np.array([112, 14, 18], float) * (0.82 + 0.28 * big[ys, xs])[..., None]
            r = 0.2 + 0.06 * fine[ys, xs]
            if k != 3:
                # chipped / rubbed edges: black undercoat where the edge noise wins
                chip = (edge < 0.035 + 0.05 * (fine[ys, xs] ** 3)) & (fine[ys, xs] > 0.45)
                rub = smooth(0.09, 0.0, edge) * 0.35
                lac = lac * (1 - rub[..., None]) + np.array([30, 16, 16]) * rub[..., None]
                lac[chip] = np.array([22, 18, 18])
                r = np.where(chip, 0.6, r + rub * 0.4)
                # fine scratches
                sc = Image.new('L', (T, T), 0); d = ImageDraw.Draw(sc)
                for _ in range(70):
                    x0, y0 = rng.random(2) * T; a = rng.random() * math.pi; L = 20 + rng.random() * 90
                    d.line([(x0, y0), (x0 + math.cos(a) * L, y0 + math.sin(a) * L)], fill=int(90 + rng.random() * 120), width=1)
                s = np.array(sc, float) / 255
                lac = lac * (1 - 0.35 * s[..., None]) + np.array([190, 120, 110]) * 0.35 * s[..., None]
                r = r + 0.3 * s
            gold = np.zeros((T, T))
            if k in (1, 2):
                m = Image.new('L', (T, T), 0); d = ImageDraw.Draw(m)
                if k == 1:
                    flame_path(d, T / 2, T * 0.84, T * 0.62, 9)
                    d.rectangle([22, 22, T - 22, T - 22], outline=255, width=7)
                else:
                    for i in range(4):
                        flame_path(d, T * (0.14 + 0.24 * i), T * 0.62, T * 0.2, 5)
                    d.line([(18, T * 0.7), (T - 18, T * 0.7)], fill=255, width=5)
                    d.line([(18, T * 0.3), (T - 18, T * 0.3)], fill=255, width=5)
                m = m.filter(ImageFilter.GaussianBlur(1.0)); gold = np.array(m, float) / 255
                engr = np.clip(np.array(m.filter(ImageFilter.MaxFilter(5)), float) / 255 - gold, 0, 1)
                lac = lac * (1 - 0.5 * engr[..., None])
                if k == 1: en = enamel(lambda d2: flame_path(d2, T / 2, T * 0.84, T * 0.62, 9, fill=True), T, fine[ys, xs])
                else: en = enamel(lambda d2: [flame_path(d2, T * (0.14 + 0.24 * i), T * 0.62, T * 0.2, 5, fill=True) for i in range(4)], T, fine[ys, xs])
                if en is not None:
                    w_en = en[0] * (1 - gold); lac = lac * (1 - w_en[..., None]) + en[1] * w_en[..., None]; r = r * (1 - w_en) + 0.28 * w_en
            gcol = np.array([168, 124, 60], float) * (0.75 + 0.35 * fine[ys, xs])[..., None]
            col[ys, xs] = lac * (1 - gold[..., None]) + gcol * gold[..., None]
            rough[ys, xs] = r * (1 - gold) + (0.32 + 0.2 * fine[ys, xs]) * gold
            metal[ys, xs] = gold
    c = Image.fromarray(np.clip(col, 0, 255).astype(np.uint8))
    mr = Image.fromarray(np.stack([np.full((S, S), 255.0), np.clip(rough, 0, 1) * 255, metal * 255], -1).astype(np.uint8))
    return c, mr


def gold_tex():
    S = 256
    f = noise_img(S, 8, 5); b = noise_img(S, 48, 6)
    grime = smooth(0.55, 0.85, b)
    col = np.array([182, 138, 70], float) * (0.8 + 0.3 * f)[..., None] * (1 - 0.45 * grime)[..., None]
    rough = 0.3 + 0.18 * f + 0.3 * grime
    return (Image.fromarray(np.clip(col, 0, 255).astype(np.uint8)),
            Image.fromarray(np.stack([np.full((S, S), 255.0), rough * 255, np.full((S, S), 255.0)], -1).astype(np.uint8)))


def fabric_tex():
    """Charcoal plain-weave cloth: colour and a normal map from the weave height."""
    S = 256
    y, x = np.mgrid[0:S, 0:S] / S * 2 * math.pi * 24
    h = 0.5 + 0.25 * np.sin(x) * np.sign(np.sin(y / 2 + 0.01)) + 0.25 * np.sin(y) * np.sign(np.sin(x / 2 + 0.01))
    f = noise_img(S, 16, 9)
    col = np.array([34, 31, 34], float) * (0.85 + 0.25 * h + 0.1 * f)[..., None]
    gy, gx = np.gradient(h)
    n = np.stack([-gx * 3, -gy * 3, np.ones_like(h)], -1); n /= np.linalg.norm(n, axis=-1, keepdims=True)
    return Image.fromarray(np.clip(col, 0, 255).astype(np.uint8)), Image.fromarray(((n * 0.5 + 0.5) * 255).astype(np.uint8))


# ---------------- geometry ----------------
TILE = {0: (0, 0), 1: (0.5, 0), 2: (0, 0.5), 3: (0.5, 0.5)}
def tuv(tile, u, v):
    ox, oy = TILE[tile]; return (ox + 0.5 * min(max(u, 0.005), 0.995), oy + 0.5 * min(max(v, 0.005), 0.995))


def build_side(sk, side, parts, jidx):
    def P(n): return sk[f'{n}_{side}']
    def J(n): return jidx[f'{n}_{side}']
    fab, lac, gold, lea = parts['fabric'], parts['lacquer'], parts['gold'], parts['leather']
    k = 1 if side == 'l' else -1
    S1, E, W = P('upperarm'), P('lowerarm'), P('hand')
    tu, tf = unit(E - S1), unit(W - E)
    S0 = S1 - tu * 0.05 + np.array([-k * 0.012, 0.012, 0])   # starts inside the shoulder
    W1 = W - tf * 0.035                                       # ends under the Round 1 wrist guard
    pts = [S0, S1, E, W1]
    seg = np.linalg.norm(np.diff(pts, axis=0), axis=1); Sa = np.r_[0, np.cumsum(seg)]
    sS, sE, sL = Sa[1], Sa[2], Sa[3]

    def frame(s):
        i = min(2, int(np.searchsorted(Sa, s, side='right') - 1)); u = (s - Sa[i]) / max(seg[i], 1e-9)
        c = pts[i] + (pts[i + 1] - pts[i]) * u
        t = unit(pts[i + 1] - pts[i])
        # smooth the direction through the elbow
        if i == 1 and u > 0.85: t = unit(t * (1 - (u - 0.85) / 0.3) + tf * ((u - 0.85) / 0.3))
        if i == 2 and u < 0.15: t = unit(tf * (0.5 + u / 0.3) + tu * (0.5 - u / 0.3))
        front = unit(np.array([0, 0, 1.0]) - t * t[2])
        lat = unit(np.cross(front, t)) * 1.0
        if lat[0] * k < 0: lat = -lat
        return c, t, lat, front

    def radius(s, ph):
        """Arm cross-section (m) at arc length s, angle ph (0 = outer side, +90 = front)."""
        cl, cf = math.cos(ph), math.sin(ph)
        outer, frontw, back, inner = max(0, cl), max(0, cf), max(0, -cf), max(0, -cl)
        if s < sE:
            u = (s - sS) / (sE - sS)
            r = 0.047 - 0.010 * smooth(0, 0.9, u)
            r += 0.016 * bell(u, 0.02, 0.22) * (0.4 + 0.6 * (1 - inner))       # deltoid cap
            r += 0.011 * bell(u, 0.55, 0.26) * frontw ** 2                     # biceps
            r += 0.010 * bell(u, 0.38, 0.28) * back ** 1.5                      # triceps
            r -= 0.004 * bell(u, 0.95, 0.08) * frontw                            # crook of the elbow
            r += 0.007 * bell(s, sE, 0.012) * back ** 3                          # olecranon (elbow point)
        else:
            v = (s - sE) / (sL - sE)
            r = 0.038 - 0.011 * smooth(0, 1, v)
            r += 0.009 * bell(v, 0.22, 0.22) * max(0, math.cos(ph - 0.7)) ** 2   # brachioradialis / extensors
            r += 0.007 * bell(v, 0.25, 0.24) * max(0, math.cos(ph - 2.2)) ** 2   # flexors
            r += 0.007 * bell(s, sE, 0.012) * back ** 3
        if s < sS: r *= 1.0 + 0.15 * (sS - s) / (sS + 1e-6)
        return r

    def weights(s):
        a = smooth(sS - 0.02, sS + 0.025, s); b = smooth(sE - 0.035, sE + 0.035, s)
        w = {J('clavicle'): 1 - a, J('upperarm'): a * (1 - b), J('lowerarm'): b}
        return {kk: vv for kk, vv in w.items() if vv > 1e-4}

    def at(s, ph, extra=0.0, rscale=1.0):
        c, t, lat, front = frame(s)
        r = radius(s, ph) * rscale + extra
        return c + (lat * math.cos(ph) + front * math.sin(ph)) * r

    # ---- fabric sleeve: one continuous skinned tube shoulder -> wrist ----
    N_AROUND = 18
    n_rings = int(sL / 0.012) + 1
    rows = []
    for i in range(n_rings):
        s = sL * i / (n_rings - 1)
        rows.append([fab.v(at(s, 2 * math.pi * j / N_AROUND), weights(s), (j / N_AROUND * 3, s * 9)) for j in range(N_AROUND + 1)])
    fab.grid(rows)

    # ---- helper: a curved plate (shell with thickness) following the arm ----
    def shell(part, s0, s1, ph0, ph1, off0, off1, wfun, tile, nu=7, nv=4, thick=0.0028, flare=0.0, uvflip=False):
        outer, inner = [], []
        for i in range(nv + 1):
            v = i / nv; s = s0 + (s1 - s0) * v
            ro, ri = [], []
            for j in range(nu + 1):
                u = j / nu; ph = ph0 + (ph1 - ph0) * u
                off = off0 + (off1 - off0) * v + flare * v * v
                uv = tuv(tile, (1 - u) if uvflip else u, v)
                ro.append(part.v(at(s, ph, off + thick), wfun(s), uv))
                ri.append(part.v(at(s, ph, off), wfun(s), tuv(3, u, v)))
            outer.append(ro); inner.append(ri)
        part.grid(outer); part.grid([r[::-1] for r in inner])
        part.grid([outer[0], inner[0]]); part.grid([inner[-1], outer[-1]])
        part.grid([[r[0] for r in inner], [r[0] for r in outer]]); part.grid([[r[-1] for r in outer], [r[-1] for r in inner]])
        return outer

    def band(part, s, ph0, ph1, off, width, wfun, nu=10):
        rows = []
        for h in (-width / 2, width / 2):
            rows.append([part.v(at(s + h, ph0 + (ph1 - ph0) * j / nu, off), wfun(s), (j / nu, 0.5 + h * 20)) for j in range(nu + 1)])
        part.grid(rows)

    up_w = lambda s: {J('upperarm'): 1.0}
    lo_w = lambda s: {J('lowerarm'): 1.0}

    # ---- sode: four overlapping lames hanging from the shoulder, outer side, flaring out ----
    span = math.radians(84)
    lames = []
    top_s = sS - 0.018
    for li in range(4):
        s0 = top_s + li * 0.044; s1 = s0 + 0.058
        off = 0.022 + li * 0.006
        wf = (lambda s: {J('clavicle'): 0.35, J('upperarm'): 0.65}) if li == 0 else up_w
        tile = (1 if side == 'l' else 0) if li == 0 else 0
        lames.append((s0, s1, off))
        shell(lac, s0, s1, -span, span, off, off + 0.008, wf, tile, nu=9, nv=3, flare=0.004)
        # worn gold edge along the bottom of each lame
        band(gold, s1 - 0.003, -span, span, off + 0.008 + 0.004 + 0.0028, 0.006, wf, nu=12)
    # top cap plate (kanmuri-ita): over the shoulder point, gold-rimmed
    shell(lac, top_s - 0.03, top_s + 0.006, -span * 1.05, span * 1.05, 0.03, 0.022, lambda s: {J('clavicle'): 0.5, J('upperarm'): 0.5},
          1 if side == 'r' else 3, nu=9, nv=2)
    band(gold, top_s - 0.03, -span * 1.05, span * 1.05, 0.03 + 0.004, 0.006, lambda s: {J('clavicle'): 0.5, J('upperarm'): 0.5}, nu=12)
    # lacing: dark cords running down the lames
    for ph in (-0.55, 0.0, 0.55):
        for li in range(3):
            s0, s1, off = lames[li]
            rows = []
            for h in (-0.0025, 0.0025):
                rows.append([lea.v(at(s0 + (s1 + 0.044 - s0) * q / 3, ph + h * 10, off + 0.0105 + 0.006 * q / 3), up_w(0), (0, 0)) for q in range(4)])
            lea.grid(rows)
    # asymmetry: the right shoulder carries a gold cord knot (agemaki) at the back of the sode
    if side == 'r':
        c = at(top_s + 0.07, -span * 0.9, 0.04)
        for rr, n0 in ((0.011, 0), (0.006, 1)):
            rows = []
            for i in range(7):
                th = math.pi * i / 6
                rows.append([gold.v(c + np.array([math.cos(ph) * math.sin(th), math.cos(th), math.sin(ph) * math.sin(th)]) * rr, up_w(0), (0, 0)) for ph in np.linspace(0, 2 * math.pi, 9)])
            gold.grid(rows)

    # ---- elbow: domed guard (hiji-gane) on the outer back of the elbow, lames above and below ----
    c, t, lat, front = frame(sE)
    axis_out = unit(lat * 0.55 - front * 0.83)
    r_el = radius(sE, -1.0) + 0.006
    centre = c + axis_out * r_el
    a1 = unit(np.cross(axis_out, t)); a2 = unit(np.cross(axis_out, a1))
    ew = lambda s: {J('upperarm'): 0.5, J('lowerarm'): 0.5}
    dome = []
    for i in range(6):
        th = math.radians(62) * i / 5
        dome.append([lac.v(centre + (axis_out * (math.cos(th) - 1) * 0.034 + (a1 * math.cos(p) + a2 * math.sin(p)) * math.sin(th) * 0.034) + axis_out * 0.012,
                           ew(0), tuv(0, 0.5 + 0.45 * math.sin(th) * math.cos(p), 0.5 + 0.45 * math.sin(th) * math.sin(p))) for p in np.linspace(0, 2 * math.pi, 15)])
    lac.grid(dome[::-1])
    rim = [[gold.v(centre + (axis_out * (math.cos(math.radians(62)) - 1) * 0.034 + (a1 * math.cos(p) + a2 * math.sin(p)) * math.sin(math.radians(62)) * 0.034 * sc) + axis_out * (0.012 + hh), ew(0), (0, 0))
            for p in np.linspace(0, 2 * math.pi, 15)] for sc, hh in ((1.0, 0.0012), (1.12, 0.0))]
    gold.grid(rim)
    shell(lac, sE - 0.05, sE - 0.018, -2.6, 0.1, 0.006, 0.008, up_w, 0, nu=7, nv=2)
    shell(lac, sE + 0.018, sE + 0.045, -2.6, 0.1, 0.007, 0.006, lo_w, 0, nu=7, nv=2)

    # ---- bracers: three lacquer splints over the fabric, gold borders, flame row, leather straps ----
    b0, b1 = sE + 0.055, sL + 0.012
    for (p0, p1, tile) in ((-1.75, -0.62, 0), (-0.52, 0.52, 2), (0.62, 1.75, 0)):
        shell(lac, b0, b1, p0, p1, 0.0075, 0.0105, lo_w, tile, nu=5, nv=6)
        for e in (p0, p1):  # thin gold line on each splint edge
            rows = []
            for h in (-0.012, 0.012):
                rows.append([gold.v(at(b0 + (b1 - b0) * q / 6, e + h, 0.0075 + 0.003 * q / 6 + 0.0034), lo_w(0), (0, 0)) for q in range(7)])
            gold.grid(rows)
    for s in (b0 + 0.004, b1 - 0.006):
        band(gold, s, -1.85, 1.85, 0.0135 if s > b0 + 0.01 else 0.011, 0.008, lo_w, nu=14)
    for v in (0.3, 0.72):
        s = b0 + (b1 - b0) * v
        band(lea, s, -math.pi, math.pi, 0.0075 + 0.003 * v + 0.0055, 0.009, lo_w, nu=18)


def write_glb(j, binb, out):
    j['buffers'] = [{'byteLength': len(binb)}]
    js = json.dumps(j, separators=(',', ':')).encode()
    while len(js) % 4: js += b' '
    while len(binb) % 4: binb.append(0)
    open(out, 'wb').write(struct.pack('<III', 0x46546C67, 2, 28 + len(js) + len(binb)) + struct.pack('<II', len(js), 0x4E4F534A) + js
                          + struct.pack('<II', len(binb), 0x004E4942) + bytes(binb))
    print('wrote', out, (28 + len(js) + len(binb)) // 1024, 'KB')


def build(src, out):
    g = GLB(src); j = g.json; nodes = j['nodes']
    Wm, _ = world_mats(g)
    sk = {nd.get('name'): Wm[i][:3, 3] for i, nd in enumerate(nodes)}
    joints = j['skins'][0]['joints']
    jidx = {nodes[jn]['name']: k for k, jn in enumerate(joints)}
    names = [nodes[jn]['name'] for jn in joints]
    mesh = j['meshes'][0]; prim = mesh['primitives'][0]
    J = g.acc(prim['attributes']['JOINTS_0']).astype(int); Wt = g.acc(prim['attributes']['WEIGHTS_0']).astype(float)
    T = g.acc(prim['indices']).astype(np.int64).reshape(-1, 3)
    arm = np.array([names[x] in ARM_BONES for x in range(len(names))])
    dom = arm[J[np.arange(len(J)), Wt.argmax(1)]]
    keep = ~dom[T].all(1)
    print('body triangles', len(T), '-> kept', keep.sum(), '(removed', (~keep).sum(), 'old sleeve / shoulder-guard triangles)')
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
    newT = T[keep].astype(np.uint16).ravel()
    prim['indices'] = add(newT, 'SCALAR', 5123, 34963)

    def tex(im, q=88):
        b = io.BytesIO(); im.save(b, 'JPEG', quality=q, optimize=True); data = b.getvalue()
        while len(binb) % 4: binb.append(0)
        off = len(binb); binb.extend(data); j['bufferViews'].append({'buffer': 0, 'byteOffset': off, 'byteLength': len(data)})
        j['images'].append({'bufferView': len(j['bufferViews']) - 1, 'mimeType': 'image/jpeg'})
        j['textures'].append({'source': len(j['images']) - 1, 'sampler': 0}); return len(j['textures']) - 1
    lc, lmr = lacquer_atlas(); gc, gmr = gold_tex(); fc, fn = fabric_tex()
    t_lc, t_lmr, t_gc, t_gmr, t_fc, t_fn = tex(lc), tex(lmr, 92), tex(gc), tex(gmr, 92), tex(fc), tex(fn, 92)
    if 'KHR_materials_clearcoat' not in j.setdefault('extensionsUsed', []): j['extensionsUsed'].append('KHR_materials_clearcoat')
    mats = {
        'fabric': {'name': 'fire_arm_fabric', 'pbrMetallicRoughness': {'baseColorTexture': {'index': t_fc}, 'metallicFactor': 0, 'roughnessFactor': 0.92},
                   'normalTexture': {'index': t_fn, 'scale': 0.8}},
        'lacquer': {'name': 'fire_arm_lacquer', 'pbrMetallicRoughness': {'baseColorTexture': {'index': t_lc}, 'metallicRoughnessTexture': {'index': t_lmr}, 'metallicFactor': 1, 'roughnessFactor': 1},
                    'extensions': {'KHR_materials_clearcoat': {'clearcoatFactor': 0.65, 'clearcoatRoughnessFactor': 0.16}}},
        'gold': {'name': 'fire_arm_gold', 'pbrMetallicRoughness': {'baseColorTexture': {'index': t_gc}, 'metallicRoughnessTexture': {'index': t_gmr}, 'metallicFactor': 1, 'roughnessFactor': 1}},
        'leather': {'name': 'fire_arm_leather', 'pbrMetallicRoughness': {'baseColorFactor': list(srgb_lin([46, 36, 32])) + [1], 'metallicFactor': 0, 'roughnessFactor': 0.72}},
    }
    parts = {k: Part(k) for k in mats}
    for side in ('l', 'r'): build_side(sk, side, parts, jidx)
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
