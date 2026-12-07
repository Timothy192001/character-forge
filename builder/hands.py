# Fire Samurai hands, round 1: new anatomical hands (bare fingers with nails) and a Fire Samurai
# gauntlet (tekko back plate, articulated finger plates, leather ties, wrist guard), built on the
# EXISTING skeleton. Nothing about the skeleton, bone names, hierarchy or animations changes: the
# old sculpted mitts are removed from the body mesh and the new parts are added as extra skinned
# primitives of the same mesh, weighted to the existing hand / finger bones.
#
# usage: hands.py <toolsdir> <base Fire.glb> <out Fire.glb>
#        hands.py <toolsdir> <hands Fire.glb> render <captain_anims.glb> <out.png> [side]
import sys, os, io, json, struct, math, numpy as np
from PIL import Image, ImageDraw, ImageFilter
sys.path.insert(0, sys.argv[1])
from gltf import GLB, world_mats

FINGERS = ['index', 'middle', 'ring', 'pinky']
HAND_BONES = ['hand', 'thumb', 'index', 'middle', 'ring', 'pinky']
# Radii (m) of proximal / middle / distal phalanx; thumb: metacarpal / proximal / distal.
RADII = {'index': (0.0098, 0.0088, 0.0080), 'middle': (0.0102, 0.0092, 0.0083), 'ring': (0.0095, 0.0086, 0.0078),
         'pinky': (0.0085, 0.0077, 0.0070), 'thumb': (0.0140, 0.0118, 0.0106)}
AROUND = 12  # vertices around each finger ring


def unit(v): v = np.asarray(v, float); return v / (np.linalg.norm(v) + 1e-12)
def smooth(e0, e1, x):
    t = np.clip((x - e0) / (e1 - e0), 0, 1); return t * t * (3 - 2 * t)
def srgb_lin(c): c = np.asarray(c, float) / 255; return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)


class Part:
    """One primitive: positions, skin (bone index + weight, up to 4), uv, colour, triangles."""
    def __init__(self, mat):
        self.mat = mat; self.P = []; self.J = []; self.W = []; self.UV = []; self.C = []; self.T = []
    def v(self, p, bones, uv=(0, 0), col=(1, 1, 1)):
        b = sorted(bones.items(), key=lambda kv: -kv[1])[:4]
        s = sum(w for _, w in b) or 1
        self.P.append(np.asarray(p, float)); self.J.append([k for k, _ in b] + [0] * (4 - len(b)))
        self.W.append([w / s for _, w in b] + [0] * (4 - len(b))); self.UV.append(uv); self.C.append(col)
        return len(self.P) - 1
    def tri(self, a, b, c): self.T.append((a, b, c))
    def quad(self, a, b, c, d): self.T.append((a, b, c)); self.T.append((a, c, d))
    def grid(self, ids, close_u=False):
        rows = len(ids); cols = len(ids[0])
        for i in range(rows - 1):
            for j in range(cols - (0 if close_u else 1)):
                j2 = (j + 1) % cols
                self.quad(ids[i][j], ids[i][j2], ids[i + 1][j2], ids[i + 1][j])


# ---------------- textures ----------------
def lacquer_textures():
    """Crimson lacquer with an engraved antique-gold flame emblem (upper half of the atlas) and plain
    lacquer (lower half), plus a metal/rough map (G = roughness, B = metalness)."""
    S = 512
    rng = np.random.default_rng(7)
    base = np.zeros((S, S, 3)); base[:] = (112, 14, 18)   # same lacquer red as the arm / torso / leg atlases
    n = rng.normal(0, 1, (S // 8, S // 8)); n = np.array(Image.fromarray(((n - n.min()) / (np.ptp(n)) * 255).astype(np.uint8)).resize((S, S), Image.BICUBIC)) / 255
    base *= (0.82 + 0.28 * n)[..., None]
    # the same fine scratches as the other plates (round 6: consistent wear across the armour)
    sc = Image.new('L', (S, S), 0); dsc = ImageDraw.Draw(sc)
    for _ in range(45):
        x0, y0 = rng.random(2) * S; a = rng.random() * math.pi; L = 10 + rng.random() * 50
        dsc.line([(x0, y0), (x0 + math.cos(a) * L, y0 + math.sin(a) * L)], fill=int(90 + rng.random() * 120), width=1)
    sca = np.array(sc, float)[..., None] / 255
    base = base * (1 - 0.35 * sca) + np.array([190, 120, 110]) * 0.35 * sca
    col = Image.fromarray(np.clip(base, 0, 255).astype(np.uint8))
    mask = Image.new('L', (S, S), 0); d = ImageDraw.Draw(mask)
    # Flame emblem in the upper half (the back-of-hand plate maps to it): three tongues of fire in
    # engraved outline, rising from a curved base, inside a fine border.
    cx, base_y = S / 2, S * 0.46
    def tongue(off, h, w, lean):
        pts = []
        for i in range(41):
            t = i / 40; y = base_y - h * t
            x = cx + off + lean * t * t * h + w * (1 - t) ** 1.3 * math.sin(math.pi * t * 1.1 + 0.2)
            pts.append((x, y))
        for i in range(40, -1, -1):
            t = i / 40; y = base_y - h * t
            x = cx + off + lean * t * t * h - w * (1 - t) ** 1.3 * math.sin(math.pi * t * 0.9 + 0.5)
            pts.append((x, y))
        return pts
    TONGUES = [(0, 190, 46, 0.12), (-62, 120, 30, -0.35), (62, 125, 30, 0.33)]
    for off, h, w, lean in TONGUES:
        d.line(tongue(off, h, w, lean) + [tongue(off, h, w, lean)[0]], fill=255, width=7, joint='curve')
    d.arc([cx - 120, base_y - 40, cx + 120, base_y + 60], 200, 340, fill=255, width=7)
    d.rectangle([14, 14, S - 14, S / 2 - 14], outline=255, width=6)
    mask = mask.filter(ImageFilter.GaussianBlur(1.2))
    m = np.array(mask)[..., None] / 255
    gold = np.array([176, 132, 64], float)
    gold_n = gold * (0.85 + 0.2 * n[..., None])
    c = np.array(col, float) * (1 - m) + gold_n * m
    # ember enamel inside the flame tongues (recipe "accent")
    from recipe import R, hex_rgb
    if R.get('accent'):
        em = Image.new('L', (S, S), 0); de = ImageDraw.Draw(em)
        for off, h, w, lean in TONGUES: de.polygon(tongue(off, h, w, lean), fill=255)
        em = np.array(em.filter(ImageFilter.MinFilter(5)).filter(ImageFilter.GaussianBlur(1.2)), float)[..., None] / 255 * (1 - m)
        c = c * (1 - em) + np.array(hex_rgb(R['accent']), float) * (0.8 + 0.25 * n[..., None]) * em
    # Engraving: a thin dark edge just outside the inlay.
    edge = np.array(mask.filter(ImageFilter.MaxFilter(5)), float)[..., None] / 255 - m
    c *= 1 - 0.45 * np.clip(edge, 0, 1)
    colour = Image.fromarray(np.clip(c, 0, 255).astype(np.uint8))
    rough = 0.22 * (1 - m[..., 0]) + 0.38 * m[..., 0]
    metal = m[..., 0]
    mr = np.stack([np.full((S, S), 255.0), rough * 255, metal * 255], -1)
    return colour, Image.fromarray(mr.astype(np.uint8))


# ---------------- building ----------------
def build_side(sk, side, parts, jidx):
    def P(name): return sk[f'{name}_{side}']
    def J(name): return jidx[f'{name}_{side}']
    H = P('hand'); LA = P('lowerarm')
    k1 = {f: P(f'{f}_01') for f in FINGERS}
    across = unit(k1['index'] - k1['pinky'])
    along = unit(np.mean([k1[f] for f in FINGERS], 0) - H)
    across = unit(across - along * (across @ along))
    palmN = unit(np.cross(along, across))
    if palmN @ (P('thumb_03') - H) < 0: palmN = -palmN
    dorsal = -palmN
    skin, nail, lac, gold, leather = parts['skin'], parts['nail'], parts['lacquer'], parts['gold'], parts['leather']

    # ---- fingers and thumb: tubes along the bone chain ----
    def finger(fname):
        chain = [P(f'{fname}_01'), P(f'{fname}_02'), P(f'{fname}_03'), sk[f'{fname}_04_leaf_{side}']]
        if fname == 'thumb':
            # The skeleton's thumb is splayed far out in front of the palm. Swing the thumb's flesh
            # (not its bones) in toward the palm and the fingers; skinning still follows the bones, so
            # every thumb animation moves it the same way, just held closer to the hand.
            d = unit(chain[3] - chain[0])
            want = unit(d - palmN * (d @ palmN) * 0.55 + along * 0.25)
            ax = unit(np.cross(d, want)); ang = math.acos(max(-1, min(1, d @ want)))
            K = np.array([[0, -ax[2], ax[1]], [ax[2], 0, -ax[0]], [-ax[1], ax[0], 0]])
            Rm = np.eye(3) + math.sin(ang) * K + (1 - math.cos(ang)) * K @ K
            chain = [chain[0]] + [chain[0] + Rm @ (q - chain[0]) for q in chain[1:]]
        d0 = unit(chain[1] - chain[0])
        tipdir = unit(chain[3] - chain[2])
        if fname == 'thumb':
            # The thumb grows out of the thenar pad: start inside the palm on the thumb side, near the wrist.
            start = H + along * 0.030 + across * 0.012 + palmN * 0.002
        else:
            start = chain[0] - d0 * 0.013
        pts = [start] + chain + [chain[3] + tipdir * 0.0035]
        seg = np.linalg.norm(np.diff(pts, axis=0), axis=1); S = np.r_[0, np.cumsum(seg)]
        Sj = S[1:4]  # joints 01, 02, 03 along the path
        Lt = S[-1]
        n_rings = int(Lt / 0.0046) + 1
        radii = RADII[fname]
        bones = [J('hand'), J(f'{fname}_01'), J(f'{fname}_02'), J(f'{fname}_03')]
        rings = []; ring_s = []
        for i in range(n_rings):
            s = Lt * i / (n_rings - 1)
            k = min(len(seg) - 1, int(np.searchsorted(S, s, side='right') - 1)); u = (s - S[k]) / max(seg[k], 1e-9)
            c = pts[k] + (pts[k + 1] - pts[k]) * u
            t = unit(pts[k + 1] - pts[k])
            if 0 < k < len(seg) and u < 0.3 and k >= 1: t = unit(t + unit(pts[k] - pts[k - 1]) * (0.3 - u) / 0.6)
            side_v = unit(across - t * (t @ across)); up = unit(np.cross(t, side_v))
            if up @ dorsal < 0: up = -up
            # radius along the finger: segment radius, eased between segments, rounded tip
            if fname == 'thumb' and s < Sj[0]: r = radii[0] * (1.0 + 0.45 * (1 - smooth(0, Sj[0], s)))
            elif s < Sj[1]: r = radii[0] * (1.08 if s < Sj[0] else 1.0)
            elif s < Sj[2]: r = radii[0] + (radii[1] - radii[0]) * smooth(Sj[1] - 0.004, Sj[1] + 0.004, s)
            else: r = radii[1] + (radii[2] - radii[1]) * smooth(Sj[2] - 0.004, Sj[2] + 0.004, s)
            tip = Lt - s
            if tip < 0.007: r *= math.sqrt(max(0.0, 1 - ((0.007 - tip) / 0.007) ** 2)) * 0.98 + 0.0002
            # skin weights: hand -> 01 -> 02 -> 03, blended across each joint
            w = {}
            a = smooth(Sj[0] - 0.008, Sj[0] + 0.004, s); b = smooth(Sj[1] - 0.004, Sj[1] + 0.004, s); cc = smooth(Sj[2] - 0.004, Sj[2] + 0.004, s)
            w[bones[0]] = 1 - a; w[bones[1]] = a * (1 - b); w[bones[2]] = b * (1 - cc); w[bones[3]] = cc
            w = {kk: vv for kk, vv in w.items() if vv > 1e-4}
            ring = []
            for j in range(AROUND):
                ph = 2 * math.pi * j / AROUND
                cs, sn = math.cos(ph), math.sin(ph)
                rr = r
                # knuckles (dorsal bumps at the joints), finger pads (palmar fullness mid-segment)
                for q, amt in ((Sj[0], 0.20), (Sj[1], 0.13), (Sj[2], 0.10)):
                    rr *= 1 + amt * max(0, sn) ** 3 * math.exp(-((s - q) / 0.0045) ** 2)
                for q0, q1 in ((Sj[0], Sj[1]), (Sj[1], Sj[2]), (Sj[2], Lt)):
                    mid = (q0 + q1) / 2; half = (q1 - q0) / 2
                    rr *= 1 + 0.07 * max(0, -sn) ** 2 * max(0, 1 - ((s - mid) / max(half, 1e-6)) ** 2)
                depth = 0.80 if sn > 0 else 0.98  # flatter on the back, fuller on the pad side
                if fname == 'thumb' and s < Sj[0]: depth = 0.95
                off = side_v * cs * rr * 1.10 + up * sn * rr * depth
                # crease lines: palmar side darkens at the joints, fine wrinkles over the knuckles
                crease = 0
                for q in Sj[1:]: crease = max(crease, math.exp(-((s - q) / 0.0012) ** 2) * max(0, -sn))
                for q in Sj: crease = max(crease, 0.5 * math.exp(-((s - q) / 0.0018) ** 2) * max(0, sn) ** 2 * (0.5 + 0.5 * math.cos(ph * 6)))
                tone = 1 - 0.35 * crease
                rosy = 1 + 0.06 * max(0, -sn)
                ring.append(skin.v(c + off, w, (j / AROUND, s / Lt), (tone * rosy, tone, tone)))
            rings.append(ring); ring_s.append((s, c, t, side_v, up, r))
        skin.grid(rings, close_u=True)
        # close the tip
        tipv = skin.v(pts[-1] + tipdir * 0.0002, {bones[3]: 1}, (0.5, 1), (1, 1, 1))
        last = rings[-1]
        for j in range(AROUND): skin.tri(last[j], last[(j + 1) % AROUND], tipv)
        return dict(chain=chain, S=S, Sj=Sj, Lt=Lt, rings=ring_s, bones=bones)

    info = {f: finger(f) for f in FINGERS + ['thumb']}

    # ---- nails: thin curved plates on the dorsal side of each distal phalanx ----
    for fname, fi in info.items():
        s0 = fi['Sj'][2] + (fi['Lt'] - fi['Sj'][2]) * 0.38; s1 = fi['Lt'] - 0.0012
        rows = []
        for i in range(7):
            s = s0 + (s1 - s0) * i / 6
            k = int(np.argmin([abs(x[0] - s) for x in fi['rings']])); _, c, t, sv, up, r = fi['rings'][k]
            row = []
            half = 0.75 if i < 5 else 0.75 * (1 - (i - 4) / 3)  # rounded free edge
            for j in range(7):
                ph = math.pi / 2 + (j / 6 - 0.5) * 2 * half * 1.05
                rr = r * 1.06 + 0.0004 + 0.0003 * math.sin(math.pi * j / 6)
                p = c + sv * math.cos(ph) * rr * 1.08 + up * math.sin(ph) * rr * 0.80
                lun = 1.12 if i == 0 else 1.0  # paler lunula at the base
                row.append(nail.v(p, {fi['bones'][3]: 1}, (j / 6, i / 6), (lun, lun, lun)))
            rows.append(row)
        nail.grid(rows)

    # ---- palm: a rounded block from the wrist to the knuckle line, thenar / hypothenar pads ----
    W0 = H - along * 0.012
    Kc = np.mean([k1[f] for f in FINGERS], 0)
    L = (Kc - W0) @ along
    rows = []
    fpos = {f: (k1[f] - Kc) @ across for f in FINGERS}
    NV, NU = 14, 24
    for i in range(NV + 1):
        v = i / NV
        c = W0 + along * L * (v * 1.02)
        halfw = 0.030 + 0.016 * smooth(0.0, 0.8, v)
        row = []
        for j in range(NU):
            th = 2 * math.pi * j / NU
            cs, sn = math.cos(th), math.sin(th)
            e = 2.8
            x = math.copysign(abs(cs) ** (2 / e), cs)
            y = math.copysign(abs(sn) ** (2 / e), sn)
            dors = 0.0105 + 0.002 * (1 - x * x)  # gentle dome on the back
            palm_t = 0.0145
            # thenar (thumb side = +across) and hypothenar pads on the palm side
            palm_t += 0.008 * smooth(0.2, 0.9, x) * math.exp(-((v - 0.32) / 0.22) ** 2)
            palm_t += 0.004 * smooth(0.2, 0.9, -x) * math.exp(-((v - 0.45) / 0.3) ** 2)
            # knuckle end rounds off so the finger roots blend in
            taper = 1 - 0.35 * smooth(0.86, 1.02, v)
            depth = (dors if y > 0 else palm_t) * taper
            p = c + across * x * halfw + dorsal * y * depth
            # weights: hand, easing into the nearest finger root near the knuckles (fist deformation)
            w = {J('hand'): 1.0}
            near = min(FINGERS, key=lambda f: abs(fpos[f] - x * halfw))
            fk = 0.55 * smooth(0.72, 1.0, v)
            if fk > 0: w = {J('hand'): 1 - fk, J(f'{near}_01'): fk}
            thb = 0.35 * smooth(0.3, 0.9, x) * math.exp(-((v - 0.25) / 0.2) ** 2) * (1 if y < 0.3 else 0.3)
            if thb > 0.01: w = {**{kk: vv * (1 - thb) for kk, vv in w.items()}, J('thumb_01'): thb}
            crease = 0
            if y < -0.2:  # palm lines: life / head / heart lines as soft dark grooves
                for a, b, cc in ((0.30, -0.6, 0.55), (0.55, 0.1, 0.25), (0.75, -0.2, 0.3)):
                    crease = max(crease, math.exp(-((v - (a + cc * (x - b) ** 2 * 0.4)) / 0.012) ** 2) * 0.6)
            tone = 1 - 0.3 * crease
            row.append(skin.v(p, w, (j / NU, v), (tone, tone, tone)))
        rows.append(row)
    skin.grid(rows, close_u=True)

    # ---- wrist guard (forearm end of the kote) running up inside the sleeve ----
    ax = unit(H - LA)
    wr = []
    for i in range(6):
        v = i / 5
        c = H + ax * (-0.075 + 0.088 * v)
        rr = 0.031 + 0.004 * v
        row = []
        for j in range(16):
            th = 2 * math.pi * j / 16
            sv = unit(across - ax * (across @ ax)); up = unit(np.cross(ax, sv))
            p = c + sv * math.cos(th) * rr * 1.12 + up * math.sin(th) * rr
            w = {J('lowerarm'): 1 - smooth(0.7, 1.0, v), J('hand'): smooth(0.7, 1.0, v)}
            row.append(lac.v(p, {kk: vv for kk, vv in w.items() if vv > 1e-4}, (j / 16 * 0.5 + 0.25, 0.75 + v * 0.2)))
        wr.append(row)
    lac.grid(wr, close_u=True)
    for v in (0.0, 1.0):  # gold bands at both ends of the guard
        c = H + ax * (-0.075 + 0.088 * v)
        rows = []
        for h in (-0.0025, 0.0025):
            row = []
            for j in range(16):
                th = 2 * math.pi * j / 16
                sv = unit(across - ax * (across @ ax)); up = unit(np.cross(ax, sv))
                rr = 0.031 + 0.004 * v + 0.0016
                p = c + ax * h + sv * math.cos(th) * rr * 1.12 + up * math.sin(th) * rr
                w = {J('lowerarm'): 1 - smooth(0.7, 1.0, v), J('hand'): smooth(0.7, 1.0, v)}
                row.append(gold.v(p, {kk: vv for kk, vv in w.items() if vv > 1e-4}))
            rows.append(row)
        gold.grid(rows, close_u=True)

    # ---- tekko: lacquered back-of-hand plate with the engraved flame, gold rim ----
    def palm_surface(v, x, lift):
        c = W0 + along * L * v
        halfw = 0.030 + 0.016 * smooth(0.0, 0.8, v)
        return c + across * x * halfw + dorsal * ((0.0105 + 0.002 * (1 - x * x)) + lift)
    NVt, NUt = 8, 10
    top = [[lac.v(palm_surface(0.12 + 0.72 * i / NVt, -0.94 + 1.88 * j / NUt, 0.0042), {J('hand'): 1}, (j / NUt, 0.04 + 0.42 * (1 - i / NVt)))
            for j in range(NUt + 1)] for i in range(NVt + 1)]
    lac.grid(top)
    # thickness walls down to the leather
    bottom = [[lac.v(palm_surface(0.12 + 0.72 * i / NVt, -0.94 + 1.88 * j / NUt, 0.0012), {J('hand'): 1}, (0.02, 0.98)) for j in range(NUt + 1)] for i in range(NVt + 1)]
    ring_top = [top[0][j] for j in range(NUt + 1)] + [top[i][NUt] for i in range(1, NVt + 1)] + [top[NVt][j] for j in range(NUt - 1, -1, -1)] + [top[i][0] for i in range(NVt - 1, 0, -1)]
    ring_bot = [bottom[0][j] for j in range(NUt + 1)] + [bottom[i][NUt] for i in range(1, NVt + 1)] + [bottom[NVt][j] for j in range(NUt - 1, -1, -1)] + [bottom[i][0] for i in range(NVt - 1, 0, -1)]
    lac.grid([ring_top, ring_bot], close_u=True)
    # gold rim around the plate edge
    edge = []
    for (i, j) in [(0, j) for j in range(NUt + 1)] + [(i, NUt) for i in range(1, NVt + 1)] + [(NVt, j) for j in range(NUt - 1, -1, -1)] + [(i, 0) for i in range(NVt - 1, 0, -1)]:
        v = 0.12 + 0.72 * i / NVt; x = -0.94 + 1.88 * j / NUt
        edge.append((v, x))
    inner = [gold.v(palm_surface(0.48 + (v - 0.48) * 0.93, x * 0.93, 0.0050), {J('hand'): 1}) for (v, x) in edge]
    outer = [gold.v(palm_surface(v, x * 1.004, 0.0050), {J('hand'): 1}) for (v, x) in edge]
    gold.grid([outer, inner], close_u=True)

    # ---- leather: under-glove on the back of the hand, a palm strap and a middle-finger loop ----
    lu = [[leather.v(palm_surface(0.05 + 0.86 * i / 6, -1.03 + 2.06 * j / 10, 0.0010), {J('hand'): 1}) for j in range(11)] for i in range(7)]
    leather.grid(lu)
    for v_band, width in ((0.42, 0.010),):
        rows = []
        for h in (-width / 2, width / 2):
            c = W0 + along * (L * v_band + h)
            row = []
            for j in range(NU):
                th = 2 * math.pi * j / NU
                cs, sn = math.cos(th), math.sin(th)
                x = math.copysign(abs(cs) ** (2 / 2.8), cs); y = math.copysign(abs(sn) ** (2 / 2.8), sn)
                halfw = 0.030 + 0.016 * smooth(0.0, 0.8, v_band)
                palm_t = 0.0145 + 0.008 * smooth(0.2, 0.9, x) * math.exp(-((v_band - 0.32) / 0.22) ** 2) + 0.004 * smooth(0.2, 0.9, -x) * math.exp(-((v_band - 0.45) / 0.3) ** 2)
                depth = (0.0105 + 0.002 * (1 - x * x) + 0.0026) if y > 0 else palm_t + 0.0012
                row.append(leather.v(c + across * x * (halfw + 0.0012) + dorsal * y * depth, {J('hand'): 1}))
            rows.append(row)
        leather.grid(rows, close_u=True)

    # ---- articulated finger plates: lacquer shells on the proximal and middle phalanges ----
    def plate(fi, seg, gold_end=True):
        s0 = fi['Sj'][seg] + 0.0035; s1 = fi['Sj'][seg + 1] - 0.0025
        bone = fi['bones'][seg + 1]
        rows_o, rows_i = [], []
        for i in range(4):
            s = s0 + (s1 - s0) * i / 3
            k = int(np.argmin([abs(x[0] - s) for x in fi['rings']])); _, c, t, sv, up, r = fi['rings'][k]
            ro, ri = [], []
            for j in range(7):
                ph = math.radians(22 + 136 * j / 6)
                for rr, dst in ((r * 1.0 + 0.0030, ro), (r * 1.0 + 0.0016, ri)):
                    p = c + sv * math.cos(ph) * rr * 1.12 + up * math.sin(ph) * rr * 0.86
                    dst.append(lac.v(p, {bone: 1}, (0.1 + 0.8 * j / 6, 0.55 + 0.35 * i / 3)))
            rows_o.append(ro); rows_i.append(ri)
        lac.grid(rows_o); lac.grid(rows_i[::-1] if False else rows_i)
        lac.grid([rows_o[0], rows_i[0]]); lac.grid([rows_i[-1], rows_o[-1]])
        lac.grid([[r[0] for r in rows_i], [r[0] for r in rows_o]]); lac.grid([[r[-1] for r in rows_o], [r[-1] for r in rows_i]])
        if gold_end:
            s = s1 - 0.0008
            k = int(np.argmin([abs(x[0] - s) for x in fi['rings']])); _, c, t, sv, up, r = fi['rings'][k]
            rows = []
            for h in (-0.0010, 0.0010):
                row = []
                for j in range(7):
                    ph = math.radians(20 + 140 * j / 6)
                    rr = r + 0.0034
                    row.append(gold.v(c + t * h + sv * math.cos(ph) * rr * 1.12 + up * math.sin(ph) * rr * 0.86, {bone: 1}))
                rows.append(row)
            gold.grid(rows)
    for f in FINGERS:
        plate(info[f], 0); plate(info[f], 1)
        # leather tie around the base of the proximal phalanx
        fi = info[f]; s = fi['Sj'][0] + 0.0022
        k = int(np.argmin([abs(x[0] - s) for x in fi['rings']])); _, c, t, sv, up, r = fi['rings'][k]
        rows = []
        for h in (-0.0016, 0.0016):
            row = []
            for j in range(AROUND):
                ph = 2 * math.pi * j / AROUND
                rr = r * 1.18 + 0.0010
                row.append(leather.v(c + t * h + sv * math.cos(ph) * rr * 1.12 + up * math.sin(ph) * (rr * (0.82 if math.sin(ph) > 0 else 1.0)), {fi['bones'][1]: 1}))
            rows.append(row)
        leather.grid(rows, close_u=True)
    plate(info['thumb'], 1)


def build(base, out):
    g = GLB(base); j = g.json; nodes = j['nodes']
    Wm, _ = world_mats(g)
    sk = {nd.get('name'): Wm[i][:3, 3] for i, nd in enumerate(nodes)}
    joints = j['skins'][0]['joints']
    jidx = {nodes[jn]['name']: k for k, jn in enumerate(joints)}
    mesh = j['meshes'][0]; prim = mesh['primitives'][0]
    J = g.acc(prim['attributes']['JOINTS_0']).astype(int); Wt = g.acc(prim['attributes']['WEIGHTS_0']).astype(float)
    T = g.acc(prim['indices']).astype(np.int64).reshape(-1, 3)
    # Remove the old sculpted mitts: triangles whose three vertices all belong mainly to a hand or
    # finger bone. Everything else of the body is untouched.
    names = [nodes[jn]['name'] for jn in joints]
    is_hand = np.array([any(names[jj].startswith(h) for h in HAND_BONES) for jj in range(len(names))])
    dom_hand = is_hand[J[np.arange(len(J)), Wt.argmax(1)]]
    keep = ~dom_hand[T].all(1)
    print('body triangles', len(T), '-> kept', keep.sum(), '(removed', (~keep).sum(), 'old hand triangles)')
    newT = T[keep].astype(np.uint32 if len(J) > 65535 else np.uint16).ravel()

    parts = {k: Part(k) for k in ('skin', 'nail', 'lacquer', 'gold', 'leather')}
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
    prim['indices'] = add(newT, 'SCALAR', 5125 if newT.dtype == np.uint32 else 5123, 34963)

    # materials
    colour, mr = lacquer_textures()
    def img(im, q=88):
        b = io.BytesIO(); im.save(b, 'JPEG', quality=q, optimize=True); return b.getvalue()
    j.setdefault('images', []); j.setdefault('textures', []); j.setdefault('samplers', [{'magFilter': 9729, 'minFilter': 9987, 'wrapS': 10497, 'wrapT': 10497}])
    def tex(data):
        while len(binb) % 4: binb.append(0)
        off = len(binb); binb.extend(data); j['bufferViews'].append({'buffer': 0, 'byteOffset': off, 'byteLength': len(data)})
        j['images'].append({'bufferView': len(j['bufferViews']) - 1, 'mimeType': 'image/jpeg'})
        j['textures'].append({'source': len(j['images']) - 1, 'sampler': 0}); return len(j['textures']) - 1
    tcol, tmr = tex(img(colour)), tex(img(mr, 92))
    j.setdefault('extensionsUsed', [])
    if 'KHR_materials_clearcoat' not in j['extensionsUsed']: j['extensionsUsed'].append('KHR_materials_clearcoat')
    mats = {
        'skin': {'name': 'fire_hand_skin', 'pbrMetallicRoughness': {'baseColorFactor': list(srgb_lin([196, 142, 112])) + [1], 'metallicFactor': 0, 'roughnessFactor': 0.58}},
        'nail': {'name': 'fire_hand_nail', 'pbrMetallicRoughness': {'baseColorFactor': list(srgb_lin([214, 168, 150])) + [1], 'metallicFactor': 0, 'roughnessFactor': 0.3}},
        'lacquer': {'name': 'fire_gauntlet_lacquer', 'pbrMetallicRoughness': {'baseColorTexture': {'index': tcol}, 'metallicRoughnessTexture': {'index': tmr}, 'metallicFactor': 1, 'roughnessFactor': 1},
                    'extensions': {'KHR_materials_clearcoat': {'clearcoatFactor': 0.8, 'clearcoatRoughnessFactor': 0.12}}},
        'gold': {'name': 'fire_gauntlet_gold', 'pbrMetallicRoughness': {'baseColorFactor': list(srgb_lin([190, 146, 78])) + [1], 'metallicFactor': 1, 'roughnessFactor': 0.36}},
        'leather': {'name': 'fire_gauntlet_leather', 'pbrMetallicRoughness': {'baseColorFactor': list(srgb_lin([40, 35, 33])) + [1], 'metallicFactor': 0, 'roughnessFactor': 0.78}},
    }
    for key, part in parts.items():
        Pp = np.array(part.P, np.float32); Tt = np.array(part.T, np.int64)
        # smooth normals, area weighted
        fn = np.cross(Pp[Tt[:, 1]] - Pp[Tt[:, 0]], Pp[Tt[:, 2]] - Pp[Tt[:, 0]])
        Nn = np.zeros_like(Pp)
        for k in range(3): np.add.at(Nn, Tt[:, k], fn)
        Nn /= np.linalg.norm(Nn, axis=1, keepdims=True) + 1e-12
        j['materials'].append(mats[key])
        attrs = {
            'POSITION': add(Pp, 'VEC3', 5126, 34962, mm=True),
            'NORMAL': add(Nn.astype(np.float32), 'VEC3', 5126, 34962),
            'TEXCOORD_0': add(np.array(part.UV, np.float32), 'VEC2', 5126, 34962),
            'JOINTS_0': add(np.array(part.J, np.uint8), 'VEC4', 5121, 34962),
            'WEIGHTS_0': add(np.array(part.W, np.float32), 'VEC4', 5126, 34962),
        }
        if key in ('skin', 'nail'): attrs['COLOR_0'] = add(np.clip(np.array(part.C, np.float32), 0, 1.3).clip(0, 1), 'VEC3', 5126, 34962)
        mesh['primitives'].append({'attributes': attrs, 'indices': add(Tt.astype(np.uint16).ravel(), 'SCALAR', 5123, 34963), 'material': len(j['materials']) - 1})
        print(f'  {key}: {len(Pp)} vertices, {len(Tt)} triangles')
    j['buffers'] = [{'byteLength': len(binb)}]
    js = json.dumps(j, separators=(',', ':')).encode()
    while len(js) % 4: js += b' '
    while len(binb) % 4: binb.append(0)
    open(out, 'wb').write(struct.pack('<III', 0x46546C67, 2, 28 + len(js) + len(binb)) + struct.pack('<II', len(js), 0x4E4F534A) + js + struct.pack('<II', len(binb), 0x004E4942) + bytes(binb))
    print('wrote', out, (28 + len(js) + len(binb)) // 1024, 'KB')


if __name__ == '__main__' and sys.argv[3] != 'render':
    build(sys.argv[2], sys.argv[3])
