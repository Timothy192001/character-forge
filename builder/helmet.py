# Helmet (kabuto) and half mask (menpo), shaped from each character's own head.
# Runs after physique.py (before merge.py) when the recipe asks for them:
#   "helmet": "kabuto" | "none"     "crest": "crescent" | "emblem" | "none"     "mask": "menpo" | "none"
#
# kabuto - a ribbed lacquer bowl fitted over the skull (the head's own shape, measured in every
#          direction, plus clearance), a gold rim, a visor (mabizashi), side turnbacks (fukigaeshi),
#          a four-lame neck guard (shikoro) hanging round the back and sides, and an optional crest
#          (gold crescent horns, or the clan emblem disc). The face stays open below the brows.
#          Hair is removed under the helmet.
# menpo  - a lacquer half mask over nose, cheeks and chin, cast from the face itself (the lower-face
#          skin, smoothed and moved out a few millimetres), with a gold edge. The eyes stay visible.
# Everything rides the Head bone, uses the armour's lacquer / gold materials (so recipe colours and
# the paint step apply), and the skeleton and animations are unchanged.
# usage: helmet.py <toolsdir> <in.glb> <out.glb>
import sys, math, numpy as np
sys.path.insert(0, sys.argv[1])
from gltf import GLB
from hands import Part, unit, smooth
from arms import write_glb
from recipe import R


def tile0(u, v):
    """Plain worn-lacquer tile of the torso atlas (top-left quarter)."""
    return (0.005 + 0.49 * (u % 1.0), 0.005 + 0.49 * min(max(v, 0), 1))


def face_way(part, t0, want):
    """Make the triangles added to `part` since index t0 face along want(centroid) (flip them if most don't)."""
    if len(part.T) <= t0: return
    P = np.array(part.P); T = np.array(part.T[t0:])
    n = np.cross(P[T[:, 1]] - P[T[:, 0]], P[T[:, 2]] - P[T[:, 0]])
    w = np.array([want(x) for x in P[T].mean(1)])
    if (np.einsum('ij,ij->i', n, w) < 0).mean() > 0.5:
        part.T[t0:] = [(a, c, b) for a, b, c in part.T[t0:]]


def build(src, out):
    g = GLB(src); j = g.json; nodes = j['nodes']
    joints = j['skins'][0]['joints']; names = [nodes[x]['name'] for x in joints]
    HEAD = {names.index('Head'): 1.0}
    mesh = j['meshes'][0]
    def prim_of(name):
        return [p for p in mesh['primitives'] if 'material' in p and j['materials'][p['material']].get('name') == name]
    def pos(p): return np.asarray(g.acc(p['attributes']['POSITION']), float)
    skin = [pos(p) for p in prim_of('fire_face_skin')]
    eyes = [pos(p) for p in prim_of('fire_eyes')]
    if not skin or not eyes:
        print('helmet: no face found, skipped'); write_glb(j, bytearray(g.bin), out); return
    S = np.concatenate(skin); E = np.concatenate(eyes)
    eye_y = float(E[:, 1].mean()); eye_z = float(E[:, 2].max())
    top_y = float(S[:, 1].max())
    head = S[S[:, 1] > eye_y - 0.03]
    c = np.array([0.0, eye_y + 0.015, float(np.median(head[:, 2]))])
    print(f'helmet: eyes at {eye_y:.3f}, crown {top_y:.3f}')
    parts = {k: Part(k) for k in ('fire_torso_lacquer', 'fire_torso_gold', 'fire_torso_emblem')}
    lac, gold, emb = parts['fire_torso_lacquer'], parts['fire_torso_gold'], parts['fire_torso_emblem']

    # ---- the skull's radius in every direction from c ----
    def dirv(th, ph): return np.array([math.sin(th) * math.cos(ph), math.sin(ph), math.cos(th) * math.cos(ph)])
    rel = head - c; rr = np.linalg.norm(rel, axis=1); un = rel / rr[:, None]
    NT, NP = 72, 24
    TH = np.linspace(-math.pi, math.pi, NT, endpoint=False); PH = np.linspace(-0.35, math.pi / 2, NP)
    Rg = np.full((NP, NT), np.nan)
    for a, ph in enumerate(PH):
        for b, th in enumerate(TH):
            d = dirv(th, ph); cosang = un @ d; sel = cosang > math.cos(math.radians(9))
            if sel.any(): Rg[a, b] = (rr[sel] * cosang[sel]).max()
    for a in range(NP):
        row = Rg[a]; ok = ~np.isnan(row)
        Rg[a] = np.interp(TH, np.r_[TH[ok] - 2 * math.pi, TH[ok], TH[ok] + 2 * math.pi], np.r_[row[ok], row[ok], row[ok]]) if ok.sum() > 3 else np.nan
    good = ~np.isnan(Rg[:, 0])
    for b in range(NT): Rg[:, b] = np.interp(PH, PH[good], Rg[good, b])
    for _ in range(4): Rg = (np.roll(Rg, 1, 1) + 2 * Rg + np.roll(Rg, -1, 1)) / 4
    for _ in range(2): Rg[1:-1] = (Rg[:-2] + 2 * Rg[1:-1] + Rg[2:]) / 4
    Rg[-1] = Rg[-1].mean()  # the crown closes in one point
    def Rof(th, ph):
        a = np.clip((ph - PH[0]) / (PH[1] - PH[0]), 0, NP - 1.001); a0 = int(a); fa = a - a0
        b = ((th + math.pi) / (2 * math.pi) * NT) % NT; b0 = int(b) % NT; fb = b - int(b); b1 = (b0 + 1) % NT
        r0 = Rg[a0, b0] * (1 - fb) + Rg[a0, b1] * fb; r1 = Rg[a0 + 1, b0] * (1 - fb) + Rg[a0 + 1, b1] * fb
        return r0 * (1 - fa) + r1 * fa

    helmet = R.get('helmet', 'none') == 'kabuto'
    if helmet:
        CLEAR = 0.016
        def rim_y(th):  # just above the brows in front, lower over the ears and at the back
            back = (1 - math.cos(th)) / 2
            return eye_y + 0.038 - 0.03 * back
        def rim_ph(th):
            r = Rof(th, 0.2) + CLEAR
            return math.asin(max(-0.9, min(0.9, (rim_y(th) - c[1]) / r)))
        NU = 96
        TU = np.linspace(-math.pi, math.pi, NU + 1)
        def shell_pt(th, s, extra=0.0):
            ph0 = rim_ph(th); ph = ph0 + (math.pi / 2 - ph0) * s
            ridge = 0.0016 * max(0.0, math.cos(24 * th)) ** 10 * smooth(0.02, 0.2, s) * (1 - smooth(0.8, 1.0, s))
            r = Rof(th, ph) + CLEAR + ridge + extra + 0.004 * smooth(0.0, 0.08, 0.08 - s)
            return c + dirv(th, ph) * r
        rows_o, rows_i = [], []
        NS = 14
        for k in range(NS + 1):
            s = (k / NS) ** 0.9
            rows_o.append([lac.v(shell_pt(th, s), HEAD, tile0(th / (2 * math.pi) * 4, s)) for th in TU])
            rows_i.append([lac.v(shell_pt(th, s, -0.004), HEAD, tile0(0.5, 0.5)) for th in TU])
        out_from_c = lambda x: x - c
        t0 = len(lac.T); lac.grid(rows_o); face_way(lac, t0, out_from_c)
        t0 = len(lac.T); lac.grid([r[::-1] for r in rows_i]); face_way(lac, t0, lambda x: c - x)
        # gold rim (a tube along the bottom edge) and a gold finial at the crown
        def tube(part, pts, rad, nseg=6, close=False):
            pts = [np.asarray(p) for p in pts]; ring = []
            for i, p in enumerate(pts):
                t = unit(pts[min(i + 1, len(pts) - 1)] - pts[max(i - 1, 0)])
                a = unit(np.cross(t, [0, 1, 0])) if abs(t[1]) < 0.9 else unit(np.cross(t, [1, 0, 0])); b = np.cross(t, a)
                ring.append([part.v(p + (a * math.cos(q) + b * math.sin(q)) * rad, HEAD, (i / len(pts), k / nseg)) for k, q in enumerate(np.linspace(0, 2 * math.pi, nseg, endpoint=False))])
            for i in range(len(ring) - (0 if close else 1)):
                i2 = (i + 1) % len(ring)
                for k in range(nseg): part.quad(ring[i][k], ring[i2][k], ring[i2][(k + 1) % nseg], ring[i][(k + 1) % nseg])
        tube(gold, [shell_pt(th, 0.0, 0.001) for th in TU], 0.0035)
        top = c + np.array([0, Rg[-1].mean() + CLEAR, 0])
        tube(gold, [top + [0, h, 0] for h in (-0.003, 0.004, 0.009, 0.012)], 0.012, 10)
        # visor (mabizashi): a curved peak over the brows
        rows_t, rows_b = [], []
        for t in np.linspace(-1.05, 1.05, 25):
            p0 = shell_pt(t, 0.0, 0.002); out_ = unit(np.array([p0[0], 0, p0[2] - c[2]]))
            L = 0.045 * math.cos(t / 1.05 * math.pi / 2) ** 0.6 + 0.008
            dirn = unit(out_ * math.cos(math.radians(22)) - np.array([0, math.sin(math.radians(22)), 0]))
            row_t, row_b = [], []
            for f in (0.0, 0.5, 1.0):
                q = p0 + dirn * L * f
                row_t.append(lac.v(q + [0, 0.0016, 0], HEAD, tile0(0.6 + t * 0.2, f)))
                row_b.append(lac.v(q - [0, 0.0016, 0], HEAD, tile0(0.6 + t * 0.2, f)))
            rows_t.append(row_t); rows_b.append(row_b)
        t0 = len(lac.T); lac.grid([list(x) for x in zip(*rows_t)]); face_way(lac, t0, lambda x: np.array([0, 1.0, 0]))
        t0 = len(lac.T); lac.grid([list(x) for x in zip(*rows_b)]); face_way(lac, t0, lambda x: np.array([0, -1.0, 0]))
        tube(gold, [lac.P[r[-1]] for r in rows_t], 0.0022)
        # neck guard (shikoro): four lames round the sides and back, flaring out and down
        TS = np.linspace(0.95, 2 * math.pi - 0.95, 61)
        for k in range(4):
            r_o, r_i, edge = [], [], []
            for th in TS:
                thw = math.atan2(math.sin(th), math.cos(th))
                p_rim = shell_pt(thw, 0.0, 0.0); out_ = unit(np.array([p_rim[0] - c[0], 0, p_rim[2] - c[2]]))
                y0 = rim_y(thw) - 0.004 - k * 0.027; y1 = y0 - 0.036
                base_r = math.hypot(p_rim[0] - c[0], p_rim[2] - c[2]) + 0.006 + k * 0.011
                ends = smooth(0.0, 0.35, min(abs(th - TS[0]), abs(th - TS[-1])))
                flare = 0.014 + 0.012 * (1 - ends)   # the front ends turn outward like small fukigaeshi
                col_o, col_i = [], []
                for f in (0.0, 0.5, 1.0):
                    y = y0 + (y1 - y0) * f; r = base_r + flare * f
                    q = np.array([c[0], y, c[2]]) + out_ * r
                    col_o.append(lac.v(q, HEAD, tile0(th, 0.2 + 0.6 * f)))
                    col_i.append(lac.v(q - out_ * 0.003, HEAD, tile0(0.5, 0.5)))
                r_o.append(col_o); r_i.append(col_i); edge.append(lac.P[col_o[-1]] + out_ * 0.001)
            hz = lambda x: np.array([x[0] - c[0], 0, x[2] - c[2]])
            t0 = len(lac.T); lac.grid([list(x) for x in zip(*r_o)]); face_way(lac, t0, hz)
            t0 = len(lac.T); lac.grid([list(x) for x in zip(*r_i)]); face_way(lac, t0, lambda x: -hz(x))
            tube(gold, edge, 0.0024)
        # side turnbacks (fukigaeshi): the neck guard's front ends fold back into flat flaps
        for side in (-1, 1):
            th = side * 1.0
            p_rim = shell_pt(th, 0.0, 0.0); out_ = unit(np.array([p_rim[0] - c[0], 0, p_rim[2] - c[2]]))
            back = np.array([0, 0, -1.0]); fold = unit(out_ * 0.8 + back * 0.6)
            rows = []
            for f in np.linspace(0, 1, 5):
                row = []
                for h in np.linspace(0, 1, 4):
                    y = rim_y(th) - 0.006 - 0.05 * h
                    q = np.array([c[0], y, c[2]]) + out_ * (math.hypot(p_rim[0] - c[0], p_rim[2] - c[2]) + 0.012) + fold * 0.045 * f
                    row.append(lac.v(q, HEAD, tile0(f, h)))
                rows.append(row)
            nrm_f = unit(np.cross(fold, [0, 1, 0])) * (1 if side > 0 else -1)
            nrm_f = nrm_f if nrm_f @ np.array([0, 0, 1.0]) > 0 else -nrm_f   # front face looks forward
            t0 = len(lac.T); lac.grid(rows); face_way(lac, t0, lambda x, n=nrm_f: n)
            t0 = len(lac.T); lac.grid([r[::-1] for r in rows]); face_way(lac, t0, lambda x, n=nrm_f: -n)
            tube(gold, [lac.P[r[-1]] for r in rows] , 0.002)
            tube(gold, [lac.P[rows[-1][k]] for k in range(4)], 0.002)
        # crest
        crest = R.get('crest', 'crescent')
        front = shell_pt(0.0, 0.12, 0.004)
        if crest == 'crescent':
            def arc(cy, rad, a):
                return np.array([rad * math.cos(a), cy + rad * math.sin(a)])
            A = np.radians(np.linspace(212, 328, 31))
            outer = [arc(0.165, 0.175, a) for a in A]; inner = [arc(0.19, 0.17, a) for a in A]
            tilt = math.radians(14)
            def place(p2, dz):
                x, y = p2; return front + np.array([x, y * math.cos(tilt), -y * math.sin(tilt) + dz])
            fwd = np.array([0, math.sin(tilt), math.cos(tilt)])
            for dz, sgn in ((0.0018, 1), (-0.0018, -1)):
                ids = [[gold.v(place(o, dz), HEAD, (i / 30, 0)) for i, o in enumerate(outer)], [gold.v(place(n, dz), HEAD, (i / 30, 1)) for i, n in enumerate(inner)]]
                t0 = len(gold.T); gold.grid(ids); face_way(gold, t0, lambda x, sgn=sgn: fwd * sgn)
            tube(gold, [place(o, 0) for o in outer], 0.0018, 4)
        elif crest == 'emblem':
            nrm = unit(front - c); a1 = unit(np.cross([0, 1, 0], nrm)); a2 = np.cross(nrm, a1)
            cc = front + nrm * 0.004 + a2 * 0.035
            rows = [[emb.v(cc + nrm * (0.003 * (1 - t * t)) + (a1 * math.cos(p) + a2 * math.sin(p)) * 0.032 * t, HEAD, (0.5 + 0.5 * t * math.cos(p), 0.5 - 0.5 * t * math.sin(p))) for p in np.linspace(0, 2 * math.pi, 33)] for t in np.linspace(0, 1, 5)]
            t0 = len(emb.T); emb.grid(rows); face_way(emb, t0, lambda x: nrm)
            tube(gold, [cc + (a1 * math.cos(p) + a2 * math.sin(p)) * 0.034 for p in np.linspace(0, 2 * math.pi, 33)], 0.0022)

    if R.get('mask', 'none') == 'menpo':
        # ---- half mask cast from the lower face ----
        for p in prim_of('fire_face_skin'):
            P = pos(p); T = np.asarray(g.acc(p['indices']), int).reshape(-1, 3)
            nose_y = eye_y - 0.032; chin_y = float(P[(P[:, 2] > c[2]) & (np.abs(P[:, 0]) < 0.02), 1].min()) if ((P[:, 2] > c[2]) & (np.abs(P[:, 0]) < 0.02)).any() else eye_y - 0.12
            sel = (P[:, 1] < nose_y + 0.012 * np.exp(-(P[:, 0] / 0.015) ** 2) * 2) & (P[:, 1] > chin_y - 0.004) & (P[:, 2] > c[2] + 0.005) & (np.abs(P[:, 0]) < 0.075)
            tk = sel[T].all(1)
            if tk.sum() < 20: continue
            used = np.unique(T[tk]); rm = -np.ones(len(P), int); rm[used] = np.arange(len(used))
            Q = P[used]; TT = rm[T[tk]]
            # smooth away lips and nostrils, keep the overall face shape
            nb = [set() for _ in range(len(Q))]
            for a, b, c3 in TT: nb[a].update((b, c3)); nb[b].update((a, c3)); nb[c3].update((a, b))
            for _ in range(6):
                Q = np.array([Q[list(n)].mean(0) * 0.6 + Q[i] * 0.4 if n else Q[i] for i, n in enumerate(nb)])
            fn = np.cross(Q[TT[:, 1]] - Q[TT[:, 0]], Q[TT[:, 2]] - Q[TT[:, 0]]); N = np.zeros_like(Q)
            for k in range(3): np.add.at(N, TT[:, k], fn)
            N /= np.linalg.norm(N, axis=1, keepdims=True) + 1e-12
            if (N[:, 2].mean()) < 0: N = -N; TT = TT[:, [0, 2, 1]]
            out_ids = [lac.v(q + n * 0.009, HEAD, tile0(0.3 + q[0] * 4, 0.4 + (eye_y - q[1]) * 4)) for q, n in zip(Q, N)]
            in_ids = [lac.v(q + n * 0.0055, HEAD, tile0(0.5, 0.5)) for q, n in zip(Q, N)]
            mc = np.array([0.0, Q[:, 1].mean(), c[2] - 0.02])
            t0 = len(lac.T)
            for a, b, c3 in TT: lac.tri(out_ids[a], out_ids[b], out_ids[c3])
            face_way(lac, t0, lambda x: x - mc)
            t0 = len(lac.T)
            for a, b, c3 in TT: lac.tri(in_ids[a], in_ids[c3], in_ids[b])
            face_way(lac, t0, lambda x: mc - x)
            # gold edge along the mask's border
            from collections import Counter
            ec = Counter(tuple(sorted(e)) for t in TT for e in ((t[0], t[1]), (t[1], t[2]), (t[2], t[0])))
            for (a, b), n in ec.items():
                if n == 1:
                    pa, pb = Q[a] + N[a] * 0.0075, Q[b] + N[b] * 0.0075
                    d = unit(pb - pa); side = unit(np.cross(d, (N[a] + N[b]) / 2)) * 0.0022; up = unit((N[a] + N[b]) / 2) * 0.002
                    ids = [gold.v(q, HEAD, (0, 0)) for q in (pa - side, pa + up, pa + side, pb + side, pb + up, pb - side)]
                    gold.quad(ids[0], ids[5], ids[4], ids[1]); gold.quad(ids[1], ids[4], ids[3], ids[2])
            print(f'menpo: {len(TT)} triangles from the face')

    # ---- remove hair under the helmet, write the new parts ----
    if helmet:
        before = len(mesh['primitives'])
        mesh['primitives'] = [p for p in mesh['primitives'] if 'material' not in p or 'hair' not in j['materials'][p['material']].get('name', '')]
        print(f'helmet: removed {before - len(mesh["primitives"])} hair parts')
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
    for part in parts.values():
        if not part.T: continue
        mat = next((i for i, m in enumerate(j['materials']) if m.get('name') == part.mat), None)
        if mat is None: continue
        Pp = np.array(part.P, np.float32); Tt = np.array(part.T, np.int64)
        fn = np.cross(Pp[Tt[:, 1]] - Pp[Tt[:, 0]], Pp[Tt[:, 2]] - Pp[Tt[:, 0]]); Nn = np.zeros_like(Pp)
        for k in range(3): np.add.at(Nn, Tt[:, k], fn)
        Nn /= np.linalg.norm(Nn, axis=1, keepdims=True) + 1e-12
        attrs = {'POSITION': add(Pp, 'VEC3', 5126, 34962, mm=True), 'NORMAL': add(Nn.astype(np.float32), 'VEC3', 5126, 34962),
                 'TEXCOORD_0': add(np.array(part.UV, np.float32), 'VEC2', 5126, 34962),
                 'JOINTS_0': add(np.array(part.J, np.uint8), 'VEC4', 5121, 34962), 'WEIGHTS_0': add(np.array(part.W, np.float32), 'VEC4', 5126, 34962)}
        mesh['primitives'].append({'attributes': attrs, 'indices': add(Tt.astype(np.uint16 if len(Pp) < 65535 else np.uint32).ravel(), 'SCALAR', 5123 if len(Pp) < 65535 else 5125, 34963), 'material': mat})
        print(f'  {part.mat}: {len(Pp)} vertices, {len(Tt)} triangles')
    write_glb(j, binb, out)


if __name__ == '__main__':
    build(sys.argv[2], sys.argv[3])
