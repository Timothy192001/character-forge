# Fire Samurai: a much more muscular build, a thicker neck, and a collar guard over the back of the neck.
# Runs after legs.py in build_fire.sh (before merge.py).
#
# Build: every body / armour vertex is pushed out from the bone it rides on (blended by its skin
# weights, so joints stay smooth). Armour plates move out with the muscle under them, so layers keep
# their order and nothing new pokes through. Bones, weights, animations, hands and weapons do not
# change: the skeleton is untouched, only the surface around it is bigger.
#   arms   - big deltoids and biceps, thick upper forearms; elbow a little, wrist barely (gauntlets fit)
#   torso  - deeper chest, broader upper back and lats, tight waist (a V shape)
#   legs   - big thighs and calves; knees a little, ankles not at all (boots fit)
#   neck   - about 30% thicker, fading out under the jaw
# Muscle grows less on the side facing the body (inner arm, inner thigh), so limbs do not sink into
# the torso or each other.
#
# Collar (eri): a lacquered crimson guard standing up around the back and sides of the neck, gold
# rolled top edge, dark fabric lining; open at the throat. Sized from the (new) neck and shoulders.
# Lower part rides the chest bone, upper part mostly the neck bone, so it follows the head turning.
# usage: physique.py <toolsdir> <in.glb> <out.glb>
import sys, math, numpy as np
sys.path.insert(0, sys.argv[1])
from gltf import GLB
from hands import Part, unit, smooth
from arms import write_glb

SPINE = {   # bone: (width x, depth front, depth back)
    'pelvis': (0.97, 0.94, 1.0),
    'spine_01': (0.95, 0.90, 0.98),
    'spine_02': (1.06, 1.02, 1.08),
    'spine_03': (1.15, 1.17, 1.15),
    'neck_01': (1.32, 1.22, 1.32),
}
LIMB = {    # bone: (child bone, factor at start, middle, end, inner-side share)
    'clavicle': ('upperarm', 1.20, 1.24, 1.30, 0.4),
    'upperarm': ('lowerarm', 1.42, 1.58, 1.20, 0.35),
    'lowerarm': ('hand', 1.28, 1.36, 1.05, 0.45),
    'thigh': ('calf', 1.22, 1.34, 1.10, 0.25),
    'calf': ('foot', 1.14, 1.30, 1.0, 0.35),
}
from recipe import R as RECIPE
_B = RECIPE['build']
def _k(f, m): return 1 + (f - 1) * m
SPINE = {b: tuple(_k(f, _B['neck'] if b == 'neck_01' else _B['chest'] if b in ('spine_02', 'spine_03') else 1.0) for f in v) for b, v in SPINE.items()}
LIMB = {b: (v[0],) + tuple(_k(f, _B['shoulders'] if b == 'clavicle' else _B['arms'] if b in ('upperarm', 'lowerarm') else _B['legs']) for f in v[1:4]) + (v[4],) for b, v in LIMB.items()}
SPINE_CHILD = {'pelvis': 'spine_01', 'spine_01': 'spine_02', 'spine_02': 'spine_03', 'spine_03': 'neck_01', 'neck_01': 'Head'}
SKIP = {'', 'fire_hand_skin', 'fire_hand_nail', 'fire_brows', 'fire_eyes', 'fire_hair', 'fire_hair_strands', 'fire_lashes'}


def profile(t, e0, mid, e1):
    t = np.clip(t, 0, 1); s = np.sin(np.pi * t)
    return np.where(t < 0.5, e0 + (mid - e0) * s, e1 + (mid - e1) * s)


def build(src, out):
    g = GLB(src); j = g.json; nodes = j['nodes']
    joints = j['skins'][0]['joints']
    names = [nodes[jn]['name'] for jn in joints]
    jidx = {n: k for k, n in enumerate(names)}
    ibm = np.asarray(g.acc(j['skins'][0]['inverseBindMatrices']), float).reshape(-1, 4, 4)
    # glTF stores matrices column-major
    bindpos = np.array([np.linalg.inv(m.T)[:3, 3] for m in ibm])
    mesh = j['meshes'][0]; binb = bytearray(g.bin)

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

    # per joint: a function giving (new position, new normal) for points that ride it
    def bone_move(k, P, N):
        n = names[k]
        side = n[-2:] if n[-2:] in ('_l', '_r') else ''
        base = n[:-2] if side else n
        if base in SPINE:
            a = bindpos[k]; b = bindpos[jidx[SPINE_CHILD[base]]]
            ab = b - a; t = np.clip(((P - a) @ ab) / (ab @ ab), 0, 1)
            c = a + t[:, None] * ab
            r = P - c
            fx, ff, fb = SPINE[base]
            fz = np.where(r[:, 2] > 0, ff, fb)
            fxv = np.full(len(P), fx)
            if base == 'neck_01':   # thicker neck, fading out under the jaw
                k2 = 1 - smooth(1.545, 1.565, P[:, 1])
                fxv = 1 + (fxv - 1) * k2; fz = 1 + (fz - 1) * k2
            if base == 'spine_03':  # chest / upper back grow, but not the neck hole above the collarbones
                k2 = 1 - 0.5 * smooth(1.45, 1.5, P[:, 1])
                fxv = 1 + (fxv - 1) * k2; fz = 1 + (fz - 1) * k2
            Pn = c + r * np.stack([fxv, np.ones(len(P)), fz], 1)
            Nn = N / np.stack([fxv, np.ones(len(P)), fz], 1)
            return Pn, Nn
        if base in LIMB:
            child, e0, mid, e1, inner = LIMB[base]
            a = bindpos[k]; b = bindpos[jidx[child + side]]
            ab = b - a; L2 = ab @ ab; ax = ab / math.sqrt(L2)
            tr = ((P - a) @ ab) / L2; t = np.clip(tr, 0, 1)
            c = a + t[:, None] * ab
            d = P - c; along = (d @ ax)[:, None] * ax; perp = d - along
            f = profile(t, e0, mid, e1)
            # less growth on the side facing the body's midline
            sgn = 1.0 if side == '_l' else -1.0
            toward = np.clip(-(perp[:, 0] * sgn) / (np.linalg.norm(perp, axis=1) + 1e-9), 0, 1)
            f = 1 + (f - 1) * (1 - (1 - inner) * toward)
            Pn = c + along + perp * f[:, None]
            nal = (N @ ax)[:, None] * ax
            Nn = nal + (N - nal) / f[:, None]
            return Pn, Nn
        return P, N

    moved = 0
    for p in mesh['primitives']:
        mname = j['materials'][p['material']].get('name', '') if 'material' in p else ''
        if mname in SKIP or 'JOINTS_0' not in p['attributes']: continue
        P = np.asarray(g.acc(p['attributes']['POSITION']), float)
        N = np.asarray(g.acc(p['attributes']['NORMAL']), float)
        J = np.asarray(g.acc(p['attributes']['JOINTS_0']), int)
        Wt = np.asarray(g.acc(p['attributes']['WEIGHTS_0']), float)
        Pn = np.zeros_like(P); Nn = np.zeros_like(N)
        for k in np.unique(J[Wt > 0]):
            w = (Wt * (J == k)).sum(1)
            sel = w > 0
            pk, nk = bone_move(int(k), P[sel], N[sel])
            Pn[sel] += w[sel, None] * pk; Nn[sel] += w[sel, None] * nk
        ws = Wt.sum(1, keepdims=True); ws[ws == 0] = 1
        Pn /= ws; Nn /= np.linalg.norm(Nn, axis=1, keepdims=True) + 1e-12
        p['attributes']['POSITION'] = add(Pn.astype(np.float32), 'VEC3', 5126, 34962, mm=True)
        p['attributes']['NORMAL'] = add(Nn.astype(np.float32), 'VEC3', 5126, 34962)
        moved += len(P)
        print(f'  {mname}: grew {len(P)} vertices, max move {np.linalg.norm(Pn - P, axis=1).max() * 100:.1f} cm')

    # ---- collar guard, fitted around the new neck and shoulders ----
    if not RECIPE.get('collar', True):
        write_glb(j, binb, out); return
    prims = {j['materials'][p['material']].get('name'): p for p in mesh['primitives'] if 'material' in p}
    # read back the moved positions from the new accessors
    def pos_of(nm):
        p = prims.get(nm)
        if not p: return np.zeros((0, 3))
        a = j['accessors'][p['attributes']['POSITION']]; v = j['bufferViews'][a['bufferView']]
        off = v.get('byteOffset', 0) + a.get('byteOffset', 0)
        return np.frombuffer(bytes(binb[off:off + a['count'] * 12]), np.float32).reshape(-1, 3).astype(float)
    neck = pos_of('fire_face_skin')
    body = np.concatenate([pos_of(nm) for nm in ('fire_torso_lacquer', 'fire_torso_gold', 'fire_torso_fabric', 'fire_arm_lacquer', 'fire_arm_fabric', 'fire_arm_gold')])
    nb = bindpos[jidx['neck_01']]; cz = nb[2]
    # top of the guard at the back: just under the hairline at the nape
    hairc = pos_of('fire_hair')
    nape = hairc[(hairc[:, 2] < cz - 0.03) & (np.abs(hairc[:, 0]) < 0.03)]
    ytop_back = (nape[:, 1].min() if len(nape) else 1.63) - 0.012
    y_bot = 1.44
    print('collar top at the back %.3f' % ytop_back)
    # angle 0 = straight back (-z), positive toward the character's left (+x)
    def ang(P): return np.arctan2(P[:, 0], -(P[:, 2] - cz))
    def rad(P): return np.hypot(P[:, 0], P[:, 2] - cz)
    A = np.radians(np.linspace(-138, 138, 37)); Y = np.linspace(y_bot, ytop_back, 14)
    R = np.zeros((len(Y), len(A)))
    allp = np.concatenate([neck, body])
    allp = allp[(rad(allp) < 0.2)]
    a_all = ang(allp); r_all = rad(allp)
    for iy, y in enumerate(Y):
        band = np.abs(allp[:, 1] - y) < 0.012
        for ia, a in enumerate(A):
            da = np.abs((a_all - a + np.pi) % (2 * np.pi) - np.pi)
            sel = band & (da < np.radians(9))
            R[iy, ia] = r_all[sel].max() if sel.any() else np.nan
    # fill gaps, keep it a smooth, standing guard: never narrower than the row above, 7 mm clearance
    for iy in range(len(Y)):
        row = R[iy]; ok = ~np.isnan(row)
        R[iy] = np.interp(A, A[ok], row[ok]) if ok.any() else 0.07
    for _ in range(3):
        R = (np.roll(R, 1, 1) + 2 * R + np.roll(R, -1, 1)) / 4
    R = np.maximum.accumulate(R[::-1], axis=0)[::-1]      # flare outward toward the bottom
    neck_r = R[-1].copy()
    R = np.minimum(R, neck_r[None, :] + 0.05) + 0.007
    print('collar radius at top %.3f..%.3f, bottom %.3f..%.3f' % (R[-1].min(), R[-1].max(), R[0].min(), R[0].max()))
    # top edge: highest at the back, lower toward the throat
    frac = np.abs(np.degrees(A)) / 138
    ytop = ytop_back - 0.075 * frac ** 1.4
    sp3, nk = jidx['spine_03'], jidx['neck_01']
    shell = Part('fire_torso_lacquer'); rim = Part('fire_torso_gold'); lining = Part('fire_torso_fabric')
    def wts(y):
        u = float(smooth(1.47, 1.54, y)); return {sp3: 1 - 0.75 * u, nk: 0.75 * u}
    def point(ia, iy_u, r_extra=0.0):
        # iy_u in [0,1] bottom..top of this column
        y = y_bot + (ytop[ia] - y_bot) * iy_u
        r = np.interp(y, Y, R[:, ia]) + r_extra
        a = A[ia]
        return np.array([math.sin(a) * r, y, cz - math.cos(a) * r]), y
    T = 4.5e-3   # lacquer thickness
    rows_o, rows_i = [], []
    nv = 12
    for iu in range(nv):
        u = iu / (nv - 1)
        ro, ri = [], []
        for ia in range(len(A)):
            po, y = point(ia, u)
            pi_, _ = point(ia, u, -T)
            ro.append(shell.v(po, wts(y), (0.08 + 0.3 * ia / (len(A) - 1), 0.62 + 0.25 * u)))
            ri.append(lining.v(pi_, wts(y), (ia / (len(A) - 1) * 3, u)))
        rows_o.append(ro); rows_i.append(ri)
    shell.grid(rows_o[::-1])          # outward facing
    lining.grid(rows_i)               # inward facing
    # rolled gold top edge: a small tube along the top
    ring = []
    for ia in range(len(A)):
        po, y = point(ia, 1.0, -T / 2)
        outw = unit(np.array([po[0], 0, po[2] - cz]))
        ids = []
        for k in range(6):
            ph = 2 * math.pi * k / 6
            q = po + outw * math.cos(ph) * 0.0045 + np.array([0, 1.0, 0]) * (math.sin(ph) * 0.0045)
            ids.append(rim.v(q, wts(y), (ia / (len(A) - 1), k / 6)))
        ring.append(ids)
    for ia in range(len(A) - 1):
        for k in range(6):
            k2 = (k + 1) % 6
            rim.quad(ring[ia][k], ring[ia + 1][k], ring[ia + 1][k2], ring[ia][k2])
    # front edges: close the shell's ends with gold strips
    for ia in (0, len(A) - 1):
        ids_o = [rows_o[iu][ia] for iu in range(nv)]
        col = []
        for iu in range(nv):
            po, y = point(ia, iu / (nv - 1)); pi_, _ = point(ia, iu / (nv - 1), -T)
            col.append([rim.v(po, wts(y), (0, iu / nv)), rim.v(pi_, wts(y), (1, iu / nv))])
        rim.grid(col if ia == 0 else [c[::-1] for c in col])

    for part in (shell, lining, rim):
        mat = next(i for i, m in enumerate(j['materials']) if m.get('name') == part.mat)
        Pp = np.array(part.P, np.float32); Tt = np.array(part.T, np.int64)
        fn = np.cross(Pp[Tt[:, 1]] - Pp[Tt[:, 0]], Pp[Tt[:, 2]] - Pp[Tt[:, 0]])
        Nn = np.zeros_like(Pp)
        for kk in range(3): np.add.at(Nn, Tt[:, kk], fn)
        Nn /= np.linalg.norm(Nn, axis=1, keepdims=True) + 1e-12
        # keep normals pointing the way each layer faces (outward shell, inward lining)
        radial = Pp - np.array([0, 0, cz], np.float32); radial[:, 1] = 0
        flip = (Nn * radial).sum(1) < 0
        if part is shell and flip.mean() > 0.5: Tt = Tt[:, [0, 2, 1]]; Nn = -Nn
        if part is lining and flip.mean() < 0.5: Tt = Tt[:, [0, 2, 1]]; Nn = -Nn
        attrs = {'POSITION': add(Pp, 'VEC3', 5126, 34962, mm=True), 'NORMAL': add(Nn.astype(np.float32), 'VEC3', 5126, 34962),
                 'TEXCOORD_0': add(np.array(part.UV, np.float32), 'VEC2', 5126, 34962),
                 'JOINTS_0': add(np.array(part.J, np.uint8), 'VEC4', 5121, 34962), 'WEIGHTS_0': add(np.array(part.W, np.float32), 'VEC4', 5126, 34962)}
        mesh['primitives'].append({'attributes': attrs, 'indices': add(Tt.astype(np.uint16).ravel(), 'SCALAR', 5123, 34963), 'material': mat})
        print(f'  collar {part.mat}: {len(Pp)} vertices, {len(Tt)} triangles')
    write_glb(j, binb, out)


if __name__ == '__main__':
    build(sys.argv[2], sys.argv[3])
