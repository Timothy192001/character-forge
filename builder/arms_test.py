# Render the Fire Samurai's upper body in the game's own animation frames (front and side) to check
# the arms and shoulders: hanging, extended, block, punch, two sword attacks, two bending stances.
# usage: arms_test.py <toolsdir> <Fire.glb> <captain_anims.glb> <out.png>
import sys, io, numpy as np
import kata
from kata import Skel, qnorm, quat_mat
from gltf import GLB
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from matplotlib.collections import PolyCollection
from PIL import Image

model, anims_path, out = sys.argv[2], sys.argv[3], sys.argv[4]
ga = GLB(anims_path); sk = Skel(ga)
m = GLB(model); mj = m.json; mn = mj['nodes']
skin = mj['skins'][0]; joints = skin['joints']; IBM = m.acc(skin['inverseBindMatrices']).reshape(-1, 4, 4).transpose(0, 2, 1)
names = [mn[j]['name'] for j in joints]
PARENT = {k: next(joints.index(p) for p, nd in enumerate(mn) if j in nd.get('children', [])) for k, j in enumerate(joints) if any(j in nd.get('children', []) for nd in mn) and next(p for p, nd in enumerate(mn) if j in nd.get('children', [])) in joints}
def tex_of(mat):
    bi = mat.get('pbrMetallicRoughness', {}).get('baseColorTexture')
    if not bi: return None
    t = mj['textures'][bi['index']]; src = t['source'] if 'source' in t else t['extensions']['EXT_texture_webp']['source']
    v = mj['bufferViews'][mj['images'][src]['bufferView']]
    return np.asarray(Image.open(io.BytesIO(m.bin[v.get('byteOffset', 0):v.get('byteOffset', 0) + v['byteLength']])).convert('RGB')) / 255
prims = []
for p in mj['meshes'][0]['primitives']:
    mat = mj['materials'][p['material']]; a = p['attributes']
    fac = np.array(mat.get('pbrMetallicRoughness', {}).get('baseColorFactor', [1, 1, 1, 1])[:3]) ** (1 / 2.2)
    prims.append(dict(P=m.acc(a['POSITION']).astype(float), J=m.acc(a['JOINTS_0']).astype(int), W=m.acc(a['WEIGHTS_0']).astype(float),
                      T=m.acc(p['indices']).astype(int).reshape(-1, 3), UV=m.acc(a['TEXCOORD_0']).astype(float) if 'TEXCOORD_0' in a else None,
                      C=m.acc(a['COLOR_0']).astype(float) if 'COLOR_0' in a else None, tex=tex_of(mat), fac=fac,
                      metal=mat.get('pbrMetallicRoughness', {}).get('metallicFactor', 0)))
def sample(clip, t):
    a = {x['name']: x for x in ga.json['animations']}[clip]
    for ch in a['channels']:
        sp = a['samplers'][ch['sampler']]; T = ga.acc(sp['input'])[:, 0]; O = ga.acc(sp['output'])
        i = int(np.searchsorted(T, t)); i = min(max(i, 0), len(T) - 1); nd = ch['target']['node']
        if ch['target']['path'] == 'rotation': sk.R[nd] = qnorm(O[i].astype(float))
        elif ch['target']['path'] == 'translation': sk.T[nd] = O[i].astype(float)
    fit_rig()
    sk.update()
# MakeHuman-rigged models keep their own bone lengths: the animation gives only rotations, plus the
# hip movement scaled to the body (same as runtime/src/character.ts does in the game).
EX = mj.get('asset', {}).get('extras', {})
REST_T = {mn[jn]['name']: np.array(mn[jn].get('translation', [0, 0, 0]), float) for jn in joints}
def fit_rig():
    if EX.get('forge_rig') != 'makehuman': return
    hs = EX.get('hipScale', 1.0)
    for nm, t in REST_T.items():
        if nm not in sk.idx: continue
        i = sk.idx[nm]
        sk.T[i] = sk.T[i] * hs if nm in ('pelvis', 'root') else t.copy()
TORSO = len(sys.argv) > 5 and sys.argv[5] in ('torso', 'head', 'legs')
LEGS = len(sys.argv) > 5 and sys.argv[5] == 'legs'
HEAD = len(sys.argv) > 5 and sys.argv[5] == 'head'
if TORSO:
    POSES_T = [('idle', 'Kata_Kamae_Loop', 0.0), ('walk', 'Walk_Loop', 0.35), ('run', 'Sprint_Loop', 0.2), ('jump', 'NinjaJump_Start', 0.55),
               ('sword A', 'Sword_Regular_A', 0.22), ('sword heavy', 'Sword_Heavy_Combo', 2.7), ('torso twist', 'Kata_SpinKick', 0.18), ('combat (block)', 'Sword_Block', 0.45)]
POSES = [('hanging', 'Idle_Loop', 0.0), ('extended', 'Kata_Palm', 0.3), ('block', 'Sword_Block', 0.45), ('punch', 'Kata_Punch', 0.25),
         ('sword A', 'Sword_Regular_A', 0.22), ('sword heavy', 'Sword_Heavy_Combo', 2.7), ('horse stance', 'Kata_Horse_Loop', 0.0), ('fire jets', 'Kata_Fly_Jet_Loop', 0.1)]
if LEGS:
    POSES_T = [('walk', 'Walk_Loop', 0.35), ('run', 'Jog_Fwd_Loop', 0.25), ('sprint', 'Sprint_Loop', 0.2), ('jump', 'Jump_Start', 0.55),
               ('crouch (horse stance)', 'Kata_Horse_Loop', 0.0), ('landing', 'Jump_Land', 0.12), ('combat dash', 'Sword_Dash', 0.6), ('front kick', 'Kata_FrontKick', 0.24)]
if TORSO: POSES = POSES_T[:int(sys.argv[6])] if len(sys.argv) > 6 else POSES_T
NV = 3 if TORSO else 2
fig, axes = plt.subplots(NV, len(POSES), figsize=(2.6 * len(POSES) * (2 if len(POSES) == 1 else 1), 3.3 * NV * (2 if len(POSES) == 1 else 1)), squeeze=False)
light = np.array([0.35, 0.7, 0.6]); light /= np.linalg.norm(light)
for col, (pname, clip, t) in enumerate(POSES):
    sk.reset(); fit_rig(); sk.update(); sample(clip, t)
    M = []; posed = {}
    for k, nm in enumerate(names):
        if nm in sk.idx:
            i = sk.i(nm); X = np.eye(4); X[:3, :3] = quat_mat(sk.Q[i]) * sk.SW[i]; X[:3, 3] = sk.P[i]
        else:  # bones the animations don't know (spring_ hair): follow their parent rigidly
            pk = PARENT[k]; X = posed[names[pk]] @ np.linalg.inv(IBM[pk]) @ np.linalg.inv(np.linalg.inv(IBM[k]))
        posed[nm] = X; M.append(X @ IBM[k])
    M = np.stack(M)
    for view in range(NV):
        polys, cols, deps = [], [], []
        for pr in prims:
            Vh = np.c_[pr['P'], np.ones(len(pr['P']))]; Q = np.zeros_like(pr['P'])
            for c in range(4): Q += pr['W'][:, c:c + 1] * np.einsum('nij,nj->ni', M[pr['J'][:, c]], Vh)[:, :3]
            T = pr['T']
            if view == 0: X = Q.copy(); X[:, 0] *= -1
            elif view == 1: X = Q[:, [2, 1, 0]] * [1, 1, -1]
            else: X = Q.copy(); X[:, 2] *= -1
            a, b, c = X[T[:, 0]], X[T[:, 1]], X[T[:, 2]]; nrm = np.cross(b - a, c - a); nrm /= np.linalg.norm(nrm, axis=1, keepdims=True) + 1e-12
            sh = 0.3 + 0.7 * np.clip(np.abs(nrm @ light), 0, 1)
            if pr['tex'] is not None and pr['UV'] is not None:
                uv = pr['UV'][T].mean(1) % 1.0; px = (np.clip(uv, 0, 0.999) * [pr['tex'].shape[1], pr['tex'].shape[0]]).astype(int); base = pr['tex'][px[:, 1], px[:, 0]] * pr['fac']
            else: base = np.tile(pr['fac'], (len(T), 1))
            if pr['C'] is not None: base = base * pr['C'][T].mean(1)
            if pr['metal'] and pr['tex'] is None: sh = 0.5 + 0.8 * np.clip(np.abs(nrm @ light), 0, 1) ** 4
            polys.append(X[T][:, :, :2]); cols.append(np.clip(base * sh[:, None], 0, 1)); deps.append(X[T].mean(1)[:, 2])
        Pp = np.concatenate(polys); Cc = np.concatenate(cols); Dd = np.concatenate(deps); o = np.argsort(Dd)
        ax = axes[view, col]; ax.add_collection(PolyCollection(Pp[o], facecolors=Cc[o], edgecolors='none'))
        cy = sk.pos('spine_03')[1]
        if HEAD:
            hp = sk.pos('Head'); hx = -hp[0] if view == 0 else (hp[2] if view == 1 else hp[0])
            ax.set_xlim(hx - 0.2, hx + 0.2); ax.set_ylim(hp[1] - 0.17, hp[1] + 0.25)
        elif LEGS: ax.set_xlim(-0.6, 0.6); ax.set_ylim(-0.05, 1.15)
        elif TORSO: ax.set_xlim(-0.55, 0.55); ax.set_ylim(cy - 0.75, cy + 0.42)
        else: ax.set_xlim(-0.62, 0.62); ax.set_ylim(cy - 0.75, cy + 0.55)
        ax.set_aspect('equal'); ax.axis('off')
        ax.set_title(f'{pname} ({["front", "side", "back"][view]})', fontsize=9)
plt.tight_layout(); plt.savefig(out, dpi=85)
print('wrote', out)
