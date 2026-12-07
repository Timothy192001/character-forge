# Fire Samurai, round 3 (part 2): remove the helmet and give him a face and hair.
# Runs after torso.py (see build_fire.sh). The head, eyes, eyebrows and hair come from Quaternius'
# Universal Base Characters (CC0, Standard version, "Superhero" male), which uses the same skeleton
# bone names as the game's animations. Each part is carried from that skeleton's bind pose onto THIS
# skeleton's bind pose bone by bone (M = our bind * their inverse bind), keeps its skin weights
# (remapped by bone name), and is added as extra skinned primitives. The old helmet, mask and horns
# (everything weighted mainly to the Head or neck bones) are removed. No bone is added or moved.
#
# usage: head.py <toolsdir> <in.glb> <out.glb> <UBC folder> [hair] [beard 0|1] [skin light|dark]
import sys, os, io, json, base64, math, numpy as np
from PIL import Image
sys.path.insert(0, sys.argv[1])
from gltf import GLB, world_mats
from arms import write_glb

# Hair colour (linear multiplier on the grey hair texture).
HAIR_TINT = [0.11, 0.06, 0.035]  # dark brown (Tim chose it)
CT = {5126: np.float32, 5125: np.uint32, 5123: np.uint16, 5121: np.uint8}
NC = {'SCALAR': 1, 'VEC2': 2, 'VEC3': 3, 'VEC4': 4, 'MAT4': 16}


class GLTF:
    """Minimal .gltf (+ external .bin) reader."""
    def __init__(self, path):
        self.dir = os.path.dirname(path); self.json = json.load(open(path))
        self.bufs = [open(os.path.join(self.dir, b['uri']), 'rb').read() for b in self.json['buffers']]
    def acc(self, i):
        a = self.json['accessors'][i]; v = self.json['bufferViews'][a['bufferView']]
        dt = np.dtype(CT[a['componentType']]); n = NC[a['type']]
        off = v.get('byteOffset', 0) + a.get('byteOffset', 0); stride = v.get('byteStride', 0) or dt.itemsize * n
        raw = np.frombuffer(self.bufs[v['buffer']], np.uint8, count=stride * (a['count'] - 1) + dt.itemsize * n, offset=off)
        out = np.lib.stride_tricks.as_strided(raw, (a['count'], dt.itemsize * n), (stride, 1)).copy().view(dt).reshape(a['count'], n)
        if a.get('normalized'): out = out.astype(np.float32) / np.iinfo(dt).max
        return out
    def image_path(self, img_index):
        return os.path.join(self.dir, self.json['images'][img_index]['uri'])


def find_tex(folder, names):
    for root, _, files in os.walk(folder):
        for n in names:
            if n in files: return os.path.join(root, n)
    return None


def carry(src, mesh_index, our_ibm_inv, our_idx, keep_fn=None):
    """Read one skinned mesh of `src`, move its vertices from their bind pose onto ours, remap joints."""
    j = src.json; skin = j['skins'][0]
    their_ibm = src.acc(skin['inverseBindMatrices']).reshape(-1, 4, 4).transpose(0, 2, 1)
    names = [j['nodes'][x]['name'] for x in skin['joints']]
    M = np.stack([our_ibm_inv[our_idx[n]] @ their_ibm[k] if n in our_idx else np.eye(4) for k, n in enumerate(names)])
    remap = np.array([our_idx.get(n, our_idx['Head']) for n in names])
    out = []
    for p in j['meshes'][mesh_index]['primitives']:
        a = p['attributes']
        P = src.acc(a['POSITION']).astype(float); N = src.acc(a['NORMAL']).astype(float)
        UV = src.acc(a['TEXCOORD_0']).astype(float); Jn = src.acc(a['JOINTS_0']).astype(int); W = src.acc(a['WEIGHTS_0']).astype(float)
        T = src.acc(p['indices']).astype(np.int64).reshape(-1, 3)
        if keep_fn is not None:
            keepv = keep_fn(Jn, W, names)
            T = T[keepv[T].all(1)]
            used = np.unique(T); re = -np.ones(len(P), np.int64); re[used] = np.arange(len(used))
            P, N, UV, Jn, W, T = P[used], N[used], UV[used], Jn[used], W[used], re[T]
        Ph = np.c_[P, np.ones(len(P))]; P2 = np.zeros((len(P), 3)); N2 = np.zeros((len(P), 3))
        for c in range(4):
            Mc = M[Jn[:, c]]
            P2 += W[:, c:c + 1] * np.einsum('nij,nj->ni', Mc, Ph)[:, :3]
            N2 += W[:, c:c + 1] * np.einsum('nij,nj->ni', Mc[:, :3, :3], N)
        N2 /= np.linalg.norm(N2, axis=1, keepdims=True) + 1e-12
        out.append(dict(P=P2, N=N2, UV=UV, J=remap[Jn], W=W, T=T, mat=j['materials'][p['material']]['name']))
    return out


def build(src_path, out, ubc, hair='Hair_Buns', beard=False, skin_tone='light'):
    g = GLB(src_path); j = g.json; nodes = j['nodes']
    skin = j['skins'][0]; joints = skin['joints']
    our_names = [nodes[x]['name'] for x in joints]
    our_idx = {n: k for k, n in enumerate(our_names)}
    our_ibm = g.acc(skin['inverseBindMatrices']).reshape(-1, 4, 4).transpose(0, 2, 1)
    our_ibm_inv = np.linalg.inv(our_ibm)
    mesh = j['meshes'][0]; prim = mesh['primitives'][0]
    J = g.acc(prim['attributes']['JOINTS_0']).astype(int); Wt = g.acc(prim['attributes']['WEIGHTS_0']).astype(float)
    T = g.acc(prim['indices']).astype(np.int64).reshape(-1, 3)
    dom = np.array([our_names[d] for d in J[np.arange(len(J)), Wt.argmax(1)]])
    old_head = np.isin(dom, ['Head', 'neck_01'])
    # helmet pieces weighted to other bones (crest, plume, neck guard) all sit above the collar
    Vb = g.acc(prim['attributes']['POSITION']).astype(float)
    rem = old_head[T].all(1) | (Vb[T][:, :, 1] > 1.50).all(1)
    print('body triangles', len(T), '-> kept', (~rem).sum(), '(removed', rem.sum(), 'helmet / mask / horn triangles)')

    base = os.path.join(ubc, 'Base Characters', 'Godot - UE')
    from recipe import R as RCP
    female = RCP.get('body', 'male') == 'female'
    sex = 'Female' if female else 'Male'
    body = GLTF(os.path.join(base, f'Superhero_{sex}_FullBody.gltf'))
    hair_dir = os.path.join(ubc, 'Hairstyles', 'Rigged to Head Bone', 'glTF (Godot -Unreal)')
    # head + neck of the body mesh: vertices mostly on Head / neck_01 (the collar hides the cut)
    def head_keep(Jn, W, names):
        hn = np.isin(np.array(names), ['Head', 'neck_01'])
        return (W * hn[Jn]).sum(1) > 0.45
    parts = []
    bm = [i for i, m in enumerate(body.json['meshes']) if body.json['materials'][m['primitives'][0]['material']]['name'].startswith('MI_Superhero')][0]
    for p in carry(body, bm, our_ibm_inv, our_idx, head_keep): p['kind'] = 'skin'; parts.append(p)
    for i, m in enumerate(body.json['meshes']):
        mn = body.json['materials'][m['primitives'][0]['material']]['name']
        if mn == 'MI_Eyes':
            for p in carry(body, i, our_ibm_inv, our_idx): p['kind'] = 'eyes'; parts.append(p)
        elif mn.startswith('MI_Hair'):  # eyebrows
            for p in carry(body, i, our_ibm_inv, our_idx): p['kind'] = 'brows'; parts.append(p)
    for hn in [hair] + (['Hair_Beard'] if beard else []):
        if not hn: continue
        hg = GLTF(os.path.join(hair_dir, hn + '.gltf'))
        for p in carry(hg, 0, our_ibm_inv, our_idx): p['kind'] = 'hair'; parts.append(p)
    for p in parts: print(f"  {p['kind']}: {len(p['P'])} vertices, {len(p['T'])} triangles")

    # ---- textures: crop the body atlas to the head's UV area, shrink everything for the phone ----
    texd = os.path.join(ubc, 'Base Characters', 'Textures')
    if female:
        skin_col = find_tex(ubc, ['T_Superhero_Female_Light_BaseColor.png']) if skin_tone == 'light' else find_tex(ubc, ['T_Superhero_Female_Dark_BaseColor.png'])
    else:
        skin_col = find_tex(ubc, ['T_Superhero_Male_Ligh.png', 'T_Superhero_Male_Light.png']) if skin_tone == 'light' else find_tex(ubc, ['T_Superhero_Male_Dark.png'])
    skin_nrm = find_tex(base, [f'T_Superhero_{sex}_Normal.png']); skin_rgh = find_tex(base, [f'T_Superhero_{sex}_Roughness.png'])
    sk_parts = [p for p in parts if p['kind'] == 'skin']
    uv_all = np.concatenate([p['UV'] for p in sk_parts])
    u0, v0 = np.clip(uv_all.min(0) - 0.01, 0, 1); u1, v1 = np.clip(uv_all.max(0) + 0.01, 0, 1)
    def crop(path, size, mode='RGB'):
        im = Image.open(path).convert(mode); W_, H_ = im.size
        return im.crop((int(u0 * W_), int(v0 * H_), int(math.ceil(u1 * W_)), int(math.ceil(v1 * H_)))).resize((size, size), Image.LANCZOS)
    for p in sk_parts: p['UV'] = (p['UV'] - [u0, v0]) / [u1 - u0, v1 - v0]
    face_col = crop(skin_col, 1024); face_nrm = crop(skin_nrm, 1024)
    rgh = crop(skin_rgh, 512, 'L'); mr = Image.merge('RGB', (Image.new('L', rgh.size, 255), rgh, Image.new('L', rgh.size, 0)))
    eye_col = Image.open(find_tex(base, ['T_Eye_Brown.png'])).convert('RGB').resize((256, 256), Image.LANCZOS)
    hair_tex = '2' if hair in ('Hair_Buns', 'Hair_Long', 'Hair_BuzzedFemale') else '1'
    # each hair mesh says which texture it uses; read it from its own file
    hcol = {}
    for hn in [hair] + (['Hair_Beard'] if beard else []) + ['__brows']:
        if hn == '__brows': hcol[hn] = find_tex(base, ['T_Hair_2_BaseColor.png' if female else 'T_Hair_1_BaseColor.png']); continue
        hg = json.load(open(os.path.join(hair_dir, hn + '.gltf')))
        nm = [im.get('name', '') for im in hg.get('images', [])]
        hcol[hn] = find_tex(ubc, [n if n.endswith('.png') else n + '.png' for n in nm if 'Base' in n] or ['T_Hair_1_BaseColor.png'])

    # median face colour, to match the Round 1 hands to the face
    fa = np.asarray(face_col).reshape(-1, 3); fa = fa[fa.sum(1) > 120]
    tone = np.median(fa, 0)
    print('face skin tone (sRGB)', tone.round())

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
    def tex(im, fmt='JPEG', q=88):
        b = io.BytesIO()
        if fmt == 'JPEG': im.convert('RGB').save(b, 'JPEG', quality=q, optimize=True); mime = 'image/jpeg'
        else: im.save(b, 'PNG', optimize=True); mime = 'image/png'
        data = b.getvalue()
        while len(binb) % 4: binb.append(0)
        off = len(binb); binb.extend(data); j['bufferViews'].append({'buffer': 0, 'byteOffset': off, 'byteLength': len(data)})
        j['images'].append({'bufferView': len(j['bufferViews']) - 1, 'mimeType': mime})
        j['textures'].append({'source': len(j['images']) - 1, 'sampler': 0}); return len(j['textures']) - 1
    prim['indices'] = add(T[~rem].astype(np.uint16).ravel(), 'SCALAR', 5123, 34963)
    t_face, t_fn, t_fmr, t_eye = tex(face_col), tex(face_nrm, q=92), tex(mr, q=92), tex(eye_col)
    def hair_tex_index(path):
        im = Image.open(path)
        im = im.resize((512, 512), Image.LANCZOS)
        return tex(im, 'PNG' if im.mode in ('RGBA', 'LA') else 'JPEG')
    hair_tex_idx = {k: hair_tex_index(v) for k, v in hcol.items() if v}
    mats = {
        'skin': {'name': 'fire_face_skin', 'pbrMetallicRoughness': {'baseColorTexture': {'index': t_face}, 'metallicRoughnessTexture': {'index': t_fmr}, 'metallicFactor': 0, 'roughnessFactor': 1},
                 'normalTexture': {'index': t_fn}},
        'eyes': {'name': 'fire_eyes', 'pbrMetallicRoughness': {'baseColorTexture': {'index': t_eye}, 'metallicFactor': 0, 'roughnessFactor': 0.15}},
    }
    for key, part in enumerate(parts):
        kind = part['kind']
        if kind in ('hair', 'brows'):
            src = hair if kind == 'hair' else '__brows'
            # The pack's hair textures are grey (its paid version tints them in a shader): tint here.
            m = {'name': f'fire_{kind}', 'pbrMetallicRoughness': {'metallicFactor': 0, 'roughnessFactor': 0.55, 'baseColorFactor': HAIR_TINT + [1]},
                 'doubleSided': True}
            ti = hair_tex_idx.get(src)
            if ti is not None: m['pbrMetallicRoughness']['baseColorTexture'] = {'index': ti}
        else:
            m = mats[kind]
        j['materials'].append(m)
        attrs = {'POSITION': add(part['P'].astype(np.float32), 'VEC3', 5126, 34962, mm=True), 'NORMAL': add(part['N'].astype(np.float32), 'VEC3', 5126, 34962),
                 'TEXCOORD_0': add(part['UV'].astype(np.float32), 'VEC2', 5126, 34962),
                 'JOINTS_0': add(part['J'].astype(np.uint8), 'VEC4', 5121, 34962), 'WEIGHTS_0': add(part['W'].astype(np.float32), 'VEC4', 5126, 34962)}
        mesh['primitives'].append({'attributes': attrs, 'indices': add(part['T'].astype(np.uint16).ravel(), 'SCALAR', 5123, 34963), 'material': len(j['materials']) - 1})
    # match the Round 1 hands to the face's skin tone
    lin = ((tone / 255 + 0.055) / 1.055) ** 2.4
    for m in j['materials']:
        if m.get('name') == 'fire_hand_skin': m['pbrMetallicRoughness']['baseColorFactor'] = list(lin) + [1]
    write_glb(j, binb, out)


if __name__ == '__main__':
    a = sys.argv
    build(a[2], a[3], a[4], a[5] if len(a) > 5 else 'Hair_Buns', (a[6] == '1') if len(a) > 6 else False, a[7] if len(a) > 7 else 'light')
