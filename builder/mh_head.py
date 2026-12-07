# A MakeHuman head (face, eyes, eyebrows, eyelashes, hair) on the armoured samurai.
# Used instead of head.py + face.py when the recipe says "head": "makehuman".
#
# The MakeHuman body is shaped from the recipe's "makehuman" settings (gender, age, weight, skin,
# eyes, eyebrows, hair...) and fitted to our skeleton in its own pose (mh_body.make). Its head and neck
# are then carried bone by bone into the samurai's standard pose: each point moves with the bones it
# is weighted to, from where those bones sit on the MakeHuman body to where they sit on the samurai.
# The old helmet is removed exactly as head.py does; the armour collar hides the neck cut.
# usage: mh_head.py <toolsdir> <in.glb> <out.glb>
import sys, io, os, numpy as np
from PIL import Image
sys.path.insert(0, sys.argv[1])
from gltf import GLB
from arms import write_glb
from recipe import R
from mh_body import make, SYS, skin_detail_normal, SKIN_SHEEN, normal_png


def build(src, out):
    mh = dict(R.get('makehuman', {}))
    M = make(src, mh, with_clothes=False)
    names, idx = M['names'], M['idx']
    Tb = np.array([M['bind_std'][n] @ np.linalg.inv(M['bind_mh'][n]) for n in names])   # MakeHuman pose -> samurai pose

    g = GLB(src); j = g.json; nodes = j['nodes']
    mesh = j['meshes'][0]; prim = mesh['primitives'][0]
    joints = j['skins'][0]['joints']; our_names = [nodes[x]['name'] for x in joints]
    assert our_names == names
    # ---- remove the old helmet, mask and horns (as head.py) ----
    J = g.acc(prim['attributes']['JOINTS_0']).astype(int); Wt = g.acc(prim['attributes']['WEIGHTS_0']).astype(float)
    T = g.acc(prim['indices']).astype(np.int64).reshape(-1, 3)
    Vb = g.acc(prim['attributes']['POSITION']).astype(float)
    dom = np.array([our_names[d] for d in J[np.arange(len(J)), Wt.argmax(1)]])
    old_head = np.isin(dom, ['Head', 'neck_01'])
    rem = old_head[T].all(1) | (Vb[T][:, :, 1] > 1.50).all(1)
    print('removed', rem.sum(), 'helmet / mask / horn triangles')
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

    def tex(im, png=False, size=1024):
        im = im.copy(); im.thumbnail((size, size), Image.LANCZOS)
        b = io.BytesIO()
        if png: im.save(b, 'PNG', optimize=True); mime = 'image/png'
        else: im.convert('RGB').save(b, 'JPEG', quality=90, optimize=True); mime = 'image/jpeg'
        data = b.getvalue()
        while len(binb) % 4: binb.append(0)
        off = len(binb); binb.extend(data); j['bufferViews'].append({'buffer': 0, 'byteOffset': off, 'byteLength': len(data)})
        j['images'].append({'bufferView': len(j['bufferViews']) - 1, 'mimeType': mime})
        j['textures'].append({'source': len(j['images']) - 1, 'sampler': 0}); return len(j['textures']) - 1

    prim['indices'] = add(T[~rem].astype(np.uint16).ravel(), 'SCALAR', 5123, 34963)
    head_bones = [idx['Head'], idx['neck_01']]
    tone = None
    for p in M['parts']:
        W = p['W'] / (p['W'].sum(1, keepdims=True) + 1e-12)
        P, UV, Tr = p['P'], p['UV'].astype(float), p['T']
        if p['name'] == 'mh_skin':
            keep = W[:, head_bones].sum(1) > 0.45
            tk = keep[Tr].all(1)
            used = np.unique(Tr[tk]); remap = -np.ones(len(P), int); remap[used] = np.arange(len(used))
            P, W, UV, Tr = P[used], W[used], UV[used], remap[Tr[tk]]
        # carry into the samurai's pose: blend each bone's MakeHuman -> samurai transform by the weights
        Ph = np.c_[P, np.ones(len(P))]
        Q = np.einsum('vb,bij,vj->vi', W, Tb, Ph)[:, :3]
        fn = np.cross(Q[Tr[:, 1]] - Q[Tr[:, 0]], Q[Tr[:, 2]] - Q[Tr[:, 0]])
        N = np.zeros_like(Q)
        for c in range(3): np.add.at(N, Tr[:, c], fn)
        N /= np.linalg.norm(N, axis=1, keepdims=True) + 1e-12
        top = np.argsort(-W, axis=1)[:, :4]
        Wq = np.take_along_axis(W, top, 1); Wq /= Wq.sum(1, keepdims=True) + 1e-12
        if p['name'] == 'mh_skin':
            skin_name = mh.get('skin') or ('young_caucasian_male' if M['macro']['gender'] >= 0.5 else 'young_caucasian_female')
            sd = os.path.join(SYS, 'skins', skin_name)
            dif = [f for f in os.listdir(sd) if f.endswith('.png') and 'diffuse' in f.lower()] or [f for f in os.listdir(sd) if f.endswith('.png')]
            im = Image.open(os.path.join(sd, dif[0])).convert('RGB'); Wi, Hi = im.size
            u0, v0 = np.clip(UV.min(0) - 0.01, 0, 1); u1, v1 = np.clip(UV.max(0) + 0.01, 0, 1)
            crop = im.crop((int(u0 * Wi), int((1 - v1) * Hi), int(np.ceil(u1 * Wi)), int(np.ceil((1 - v0) * Hi))))
            UV = (UV - [u0, v0]) / [u1 - u0, v1 - v0]
            a = np.asarray(crop.resize((256, 256))).reshape(-1, 3); a = a[a.sum(1) > 150]
            tone = np.median(a, 0)
            mat = {'name': 'fire_face_skin', 'pbrMetallicRoughness': {'baseColorTexture': {'index': tex(crop, size=1024)}, 'metallicFactor': 0, 'roughnessFactor': 0.55},
                   'normalTexture': {'index': tex(skin_detail_normal(crop), size=1024), 'scale': 0.6}, 'extensions': dict(SKIN_SHEEN)}
        elif p['name'] == 'fire_eyes':
            eye = os.path.join(SYS, 'eyes', 'materials', mh.get('eye_color', 'brown') + '_eye.png')
            mat = {'name': 'fire_eyes', 'pbrMetallicRoughness': {'baseColorTexture': {'index': tex(Image.open(eye), size=256)}, 'metallicFactor': 0, 'roughnessFactor': 0.15}}
        else:
            pngs = [f for f in os.listdir(p['dir']) if f.endswith('.png') and 'normal' not in f and '_ao' not in f]
            pngs.sort(key=lambda f: 'diffuse' not in f)
            mat = {'name': p['name'], 'pbrMetallicRoughness': {'baseColorTexture': {'index': tex(Image.open(os.path.join(p['dir'], pngs[0])), png=True, size=512)}, 'metallicFactor': 0, 'roughnessFactor': 0.6},
                   'alphaMode': 'MASK', 'alphaCutoff': 0.4, 'doubleSided': True}
            nm = normal_png(p['dir'])
            if nm and p['name'] == 'fire_hair':
                mat['normalTexture'] = {'index': tex(Image.open(nm).convert('RGB'), size=512)}
                mat['extensions'] = {'KHR_materials_sheen': {'sheenColorFactor': [0.25, 0.22, 0.2], 'sheenRoughnessFactor': 0.35}}
        j['materials'].append(mat)
        UVg = UV.astype(np.float32).copy(); UVg[:, 1] = 1 - UVg[:, 1]
        attrs = {'POSITION': add(Q.astype(np.float32), 'VEC3', 5126, 34962, mm=True), 'NORMAL': add(N.astype(np.float32), 'VEC3', 5126, 34962),
                 'TEXCOORD_0': add(UVg, 'VEC2', 5126, 34962), 'JOINTS_0': add(top.astype(np.uint8), 'VEC4', 5121, 34962),
                 'WEIGHTS_0': add(Wq.astype(np.float32), 'VEC4', 5126, 34962)}
        mesh['primitives'].append({'attributes': attrs, 'indices': add(Tr.astype(np.uint16).ravel(), 'SCALAR', 5123, 34963), 'material': len(j['materials']) - 1})
        print(f"  {p['name']}: {len(Q)} vertices, {len(Tr)} triangles")
    # hands match the face
    if tone is not None:
        lin = ((tone / 255 + 0.055) / 1.055) ** 2.4
        for m in j['materials']:
            if m.get('name') == 'fire_hand_skin': m['pbrMetallicRoughness']['baseColorFactor'] = list(map(float, lin)) + [1]
    j.setdefault('extensionsUsed', [])
    if 'KHR_materials_sheen' not in j['extensionsUsed']: j['extensionsUsed'].append('KHR_materials_sheen')
    write_glb(j, binb, out)


if __name__ == '__main__':
    build(sys.argv[2], sys.argv[3])
