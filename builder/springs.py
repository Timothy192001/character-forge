# Spring bones for hanging hair (ponytails, long hair, braids): adds a short chain of extra bones
# under the Head and moves the hanging part of the hair onto them, so the game can let it swing
# (runtime/src/springs.ts simulates every bone whose name starts with "spring_").
# The animations don't know these bones, so nothing else changes. Short hair is left alone.
# Runs on the finished model, before optimize.py.
# usage: springs.py <toolsdir> <in.glb> <out.glb>
import sys, math, numpy as np
sys.path.insert(0, sys.argv[1])
from gltf import GLB, world_mats
from arms import write_glb
from mh_body import mat_to_quat


def build(src, out):
    g = GLB(src); j = g.json; nodes = j['nodes']
    skin = j['skins'][0]; joints = skin['joints']; names = [nodes[n]['name'] for n in joints]
    if any(n.startswith('spring_') for n in names) or 'Head' not in names:
        write_glb(j, bytearray(g.bin), out); return
    W, parent = world_mats(g)
    hi = names.index('Head'); head_node = joints[hi]; Hw = W[head_node]
    mesh = j['meshes'][0]
    hair = [p for p in mesh['primitives'] if 'material' in p and 'hair' in j['materials'][p['material']].get('name', '')]
    skin_p = [p for p in mesh['primitives'] if 'material' in p and j['materials'][p['material']].get('name') in ('fire_face_skin', 'mh_skin')]
    if not hair or not skin_p:
        print('springs: no hair'); write_glb(j, bytearray(g.bin), out); return
    S = np.concatenate([np.asarray(g.acc(p['attributes']['POSITION']), float) for p in skin_p])
    Hp = Hw[:3, 3]
    head_pts = S[S[:, 1] > Hp[1] - 0.02]
    c = np.array([0.0, Hp[1] + 0.09, float(np.median(head_pts[:, 2]))])
    skull_r = float(np.percentile(np.linalg.norm(head_pts - c, axis=1), 90))
    P = np.concatenate([np.asarray(g.acc(p['attributes']['POSITION']), float) for p in hair])
    # hanging hair: below the back of the skull, behind the ears
    behind = P[:, 2] < c[2] - 0.02
    hang = behind & (P[:, 1] < c[1] - 0.03)
    if hang.sum() < 30 or (c[1] - P[hang, 1].min()) < 0.10:
        print('springs: hair too short for springs'); write_glb(j, bytearray(g.bin), out); return
    low = P[hang]
    root = np.array([0.0, c[1] - 0.04, c[2] - skull_r * 0.85])
    tip = low[np.argmin(low[:, 1])]; tip = np.array([np.median(low[:, 0]), tip[1], np.median(low[low[:, 1] < tip[1] + 0.05, 2])])
    NB = 3
    pts = [root + (tip - root) * (k / NB) for k in range(NB + 1)]
    print(f'springs: hair chain {np.linalg.norm(tip - root):.2f} m, {NB} bones')
    # ---- new nodes: spring_hair_1..3 (+ an end point) under the Head ----
    new_idx = []; Wb = []
    parent_node, parent_w = head_node, Hw
    for k in range(NB + 1):
        nm = f'spring_hair_{k + 1}' if k < NB else 'spring_hair_end'
        local = np.linalg.inv(parent_w) @ np.r_[np.c_[np.eye(3), pts[k]], [[0, 0, 0, 1]]]
        R = local[:3, :3]; s3 = np.linalg.norm(R, axis=0)
        nodes.append({'name': nm, 'translation': local[:3, 3].tolist(), 'rotation': mat_to_quat(R / s3).tolist(), 'scale': s3.tolist()})
        ni = len(nodes) - 1
        nodes[parent_node].setdefault('children', []).append(ni)
        parent_w = parent_w @ local; parent_node = ni
        new_idx.append(ni); Wb.append(parent_w)
    joints.extend(new_idx); new_names = [nodes[n]['name'] for n in new_idx]
    # inverse bind matrices for the new joints
    ibm = np.asarray(g.acc(skin['inverseBindMatrices']), np.float32).reshape(-1, 16)
    extra = np.array([np.linalg.inv(m).T.reshape(16) for m in Wb], np.float32)
    binb = bytearray(g.bin)
    def add(arr, typ, comp, target=None):
        arr = np.ascontiguousarray(arr)
        while len(binb) % 4: binb.append(0)
        off = len(binb); binb.extend(arr.tobytes())
        v = {'buffer': 0, 'byteOffset': off, 'byteLength': arr.nbytes}
        if target: v['target'] = target
        j['bufferViews'].append(v)
        j['accessors'].append({'bufferView': len(j['bufferViews']) - 1, 'componentType': comp, 'count': int(arr.shape[0]), 'type': typ}); return len(j['accessors']) - 1
    skin['inverseBindMatrices'] = add(np.concatenate([ibm, extra]), 'MAT4', 5126)
    base = len(names)
    # ---- reweight the hair: along the chain, blended from the Head into the springs ----
    axis = tip - root; L = np.linalg.norm(axis); ax = axis / L
    for p in hair:
        Q = np.asarray(g.acc(p['attributes']['POSITION']), float)
        Jt = np.asarray(g.acc(p['attributes']['JOINTS_0']), int); Wt = np.asarray(g.acc(p['attributes']['WEIGHTS_0']), float)
        t = ((Q - root) @ ax) / L                                     # 0 at the nape .. 1 at the tip
        behind = Q[:, 2] < c[2] - 0.01
        k = np.clip(t, 0, 0.999) * NB
        b0 = np.floor(k).astype(int); f = k - b0
        on = behind & (t > -0.05)
        blend = np.clip((t + 0.05) / 0.15, 0, 1) * on                 # fade in below the nape
        Jn = np.zeros((len(Q), 4), np.uint8); Wn = np.zeros((len(Q), 4), np.float32)
        Jn[:, 0] = hi; Wn[:, 0] = 1 - blend
        Jn[:, 1] = base + b0; Wn[:, 1] = blend * (1 - f)
        Jn[:, 2] = base + np.minimum(b0 + 1, NB - 1); Wn[:, 2] = blend * f
        Wn /= Wn.sum(1, keepdims=True)
        p['attributes']['JOINTS_0'] = add(Jn, 'VEC4', 5121, 34962)
        p['attributes']['WEIGHTS_0'] = add(Wn, 'VEC4', 5126, 34962)
    j.setdefault('asset', {}).setdefault('extras', {})['springs'] = {'hair': {'radius': skull_r, 'center': c.tolist()}}
    write_glb(j, binb, out)


if __name__ == '__main__':
    build(sys.argv[2], sys.argv[3])
