# Rewrite a GLB keeping only bufferViews/accessors that are still referenced (drops dead bytes).
import sys, json, struct
sys.path.insert(0, sys.argv[1]); from gltf import GLB
g = GLB(sys.argv[2]); j = g.json
# Safety: no zero-length normals. One lights to NaN ("not a number"), and the bloom effect smears that
# pixel into big black boxes. Rebuild each from its neighbouring triangles (or point it up).
import numpy as np
g.bin = bytearray(g.bin); fixed = 0
for m in j.get('meshes', []):
    for p in m['primitives']:
        if 'NORMAL' not in p['attributes'] or 'indices' not in p: continue
        na = j['accessors'][p['attributes']['NORMAL']]; nv = j['bufferViews'][na['bufferView']]
        if na.get('componentType') != 5126 or nv.get('byteStride', 12) != 12: continue
        noff = nv.get('byteOffset', 0) + na.get('byteOffset', 0)
        N = np.frombuffer(g.bin, np.float32, na['count'] * 3, noff).reshape(-1, 3).copy()
        bad = np.where(~(np.linalg.norm(N, axis=1) > 0.5))[0]
        if len(bad) == 0: continue
        P = np.asarray(g.acc(p['attributes']['POSITION']), float); T = np.asarray(g.acc(p['indices']), np.int64).reshape(-1, 3)
        fn = np.cross(P[T[:, 1]] - P[T[:, 0]], P[T[:, 2]] - P[T[:, 0]])
        acc = np.zeros_like(P)
        for k in range(3): np.add.at(acc, T[:, k], fn)
        for i in bad:
            v = acc[i]
            if not np.linalg.norm(v) > 1e-12:   # isolated: borrow the nearest good vertex's normal
                good = np.where(np.linalg.norm(N, axis=1) > 0.5)[0]
                v = N[good[np.argmin(np.linalg.norm(P[good] - P[i], axis=1))]] if len(good) else np.array([0, 1.0, 0])
            N[i] = v / np.linalg.norm(v)
        g.bin[noff:noff + N.nbytes] = N.astype(np.float32).tobytes(); fixed += len(bad)
if fixed: print('fixed', fixed, 'zero normals')
used_acc = set()
def walk(o):
    if isinstance(o, dict):
        for k, v in o.items():
            if k in ('input', 'output', 'indices', 'inverseBindMatrices') and isinstance(v, int): used_acc.add(v)
            elif k == 'attributes': used_acc.update(v.values())
            else: walk(v)
    elif isinstance(o, list):
        for v in o: walk(v)
for key in ('meshes', 'skins', 'animations'): walk(j.get(key, []))
used_bv = {j['accessors'][a]['bufferView'] for a in used_acc}
for im in j.get('images', []):
    if 'bufferView' in im: used_bv.add(im['bufferView'])
bvmap = {}; out = bytearray(); bvs = []
for i in sorted(used_bv):
    bv = dict(j['bufferViews'][i]); data = g.bin[bv.get('byteOffset', 0): bv.get('byteOffset', 0) + bv['byteLength']]
    bv['byteOffset'] = len(out); out.extend(data)
    while len(out) % 4: out.append(0)
    bvmap[i] = len(bvs); bvs.append(bv)
accmap = {}; accs = []
for i in sorted(used_acc):
    a = dict(j['accessors'][i]); a['bufferView'] = bvmap[a['bufferView']]; accmap[i] = len(accs); accs.append(a)
def fix(o):
    if isinstance(o, dict):
        for k, v in list(o.items()):
            if k in ('input', 'output', 'indices', 'inverseBindMatrices') and isinstance(v, int): o[k] = accmap[v]
            elif k == 'attributes': o[k] = {kk: accmap[vv] for kk, vv in v.items()}
            else: fix(v)
    elif isinstance(o, list):
        for v in o: fix(v)
for key in ('meshes', 'skins', 'animations'): fix(j.get(key, []))
for im in j.get('images', []):
    if 'bufferView' in im: im['bufferView'] = bvmap[im['bufferView']]
j['bufferViews'] = bvs; j['accessors'] = accs; j['buffers'] = [{'byteLength': len(out)}]
js = json.dumps(j, separators=(',', ':')).encode()
while len(js) % 4: js += b' '
open(sys.argv[3], 'wb').write(struct.pack('<III', 0x46546C67, 2, 28 + len(js) + len(out)) + struct.pack('<II', len(js), 0x4E4F534A) + js + struct.pack('<II', len(out), 0x004E4942) + bytes(out))
print(sys.argv[3], 28 + len(js) + len(out))
