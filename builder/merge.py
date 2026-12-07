# Last step of build_fire.sh: fewer draw calls. Parts that look the same (all the worn gold, all
# the leather, the woven fabric, the arm and leg lacquer, which share textures) are merged into one
# primitive each, so a Fire captain or soldier is drawn in ~15 pieces instead of ~25. Unused data
# left over from the earlier steps is dropped by compact.py afterwards.
# usage: merge.py <toolsdir> <in.glb> <out.glb>
import sys, json, numpy as np
sys.path.insert(0, sys.argv[1])
from gltf import GLB
from arms import write_glb

# merged name -> the material names it absorbs (the first one's material is kept)
GROUPS = {
    'fire_gold': ['fire_arm_gold', 'fire_leg_gold', 'fire_torso_gold', 'fire_gauntlet_gold'],
    'fire_leather': ['fire_arm_leather', 'fire_leg_leather', 'fire_torso_leather', 'fire_gauntlet_leather'],
    'fire_fabric': ['fire_arm_fabric', 'fire_leg_fabric', 'fire_torso_fabric'],
    'fire_limb_lacquer': ['fire_arm_lacquer', 'fire_leg_lacquer'],
}
ATTRS = ['POSITION', 'NORMAL', 'TEXCOORD_0', 'JOINTS_0', 'WEIGHTS_0']

g = GLB(sys.argv[2]); j = g.json; mesh = j['meshes'][0]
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

by_name = {}
for i, p in enumerate(mesh['primitives']):
    by_name.setdefault(j['materials'][p['material']].get('name', ''), []).append(i)
drop = set(); new_prims = []
for gname, members in GROUPS.items():
    idx = [i for m in members for i in by_name.get(m, [])]
    if len(idx) < 2: continue
    keep_mat = mesh['primitives'][idx[0]]['material']
    j['materials'][keep_mat]['name'] = gname
    if any(j['materials'][mesh['primitives'][i]['material']].get('doubleSided') for i in idx): j['materials'][keep_mat]['doubleSided'] = True
    data = {a: [] for a in ATTRS}; tris = []; base = 0
    for i in idx:
        p = mesh['primitives'][i]
        cnt = None
        for a in ATTRS:
            arr = g.acc(p['attributes'][a])
            if a in ('JOINTS_0',): arr = arr.astype(np.uint8)
            elif a != 'JOINTS_0': arr = arr.astype(np.float32)
            data[a].append(arr); cnt = len(arr)
        tris.append(g.acc(p['indices']).astype(np.int64).ravel() + base); base += cnt
        drop.add(i)
    T = np.concatenate(tris)
    attrs = {
        'POSITION': add(np.concatenate(data['POSITION']), 'VEC3', 5126, 34962, mm=True),
        'NORMAL': add(np.concatenate(data['NORMAL']), 'VEC3', 5126, 34962),
        'TEXCOORD_0': add(np.concatenate(data['TEXCOORD_0']), 'VEC2', 5126, 34962),
        'JOINTS_0': add(np.concatenate(data['JOINTS_0']), 'VEC4', 5121, 34962),
        'WEIGHTS_0': add(np.concatenate(data['WEIGHTS_0']), 'VEC4', 5126, 34962),
    }
    comp = 5123 if base < 65536 else 5125
    new_prims.append({'attributes': attrs, 'indices': add(T.astype(np.uint16 if comp == 5123 else np.uint32), 'SCALAR', comp, 34963), 'material': keep_mat})
    print(f'{gname}: merged {len(idx)} parts, {base} vertices, {len(T) // 3} triangles')
before = len(mesh['primitives'])
mesh['primitives'] = [p for i, p in enumerate(mesh['primitives']) if i not in drop] + new_prims
print('primitives', before, '->', len(mesh['primitives']))
write_glb(j, binb, sys.argv[3])
