# Make a built character smaller to download, without visibly changing it. Last step (after compact).
#   - textures nothing uses are dropped
#   - textures are capped in size: the old sculpt's atlas (only the two sheathed swords use it now)
#     to 512, everything else to the recipe's texture limit (quality: "full" 1024, "phone" 512)
#   - skin weights stored as bytes (0..255, standard glTF) instead of 32-bit numbers
#   - normals as bytes (KHR_mesh_quantization), texture coordinates as 16-bit (standard glTF)
#   - textures as WebP (EXT_texture_webp), about a third smaller than JPEG at the same quality
#   (recipe "compress": false keeps plain JPEG / PNG and 32-bit normals and coordinates)
# usage: optimize.py <toolsdir> <in.glb> <out.glb>
import sys, os, io, numpy as np
from PIL import Image
sys.path.insert(0, sys.argv[1])
from gltf import GLB
from arms import write_glb
from recipe import R

LIMIT = int(os.environ.get('FORGE_TEXLIMIT') or {'full': 1024, 'phone': 512}.get(R.get('quality', 'full'), 1024))
SWORD_LIMIT = 512


def refs(o, out):
    """Every texture index referenced anywhere inside a material (including extensions)."""
    if isinstance(o, dict):
        if isinstance(o.get('index'), int): out.add(o['index'])  # a texture reference
        for v in o.values(): refs(v, out)
    elif isinstance(o, list):
        for v in o: refs(v, out)


def build(src, out):
    g = GLB(src); j = g.json; old = bytes(g.bin)
    # ---- which textures are used, and by what ----
    used_by = {}
    for mi, m in enumerate(j['materials']):
        s = set(); refs(m, s)
        for t in s: used_by.setdefault(t, []).append(m.get('name', ''))
    keep_tex = sorted(used_by)
    tex_map = {o: n for n, o in enumerate(keep_tex)}
    new_textures = [j['textures'][o] for o in keep_tex]
    keep_img = sorted({t['source'] for t in new_textures})
    img_map = {o: n for n, o in enumerate(keep_img)}
    for t in new_textures: t['source'] = img_map[t['source']]

    def remap(o):
        if isinstance(o, dict):
            if isinstance(o.get('index'), int): o['index'] = tex_map[o['index']]
            for v in o.values():
                if isinstance(v, (dict, list)): remap(v)
        elif isinstance(o, list):
            for v in o: remap(v)
    for m in j['materials']: remap(m)
    dropped = len(j['textures']) - len(new_textures)
    j['textures'] = new_textures

    # ---- accessors nothing refers to (left by earlier steps) are dropped ----
    used_acc = set()
    for m in j['meshes']:
        for p in m['primitives']:
            used_acc.update(p['attributes'].values())
            if 'indices' in p: used_acc.add(p['indices'])
            for t in p.get('targets', []): used_acc.update(t.values())
    for s in j.get('skins', []):
        if 'inverseBindMatrices' in s: used_acc.add(s['inverseBindMatrices'])
    for an in j.get('animations', []):
        for sp in an['samplers']: used_acc.update((sp['input'], sp['output']))
    keep_acc = sorted(used_acc); acc_map = {o: n for n, o in enumerate(keep_acc)}
    j['accessors'] = [j['accessors'][o] for o in keep_acc]
    for m in j['meshes']:
        for p in m['primitives']:
            p['attributes'] = {k: acc_map[v] for k, v in p['attributes'].items()}
            if 'indices' in p: p['indices'] = acc_map[p['indices']]
            if 'targets' in p: p['targets'] = [{k: acc_map[v] for k, v in t.items()} for t in p['targets']]
    for s in j.get('skins', []):
        if 'inverseBindMatrices' in s: s['inverseBindMatrices'] = acc_map[s['inverseBindMatrices']]
    for an in j.get('animations', []):
        for sp in an['samplers']: sp['input'] = acc_map[sp['input']]; sp['output'] = acc_map[sp['output']]
    dropped_acc = len(used_acc) and (len(acc_map),)

    # ---- rebuild the buffer: geometry views as they are, images (maybe resized), new weights ----
    binb = bytearray()
    def put(data):
        while len(binb) % 4: binb.append(0)
        off = len(binb); binb.extend(data); return off
    img_views = {im['bufferView'] for im in j['images']}
    # skin weights -> normalized bytes
    wacc = set()
    # (accessor indices below are the new, compacted ones)
    for p in j['meshes'][0]['primitives']:
        a = p['attributes'].get('WEIGHTS_0')
        if a is not None and j['accessors'][a]['componentType'] == 5126: wacc.add(a)
    new_views = []
    view_of = {}
    # only data something still uses: earlier build steps leave replaced copies behind
    used_views = {a['bufferView'] for a in j['accessors'] if 'bufferView' in a}
    for vi, v in enumerate(j['bufferViews']):
        if vi in img_views or vi not in used_views: continue
        data = old[v.get('byteOffset', 0):v.get('byteOffset', 0) + v['byteLength']]
        nv = dict(v); nv['byteOffset'] = put(data); view_of[vi] = len(new_views); new_views.append(nv)
    for a in j['accessors']:
        if 'bufferView' in a: a['bufferView'] = view_of[a['bufferView']]
    for ai in sorted(wacc):
        a = j['accessors'][ai]; v = new_views[a['bufferView']]
        W = np.frombuffer(binb[v['byteOffset']:v['byteOffset'] + a['count'] * 16], np.float32).reshape(-1, 4).astype(float)
        s = W.sum(1, keepdims=True); s[s == 0] = 1; W = W / s
        Q = np.floor(W * 255).astype(int)
        # give the rounding remainder to the largest weights so each vertex sums to exactly 255
        rem = 255 - Q.sum(1)
        order = np.argsort(-(W * 255 - Q), axis=1)
        for k in range(4):
            add = (rem > k).astype(int)
            Q[np.arange(len(Q)), order[:, k]] += add
        Q[W.sum(1) == 0] = 0
        data = Q.astype(np.uint8).tobytes()
        new_views.append({'buffer': 0, 'byteOffset': put(data), 'byteLength': len(data), 'target': 34962})
        a['bufferView'] = len(new_views) - 1; a['componentType'] = 5121; a['normalized'] = True; a.pop('byteOffset', None)
    # ---- normals -> int8 (padded to 4 bytes), UVs in 0..1 -> uint16 ----
    compress = R.get('compress', True)
    q_norm = q_uv = 0
    if compress:
        seen = {}
        for p in j['meshes'][0]['primitives']:
            for key in ('NORMAL', 'TEXCOORD_0'):
                ai = p['attributes'].get(key)
                if ai is None or ai in seen: continue
                a = j['accessors'][ai]
                if a['componentType'] != 5126: continue
                v = new_views[a['bufferView']]; nc = 3 if key == 'NORMAL' else 2
                arr = np.frombuffer(binb[v['byteOffset'] + a.get('byteOffset', 0):v['byteOffset'] + a.get('byteOffset', 0) + a['count'] * nc * 4], np.float32).reshape(-1, nc)
                if key == 'NORMAL':
                    n = arr / (np.linalg.norm(arr, axis=1, keepdims=True) + 1e-12)
                    q = np.zeros((len(n), 4), np.int8); q[:, :3] = np.clip(np.round(n * 127), -127, 127)
                    data = q.tobytes(); view = {'buffer': 0, 'byteOffset': put(data), 'byteLength': len(data), 'byteStride': 4, 'target': 34962}
                    ct = 5120; q_norm += 1
                else:
                    if arr.min() < 0 or arr.max() > 1: continue
                    data = np.round(arr * 65535).astype(np.uint16).tobytes()
                    view = {'buffer': 0, 'byteOffset': put(data), 'byteLength': len(data), 'target': 34962}
                    ct = 5123; q_uv += 1
                new_views.append(view)
                a['bufferView'] = len(new_views) - 1; a['componentType'] = ct; a['normalized'] = True; a.pop('byteOffset', None)
                a.pop('min', None); a.pop('max', None)
                seen[ai] = True
        # bone numbers fit in a byte (65 bones)
        for p in j['meshes'][0]['primitives']:
            ai = p['attributes'].get('JOINTS_0')
            if ai is None or ai in seen: continue
            a = j['accessors'][ai]
            if a['componentType'] != 5123: continue
            v = new_views[a['bufferView']]; off = v['byteOffset'] + a.get('byteOffset', 0)
            arr = np.frombuffer(binb[off:off + a['count'] * 8], np.uint16)
            if arr.max() > 255: continue
            data = arr.astype(np.uint8).tobytes()
            new_views.append({'buffer': 0, 'byteOffset': put(data), 'byteLength': len(data), 'target': 34962})
            a['bufferView'] = len(new_views) - 1; a['componentType'] = 5121; a.pop('byteOffset', None); seen[ai] = True
        if q_norm:
            for k in ('extensionsUsed', 'extensionsRequired'):
                j.setdefault(k, [])
                if 'KHR_mesh_quantization' not in j[k]: j[k].append('KHR_mesh_quantization')
    resized = 0
    for ii in keep_img:
        im = j['images'][ii]; v = j['bufferViews'][im['bufferView']]
        data = old[v.get('byteOffset', 0):v.get('byteOffset', 0) + v['byteLength']]
        users = [n for t, names in used_by.items() if j['textures'][tex_map[t]]['source'] == img_map[ii] for n in names]
        lim = SWORD_LIMIT if all(u in ('', None) for u in users) else LIMIT
        pic = Image.open(io.BytesIO(data))
        if max(pic.size) > lim:
            f = lim / max(pic.size)
            pic = pic.resize((max(1, round(pic.size[0] * f)), max(1, round(pic.size[1] * f))), Image.LANCZOS)
            b = io.BytesIO()
            if im.get('mimeType') == 'image/png': pic.save(b, 'PNG', optimize=True)
            else: pic.convert('RGB').save(b, 'JPEG', quality=88, optimize=True)
            data = b.getvalue(); resized += 1
        if compress and not os.environ.get('FORGE_FAST'):
            b = io.BytesIO()
            has_alpha = pic.mode in ('RGBA', 'LA') or (pic.mode == 'P' and 'transparency' in pic.info)
            pic.convert('RGBA' if has_alpha else 'RGB').save(b, 'WEBP', quality=86, method=4)
            if len(b.getvalue()) < len(data): data = b.getvalue(); im['mimeType'] = 'image/webp'
        new_views.append({'buffer': 0, 'byteOffset': put(data), 'byteLength': len(data)})
        im['bufferView'] = len(new_views) - 1
    j['images'] = [j['images'][o] for o in keep_img]
    webp = False
    for t in j['textures']:
        if j['images'][t['source']].get('mimeType') == 'image/webp':
            t.setdefault('extensions', {})['EXT_texture_webp'] = {'source': t.pop('source')}; webp = True
    if webp:
        for k in ('extensionsUsed', 'extensionsRequired'):
            j.setdefault(k, [])
            if 'EXT_texture_webp' not in j[k]: j[k].append('EXT_texture_webp')
    # final pass: keep only data an accessor or image still points at, packed tightly
    live = {a['bufferView'] for a in j['accessors'] if 'bufferView' in a} | {im['bufferView'] for im in j['images']}
    packed = bytearray(); vmap = {}; final = []
    for vi, v in enumerate(new_views):
        if vi not in live: continue
        while len(packed) % 4: packed.append(0)
        nv = dict(v); nv['byteOffset'] = len(packed); packed.extend(binb[v['byteOffset']:v['byteOffset'] + v['byteLength']])
        vmap[vi] = len(final); final.append(nv)
    for a in j['accessors']:
        if 'bufferView' in a: a['bufferView'] = vmap[a['bufferView']]
    for im in j['images']: im['bufferView'] = vmap[im['bufferView']]
    binb = packed
    j['bufferViews'] = final
    j['buffers'] = [{'byteLength': len(binb)}]
    print(f'optimize: dropped {dropped} unused textures, resized {resized}, {len(wacc)} weight sets, {q_norm} normal sets, {q_uv} uv sets packed; '
          f'{len(old) / 1e6:.2f} -> {len(binb) / 1e6:.2f} MB')
    write_glb(j, binb, out)


if __name__ == '__main__':
    build(sys.argv[2], sys.argv[3])
