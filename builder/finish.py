# Round 6: material finish, so every part of the armour reads as one set.
# Runs after paint.py (colours are final), before compact.py.
#
#   lacquer  - one clearcoat for every plate (arms, legs, torso, gauntlets), and a relief map made
#              from the plate's own texture: scratches and chips sit slightly into the surface, the
#              gold inlay slightly proud of it, plus the faint "orange peel" of real lacquer
#   gold     - relief from its own engraving and wear; roughness kept from the texture
#   leather  - grain (relief, colour and roughness variation) instead of a flat colour
#   fabric   - finer weave relief (twice the resolution) over the existing pattern
#   hands    - skin texture, pores and sheen to match the face; nails a light gloss
# Colours do not change (the recipe palette stays exact); only the surface response does.
# usage: finish.py <toolsdir> <in.glb> <out.glb>
import sys, io, struct, numpy as np
from PIL import Image, ImageFilter
sys.path.insert(0, sys.argv[1])
from gltf import GLB
from arms import write_glb

LACQUER_COAT = {'clearcoatFactor': 0.72, 'clearcoatRoughnessFactor': 0.12}
rng = np.random.default_rng(66)


def to_normal(h, strength):
    dx = (np.roll(h, -1, 1) - np.roll(h, 1, 1)) * 0.5; dy = (np.roll(h, -1, 0) - np.roll(h, 1, 0)) * 0.5
    N = np.stack([-dx * strength, dy * strength, np.ones_like(h)], -1); N /= np.linalg.norm(N, axis=-1, keepdims=True)
    return Image.fromarray(((N * 0.5 + 0.5) * 255).astype(np.uint8))


def noise(size, cell, seed):
    r = np.random.default_rng(seed).random((max(2, size // cell), max(2, size // cell)))
    return np.asarray(Image.fromarray((r * 255).astype(np.uint8)).resize((size, size), Image.BICUBIC), float) / 255


def lacquer_relief(img):
    """Scratches (light lines) and chips (black undercoat) as shallow grooves, gold inlay raised."""
    a = np.asarray(img.convert('RGB'), float) / 255; S = a.shape[0]
    L = a.mean(-1)
    goldish = np.clip((a[..., 1] - a[..., 2]) * 4 + (a[..., 0] - 0.45) * 2, 0, 1) * (a[..., 1] > 0.25)
    dark = np.clip((0.09 - L) * 12, 0, 1)                                     # chipped to the undercoat
    hp = L - np.asarray(Image.fromarray((L * 255).astype(np.uint8)).filter(ImageFilter.GaussianBlur(3)), float) / 255
    scratch = np.clip(hp * 6, 0, 1) * (1 - goldish)                           # thin bright lines
    peel = noise(S, 6, 5) * 0.5 + noise(S, 3, 6) * 0.5                       # orange peel
    h = goldish * 0.8 - dark * 0.9 - scratch * 0.6 + (peel - 0.5) * 0.15
    h = np.asarray(Image.fromarray(np.clip((h + 1) * 127.5, 0, 255).astype(np.uint8)).filter(ImageFilter.GaussianBlur(0.7)), float) / 127.5 - 1
    return to_normal(h, 2.2)


def gold_relief(img):
    a = np.asarray(img.convert('RGB'), float) / 255; L = a.mean(-1)
    hp = L - np.asarray(Image.fromarray((L * 255).astype(np.uint8)).filter(ImageFilter.GaussianBlur(4)), float) / 255
    return to_normal(hp * 2.5, 2.0)


def leather_maps(size=512):
    S = size
    pts = rng.random((900, 2)) * S
    yy, xx = np.mgrid[0:S, 0:S]
    d1 = np.full((S, S), 1e9); d2 = np.full((S, S), 1e9)
    for (px, py) in pts:   # nearest two cell centres (wrapping, so the texture tiles)
        dx = np.abs(xx - px); dx = np.minimum(dx, S - dx); dy = np.abs(yy - py); dy = np.minimum(dy, S - dy)
        d = dx * dx + dy * dy
        sm = d < d1; d2 = np.where(sm, d1, np.minimum(d2, d)); d1 = np.where(sm, d, d1)
    crease = np.clip((np.sqrt(d2) - np.sqrt(d1)) / 3.0, 0, 1)               # 0 in the creases
    h = crease * 0.7 + noise(S, 4, 9) * 0.3
    col = 0.78 + 0.22 * h * (0.85 + 0.3 * noise(S, 32, 10))                  # multiplies the leather colour
    rough = 0.62 + 0.2 * (1 - crease) + 0.08 * noise(S, 16, 11)
    color = Image.fromarray(np.clip(np.stack([col] * 3, -1) * 255, 0, 255).astype(np.uint8))
    mr = Image.fromarray(np.stack([np.full((S, S), 255.0), np.clip(rough, 0, 1) * 255, np.zeros((S, S))], -1).astype(np.uint8))
    return color, mr, to_normal(h, 3.0), float(col.mean())


def weave_detail(size=512):
    S = size; yy, xx = np.mgrid[0:S, 0:S] / S
    k = 48
    warp = np.sin(xx * k * np.pi * 2) * 0.5 + 0.5; weft = np.sin(yy * k * np.pi * 2) * 0.5 + 0.5
    over = (np.floor(xx * k) + np.floor(yy * k)) % 2
    h = np.where(over > 0, warp, weft) * 0.7 + noise(S, 2, 12) * 0.3           # threads + fibres
    return to_normal(h, 2.5)


def skin_maps(size=512):
    """Tiling skin for the hands: gentle tone variation (multiplies the hand colour) and pores."""
    S = size
    tone = 0.9 + 0.1 * (noise(S, 64, 20) * 0.6 + noise(S, 16, 21) * 0.4)
    red = 1 + 0.04 * (noise(S, 48, 22) - 0.5)
    col = np.stack([tone * red, tone, tone * (2 - red)], -1)
    pores = np.zeros((S, S)); n = S * S // 70
    pores[rng.integers(0, S, n), rng.integers(0, S, n)] = -1
    pores = np.asarray(Image.fromarray(((pores + 1) * 127.5).astype(np.uint8)).filter(ImageFilter.GaussianBlur(0.8)), float) / 127.5 - 1
    h = pores * 0.4 + (noise(S, 6, 23) - 0.5) * 0.3 + (noise(S, 24, 24) - 0.5) * 0.2
    color = Image.fromarray(np.clip(col * 255, 0, 255).astype(np.uint8))
    return color, to_normal(h, 2.0), float(tone.mean())


def rigid_swords(j, binb):
    """The two sheathed swords (the old sculpt's, unnamed material) were skinned partly to the thighs,
    so in wide stances they bent and the scabbard cut through the belly. Steel does not bend: bind
    them to the pelvis only."""
    skin = j['skins'][0]; names = [j['nodes'][n].get('name') for n in skin['joints']]
    if 'pelvis' not in names: return
    pi = names.index('pelvis')
    size = {5121: 1, 5123: 2, 5125: 4, 5126: 4}; fmt = {5121: 'B', 5123: 'H', 5125: 'I', 5126: 'f'}
    for p in j['meshes'][0]['primitives']:
        m = j['materials'][p['material']] if 'material' in p else {}
        if m.get('name'): continue
        a = p['attributes']
        if 'JOINTS_0' not in a: continue
        for key, val in (('JOINTS_0', pi), ('WEIGHTS_0', None)):
            acc = j['accessors'][a[key]]; v = j['bufferViews'][acc['bufferView']]
            ct = acc['componentType']; cs = size[ct]; stride = v.get('byteStride', cs * 4)
            base = v.get('byteOffset', 0) + acc.get('byteOffset', 0)
            if val is None:   # weight 1 in the first slot, in whatever encoding the file uses
                one = {5121: 255, 5123: 65535, 5126: 1.0}[ct] if acc.get('normalized') or ct == 5126 else 1
                vals = (one, 0, 0, 0)
            else: vals = (val, 0, 0, 0)
            chunk = struct.pack('<4' + fmt[ct], *vals)
            for i in range(acc['count']):
                o = base + i * stride; binb[o:o + cs * 4] = chunk
        print('  swords bound rigidly to the pelvis:', j['accessors'][a['POSITION']]['count'], 'vertices')


def build(src, out):
    g = GLB(src); j = g.json; binb = bytearray(g.bin)
    j.setdefault('samplers', [])
    j['samplers'].append({'magFilter': 9729, 'minFilter': 9987, 'wrapS': 10497, 'wrapT': 10497}); samp = len(j['samplers']) - 1

    def image_of(ti):
        im = j['images'][j['textures'][ti]['source']]; v = j['bufferViews'][im['bufferView']]
        return Image.open(io.BytesIO(bytes(binb[v.get('byteOffset', 0):v.get('byteOffset', 0) + v['byteLength']])))

    def tex(im, png=True):
        b = io.BytesIO()
        if png: im.save(b, 'PNG', optimize=True); mime = 'image/png'
        else: im.convert('RGB').save(b, 'JPEG', quality=90); mime = 'image/jpeg'
        data = b.getvalue()
        while len(binb) % 4: binb.append(0)
        off = len(binb); binb.extend(data); j['bufferViews'].append({'buffer': 0, 'byteOffset': off, 'byteLength': len(data)})
        j['images'].append({'bufferView': len(j['bufferViews']) - 1, 'mimeType': mime})
        j['textures'].append({'source': len(j['images']) - 1, 'sampler': samp}); return len(j['textures']) - 1

    used = set()
    for p in j['meshes'][0]['primitives']:
        if 'material' in p: used.add(p['material'])
    cache = {}
    leather_tex = None; weave_tex = None; skin_tex = None
    done = []
    for mi, m in enumerate(j['materials']):
        if mi not in used: continue
        name = m.get('name') or ''
        pbr = m.setdefault('pbrMetallicRoughness', {})
        if 'lacquer' in name and 'baseColorTexture' in pbr:
            ti = pbr['baseColorTexture']['index']
            if ti not in cache: cache[ti] = tex(lacquer_relief(image_of(ti)))
            m['normalTexture'] = {'index': cache[ti], 'scale': 0.55}
            m.setdefault('extensions', {})['KHR_materials_clearcoat'] = dict(LACQUER_COAT)
            # The gloss is the clear coat's job. Under it the red pigment is satin; left glossy as well,
            # the two highlights stacked and the red read as pink copper in the game's sunlight.
            mr = pbr.get('metallicRoughnessTexture')
            if mr:
                key = ('mr', mr['index'])
                if key not in cache:
                    a = np.asarray(image_of(mr['index']).convert('RGB'), float) / 255
                    paint = a[..., 2] < 0.5
                    a[..., 1] = np.where(paint, np.maximum(a[..., 1], 0.55), a[..., 1])
                    cache[key] = tex(Image.fromarray((a * 255).astype(np.uint8)))
                pbr['metallicRoughnessTexture'] = {'index': cache[key]}
            done.append(name)
        elif ('gold' in name or 'emblem' in name) and 'baseColorTexture' in pbr:
            ti = pbr['baseColorTexture']['index']
            if ti not in cache: cache[ti] = tex(gold_relief(image_of(ti)))
            m['normalTexture'] = {'index': cache[ti], 'scale': 0.6}
            done.append(name)
        elif 'leather' in name or 'sole' in name:
            if leather_tex is None:
                c, mr, n, mean = leather_maps()
                leather_tex = (tex(c, png=False), tex(mr), tex(n), mean)
            c_i, mr_i, n_i, mean = leather_tex
            f = pbr.get('baseColorFactor', [1, 1, 1, 1])
            pbr['baseColorFactor'] = [min(1.0, v / mean) for v in f[:3]] + [f[3] if len(f) > 3 else 1]
            pbr['baseColorTexture'] = {'index': c_i}; pbr['metallicRoughnessTexture'] = {'index': mr_i}
            pbr['roughnessFactor'] = 1.0; pbr['metallicFactor'] = 0.0
            m['normalTexture'] = {'index': n_i, 'scale': 0.7}
            done.append(name)
        elif ('fabric' in name or 'cloth' in name) and 'normalTexture' in m:
            if weave_tex is None: weave_tex = tex(weave_detail())
            m['normalTexture'] = {'index': weave_tex, 'scale': 0.8}
            pbr['roughnessFactor'] = 0.9
            m.setdefault('extensions', {})['KHR_materials_sheen'] = {'sheenColorFactor': [0.08, 0.07, 0.07], 'sheenRoughnessFactor': 0.6}
            done.append(name)
        elif name == 'fire_hand_skin':
            if skin_tex is None:
                c, n, mean = skin_maps(); skin_tex = (tex(c, png=False), tex(n), mean)
            c_i, n_i, mean = skin_tex
            f = pbr.get('baseColorFactor', [1, 1, 1, 1])
            pbr['baseColorFactor'] = [min(1.0, v / mean) for v in f[:3]] + [1]
            pbr['baseColorTexture'] = {'index': c_i}; pbr['roughnessFactor'] = 0.52; pbr['metallicFactor'] = 0
            m['normalTexture'] = {'index': n_i, 'scale': 0.5}
            m.setdefault('extensions', {})['KHR_materials_sheen'] = {'sheenColorFactor': [0.32, 0.1, 0.08], 'sheenRoughnessFactor': 0.55}
            done.append(name)
        elif name.endswith('face_skin') and 'normalTexture' in m:
            # pores read as sandpaper at close range in the game; soften to match the hands
            m['normalTexture']['scale'] = round(m['normalTexture'].get('scale', 1.0) * 0.6, 3)
            done.append(name)
        elif name == 'fire_hand_nail':
            m.setdefault('extensions', {})['KHR_materials_clearcoat'] = {'clearcoatFactor': 0.35, 'clearcoatRoughnessFactor': 0.25}
            done.append(name)
    rigid_swords(j, binb)
    for k in ('KHR_materials_clearcoat', 'KHR_materials_sheen'):
        j.setdefault('extensionsUsed', [])
        if k not in j['extensionsUsed'] and any(k in (mm.get('extensions') or {}) for mm in j['materials']): j['extensionsUsed'].append(k)
    print('finish:', ', '.join(done))
    write_glb(j, binb, out)


if __name__ == '__main__':
    build(sys.argv[2], sys.argv[3])
