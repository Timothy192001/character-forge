# Recolour a built character to the recipe's palette, hair colour and skin.
# Runs after merge.py, before compact.py (compact drops the old, replaced image bytes).
# The builders paint everything in the Fire Samurai's colours; this step moves each material's texture
# (and plain colour) to the recipe's colour while keeping all of its shading, wear, scratches and
# grain: every pixel keeps its brightness relative to the texture's main colour.
# Lacquer textures hold the red lacquer, gold engravings and dark chipped undercoat together, so there
# the red and the gold are moved separately and the dark chips are left alone.
# usage: paint.py <toolsdir> <in.glb> <out.glb>
import sys, io, colorsys, numpy as np
from PIL import Image
sys.path.insert(0, sys.argv[1])
from gltf import GLB
from arms import write_glb
from recipe import R, DEFAULT, hex_rgb

LUMA = np.array([0.299, 0.587, 0.114])


def category(name):
    n = name.lower()
    if 'lacquer' in n: return 'lacquer'
    if 'gold' in n or 'emblem' in n: return 'trim'
    if 'cloth' in n: return 'cloth'
    if 'fabric' in n: return 'fabric'
    if 'leather' in n or 'sole' in n: return 'leather'
    if 'hair' in n or 'brows' in n: return 'hair'
    return None


def target(cat):
    if cat == 'hair':
        if R.get('outfit') == 'makehuman' or R.get('head') == 'makehuman':
            c = R.get('makehuman', {}).get('hair_color') or ''
            return (hex_rgb(c), hex_rgb('#000001')) if c else ((1, 1, 1), (1, 1, 1))
        ref = DEFAULT['hair']['color'] if R['hair']['style'] == 'topknot' else '#000001'
        return hex_rgb(R['hair']['color']), hex_rgb(ref)
    return hex_rgb(R['palette'][cat]), hex_rgb(DEFAULT['palette'][cat])


def move_colour(rgb, ref, tgt, w):
    """Move pixels (weight w 0..1) from around colour ref to around colour tgt, keeping brightness ratios."""
    ref = np.array(ref, float); tgt = np.array(tgt, float)
    lr = max(8.0, ref @ LUMA); lt = max(8.0, tgt @ LUMA)
    ratio = (rgb @ LUMA) / lr
    new = np.clip(tgt[None, None, :] * ratio[..., None] * (lt / lt), 0, 255)
    # very dark targets: keep a little of the texture's contrast visible
    return rgb * (1 - w[..., None]) + new * w[..., None]


def hue_weight(hsv, lo, hi, smin):
    h = hsv[..., 0] * 360; s = hsv[..., 1]
    if lo < 0: inside = (h >= 360 + lo) | (h <= hi)
    else: inside = (h >= lo) & (h <= hi)
    return inside * np.clip((s - smin) / 0.15, 0, 1)


def rgb_to_hsv(rgb):
    r, g, b = [rgb[..., k] / 255 for k in range(3)]
    mx = np.max(rgb, -1) / 255; mn = np.min(rgb, -1) / 255; d = mx - mn + 1e-9
    h = np.where(mx == r, ((g - b) / d) % 6, np.where(mx == g, (b - r) / d + 2, (r - g) / d + 4)) / 6
    s = np.where(mx > 0, (mx - mn) / (mx + 1e-9), 0)
    return np.stack([h, s, mx], -1)


def recolour_image(im, cat):
    a = np.asarray(im.convert('RGBA'), float); rgb = a[..., :3]; alpha = a[..., 3:]
    tgt, ref0 = target(cat)
    if cat == 'lacquer':
        hsv = rgb_to_hsv(rgb)
        wr = hue_weight(hsv, -25, 18, 0.35)
        if tgt == ref0 and target('trim')[0] == target('trim')[1]: return None
        if tgt != ref0:
            ref = np.median(rgb[wr > 0.9], 0) if (wr > 0.9).sum() > 50 else ref0
            rgb = move_colour(rgb, ref, tgt, wr)
        ttrim, rtrim = target('trim')
        wg = hue_weight(hsv, 22, 60, 0.25)
        if ttrim != rtrim and (wg > 0.9).sum() > 20:
            rgb = move_colour(rgb, np.median(rgb[wg > 0.9], 0), ttrim, wg)
    else:
        if tgt == ref0: return None
        mask = alpha[..., 0] > 20
        ref = np.median(rgb[mask], 0) if mask.sum() > 50 else np.array(ref0, float)
        rgb = move_colour(rgb, ref, tgt, np.ones(rgb.shape[:2]))
    return Image.fromarray(np.clip(np.concatenate([rgb, alpha], -1), 0, 255).astype(np.uint8), 'RGBA' if im.mode in ('RGBA', 'LA', 'P') else None).convert(im.mode if im.mode in ('RGB', 'RGBA') else 'RGBA')


def srgb_to_lin(c): c = np.asarray(c, float) / 255; return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)
def lin_to_srgb(c): c = np.clip(np.asarray(c, float), 0, 1); return np.where(c <= 0.0031308, c * 12.92, 1.055 * c ** (1 / 2.4) - 0.055) * 255


def build(src, out):
    g = GLB(src); j = g.json; binb = bytearray(g.bin)
    done = {}
    changed = 0
    for m in j['materials']:
        cat = category(m.get('name', ''))
        if not cat: continue
        pbr = m.setdefault('pbrMetallicRoughness', {})
        tgt, ref0 = target(cat)
        bt = pbr.get('baseColorTexture')
        if bt is None:
            if tgt == ref0 or cat == 'lacquer': continue
            f = pbr.get('baseColorFactor', [1, 1, 1, 1])
            cur = lin_to_srgb(f[:3])
            ratio = (cur @ LUMA) / max(8.0, np.array(ref0, float) @ LUMA)
            new = np.clip(np.array(tgt, float) * ratio, 0, 255)
            pbr['baseColorFactor'] = list(srgb_to_lin(new)) + [f[3] if len(f) > 3 else 1]
            changed += 1; continue
        img_i = j['textures'][bt['index']]['source']
        if img_i in done: continue
        imd = j['images'][img_i]; v = j['bufferViews'][imd['bufferView']]
        off = v.get('byteOffset', 0)
        im = Image.open(io.BytesIO(bytes(binb[off:off + v['byteLength']])))
        res = recolour_image(im, cat)
        done[img_i] = True
        if res is None: continue
        b = io.BytesIO()
        if imd.get('mimeType') == 'image/jpeg' and res.mode == 'RGB': res.save(b, 'JPEG', quality=90); mime = 'image/jpeg'
        else: res.save(b, 'PNG', optimize=True); mime = 'image/png'
        data = b.getvalue()
        while len(binb) % 4: binb.append(0)
        o2 = len(binb); binb.extend(data)
        j['bufferViews'].append({'buffer': 0, 'byteOffset': o2, 'byteLength': len(data)})
        imd['bufferView'] = len(j['bufferViews']) - 1; imd['mimeType'] = mime
        changed += 1
        print(f'  repainted {m.get("name")} ({cat})')
    print(f'paint: {changed} textures / colours changed')
    write_glb(j, binb, out)


if __name__ == '__main__':
    build(sys.argv[2], sys.argv[3])
