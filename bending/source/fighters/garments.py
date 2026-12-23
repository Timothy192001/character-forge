"""The wardrobe: what a fighter wears, as parts for the game file.

    parts, materials = garments.build(body, recipe)               body: body.fit_body(recipe), recipe: an entry of recipes.json
    hidden = garments.covered(body, recipe)                       skin that no pose ever shows

The clothes themselves are cut and draped by garments_sew.py and kept in cache/<name>.npz, in the design pose and with their final
bones and weights. Here they are carried to the rest pose of the skeleton, dyed, shaded and given their materials. This needs
numpy and Pillow only. If the cache is missing, or the recipe's "wear" or the body changed since, they are sewn anew first, which
needs a C compiler and most of a minute. It does not notice changes in the code of the garments: run garments_sew.py after those.
"""
import hashlib
import json
import os

import numpy as np

import materials
from body import unpose
from parts import Part

HERE = os.path.dirname(os.path.abspath(__file__))
CACHE = os.path.join(HERE, 'cache')
# what a piece is mostly made of (else cloth); the rest of it gets a longer name
OWN = {'Boots': 'leather', 'Bracers': 'leather', 'ShoulderGuard': 'leather', 'Pouches': 'leather', 'Belt': 'trim',
       'Strap': 'trim', 'Pendant': 'metal', 'Plates': 'metal', 'Pockets': 'under', 'Cuirass': 'armour', 'Tassets': 'armour',
       'Greaves': 'armour', 'Cape': 'wrap', 'Headband': 'wrap', 'Mask': 'armour', 'ChestWrap': 'wrap', 'Beads': 'leather', 'Armband': 'trim',
       'Vest': 'guard'}
KINDS = {'coat': 'cloth', 'under': 'cloth', 'wrap': 'cloth', 'leather': 'leather', 'metal': 'metal', 'guard': 'leather',
         'trim': 'cloth', 'armour': 'metal'}


def fingerprint(body, recipe):
    """Changes when the clothes have to be sewn anew: another body or another cut. The face does not matter, only the skull behind
    it."""
    text = json.dumps(recipe['outfit']['wear'], sort_keys=True)
    shape = body.design[~body.regions['head'] | (body.design[:, 2] < body.landmarks['ear_l'][2])]
    return hashlib.sha1(text.encode() + np.round(shape, 4).astype(np.float32).tobytes()).hexdigest()[:16]


def load(body, recipe):
    path = os.path.join(CACHE, body.name + '.npz')
    mark = fingerprint(body, recipe)
    if not os.path.exists(path) or str(np.load(path)['mark']) != mark:
        import garments_sew
        garments_sew.make(body, recipe, mark)
    return np.load(path)


def covered(body, recipe):
    """(13380,) bool: skin points that stay under the clothes in every pose."""
    return load(body, recipe)['covered'].astype(bool)


def build(body, recipe):
    """The clothes of a fighter: (list of Part, {name: Material})."""
    z, look = load(body, recipe), recipe['outfit']['look']
    pieces = [piece | {a: z[f'{k}{a}'] for a in ('p', 't', 'uv', 'n', 'open', 'low', 'rim', 'joints', 'weights')}
              for k, piece in enumerate(json.loads(str(z['info'])))]
    return assemble(body, pieces, look)


def assemble(body, pieces, look, made=None):
    """Finished pieces (as in the cache) -> (list of Part in the rest pose, {name: Material}). made: the materials, if they are there already."""
    table, tiles = made or materials.table(look)
    groups = {}
    for piece in pieces:
        groups.setdefault((piece['name'], piece['material']), []).append(piece)
    parts = []
    for (name, material), pieces in groups.items():
        k, tris = 0, []
        for q in pieces:
            tris.append(q['t'].astype(int) + k)
            k += len(q['p'])
        whole = {a: np.concatenate([q[a] for q in pieces]) for a in ('p', 'n', 'open', 'low', 'rim', 'joints', 'weights')}
        w = whole['weights'] / 65535.
        p, n = unpose(whole['p'].astype(float), whole['joints'], w, body.design_world, whole['n'] / 32767.)
        colour = np.concatenate([dye(q, look, table[material]) for q in pieces])
        strap = material == 'trim' and pieces[0]['strip'] in ('belt', 'strap')
        woven = material == 'guard' and look.get('guard', '')[0] == 'cordura'       # a vest of cloth, no plate
        extra = {'metal': 'Buckles', 'trim': 'Straps' if strap else 'Trim'}.get(material, '')
        if material == OWN.get(name, material) and (material != 'trim' or strap):
            extra = ''
        parts.append(Part(name + extra, p, np.concatenate(tris), whole['joints'], w, material,
                          np.concatenate([materials.place(q, tiles) for q in pieces]),
                          n, colour, kind='leather' if strap else 'cloth' if woven else KINDS[material]))
    used = {p.material for p in parts}
    return parts, {k: m for k, m in table.items() if k in used}


def dye(piece, look, material):
    """Vertex colours: darker in the folds, worn and lighter along the edges, dusty near the ground, never quite even."""
    p, light = piece['p'].astype(float), piece['open'] / 255.
    depth = {'metal': .55, 'leather': .8}.get(piece['material'], 1.)
    fold = np.clip((light - .10) / .62, 0, 1) ** .85
    fold = 1 - depth * (1 - (.50 + .50 * fold))
    cloud = 1 + .05 * np.sin(p[:, 0] * 23 + 4 * np.sin(p[:, 1] * 11)) * np.sin(p[:, 1] * 17 + 3 * np.sin(p[:, 2] * 19))
    c = np.repeat((materials.SHADE * fold * cloud)[:, None], 3, 1)
    if piece['material'] != 'metal':
        c *= 1 + (.20 * piece['rim'] / 255.)[:, None]
    base = whole = np.maximum(np.array(material.base[:3]), .02)
    tints = look.get('tints', {})
    tint = tints.get(f"{piece['name']}:{piece['material']}", tints.get(piece['name']))
    if look.get('panels') and piece['material'] in ('coat', 'under', 'wrap'):
        tint = tint or look[piece['material']][1]
    if tint and piece['material'] in ('coat', 'under', 'wrap'):   # another colour of the same cloth
        tint = materials.linear(tint) / materials.GREY / materials.SHADE
        c *= tint / base
        base = np.maximum(tint, .02)
    if piece['material'] == 'trim':
        base = np.maximum(materials.linear(look['leather'] if piece['strip'] in ('belt', 'strap') else look['trim']['cloth']),
                          .03)
    dust = materials.linear(look.get('dust', '#7a6a54')) / base * (.35 + .65 * fold)[:, None] * materials.SHADE
    if look.get('layers'):                                        # colours far apart in one material: the dust is worked out from that
        dust = materials.linear(look.get('dust', '#7a6a54')) / np.maximum(whole, .005) * (.35 + .65 * fold)[:, None] * materials.SHADE
    patches = .75 + .5 * np.sin(p[:, :1] * 31 + p[:, 2:] * 27) * np.sin(p[:, 1:2] * 43)
    k = (piece['low'] / 255.)[:, None] * look.get('dusty', .35) * patches
    c = c + (np.minimum(dust, 1) - c) * np.clip(k, 0, 1)
    if piece.get('shade') is not None:                            # places that are dark in any light: the mouth of a mask
        c *= piece['shade'][:, None]
    if piece.get('dark'):
        c *= piece['dark']
    return np.clip(c, 0, 1)
