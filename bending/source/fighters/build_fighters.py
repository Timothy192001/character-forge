"""Put the fighters together, from the repository alone and with one command:

python3 bending/source/fighters/build_fighters.py [stone earth water fire air ...]    (no names: all five; `battlegear`, `warrior` ...:
all of them in that outfit)

recipes.json says who they are, battlegear.json, samurai.json, warrior.json ... what they wear instead of the robe (stone_battlegear,
water_samurai ...; recipes.OUTFITS has them all). Body, skin, eyes and hair come from the modules in this folder, the clothes from garments.py. The
result is bending/fighters/<name>.glb, ready for any glTF reader, and one line per fighter in bending/fighters/fighters.json.
Needs numpy and Pillow; about a minute per fighter, a few seconds if only the clothes changed.
"""
import copy
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import body as human                                              # noqa: E402
import drape                                                      # noqa: E402
import garments                                                   # noqa: E402
import hair                                                       # noqa: E402
import head                                                       # noqa: E402
import recipes as book                                            # noqa: E402
import rig                                                        # noqa: E402
import skin                                                       # noqa: E402
import skin_body                                                  # noqa: E402
from parts import Material, Part, write_fighter                   # noqa: E402

OUT = os.path.join(rig.ROOT, 'bending', 'fighters')
TRIANGLES, MATERIALS, BYTES = 45000, 10, 8e6                        # what one fighter may cost a game


def suit(person):
    """A plain dark suit over everything but head and hands, for a fighter who has no clothes yet."""
    f = human.skin_faces()[0]
    f = np.delete(f, skin.layout()[0], axis=0)
    tris = np.concatenate([f[:, [0, 1, 2]], f[:, [0, 2, 3]]])
    tris = tris[[len(set(t)) == 3 for t in tris]]
    return [Part('Suit', person.points + .002 * person.normals, tris, person.joints, person.weights, 'suit',
                 normals=person.normals)], {
        'suit': Material(base=(.03, .03, .035, 1), roughness=.9)}


def tucked(person, covered, clothes, bare=False):
    """The same person with the skin under the clothes a little deeper than it really is: raised arms lift the collarbones more
    than the cloth that lies on them, and skin would come through. What is in sight stays, and so does the neck inside a hood."""
    use, piece, _ = skin.layout()
    use = use[np.isin(piece, (skin.NECK, skin.WRIST))]
    near = np.unique(human.skin_faces()[0][np.r_[use, skin_body.layout()[0]] if bare else use])
    p, n = person.design[near], person.design_normals[near]
    middles = lambda q, t: ((q[t[:, k]] + q[t[:, k - 1]]) / 2 for k in range(3))
    cloth = np.concatenate([x for q, t, *_ in clothes for x in (q, q[t].mean(1), *middles(q, t))])
    cloth = cloth[((cloth > p.min(0) - .03) & (cloth < p.max(0) + .03)).all(1)]
    under = covered.astype(float)
    for a in range(0, len(near), 64):
        way = cloth - p[a:a + 64, None]
        high = np.einsum('ijk,ik->ij', way, n[a:a + 64])
        under[near[a:a + 64]] = ((high > -.003) & (high < .03) & ((way ** 2).sum(2) - high ** 2 < .012 ** 2)).any(1)
    weight = lambda *bones: np.where(np.isin(person.joints, [human.N[b] for b in bones]), person.weights, 0).sum(1)
    trunk = weight('spine_02', 'spine_03', 'clavicle_l', 'clavicle_r', 'upperarm_l', 'upperarm_r')
    deep = .012 * trunk + .004 * weight('lowerarm_l', 'lowerarm_r')
    deep *= human.step((human.smooth(under[:, None], 4)[:, 0] - .6) / .4)
    person = copy.copy(person)
    person.points = person.points - deep[:, None] * person.normals
    return person


def lighter(table):
    """The same materials with smaller pictures: with seven outfits for each fighter every megabyte counts. The face stays as it is."""
    from PIL import Image
    for name, m in table.items():
        if name in ('eyes', 'hair'):
            continue
        most = 2048 if name.startswith('skin') else 1024 if name in ('trim', 'armour') else 704
        for k in ('color', 'normal', 'orm'):
            im = getattr(m, k)
            if im is None:
                continue
            im = Image.open(im) if isinstance(im, (str, os.PathLike)) else Image.fromarray(im) if isinstance(im, np.ndarray) else im
            n = min(most // 2 if k == 'orm' and name.startswith('skin') else most, im.width)
            setattr(m, k, im.convert('RGB').resize((n, n), Image.LANCZOS) if n < im.width else im)
        m.quality, m.relief = (88 if name == 'skin' else 84), 86


def shadowed(person, parts, strength):
    """The shadow of a deep hood on the face, as vertex colours, so that it is there in any light: darkest under the brim and beside
    the cheeks, lighter toward the chin."""
    eye, chin, ear = (person.landmarks[k] for k in ('eye_l', 'chin', 'ear_l'))
    neck = person.design_world[human.N['neck_01'], :3, 3]
    for p in parts:
        at = human.pose(p.points, p.joints, p.weights, person.design_world)
        mine = np.where(np.isin(p.joints, [human.N['Head'], human.N['neck_01']]), p.weights, 0).sum(1)
        up = human.step((at[:, 1] - chin[1] + .02) / (eye[1] + .03 - chin[1]))
        aside = np.clip(np.abs(at[:, 0]) / ear[0], 0, 1) ** 2
        if p.name.startswith(('Tunic', 'Coat')):                   # their collars stand in the hood
            mine = human.step((.11 - np.hypot(at[:, 0], at[:, 2] - neck[2])) / .02) * human.step((at[:, 1] - neck[1] + .03) / .04)
        dark = strength * mine * np.clip(.66 + .26 * up + .25 * aside, 0, 1)
        colour = np.ones((len(at), 3)) if p.color is None else np.array(p.color)[:, :3]
        p.color = colour * (1 - dark[:, None] * [.94, .97, 1.])


def make(name, recipe):
    person = human.fit_body({**recipe, 'name': name})
    if 'outfit' in recipe:
        clothes, materials = garments.build(person, recipe)
        covered = garments.covered(person, recipe)
    else:
        (clothes, materials), covered = suit(person), None
    draped = [(human.pose(p.points, p.joints, p.weights, person.design_world), p.tris, p.joints, p.weights) for p in clothes]
    pieces = [head.build(person, recipe['eyes']), hair.build(person, recipe['hair'], recipe['skin'], [d[:2] for d in draped]),
              (clothes, materials)]
    rest = sum(len(p.tris) for some, _ in pieces for p in some)
    inner = person if covered is None else tucked(person, covered, draped, recipe.get('bare'))
    if recipe.get('bare'):
        bare_arms = 'outfit' in recipe and recipe['outfit']['wear'].get('tunic', {}).get('reach', 1) < .2
        shirt = next((d for p, d in zip(clothes, draped) if p.name == 'Tunic'), None) if bare_arms else None
        pieces.insert(0, skin_body.build(inner, recipe['skin'], covered, draped, shirt=shirt))
        rest += len(pieces[0][0][0].tris)
    pieces.insert(0, skin.build(inner, recipe['skin'], covered, draped, int(np.clip(TRIANGLES - rest, 5500, 8600)),
                                hood=any(p.name.startswith('Hood') for p in clothes)))
    if recipe.get('hooded'):
        shadowed(person, [p for some, _ in pieces for p in some if p.name in ('Skin', 'Eyes', 'Mouth', 'Hair', 'Brows', 'Lashes', 'Tunic', 'TunicTrim',
                                                                       'Coat', 'CoatTrim')], recipe['hooded'])
    parts = [drape.loosen(p) for some, _ in pieces for p in some]
    table = {k: m for _, some in pieces for k, m in some.items()}
    if recipe.get('light'):
        lighter(table)
    if 'armour' in table:                                         # the most pictures of all: the pores are packed a little tighter
        table['skin'].relief = 88
    up = lambda p: round(float(p[1] + rig.SOLE) * person.scale, 4)
    entry = dict(title=recipe['title'], element=recipe['element'], file=f'fighters/{name}.glb', scale=person.scale,
                 height=up(person.rest_landmarks['crown']),
                 eye_height=up((person.rest_landmarks['eye_l'] + person.rest_landmarks['eye_r']) / 2))
    size = write_fighter(os.path.join(OUT, f'{name}.glb'), parts, table, person.scale,
                         {k: entry[k] for k in ('title', 'element', 'height', 'eye_height')}, name)
    if 'of' in recipe:
        entry = {'of': recipe['of'], **entry}
    entry |= dict(triangles=size['triangles'], materials=size['materials'], parts=[p.name for p in parts],
                  bytes=os.path.getsize(os.path.join(OUT, f'{name}.glb')))
    return entry


def timed(name, recipe):
    t = time.time()
    return name, make(name, recipe), time.time() - t


def main(names):
    recipes, others = book.everyone(), book.outfits()
    names = [n for name in names or [k for k in recipes if k not in others]
             for n in ([k for k in others if k.endswith('_' + name)] if name in book.OUTFITS else [name])]
    os.makedirs(OUT, exist_ok=True)
    # each fighter for himself, side by side; the table is written here alone
    with ProcessPoolExecutor(min(len(names), os.cpu_count() or 1, 4)) as pool:
        for name, entry, seconds in pool.map(timed, names, [recipes[n] for n in names]):
            path = os.path.join(OUT, 'fighters.json')
            table = json.load(open(path)) if os.path.exists(path) else {}
            table.setdefault('outfits' if name in others else 'fighters', {})[name] = entry
            with open(path, 'w') as f:
                parts = [f'  "{k}": {{\n' + ',\n'.join(f'    {json.dumps(n)}: {json.dumps(table[k][n])}' for n in recipes if n in table[k])
                         + '\n  }' for k in ('fighters', 'outfits') if table.get(k)]
                f.write('{\n' + ',\n'.join(parts) + '\n}\n')
            print(f"{name}: {entry['triangles']} triangles, {entry['materials']} materials, {entry['bytes'] / 1e6:.2f} MB, "
                  f"{entry['height']} m, {seconds:.0f} s"
                  + '   TOO MUCH' * (entry['triangles'] > TRIANGLES or entry['materials'] > MATERIALS or entry['bytes'] > BYTES), flush=True)

if __name__ == '__main__':
    main(sys.argv[1:])
