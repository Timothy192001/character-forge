"""Put the fighters together, from the repository alone and with one command:

python3 bending/source/fighters/build_fighters.py [stone earth water fire air]        (no names: all five)

recipes.json says who they are. Body, skin, eyes and hair come from the modules in this folder, the clothes from garments.py. The
result is bending/fighters/<name>.glb, ready for any glTF reader, and one line per fighter in bending/fighters/fighters.json.
Needs numpy and Pillow; about a minute per fighter, a few seconds if only the clothes changed.
"""
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import body as human                                              # noqa: E402
import garments                                                   # noqa: E402
import hair                                                       # noqa: E402
import head                                                       # noqa: E402
import rig                                                        # noqa: E402
import skin                                                       # noqa: E402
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
    pieces.insert(0, skin.build(person, recipe['skin'], covered, draped, int(np.clip(TRIANGLES - rest, 6000, 8600))))
    parts = [p for some, _ in pieces for p in some]
    table = {k: m for _, some in pieces for k, m in some.items()}
    up = lambda p: round(float(p[1] + rig.SOLE) * person.scale, 4)
    entry = dict(title=recipe['title'], element=recipe['element'], file=f'fighters/{name}.glb', scale=person.scale,
                 height=up(person.rest_landmarks['crown']),
                 eye_height=up((person.rest_landmarks['eye_l'] + person.rest_landmarks['eye_r']) / 2))
    size = write_fighter(os.path.join(OUT, f'{name}.glb'), parts, table, person.scale,
                         {k: entry[k] for k in ('title', 'element', 'height', 'eye_height')}, name)
    entry |= dict(triangles=size['triangles'], materials=size['materials'], parts=[p.name for p in parts],
                  bytes=os.path.getsize(os.path.join(OUT, f'{name}.glb')))
    return entry


def main(names):
    with open(os.path.join(human.HERE, 'recipes.json')) as f:
        recipes = json.load(f)
    os.makedirs(OUT, exist_ok=True)
    for name in names or recipes:
        t = time.time()
        entry = make(name, recipes[name])
        path = os.path.join(OUT, 'fighters.json')
        table = json.load(open(path))['fighters'] if os.path.exists(path) else {}
        table[name] = entry
        with open(path, 'w') as f:
            rows = [f'    {json.dumps(n)}: {json.dumps(table[n])}' for n in recipes if n in table]
            f.write('{\n  "fighters": {\n' + ',\n'.join(rows) + '\n  }\n}\n')
        print(f"{name}: {entry['triangles']} triangles, {entry['materials']} materials, {entry['bytes']
                / 1e6:.2f} MB, {entry['height']} m, {time.time() - t:.0f} s"
              + '   TOO MUCH' * (entry['triangles'] > TRIANGLES or entry['materials'] > MATERIALS or entry['bytes'] > BYTES))


if __name__ == '__main__':
    main(sys.argv[1:])
