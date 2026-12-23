"""The hairstyles of hair_styles.py for every fighter.

python3 bending/source/fighters/build_hair.py [stone earth water fire air]                 (no names: all five)

The result is bending/hair/<fighter>_hair.glb: the same 65 + 13 bones as the fighters and one or two meshes for each style. The mesh says which
it is: extras.style ('locs'), and `loose` where it is hidden under a raised hood. hair.json has a line for every fighter.
"""
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor

for _v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS'):
    os.environ.setdefault(_v, '1')
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import body as human                                              # noqa: E402
import drape                                                      # noqa: E402,F401
import hair_styles                                                # noqa: E402
import recipes as book                                            # noqa: E402
import rig                                                        # noqa: E402
from parts import write_fighter                                   # noqa: E402

OUT = os.path.join(rig.ROOT, 'bending', 'hair')
TRIANGLES, BYTES = 11000, 5e6                                     # what one style, and what one file may cost


def make(who):
    t0, recipe = time.time(), book.everyone()[who]
    body = human.fit_body({**recipe, 'name': who})
    parts, count = [], {}
    for style in hair_styles.STYLES:
        mine = hair_styles.make(body, style, recipe['hair'].get('seed', 1), recipe['skin'].get('recede', 0.))
        for q in mine:
            q.more = dict(style=style, **({'loose': True} if q.name == 'HairLoose' else {}))
            q.name = f'{style.capitalize()}_{q.name}'
        parts += mine
        count[style] = sum(len(q.tris) for q in mine)
    os.makedirs(OUT, exist_ok=True)
    path = os.path.join(OUT, f'{who}_hair.glb')
    size = write_fighter(path, parts, {'hair': hair_styles.material(recipe['hair'].get('seed', 1))}, body.scale, dict(title=f'Hair for {who.capitalize()}', of=who), who + '_hair')
    return who, dict(file=f'hair/{who}_hair.glb', scale=body.scale, triangles=size['triangles'], materials=size['materials'], bytes=os.path.getsize(path),
                     styles=count), time.time() - t0


def main(names):
    names = names or list(book.load())
    path = os.path.join(OUT, 'hair.json')
    table = json.load(open(path)) if os.path.exists(path) else {}
    with ProcessPoolExecutor(min(len(names), os.cpu_count() or 1, 4)) as pool:
        for who, entry, seconds in pool.map(make, names):
            table[who] = entry
            most = max(entry['styles'].values())
            print(f"{who}: {len(entry['styles'])} styles, at most {most} triangles, {entry['bytes'] / 1e6:.2f} MB, {seconds:.0f} s"
                  + '   TOO MUCH' * (most > TRIANGLES or entry['bytes'] > BYTES), flush=True)
    with open(path, 'w') as f:
        f.write('{\n' + ',\n'.join(f'  {json.dumps(k)}: {json.dumps(table[k])}' for k in book.load() if k in table) + '\n}\n')


if __name__ == '__main__':
    main(sys.argv[1:])
