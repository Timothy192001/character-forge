"""Gear that a fighter can put on over any outfit: gauntlets, a war mask, a headband, pauldrons and a cape.

python3 bending/source/fighters/build_gear.py [stone earth water fire air] [--gear] [--gear_more]    (no names: all five)

The result is bending/gear/<fighter>_gear.glb for robe, battlegear and samurai armour, and <fighter>_gear_more.glb for the other outfits: the same 65 + 13 bones as the fighters, and one mesh for each part of each item. Every
item is shaped anew over each of the fighter's outfits, because a gauntlet has to end where that sleeve does and a cape lies on that
collar. The mesh says which it is: extras.item ('forged'), extras.outfit ('samurai'). One line per item goes into bending/gear/gear.json,
also with the parts of the outfit that it takes the place of. garments_armour.GEAR has the items and their shapes; their colours are those of
the fighter's samurai outfit. The clothes below come from cache/ (see garments.py): build the fighters first, then the gear.
"""
import copy
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor

for _v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS'):
    os.environ.setdefault(_v, '1')
import numpy as np                                                # noqa: E402
from PIL import Image                                             # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import body as human                                              # noqa: E402
import drape                                                      # noqa: E402
import garments                                                   # noqa: E402
import hair                                                       # noqa: E402
import materials                                                  # noqa: E402
import recipes as book                                            # noqa: E402
import rig                                                        # noqa: E402
from garments_armour import GEAR, Fitted                          # noqa: E402
from garments_cloth import daylight                               # noqa: E402
from garments_cut import smooth01                                 # noqa: E402
from glb_pack import whole                                        # noqa: E402
from parts import top_four, write_fighter                         # noqa: E402

OUT = os.path.join(rig.ROOT, 'bending', 'gear')
PIXELS = {'gear': {'armour': 1024}, 'gear_more': {'armour': 768}}  # the pictures of the other materials are 512 here; the second file has more meshes
TRIANGLES, BYTES = 9000, 5e6                                      # what one item, and what one file may cost


# the outfits that share a file: a game loads only the one it needs. The first keeps the name and content it had before there were more outfits
FILES = {'gear': ('robe', 'battlegear', 'samurai'), 'gear_more': tuple(o for o in book.OUTFITS if o not in ('battlegear', 'samurai'))}


def outfits(who):
    """{outfit: name of its recipe} of one fighter."""
    return {'robe': who, **{o: f'{who}_{o}' for o in book.OUTFITS}}


def sleeve(wear):
    """Where the sleeves end in the bracers (share of the forearm), and from where on no wide sleeve hangs over them."""
    start = next((wear[k].get('start', .36) for k in ('bracers', 'wraps', 'kote') if k in wear), .36)
    reach = wear.get('coat', {}).get('reach', 0)
    return start, max(start, reach - 1 + .03) if reach > 1 else start


def dressed(name, recipe):
    """The fighter in one outfit, as something to put gear on."""
    body = human.fit_body({**recipe, 'name': name})
    z, wear = garments.load(body, recipe), recipe['outfit']['wear']
    meshes = {}

    def put(part, p, t, joints, weights):
        w = np.zeros((len(p), len(human.N)))
        for k in range(4):
            np.add.at(w, (np.arange(len(p)), joints[:, k]), weights[:, k])
        meshes.setdefault(part, []).append((p, t, w / w.sum(1, keepdims=True)))
    for k, piece in enumerate(json.loads(str(z['info']))):
        put(piece['name'], z[f'{k}p'].astype(float), z[f'{k}t'].astype(int), z[f'{k}joints'].astype(int), z[f'{k}weights'] / 65535.)
    for q in hair.build(body, recipe['hair'], recipe['skin'])[0]:
        put(q.name, human.pose(q.points, q.joints, q.weights, body.design_world), np.asarray(q.tris), q.joints.astype(int), q.weights)
    return body, meshes, sleeve(wear), 'hood' in wear and not wear['hood'].get('down')


def finished(piece, bright):
    """A piece the way garments.assemble wants it."""
    joints, four = top_four(piece.pop('w65'))
    edge = np.zeros(len(piece['p']), bool)
    t = piece['t']
    e, count = np.unique(np.sort(np.concatenate([t[:, [0, 1]], t[:, [1, 2]], t[:, [2, 0]]]), 1), axis=0, return_counts=True)
    edge[e[count == 1].ravel()] = True
    return piece | dict(n=np.round(piece['n'] * 32767).astype(np.int16), open=np.round(np.clip(bright, 0, 1) * 255), rim=edge * 255.,
                        low=np.round(smooth01((.62 - piece['p'][:, 1]) / .50) * 255), joints=joints, weights=whole(four))


def small(material, name, group):
    """The same material with pictures that suit something small."""
    n = PIXELS[group].get(name, 512)
    for k in ('color', 'normal', 'orm'):
        im = getattr(material, k)
        if im is not None and (im := Image.open(im) if isinstance(im, (str, os.PathLike)) else im).width > n:
            setattr(material, k, im.resize((n, n), 1))
    return material


def make(job):
    who, group = job
    t0, everyone = time.time(), book.everyone()
    look = everyone[who + '_samurai']['outfit']['look']
    look = {k: v for k, v in look.items() if k != 'tints'}
    table, tiles = materials.table(look)
    table = {k: small(m, k, group) for k, m in table.items()}
    parts, items, scale = [], {}, 1.
    for outfit, name in outfits(who).items():
        if outfit not in FILES[group]:
            continue
        body, meshes, (start, clear), hooded = dressed(name, {**everyone[name]})
        scale = body.scale
        base = Fitted(body, meshes, start, clear, hooded)
        for item, (slot, title, hides, shape) in GEAR.items():
            f = copy.copy(base)
            f.meshes, f.pieces = {k: list(v) for k, v in meshes.items()}, []
            shape(f)
            around = [(p, t) for k, q in meshes.items() if not k.startswith(hides or ('-',)) for p, t, _ in q] + [f.skin, *((m['p'], m['t']) for m in f.pieces)]
            first = np.r_[0, np.cumsum([len(p) for p, _ in around])]
            p, t = np.concatenate([p for p, _ in around]), np.concatenate([t + a for (_, t), a in zip(around, first)])
            pieces = [finished(m, daylight(p, t, m['p'] + m['n'] * .001, m['n'], 40, .2)) for m in f.pieces]
            mine, _ = garments.assemble(body, pieces, look, (table, tiles))
            for q in map(drape.loosen, mine):
                q.name, q.more = f'{outfit.capitalize()}_{item.capitalize()}_{q.name}', dict(item=item, outfit=outfit)
                parts.append(q)
            have = items.setdefault(item, dict(slot=slot, title=title, hides=list(hides), triangles={}))
            have['triangles'][outfit] = sum(len(q.tris) for q in mine)
    os.makedirs(OUT, exist_ok=True)
    path = os.path.join(OUT, f'{who}_{group}.glb')
    used = {q.material for q in parts}
    size = write_fighter(path, parts, {k: m for k, m in table.items() if k in used}, scale, dict(title=f'Gear for {who.capitalize()}', of=who), f'{who}_{group}')
    return job, dict(file=f'gear/{who}_{group}.glb', scale=scale, triangles=size['triangles'], materials=size['materials'], bytes=os.path.getsize(path),
                     items=items), time.time() - t0


def main(args):
    flags = [a for a in args if a.startswith('--')]
    names = [a for a in args if a not in flags] or list(book.load())
    path = os.path.join(OUT, 'gear.json')
    table = json.load(open(path)) if os.path.exists(path) else {}
    groups = [g for g in FILES if '--' + g in flags] or list(FILES)
    jobs = [(n, g) for g in groups for n in names]
    with ProcessPoolExecutor(min(len(jobs), os.cpu_count() or 1, 4)) as pool:
        for (who, group), entry, seconds in pool.map(make, jobs):
            most = max(n for i in entry['items'].values() for n in i['triangles'].values())
            print(f"{who}, {group}: {len(entry['items'])} items for {len(FILES[group])} outfits, at most {most} triangles each, {entry['bytes'] / 1e6:.2f} MB, {seconds:.0f} s"
                  + '   TOO MUCH' * (most > TRIANGLES or entry['bytes'] > BYTES), flush=True)
            if group == 'gear':
                table[who] = {**entry, **{k: v for k, v in table.get(who, {}).items() if k == 'more'}}
            else:
                table[who]['more'] = {**entry, 'outfits': list(FILES[group])}
    with open(path, 'w') as f:
        f.write('{\n' + ',\n'.join(f'  {json.dumps(k)}: {json.dumps(table[k])}' for k in book.load() if k in table) + '\n}\n')


if __name__ == '__main__':
    main(sys.argv[1:])
