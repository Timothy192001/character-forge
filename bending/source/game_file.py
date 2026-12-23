"""One fighter and all its clips in a single .glb, the way elemental-bastions loads its V68 today.

  python3 bending/source/game_file.py [--fighter stone] [--out bending/game/V68.glb]

Reads only finished files: bending/fighters/<name>.glb, bending/packs/*.glb and bending/animation-manifest.json. Every library clip is in
it under its own name; the moves that the game already plays are in it a second time under the old names (Bend_E01_Splitstone_v01 ...),
which costs nothing, because both names share one copy of the numbers.
"""
import argparse
import copy
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import rig                                                        # noqa: E402
from glb_pack import CODE, INDICES, SIZE, VERTICES, Glb, Writer   # noqa: E402

HOME = os.environ.get('FORGE_BENDING', os.path.join(rig.ROOT, 'bending'))


def raw(g, i):
    """The numbers of an accessor exactly as they are stored, with its description."""
    return g.array(i, floats=False), g.j['accessors'][i]


def copy_accessor(g, w, i, target=None, pool=False):
    a, info = raw(g, i)
    assert CODE[a.dtype] == info['componentType'] and a.shape[1] == SIZE[info['type']]
    return w.accessor(a, info['type'], target, info.get('normalized', False), bounds='min' in info, pool=pool)


def join(fighter, packs, out, names=None):
    """fighter: path; packs: paths; names: {clip name in a pack: [names in the new file]}, everything else keeps its own name."""
    g, w = Glb(fighter), Writer()
    j = {k: copy.deepcopy(v) for k, v in g.j.items() if k not in ('accessors', 'bufferViews', 'buffers', 'animations')}
    for m in j['meshes']:
        for p in m['primitives']:
            p['attributes'] = {k: copy_accessor(g, w, i, VERTICES) for k, i in p['attributes'].items()}
            p['indices'] = copy_accessor(g, w, p['indices'], INDICES)
            if 'targets' in p:                                    # the expressions of the face
                moved = [{k: g.array(i) for k, i in t.items()} for t in p['targets']]
                p['targets'] = [{k: w.sparse(a, np.flatnonzero(np.any([b.any(1) for b in t.values()], 0))) for k, a in t.items()} for t in moved]
    for s in j['skins']:
        s['inverseBindMatrices'] = copy_accessor(g, w, s['inverseBindMatrices'])
    for image in j.get('images', []):
        image['bufferView'] = w.view(g.view(image['bufferView']))
    node = {n['name']: i for i, n in enumerate(j['nodes'])}
    j['animations'] = []
    for path in packs:
        q = Glb(path)
        for a in q.j['animations']:
            samplers = [dict(s, input=copy_accessor(q, w, s['input'], pool=True), output=copy_accessor(q, w, s['output'], pool=True)) for s in a['samplers']]
            channels = [dict(c, target=dict(c['target'], node=node[q.j['nodes'][c['target']['node']]['name']])) for c in a['channels']]
            for name in (names or {}).get(a['name'], [a['name']]):
                j['animations'].append({**a, 'name': name, 'samplers': samplers, 'channels': channels})
    have = [a['name'] for a in j['animations']]
    if len(set(have)) != len(have):
        raise ValueError('two clips have the same name: ' + ', '.join(sorted({n for n in have if have.count(n) > 1})))
    # the game holds the first clip's first frame when nothing else plays: keep the old names in front
    j['animations'].sort(key=lambda a: not a['name'].startswith('Bend_'))
    w.save(out, j)
    return have


def build(fighter='stone', out=None):
    out = out or os.path.join(HOME, 'game', 'V68.glb')
    with open(os.path.join(HOME, 'animation-manifest.json')) as f:
        m = json.load(f)
    names = {n: [n, *c.get('aliases', [])] for n, c in {**m['clips'], **m['extra_clips']}.items()}
    files = [os.path.join(HOME, p['file']) for p in m['packs'].values()]
    os.makedirs(os.path.dirname(out), exist_ok=True)
    have = join(os.path.join(HOME, 'fighters', f'{fighter}.glb'), files, out, names)
    print(f'{os.path.relpath(out, rig.ROOT)}: {fighter}, {len(have)} clips ({sum(n.startswith("Bend_") for n in have)} under the old names), '
          f'{os.path.getsize(out) / 1e6:.1f} MB')
    return have


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--fighter', default='stone')
    p.add_argument('--out')
    a = p.parse_args()
    build(a.fighter, a.out)
