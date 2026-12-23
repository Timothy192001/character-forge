"""The workshop: cuts, drapes and finishes the clothes of a fighter, and keeps the result in cache/<name>.npz.

    python bending/source/fighters/garments_sew.py stone earth ...

Needs a C compiler (see garments_cloth.py). Everything is made in the design pose, in the order in which recipes.json lists the
clothes: each layer lies on the ones before it. garments.py turns the cache into the fighter's parts.
"""
import json
import os
import sys
import time

import numpy as np

from garments_cloth import border, daylight
from garments_cut import smooth01
from garments_tailor import Wardrobe, hidden_skin
from garments_wear import WEAR
from glb_pack import Glb, whole
from parts import top_four
import rig

HERE = os.path.dirname(os.path.abspath(__file__))
CACHE = os.path.join(HERE, 'cache')
# poses in which the light in the folds is measured, too: (clip of assets/animations.glb, second)
POSES = ('Kata_Kamae_Loop', 0.), ('Kata_Horse_Loop', .6), ('Kata_FrontKick', .33)


def sew(body, wear):
    """wear: {garment: its options}, from the skin outward."""
    w = Wardrobe(body)
    for name, spec in wear.items():
        WEAR[name.split('_')[0]](w, dict(spec))
    w.finish()
    return w


def moved(body):
    """The skin matrices of a few poses, from the design pose: (65, 4, 4) each."""
    g = Glb(os.path.join(rig.ROOT, 'assets', 'animations.glb'))
    for clip, second in POSES:
        rot, loc = rig.REST_Q.copy()[None], {}
        an = next(a for a in g.j['animations'] if a['name'] == clip)
        for c in an['channels']:
            name, s = g.j['nodes'][c['target']['node']]['name'], an['samplers'][c['sampler']]
            if name in rig.INDEX and c['target']['path'] == 'rotation':
                rot[0, rig.INDEX[name]] = g.array(s['output'])[np.argmin(np.abs(g.array(s['input']).ravel() - second))]
        yield rig.pose_world(rot, loc)[0] @ np.linalg.inv(body.design_world)


def light(w):
    """How open every finished point is to its surroundings, with everything on: 0 (deep in a fold) .. 1. Folds that open when the
    fighter moves must not stay dark, so several poses count."""
    p, t = w.worn()
    at, n = [np.concatenate([m[k] for m in w.pieces]) for k in 'pn']
    seen = [daylight(p, t, at + n * .001, n)]
    near = w.worn_weights()
    own = np.concatenate([m['w65'] for m in w.pieces])
    for M in moved(w.body):
        bend = lambda x, a, v=1.: np.einsum('nk,kij,nj->ni', a, M[:, :3], np.c_[x, np.full(len(x), v)], optimize=True)
        m = bend(n, own, 0.)
        m /= np.maximum(np.linalg.norm(m, axis=1, keepdims=True), 1e-9)
        seen.append(daylight(bend(p, near), t, bend(at, own) + m * .001, m))
    seen = np.split(.4 * np.mean(seen, 0) + .6 * np.max(seen, 0), np.cumsum([len(m['p']) for m in w.pieces])[:-1])
    for m, v in zip(w.pieces, seen):                              # no dark specks: spread over the neighbours
        i, j = np.concatenate([m['t'][:, [a, b]] for a in range(3) for b in range(3) if a != b]).T
        many = np.maximum(np.bincount(i, minlength=len(v)), 1)
        for _ in range(4):
            v[:] = .5 * v + .5 * np.bincount(i, v[j], len(v)) / many
    return seen


def below_shirt(w, close=.002, deep=.05):
    """Skin right below a shirt with short or no sleeves, farther from its rims than `close`: in a pose it would come up through the cloth."""
    _, x, _ = w.cloth['tunic']
    t = w.layers['tunic'][1]
    rim, used = np.zeros(len(x), bool), np.unique(t)
    rim[np.unique(border(t))] = True
    away = lambda p, q: np.sqrt(np.maximum((p ** 2).sum(1)[:, None] + (q ** 2).sum(1) - 2 * p @ q.T, 0))
    inner = away(x[used], x[rim]).min(1) > close
    out = np.zeros(len(w.body.design), bool)
    mine = np.unique(w.body.tris)
    for part in np.array_split(mine, 12):
        d = away(w.body.design[part], x[used])
        k = d.argmin(1)
        out[part] = (d.min(1) < deep) & inner[k]
    return out & ~w.body.regions['head']


def make(body, recipe, mark):
    """Sew the outfit of one fighter and write its cache."""
    w = sew(body, recipe['outfit']['wear'])
    out, info = dict(mark=mark, covered=hidden_skin(body, w.pieces, 'hood' in w.cloth and not w.cloth['hood'][2]['down'],
                                               snug=None if w.solid else .022)), []
    if recipe.get('bare') and 'tunic' in w.cloth:
        out['covered'] = out['covered'] | below_shirt(w)
    for k, (m, bright) in enumerate(zip(w.pieces, light(w))):
        edge = np.zeros(len(m['p']), bool)
        edge[np.unique(border(m['t']))] = True
        joints, four = top_four(m['w65'])
        low = smooth01((.62 - m['p'][:, 1]) / .50)
        numbers = dict(p=m['p'].astype(np.float32), t=m['t'].astype(np.uint16), uv=m['uv'].astype(np.float32),
                       n=np.round(m['n'] * 32767).astype(np.int16),
                       open=np.round(bright * 255).astype(np.uint8), low=np.round(low * 255).astype(np.uint8),
                       rim=(edge * 255).astype(np.uint8), joints=joints, weights=whole(four))
        out |= {f'{k}{a}': b for a, b in numbers.items()}
        info.append({a: b for a, b in m.items() if not isinstance(b, np.ndarray)})
    os.makedirs(CACHE, exist_ok=True)
    path = os.path.join(CACHE, body.name + '.npz')
    np.savez_compressed(path + '.new.npz', info=json.dumps(info), **out)
    os.replace(path + '.new.npz', path)                           # others may be reading it
    return w


if __name__ == '__main__':
    import garments
    import body as people
    from recipes import everyone
    recipes = everyone()
    for who in sys.argv[1:] or recipes:
        t0 = time.time()
        print(who, flush=True)
        r = {**recipes[who], 'name': who}
        b = people.fit_body(r)
        wardrobe = make(b, r, garments.fingerprint(b, r))
        size = os.path.getsize(os.path.join(CACHE, who + '.npz')) // 1024
        print(f"  {sum(len(m['t']) for m in wardrobe.pieces)} triangles, {size} kB, {time.time() - t0:.0f} s", flush=True)
