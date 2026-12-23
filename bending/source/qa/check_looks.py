"""Do the hairstyles fit: in every clip, on every fighter, under a raised hood and below a headband?

  python3 bending/source/qa/check_looks.py [--fighters fire,air] [--styles locs,braids] [--every 6] [--jobs 4]

Reads the finished files: bending/hair/<fighter>_hair.glb, the fighters, the gear and the packs. All lengths in mm at size 1.
  face  frames in which hair hides an eye or a brow, seen from in front or from beside                                    limit 0
  skin  places of the face between brow and chin that have hair in front of them                                         limit 0
  hood  how far hair comes out of a raised hood, in the shape that it takes there (the free ends are hidden then)            limit 3
  band  how far hair comes out of a headband, in the shape that it takes there                                              limit 3
  back  how deep hanging hair sinks into the neck or the back below it, in the outfit with the barest neck; its worst frame  limit 10
Exit code 1 if a limit is broken. FORGE_BENDING=folder: another folder with fighters/, hair/, gear/, packs/ and animation-manifest.json.
"""
import argparse
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor

for _v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS'):
    os.environ.setdefault(_v, '1')
import numpy as np                                                # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [os.path.dirname(HERE), os.path.join(HERE, '..', 'fighters')]
import rig                                                        # noqa: E402
from check_garments import Face                         # noqa: E402
from delivered import Dress, read_clip, read_skin                 # noqa: E402
from garments_cloth import rays                                   # noqa: E402
from glb_pack import Glb                                          # noqa: E402

HOME = os.environ.get('FORGE_BENDING', os.path.join(rig.ROOT, 'bending'))
LIMIT = dict(face=0, skin=0, hood=3., band=3., back=10.)
HEAD = rig.INDEX['Head']
REST = np.broadcast_to(np.eye(4), (len(rig.BONES), 4, 4))


class Mesh:
    """Points as a matrix on the bones, triangles, and the names they came from."""

    def __init__(self, pieces):
        A, tri, of, n = [], [], [], 0
        for name, g, order, p, points in pieces:
            a = p['attributes']
            j, w = order[g.array(a['JOINTS_0']).astype(int)], g.array(a['WEIGHTS_0']).astype(float)
            h, m = np.c_[points, np.ones(len(points))], np.zeros((len(points), len(rig.BONES), 4))
            for k in range(4):
                np.add.at(m, (np.arange(len(points)), j[:, k]), h * w[:, k:k + 1])
            A.append(m.reshape(len(points), -1)), tri.append(g.array(p['indices']).astype(int).reshape(-1, 3) + n), of.append(np.full(len(points), name, object))
            n += len(points)
        self.A = np.vstack(A) if A else np.zeros((0, 4 * len(rig.BONES)))
        self.t, self.of = (np.vstack(tri), np.concatenate(of)) if A else (np.zeros((0, 3), int), np.zeros(0, object))
        self.p = self.pose(REST)

    def pose(self, M):
        return self.A @ np.swapaxes(M[:, :3], 1, 2).reshape(-1, 3)


def points(g, p, shape=None):
    """The points of a primitive, in one of its other shapes if it has it."""
    out = g.array(p['attributes']['POSITION']).astype(float)
    return out if shape is None else out + g.array(p['targets'][shape]['POSITION'])


def worn(name, parts):
    d = Dress(name)
    return d, Mesh([(n, g, order, p, points(g, p)) for g, order, n, _, p, _ in d.meshes if parts(n)])


def outside(hair, cover, M):
    """How far points of the hair are outside a cover, metres: from the inside of the head straight out, the cover should come after the hair."""
    if not len(hair.p):
        return 0.
    P, C = hair.pose(M), cover.pose(M)
    middle = M[HEAD, :3, :3] @ Mesh.middle + M[HEAD, :3, 3]
    way = P - middle
    far = np.linalg.norm(way, axis=1)
    hit = rays(C, cover.t, middle, way, .5, last=True)[0]
    return max(0., float(np.nanmax(np.where(np.isnan(hit), 0., far - hit), initial=0.)))


def sunk(loose, body, P, M):
    """How deep hanging hair is below the skin of neck and back, metres: against the plane of the nearest skin."""
    if not hasattr(body, 'near'):                                 # the skin that hair can reach, and its triangles
        body.near = np.flatnonzero((body.p[:, 1] > body.p[:, 1].max() - .52) & (np.abs(body.p[:, 0]) < .20))
        body.near = body.near[::max(1, len(body.near) // 2500)]
    n = np.cross(P[body.t[:, 1]] - P[body.t[:, 0]], P[body.t[:, 2]] - P[body.t[:, 0]])
    normal = np.zeros_like(P)
    for k in range(3):
        for c in range(3):
            normal[:, c] += np.bincount(body.t[:, k], n[:, c], len(P))
    skin, normal, q = P[body.near], normal[body.near], loose.pose(M)[::3]
    d = (q * q).sum(1)[:, None] + (skin * skin).sum(1) - 2 * q @ skin.T
    k = d.argmin(1)
    deep = ((skin[k] - q) * normal[k]).sum(1) / np.maximum(np.linalg.norm(normal[k], axis=1), 1e-12)
    return max(0., float(deep.max()))


def measure(job):
    """One fighter with some styles through all packs -> {(fighter, style): {what: (worst, where)}}."""
    who, styles, every, packs = job
    with open(os.path.join(HOME, 'animation-manifest.json')) as f:
        m = json.load(f)
    info, g = {**m['clips'], **m['extra_clips']}, Glb(os.path.join(HOME, m['hair']['files'][who]))
    order, skin = read_skin(g), worn(who, lambda n: n in ('Skin', 'SkinBody'))
    dress, _ = skin
    eyes = np.concatenate([points(q, p) for q, _, n, kind, p, _ in dress.meshes if kind == 'eyes'])
    Mesh.middle = eyes.mean(0) + [0, .035, -.095]                 # about the middle of the skull
    bare = worn(f'{who}_warrior', lambda n: n in ('Skin', 'SkinBody', 'ChestWrap'))[1]
    hoods = [worn(o['id'], lambda n: n == 'Hood')[1] for o in m['characters'] + m['outfits'] if o.get('hood') and o['id'].split('_')[0] == who]
    band = worn(f'{who}_warrior+headband', lambda n: n == 'Headband')[1]
    # the face: skin on the head that looks forward, from the brows down
    level = eyes[:, 1].mean()
    mine = {}
    for style in styles:
        meshes = [(x, p) for x in g.j['meshes'] if x['extras']['style'] == style for p in x['primitives']]
        shape = lambda k: Mesh([('Hair', g, order, p, points(g, p, k)) for x, p in meshes if k is None or not x['extras'].get('loose')])
        mine[style] = dict(whole=shape(None), hood=shape(0), band=shape(1), loose=Mesh([('Hair', g, order, p, points(g, p)) for x, p in meshes if x['extras'].get('loose')]))
        mine[style]['face'] = None
        if len(mine[style]['whole'].p):
            mine[style]['face'] = Face(mine[style]['whole'], dress.glb, {'Hair': mine[style]['whole'].t})
    out = {(who, s): {k: (0., '') for k in LIMIT} for s in styles}

    def note(style, what, value, where):
        if value > out[who, style][what][0]:
            out[who, style][what] = float(value), where

    front = bare.p[(np.abs(bare.p[:, 0]) < .045) & (bare.p[:, 1] < level + .030) & (bare.p[:, 1] > level - .10) & (bare.p[:, 2] > eyes[:, 2].max() - .02)]
    for style, x in mine.items():                                 # what lies on the head stays the same in every pose
        if len(x['whole'].p) and len(front):
            hit = rays(x['whole'].p, x['whole'].t, front + [0, 0, .002], [0, 0, 1.], .3)[0]
            note(style, 'skin', (~np.isnan(hit)).sum(), 'at rest')
        note(style, 'band', outside(x['band'], band, REST) * 1000, 'at rest')
    for pack in packs or m['packs']:
        clips = Glb(os.path.join(HOME, m['packs'][pack]['file']))
        for clip in [a['name'] for a in clips.j['animations']]:
            n = info[clip]['frames']
            t = np.unique(np.r_[np.arange(0, n, every), n - 1])
            M = (rig.pose_world(*read_clip(clips, clip, n)) @ rig.IBM)[t]
            for k, bones in zip(t, M):
                where, body = f'{clip}, frame {k + 1}', None
                for style, x in mine.items():
                    if x['face'] and len(x['loose'].p):
                        hides = x['face'].hidden(x['whole'].pose(bones), bones)
                        if hides:
                            out[who, style]['face'] = out[who, style]['face'][0] + 1, out[who, style]['face'][1] or f'{hides}, {where}'
                        body = bare.pose(bones) if body is None else body
                        note(style, 'back', sunk(x['loose'], bare, body, bones) * 1000, where)
                    for hood in hoods:
                        note(style, 'hood', outside(x['hood'], hood, bones) * 1000, where)
    for style, x in mine.items():
        if x['face'] and not len(x['loose'].p) and (hides := x['face'].hidden(x['whole'].p, REST)):
            out[who, style]['face'] = 1., hides + ', at rest'
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--fighters')
    p.add_argument('--styles')
    p.add_argument('--packs')
    p.add_argument('--every', type=int, default=6, help='every so many frames')
    p.add_argument('--jobs', type=int, default=os.cpu_count())
    a = p.parse_args()
    with open(os.path.join(HOME, 'animation-manifest.json')) as f:
        m = json.load(f)
    who = a.fighters.split(',') if a.fighters else list(m['hair']['files'])
    styles = a.styles.split(',') if a.styles else list(m['hair']['styles'])
    with ProcessPoolExecutor(a.jobs) as pool:
        packs = a.packs.split(',') if a.packs else list(m['packs'])
        rows, bad = {}, 0
        for part in pool.map(measure, [(n, styles, a.every, [k]) for n in who for k in packs]):
            for key, found in part.items():
                row = rows.setdefault(key, {k: (0., '') for k in LIMIT})
                for k, (v, where) in found.items():
                    row[k] = (row[k][0] + v, row[k][1] or where) if k == 'face' else max(row[k], (v, where))
    for (n, style), row in rows.items():
        over = [k for k in LIMIT if row[k][0] > LIMIT[k]]
        bad += len(over)
        print(f"{n + ' ' + style:16}" + '  '.join(f'{k} {row[k][0]:5.1f}' for k in LIMIT) + ''.join(f'   {k.upper()}: {row[k][1]}' for k in over))
    print(f'{len(rows)} hairstyles on heads, {bad} limits broken')
    return 1 if bad else 0


if __name__ == '__main__':
    sys.exit(main())
