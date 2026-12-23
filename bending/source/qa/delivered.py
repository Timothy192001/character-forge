"""Measure the finished files, exactly as a game would play them: every clip of every pack on every fighter, with its real mesh.

  python3 bending/source/qa/delivered.py [--fighters earth,fire_samurai+forged+cape] [--packs fire,air] [--clips Fire_Jab_Left] [--jobs 4]

Nothing here looks at the solver: bones, clips and meshes come out of the .glb files. All lengths are at the fighter's own size.
  slide  how far the touching part of a standing boot creeps over the ground, longest way in one stance, mm            limit 20
  under  how far boots, skin or hair go below the floor, mm                                                          limit 5
  arm    how deep forearm, hand or fingers are inside the dressed torso, mm                                            limit 3
         (a quick test against the outline of the body first; where that says yes, rays through the real surface of the clothes decide)
  hem    how far cloth goes below the floor, mm (cloth cannot give way in a plain skinned mesh)                        limit 60
A run over everything writes bending/source/qa/report.json and report.md. Exit code 1 if a limit is broken.
FORGE_BENDING=folder: another folder with fighters/, packs/ and animation-manifest.json; its report goes into that folder.
"""
import argparse
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor

for _v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS'):
    os.environ.setdefault(_v, '1')
import numpy as np                                                # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import envelope                                                   # noqa: E402
import rig                                                        # noqa: E402
from glb_pack import Glb                                          # noqa: E402

HOME = os.environ.get('FORGE_BENDING', os.path.join(rig.ROOT, 'bending'))      # the folder with fighters/, packs/ and the manifest
N4 = 4 * len(rig.BONES)
LIMIT = dict(slide=20., under=5., arm=3., hem=60.)
ROBED = ('earth', 'stone', 'water', 'fire', 'air')
OUTFITS = 'battlegear', 'samurai', 'warrior', 'monk', 'wanderer', 'soldier', 'royal'        # what the same five can wear instead of their robes
# gear over the outfits: every item is in one of these sets, and the sets go over every outfit
SETS = 'forged+menpo+pauldrons+cape', 'kote+headband+cape', 'wraps+menpo+headband+pauldrons'
DRESSED = (*ROBED, *(f'{n}_{o}' for o in OUTFITS for n in ROBED))
FIGHTERS = (*DRESSED, *(f'{n}+{k}' for n in DRESSED for k in SETS))
HANDS = 'Bracers', 'Plates', 'HandWraps', 'Wraps'                  # what is worn on the forearms and hands
SOLID = ('skin', 'leather', 'metal', 'hair', 'eyes')
ARM = [b for b in rig.BONES if b.startswith(('lowerarm', 'hand', 'thumb', 'index', 'middle', 'ring', 'pinky'))]
LEFT = np.array([b.endswith('_l') for b in rig.BONES])
SPINE = ('pelvis', 'spine_01', 'spine_02', 'spine_03', 'neck_01')
TORSO = [rig.INDEX[b] for b in envelope.TORSO]
REACH = .12                                                       # metres: an arm deeper inside than that is found from its other points


def read_skin(g):
    """Order of the joints in the file -> numbers in rig.BONES, after checking that the skeleton is ours."""
    skin = g.j['skins'][0]
    names = [g.j['nodes'][n]['name'] for n in skin['joints']]
    if sorted(names) != sorted(rig.BONES):
        raise ValueError('these are not the bones of the rig')
    order = np.array([rig.INDEX[n] for n in names])
    ibm = np.swapaxes(g.array(skin['inverseBindMatrices']).reshape(-1, 4, 4), 1, 2)
    if np.abs(ibm - rig.IBM[order]).max() > 2e-4:
        raise ValueError('the bind pose is not that of the rig')
    for n, k in zip(skin['joints'], order):
        node = g.j['nodes'][n]
        if np.abs(np.array(node['translation']) - rig.REST_T[k]).max() > 1e-4:
            raise ValueError(f"{node['name']} does not rest where the rig has it")
    return order


class Dress:
    """What a fighter has on: `meshes` are (file, its joints, name, kind, primitive, whether it is gear). name: 'fire_samurai', or with gear on top of it
    'fire_samurai+forged+cape'; then the parts that the gear takes the place of are gone, as in the game (Bender.wear)."""

    def __init__(self, name):
        name, *gear = name.split('+')
        self.path = os.path.join(HOME, 'fighters', f'{name}.glb')
        self.glb = g = Glb(self.path)
        who, outfit = (name.split('_') + ['robe'])[:2]
        self.gear, hides, files = None, (), [(g, None)]
        if gear:
            with open(os.path.join(HOME, 'gear', 'gear.json')) as f:
                table = json.load(f)[who]
            items, more = table['items'], table.get('more', {})
            self.gear = os.path.join(HOME, (more if outfit in more.get('outfits', ()) else table)['file'])
            hides = tuple(h for i in gear for h in items[i]['hides'])
            files.append((Glb(self.gear), {(i, outfit) for i in gear}))
        self.meshes = []
        for g, wanted in files:
            order = read_skin(g)
            for m in g.j['meshes']:
                x = m.get('extras', {})
                if (x['item'], x['outfit']) in wanted if wanted else not (hides and m['name'].startswith(hides)):
                    self.meshes += [(g, order, m['name'].split('_')[-1], x.get('kind', 'cloth'), p, bool(wanted)) for p in m['primitives']]


class Fighter:
    """The points of a fighter as one matrix per part: points x (bones * 4), so that posing is a single product."""

    def __init__(self, name):
        self.name, dress = name, Dress(name)
        arm = dress.glb.j['nodes'][0]
        self.scale, self.lift = float(arm['scale'][0]), float(arm['translation'][1])
        self.parts = []
        for g, order, part, kind, p, new in dress.meshes:
            a = p['attributes']
            pts = g.array(a['POSITION']).astype(float)
            j, w = order[g.array(a['JOINTS_0']).astype(int)], g.array(a['WEIGHTS_0']).astype(float)
            if np.abs(w.sum(1) - 1).max() > .01:
                raise ValueError(f'weights of {part} do not add up to 1')
            self.parts.append(dict(name=part, kind=kind, new=new, p=pts, j=j, w=w, tri=g.array(p['indices']).astype(int).reshape(-1, 3)))
        self.soles, self.arms, solid, cloth = {}, {}, [], []
        # with gear on, only the gear is measured: the outfit below it has its own runs
        measured = [p for p in self.parts if p['new'] or not dress.gear]
        for part in measured:
            strongest = part['j'][np.arange(len(part['j'])), part['w'].argmax(1)]
            if part['kind'] in SOLID:
                solid.append(self.matrix(part, self.outer(part, strongest)))
            elif part['p'][:, 1].min() < .75:
                cloth.append(self.matrix(part, part['p'][:, 1] < .75))
        if not solid and not dress.gear:
            raise ValueError(f'{name}: no part is marked as skin or leather')
        self.sole = min(part['p'][:, 1].min() for part in self.parts if part['kind'] in SOLID)      # should be -rig.SOLE: the floor
        floor = [(part, part['p'][:, 1] < self.sole + .012) for part in self.parts if part['kind'] in SOLID]
        for s in 'lr':
            foot = [rig.INDEX[f'{b}_{s}'] for b in ('foot', 'ball', 'ball_leaf')]
            self.soles[s] = np.vstack([self.matrix(part, on & (np.where(np.isin(part['j'], foot), part['w'], 0).sum(1) > .9)) for part, on in floor])
        reach = [rig.INDEX[b] for b in ARM]
        for part in measured:
            if part['kind'] in ('skin', 'leather', 'metal', *(['cloth'] if part['name'] in HANDS else [])) and not part['name'].startswith(envelope.NOT_TORSO):
                share = np.where(np.isin(part['j'], reach), part['w'], 0).sum(1)
                for s in 'lr':
                    mine = LEFT[part['j'][:, 0]] == (s == 'l')
                    self.arms.setdefault(s, []).append(self.matrix(part, (share > .95) & mine))
        self.arms = {s: np.vstack(v)[::4] for s, v in self.arms.items() if sum(map(len, v))}
        self.solid, self.cloth = np.vstack(solid) if solid else np.zeros((0, N4), np.float32), np.vstack(cloth) if cloth else np.zeros((0, N4), np.float32)
        self.table = envelope.measure([dress.path], save=False)
        points, self.torso_tri, n = [], [], 0
        for part in [p for p in self.parts if p['name'] not in HANDS]:         # the surface of the dressed torso, for the exact test
            if not part['name'].startswith(envelope.NOT_TORSO):
                on = np.where(np.isin(part['j'], TORSO), part['w'], 0).sum(1) > .8
                tri = part['tri'][on[part['tri']].all(1)]
                points.append(self.matrix(part, np.ones(len(on), bool)))
                self.torso_tri.append(tri + n)
                n += len(on)
        self.torso_tri = np.vstack(self.torso_tri)
        used, self.torso_tri = np.unique(self.torso_tri, return_inverse=True)
        self.torso_tri, self.torso = self.torso_tri.reshape(-1, 3), np.vstack(points)[used]

    @staticmethod
    def outer(part, strongest):
        """The points of each bone that can be its lowest one: outermost in 98 directions."""
        dirs = np.array([(x, y, z) for x in range(-2, 3) for y in range(-2, 3) for z in range(-2, 3) if max(abs(x), abs(y), abs(z)) == 2], float)
        dirs /= np.linalg.norm(dirs, axis=1)[:, None]
        keep = np.zeros(len(part['p']), bool)
        for b in np.unique(strongest):
            i = np.flatnonzero(strongest == b)
            keep[i[np.unique((part['p'][i] @ dirs.T).argmax(0))]] = True
        return keep

    @staticmethod
    def matrix(part, keep):
        i = np.flatnonzero(keep)
        out = np.zeros((len(i), len(rig.BONES), 4), np.float32)
        h = np.c_[part['p'][i], np.ones(len(i))]
        for k in range(4):
            np.add.at(out, (np.arange(len(i)), part['j'][i, k]), h * part['w'][i, k:k+1])
        return out.reshape(len(i), N4)

    def buried(self, M, p):
        """How deep points p (k, 3) are under the outermost surface of the torso in one frame (M: (bones, 4, 4)), metres; 0: outside.
        Rays leave each point away from the spine; it is inside if most of them have to go out through a piece of clothing."""
        V = self.pose(self.torso, M[None])[0].astype(float)
        a, b, c = (V[self.torso_tri[:, i]] for i in range(3))
        J = (M @ np.linalg.inv(rig.IBM))[[rig.INDEX[b] for b in SPINE], :3, 3] * self.scale + [0, self.lift, 0]
        out = np.zeros(len(p))
        for i, q in enumerate(p):
            u = J[1:] - J[:-1]
            t = np.clip(((q - J[:-1]) * u).sum(1) / (u * u).sum(1), 0, 1)[:, None]
            foot = J[:-1] + u * t
            k = np.linalg.norm(q - foot, axis=1).argmin()
            way, up = q - foot[k], u[k] / np.linalg.norm(u[k])
            way = way / max(np.linalg.norm(way), 1e-9)
            side = np.cross(up, way)
            near = np.linalg.norm((a + b + c) / 3 - q, axis=1) < REACH + .04
            A, e1, e2 = a[near], (b - a)[near], (c - a)[near]
            n, hits = np.cross(e1, e2), []
            for x, y in ((0, 0), (.6, 0), (-.6, 0), (0, .6), (0, -.6), (.45, .45), (.45, -.45), (-.45, .45), (-.45, -.45)):
                d = way + side * x + up * y
                d = d / np.linalg.norm(d)
                h = np.cross(d, e2)
                det = (e1 * h).sum(1)
                inv = 1 / np.where(np.abs(det) < 1e-12, np.inf, det)
                s = q - A
                g = np.cross(s, e1)
                v, w, far = (s * h).sum(1) * inv, (g @ d) * inv, (e2 * g).sum(1) * inv
                on = (v >= 0) & (w >= 0) & (v + w <= 1) & (far > 0) & (far < REACH) & (inv != 0)
                last = np.flatnonzero(on)[far[on].argmax()] if on.any() else None
                hits.append(far[last] if last is not None and n[last] @ d > 0 else 0.)       # the last thing it meets faces outward
            if hits[0] and np.count_nonzero(hits) >= 5:
                out[i] = min(h for h in hits if h)
        return out

    def pose(self, A, M):
        """Points of a part in every frame, metres, floor at y = 0: (frames, points, 3). M: (frames, bones, 4, 4) skin matrices."""
        B = np.swapaxes(M[:, :, :3, :], 2, 3).reshape(len(M), N4, 3).astype(np.float32)
        out = np.einsum('vk,fkc->fvc', A, B, optimize=True)
        return out * self.scale + np.array([0, self.lift, 0], np.float32)


def read_clip(g, name, frames):
    """Rotations and places of the bones as the file has them."""
    an = next(a for a in g.j['animations'] if a['name'] == name)
    rot, loc = np.tile(rig.REST_Q, (frames, 1, 1)), {b: np.tile(rig.REST_T[rig.INDEX[b]], (frames, 1)) for b in ('root', 'pelvis')}
    for c in an['channels']:
        b, s = g.j['nodes'][c['target']['node']]['name'], an['samplers'][c['sampler']]
        v = g.array(s['output']).astype(float)
        if c['target']['path'] == 'rotation':
            rot[:, rig.INDEX[b]] = v
        elif c['target']['path'] == 'translation':
            loc[b] = np.broadcast_to(v, (frames, 3))
        else:
            raise ValueError(f'{name} scales {b}')
    return rot, loc


def creep(p, on, belt):
    """Longest way in metres that the touching part of a boot moves over the ground during one stance. p: (frames, points, 3)."""
    n, worst, at, way = len(p), 0., 0, np.zeros(2)
    ground = p[..., [0, 2]] + np.array(belt) / rig.FPS * np.arange(n)[:, None, None]
    for i in range(n - 1):
        if not (on[i] and on[i + 1]):
            way = np.zeros(2)
            continue
        low = np.maximum(p[i, :, 1], p[i + 1, :, 1])
        d = (ground[i + 1] - ground[i])[low < max(low.min() + .004, .008)]
        way = way + d[np.linalg.norm(d, axis=1).argmin()]
        if np.linalg.norm(way) > worst:
            worst, at = np.linalg.norm(way), i + 2
    return worst, at


def measure(job):
    """One fighter through one pack: [{fighter, clip, slide, under, arm, hem, at, bad}]."""
    name, pack, only = job
    with open(os.path.join(HOME, 'animation-manifest.json')) as f:
        manifest = json.load(f)
    f, g, out = Fighter(name), Glb(os.path.join(HOME, manifest['packs'][pack]['file'])), []
    order = read_skin(g)
    assert (order == np.arange(len(rig.BONES))).all()
    env = envelope.Envelope(table=f.table)
    names = [a['name'] for a in g.j['animations']]
    if len(set(names)) != len(names) or names != manifest['packs'][pack]['clips']:
        raise ValueError(f'{pack}: the clips in the file are not those of the manifest')
    for clip in names:
        if only and clip not in only:
            continue
        info = {**manifest['clips'], **manifest.get('extra_clips', {})}[clip]
        n = info['frames']
        rot, loc = read_clip(g, clip, n)
        W = rig.pose_world(rot, loc)
        M = W @ rig.IBM
        t, k = np.arange(1, n + 1), f.scale / rig.SCALE
        belt = info.get('speed', dict(left=0, forward=0))
        r = dict(fighter=name, clip=clip, slide=0., under=0., arm=0., hem=0., at={})
        ride = info.get('rides', [])
        riding = np.any([(t >= a) & (t <= b) for a, b in ride] or [np.zeros(n, bool)], 0)

        def note(key, value, frame):
            if value * 1000 > r[key]:
                r[key], r['at'][key] = float(value * 1000), int(frame)
        for s in 'lr' if '+' not in name else '':
            on = np.any([(t >= a) & (t <= b) for a, b in info['contacts'][s]] or [np.zeros(n, bool)], 0) & ~riding
            note('slide', *creep(f.pose(f.soles[s], M), on, (belt['left'] * k, belt['forward'] * k)))
        for key, A in (('under', f.solid), ('hem', f.cloth)):
            if len(A):
                low = np.where(riding, 1., f.pose(A, M)[..., 1].min(1))
                note(key, -low.min(), low.argmin() + 1)
        P = {b: (W[:, i, :3, 3] @ rig.AXES + np.array([0, 0, rig.SOLE])) * rig.SCALE for i, b in enumerate(rig.BONES)}
        D = {b: rig.AXES.T @ (W[:, i, :3, :3] @ rig.REST[i, :3, :3].T) @ rig.AXES for i, b in enumerate(rig.BONES)}
        for s in f.arms:
            pts = ((f.pose(f.arms[s], M) - [0, f.lift, 0]) / f.scale) @ rig.AXES + np.array([0, 0, rig.SOLE])
            rough = env.depth(pts * rig.SCALE, D, P) * k
            for i in np.flatnonzero(rough.max(1) * 1000 > LIMIT['arm']):
                worst = np.argsort(-rough[i])[:24]
                note('arm', f.buried(M[i], f.pose(f.arms[s][worst[rough[i, worst] > 0]], M[i:i+1])[0].astype(float)).max(), i + 1)
        r['bad'] = [key for key, lim in LIMIT.items() if r[key] > lim]
        out.append(r)
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--fighters', default=','.join(FIGHTERS))
    p.add_argument('--packs')
    p.add_argument('--clips')
    p.add_argument('--jobs', type=int, default=os.cpu_count())
    a = p.parse_args()
    with open(os.path.join(HOME, 'animation-manifest.json')) as f:
        packs = list(json.load(f)['packs'])
    jobs = [(n, k, a.clips and a.clips.split(',')) for n in a.fighters.split(',') for k in (a.packs.split(',') if a.packs else packs)]
    with ProcessPoolExecutor(a.jobs) as pool:
        rows = [r for part in pool.map(measure, jobs) for r in part]
    bad = [r for r in rows if r['bad']]
    worst = {k: max(rows, key=lambda r: r[k]) for k in LIMIT}
    text = [f'# Measured on the finished files: {len(rows)} runs ({len({r["clip"] for r in rows})} clips, {len({r["fighter"] for r in rows})} fighters)', '',
            '| check | limit | worst | where |', '|---|---|---|---|']
    text += [f"| {k} | {LIMIT[k]:.0f} mm | {r[k]:.1f} mm | {r['fighter']}, {r['clip']}, frame {r['at'].get(k, 1)} |" for k, r in worst.items()]
    text += ['', f'{len(bad)} runs break a limit.'] + [f"- {r['fighter']} {r['clip']}: " + ', '.join(f"{k} {r[k]:.0f} mm on frame {r['at'][k]}" for k in r['bad']) for r in bad]
    print('\n'.join(text[:60]))
    if not (a.packs or a.clips) and a.fighters == ','.join(FIGHTERS):
        here = HOME if 'FORGE_BENDING' in os.environ else os.path.dirname(os.path.abspath(__file__))
        with open(os.path.join(here, 'report.md'), 'w') as f:
            f.write('\n'.join(text) + '\n')
        with open(os.path.join(here, 'report.json'), 'w') as f:
            f.write('[\n' + ',\n'.join(json.dumps({k: round(v, 2) if isinstance(v, float) else v for k, v in r.items()}) for r in rows) + '\n]\n')
    return 1 if bad else 0


if __name__ == '__main__':
    sys.exit(main())
