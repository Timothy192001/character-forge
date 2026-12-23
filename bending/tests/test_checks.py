"""A check that never fails is worth nothing: here motion is broken on purpose, and every check has to notice.

  python3 bending/tests/test_checks.py
"""
import copy
import os
import struct
import sys
import tempfile
import unittest

for _v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS'):
    os.environ.setdefault(_v, '1')
import numpy as np                                                # noqa: E402

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'source'))
import rig                                                        # noqa: E402
import catalog                                                    # noqa: E402
import checks                                                     # noqa: E402
import clips                                                      # noqa: E402
import motion                                                     # noqa: E402,F401
from motion.solve import refresh                                  # noqa: E402
from motion.vec import Z, rot                                     # noqa: E402


HOME = os.environ.get('FORGE_BENDING', os.path.join(rig.ROOT, 'bending'))    # the finished files


def broken(s, **change):
    """A copy of a solved clip with changed tracks."""
    out = copy.copy(s)
    out.rot, out.loc = s.rot.copy(), {k: v.copy() for k, v in s.loc.items()}
    if 'root' in change:
        out.loc['root'] = out.loc['root'] + change['root']
    if 'bone' in change:
        b, q = change['bone']
        i = rig.INDEX[b]
        out.rot[:, i] = rig.matrix_quat(rig.quat_matrix(out.rot[:, i]) @ q)
    out = refresh(out)
    return out


class Notice(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.jab = clips.get('Example_Jab')
        cls.n = cls.jab.frames

    def test_the_clean_clip_passes(self):
        r = checks.check(self.jab)
        self.assertEqual(r['bad'], [])

    def test_sliding(self):
        drift = np.linspace(0, .06, self.n)[:, None] * [1, 0, 0] / rig.SCALE
        r = checks.check(broken(self.jab, root=drift))
        self.assertGreater(r['slide'], 30)
        self.assertTrue(any(b.startswith('slide') for b in r['bad']))

    def test_a_little_sliding_is_measured_right(self):
        clean = checks.check(self.jab)['slide']
        r = checks.check(broken(self.jab, root=np.linspace(0, .015, self.n)[:, None] * [0, 0, 1] / rig.SCALE))
        longest = max(b - a for v in self.jab.clip.contacts().values() for a, b in v['planted'])
        self.assertAlmostEqual(r['slide'], 15 * longest / (self.n - 1), delta=clean + 3)

    def test_sinking_into_the_ground(self):
        r = checks.check(broken(self.jab, root=np.array([0, -.012, 0]) / rig.SCALE))
        self.assertAlmostEqual(r['under'], 12, delta=1.5)
        self.assertTrue(any(b.startswith('under') for b in r['bad']))

    def test_an_arm_through_the_body(self):
        found = []
        for a in range(20, 160, 20):                              # swing the upper arm in: at some angle the hand is in the chest
            for axis in np.eye(3):
                r = checks.check(broken(self.jab, bone=('upperarm_r', rot(axis, np.array([a]))[0])))
                found.append(r['arm'])
        self.assertGreater(max(found), 40)
        self.assertGreater(sum(f > checks.LIMIT['arm'] for f in found), 4)

    def test_a_clip_that_does_not_come_back_to_the_guard(self):
        r = checks.check(broken(self.jab, bone=('spine_02', rot(np.array([1., 0, 0]), np.array([8.]))[0])))
        self.assertGreater(r['ends'], 10)

    def test_windows_outside_the_clip(self):
        s = copy.copy(self.jab)
        s.clip = copy.copy(s.clip)
        s.clip.events = [dict(frame=99, name='late')]
        self.assertTrue(any('late' in b for b in checks.check(s)['bad']))


class Finished(unittest.TestCase):
    """The same for the checks that read the finished files, with a small fighter: two boots, a body and an arm."""

    def play(self, s):
        import delivered
        import json
        import packs
        from parts import Material, Part, write_fighter
        P, points, joints, tris, kinds = rig.JOINT, [], [], [], []

        def ball(at, r, bone, squash=(1, 1, 1)):
            n = len(points)
            d = np.array([(x, y, z) for x in (-1, 0, 1) for y in (-1, 0, 1) for z in (-1, 0, 1) if (x, y, z) != (0, 0, 0)], float)
            points.extend(at + d / np.linalg.norm(d, axis=1)[:, None] * r * squash)
            joints.extend([rig.INDEX[bone]] * len(d))
            tris.extend([[n + i, n + i + 1, n + i + 2] for i in range(len(d) - 2)])
        parts = []
        for name, kind in (('Boots', 'leather'), ('Tunic', 'cloth'), ('Skin', 'skin')):
            points, joints, tris = [], [], []
            if name == 'Boots':
                for k in 'lr':
                    ball(P[f'ball_{k}'] + [0, -P[f'ball_{k}'][1] + .02 - rig.SOLE, 0], .02 * 3 ** .5, f'ball_{k}', (1, 1 / 3 ** .5, 1))
                    ball(P[f'foot_{k}'] * [1, 0, 1] + [0, .02 - rig.SOLE, -.03], .02 * 3 ** .5, f'foot_{k}', (1, 1 / 3 ** .5, 1))
            elif name == 'Tunic':
                rows = np.arange(.95, 1.42, .02)                 # a tube round the body, its outside facing outward
                for h in rows:
                    points.extend([.15 * np.sin(a), h, .11 * np.cos(a)] for a in np.radians(range(0, 360, 10)))
                    joints.extend([rig.INDEX['pelvis' if h < 1.05 else 'spine_01' if h < 1.16 else 'spine_02' if h < 1.29 else 'spine_03']] * 36)
                for i in range(len(rows) - 1):
                    for k in range(36):
                        a, b = 36 * i + k, 36 * i + (k + 1) % 36
                        tris.extend([[a, b, a + 36], [b, b + 36, a + 36]])
            else:
                for k in 'lr':
                    ball(P[f'hand_{k}'], .03, f'hand_{k}')
                    ball((P[f'lowerarm_{k}'] + P[f'hand_{k}']) / 2, .03, f'lowerarm_{k}')
            w = np.zeros((len(points), 4))
            w[:, 0] = 1
            j = np.zeros((len(points), 4), int)
            j[:, 0] = joints
            parts.append(Part(name, np.array(points), np.array(tris), j, w, 'm', kind=kind))
        with tempfile.TemporaryDirectory() as d:
            for x in ('fighters', 'packs'):
                os.makedirs(os.path.join(d, x))
            write_fighter(os.path.join(d, 'fighters', 'test.glb'), parts, {'m': Material()})
            packs.write_pack(os.path.join(d, 'packs', 'p.glb'), [packs.as_track(s, 'Clip')])
            info = dict(frames=s.frames, contacts={k: v['planted'] for k, v in s.clip.contacts().items()})
            with open(os.path.join(d, 'animation-manifest.json'), 'w') as f:
                json.dump(dict(packs=dict(p=dict(file='packs/p.glb', clips=['Clip'])), clips=dict(Clip=info)), f)
            delivered.HOME = d
            return delivered.measure(('test', 'p', None))[0]

    @classmethod
    def setUpClass(cls):
        sys.path[:0] = [os.path.join(rig.HERE, 'qa'), os.path.join(rig.HERE, 'fighters')]
        cls.jab = clips.get('Example_Jab')

    def test_clean(self):
        r = self.play(self.jab)
        self.assertEqual(r['bad'], [])
        self.assertLess(r['slide'], 10)

    def test_sliding(self):
        r = self.play(broken(self.jab, root=np.linspace(0, .06, self.jab.frames)[:, None] * [1, 0, 0] / rig.SCALE))
        self.assertIn('slide', r['bad'])

    def test_sinking(self):
        r = self.play(broken(self.jab, root=np.array([0, -.012, 0]) / rig.SCALE))
        self.assertAlmostEqual(r['under'], 12, delta=2)
        self.assertIn('under', r['bad'])

    def test_arm_in_the_body(self):
        deep = [self.play(broken(self.jab, bone=('upperarm_r', rot(axis, np.array([a]))[0])))['arm'] for a in (60, 100, 140) for axis in np.eye(3)]
        self.assertGreater(max(deep), 20)

    def test_how_deep_a_point_is(self):
        """The exact test on a finished fighter: points at known depths under the surface of the clothes, and outside of it."""
        import delivered
        delivered.HOME = HOME
        f, rest = delivered.Fighter('stone'), np.tile(np.eye(4), (len(rig.BONES), 1, 1))
        a, b, c = (f.pose(f.torso, rest[None])[0].astype(float)[f.torso_tri[:, i]] for i in range(3))
        n, mid = np.cross(b - a, c - a), (a + b + c) / 3
        n /= np.maximum(np.linalg.norm(n, axis=1), 1e-12)[:, None]
        away = mid * [1, 0, 1] / np.linalg.norm(mid * [1, 0, 1], axis=1)[:, None]
        k = np.flatnonzero((np.abs(mid[:, 1] / f.scale - 1.15) < .15) & ((n * away).sum(1) > .8))[::25]
        k = k[f.buried(rest, mid[k] + n[k] * .004) == 0]          # those with no other layer over them
        self.assertGreater(len(k), 15)
        for deep in (.005, .02, .04):
            r = f.buried(rest, mid[k] - n[k] * deep)
            self.assertGreater((r > 0).mean(), .85)
            self.assertAlmostEqual(np.median(r[r > 0]), deep, delta=.006)
        self.assertLess((f.buried(rest, mid[k] + n[k] * .01) > 0).mean(), .1)


class Settled(unittest.TestCase):
    """The last touch on a fighter, source/fighters/settle.py."""

    def test_cloth_that_comes_out_goes_back_in(self):
        """The seat of the trousers is pushed out through the coat on purpose."""
        import json
        import shutil
        sys.path[:0] = [os.path.join(os.path.dirname(clips.__file__), d) for d in ('qa', 'fighters')]
        import check_garments
        import delivered
        import settle
        was = HOME
        with open(os.path.join(was, 'animation-manifest.json')) as f:
            pack = json.load(f)['packs']['air']['file']
        with tempfile.TemporaryDirectory() as home:
            os.makedirs(os.path.join(home, 'fighters')), os.makedirs(os.path.join(home, 'packs'))
            for f in ('animation-manifest.json', pack, 'fighters/air.glb'):
                shutil.copy(os.path.join(was, f), os.path.join(home, f))
            # Air's nine moves of the 100, which this was measured with: what the deepest of the others leave would hide what it looks for
            g = settle.Glb(os.path.join(home, pack))
            g.j['animations'] = [a for a in g.j['animations'] if a['name'] in catalog.ROLE_OF]
            j = json.dumps(g.j).encode()
            j += b' ' * (-len(j) % 4)
            with open(os.path.join(home, pack), 'wb') as f:
                f.write(struct.pack('<4sIIII', b'glTF', 2, 28 + len(j) + len(g.bin), len(j), 0x4E4F534A) + j + struct.pack('<II', len(g.bin), 0x004E4942) + g.bin)
            file = lambda: settle.Glb(os.path.join(home, 'fighters', 'air.glb'))
            try:
                check_garments.HOME = delivered.HOME = settle.HOME = home
                settle.line('air')
                g = file()
                new, coat = ({m['name']: m['primitives'][0] for m in g.j['meshes']}[n] for n in ('TrousersLining', 'Coat'))
                self.assertEqual(new['material'], coat['material'])
                tint, dye = (g.array(q['attributes']['COLOR_0']) for q in (new, coat))
                np.testing.assert_allclose(tint, np.tile(np.median(dye, axis=0), (len(tint), 1)), atol=.005)
                at = settle.Layers('air')
                seat = (at.room > .02) & (at.who.of == 'Trousers')
                self.assertGreater(seat.sum(), 60)
                _, same, count = settle.set_back(at, np.zeros(len(seat)))
                bone = settle.moved(at.who.core, np.eye(4)[None, None].repeat(len(rig.BONES), 1))[0]
                settle.save('air', at.who, settle.unit(at.who.p - bone) * (.042 * seat)[:, None], same, count)
                bad = file()
                who = check_garments.Dressed('air')
                P, M = check_garments.moved(who.A, np.eye(4)[None, None].repeat(len(rig.BONES), 1))[0], np.eye(4)[None].repeat(len(rig.BONES), 0)
                deep = seat & (at.inside > settle.INSIDE[0] + .07) & (who.p[:, 2] < -.05)
                P[deep] += settle.unit(who.p - bone)[deep] * .05  # far outside
                self.assertLess(who.noticed(P, *who.through(P, M))[0], .01)               # the lining has the colour of the coat
                who.lab[who.of == 'Trousers'] += [60, 0, 0]       # without it, the check has to see the hole
                self.assertGreater(who.noticed(P, *who.through(P, M))[0], .01)
                need = settle.comes_out(('air', 'air', 30, 0))
                self.assertGreater((need[seat] > .004).sum(), 15)      # the damage shows: 20 to 22 points, by the poses that are looked at
                again, longest = need, 0
                for k in range(3):                                # as many rounds as the real run
                    now = settle.Layers('air')
                    d, same, count = settle.set_back(now, again)
                    settle.save('air', now.who, d, same, count)
                    again, longest = settle.comes_out(('air', 'air', 30, k + 1)), max(longest, np.linalg.norm(d, axis=1).max())
                out = lambda far: np.maximum(far[seat] - settle.SPARE, 0).sum()
                self.assertLess(out(again), .2 * out(need))
            finally:
                check_garments.HOME = delivered.HOME = settle.HOME = was
            new = file()
        self.assertLess(longest, settle.SEAT + 1e-6)
        for m, k in zip(bad.j['meshes'], new.j['meshes']):
            for q, r in zip(m['primitives'], k['primitives']):
                for key, i in {**q['attributes'], 'indices': q['indices']}.items():
                    i_new = r['indices'] if key == 'indices' else r['attributes'][key]
                    if key not in ('POSITION', 'NORMAL') or settle.garment(m['name']) not in settle.DEEPEST:
                        np.testing.assert_array_equal(bad.array(i), new.array(i_new), f"{m['name']} {key}")
                    elif key == 'POSITION' and m['name'] == 'Skin':
                        face = bad.array(i)[:, 1] > 1.62
                        np.testing.assert_array_equal(bad.array(i)[face], new.array(i_new)[face])


class Looks(unittest.TestCase):
    """source/qa/check_looks.py: hair in the face, through a hood, below a headband and in the shoulder has to be noticed."""

    def test_hair_in_the_wrong_place_is_found(self):
        sys.path[:0] = [os.path.join(rig.HERE, 'qa')]
        import check_looks as looks
        import delivered
        delivered.HOME = HOME                                      # another test may have left it at a folder that is gone
        normal = looks.points

        def moved(by):
            def points_(g, p, shape=None):
                out = normal(g, p, shape)
                return out + by if 'style' in g.j['meshes'][0].get('extras', {}) else out
            return points_
        try:
            find = lambda by: (setattr(looks, 'points', moved(np.array(by))), looks.measure(('water', ['swept'], 60, ['locomotion']))['water', 'swept'])[1]
            good = find([0, 0, 0])
            for k, limit in looks.LIMIT.items():
                self.assertLessEqual(good[k][0], limit, k)
            low = find([0, -.05, .05])                            # a wig that has slipped over the eyes
            self.assertGreater(low['face'][0], 0)
            self.assertGreater(low['skin'][0], 0)
            high = find([0, .04, -.03])                           # one that stands off at the top and the back
            self.assertGreater(high['hood'][0], looks.LIMIT['hood'])
            self.assertGreater(high['band'][0], looks.LIMIT['band'])
            self.assertGreater(find([0, -.10, .03])['back'][0], looks.LIMIT['back'])
        finally:
            looks.points = normal


if __name__ == '__main__':
    unittest.main(verbosity=1)
