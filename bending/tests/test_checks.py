"""A check that never fails is worth nothing: here motion is broken on purpose, and every check has to notice.

  python3 bending/tests/test_checks.py
"""
import copy
import os
import sys
import tempfile
import unittest

for _v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS'):
    os.environ.setdefault(_v, '1')
import numpy as np                                                # noqa: E402

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'source'))
import rig                                                        # noqa: E402
import checks                                                     # noqa: E402
import clips                                                      # noqa: E402
import motion                                                     # noqa: E402,F401
from motion.solve import refresh                                  # noqa: E402
from motion.vec import Z, rot                                     # noqa: E402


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
                for h, bone in ((1.0, 'pelvis'), (1.1, 'spine_01'), (1.22, 'spine_02'), (1.36, 'spine_03')):
                    for a in np.radians(range(0, 360, 10)):
                        for up in (-.05, 0, .05):
                            ball(np.array([.15 * np.sin(a), h + up, .11 * np.cos(a)]), .004, bone)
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


if __name__ == '__main__':
    unittest.main(verbosity=1)
