"""The faces in the files: every fighter in every outfit has the same shapes, lids shut, lips part, and nothing comes through a cheek.

    python3 bending/tests/test_faces.py            (FORGE_BENDING=<folder> for another library)
"""
import json
import os
import sys
import unittest

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, 'game_ready'))
from glb_pack import Glb                                          # noqa: E402

HOME = os.environ.get('FORGE_BENDING') or os.path.join(ROOT, 'bending')
with open(os.path.join(HOME, 'fighters', 'fighters.json')) as text:
    TABLE = json.load(text)
NAMES = [*TABLE['fighters'], *TABLE.get('outfits', {})]
WHOLE = 'focus', 'effort', 'pain', 'smirk'
HALVES = [n + '_mouth' for n in WHOLE]
HANDS = ['fist_l', 'fist_r', 'open_l', 'open_r']
WANTED = {'Skin': {'blink', 'breath', *WHOLE, *HALVES, *HANDS}, 'Eyes': {'blink', 'look_side', 'look_up'}, 'Mouth': set(HALVES), 'Brows': set(WHOLE),
          'Lashes': {'blink', *WHOLE}}


class Face:
    def __init__(self, name):
        self.g = g = Glb(os.path.join(HOME, 'fighters', name + '.glb'))
        self.mesh = {m['name']: m for m in g.j['meshes']}
        self.scale = next(n for n in g.j['nodes'] if n.get('name') == 'Armature')['scale'][0]

    def at(self, mesh, **weights):
        """Points of a mesh with a face on, in metres; the triangles."""
        m = self.mesh[mesh]
        p = m['primitives'][0]
        v = self.g.array(p['attributes']['POSITION']).astype(float)
        for k, name in enumerate(m['extras']['targetNames']):
            if name in weights:
                v = v + weights[name] * self.g.array(p['targets'][k]['POSITION'])
        return v * self.scale, self.g.array(p['indices']).reshape(-1, 3).astype(int)


def in_front(points, v, t):
    """For each point: does the skin (v, t) lie before it, seen from the front?"""
    near = v[t][..., :2]                                          # only triangles that can cover one of them
    t = t[((near.max(1) >= points[:, :2].min(0)) & (near.min(1) <= points[:, :2].max(0))).all(1)]
    a, b, c = (v[t[:, k]] for k in range(3))
    cross = lambda u, w: u[..., 0] * w[..., 1] - u[..., 1] * w[..., 0]
    area = cross(b - a, c - a)
    keep = area > 1e-10                                           # that face us
    a, b, c, area = a[keep], b[keep], c[keep], area[keep]
    p = points[:, None]
    s = np.stack([cross(b - p, c - p), cross(c - p, a - p), cross(a - p, b - p)], -1) / area[None, :, None]
    z = s[..., 0] * a[:, 2] + s[..., 1] * b[:, 2] + s[..., 2] * c[:, 2]
    return ((s >= -1e-6).all(-1) & (z > points[:, None, 2])).any(1)


def every(test):
    """Run a test on every file and report each one that fails."""
    def run(self):
        for name, face in self.all.items():
            with self.subTest(fighter=name):
                test(self, face)
    run.__name__, run.__doc__ = test.__name__, test.__doc__
    return run


class Faces(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.all = {n: Face(n) for n in NAMES}

    @every
    def test_every_file_has_every_shape_with_its_name(self, face):
        for part, wanted in WANTED.items():
            m = face.mesh[part]
            names = m['extras']['targetNames']
            self.assertLessEqual(wanted, set(names), part)
            self.assertEqual(len(names), len(set(names)))
            self.assertEqual(m['weights'], [0] * len(names))
            for p in m['primitives']:
                self.assertEqual(len(p['targets']), len(names))
                # three.js adds the normals a second time where one shape has some and another has none
                self.assertTrue(all(set(t) == {'POSITION', 'NORMAL'} for t in p['targets']))
        self.assertFalse(face.g.j.get('extensionsRequired'))

    @every
    def test_moves_are_sound(self, face):
        for part, wanted in WANTED.items():
            m = face.mesh[part]
            p = m['primitives'][0]
            n = face.g.array(p['attributes']['NORMAL'])
            for name, t in zip(m['extras']['targetNames'], p['targets']):
                d, turn = face.g.array(t['POSITION']), face.g.array(t['NORMAL'])
                self.assertEqual(len(d), len(n))
                self.assertTrue(np.isfinite(d).all() and np.isfinite(turn).all())
                far = np.linalg.norm(d, axis=1).max()
                # a shape that is no job of this part may be next to nothing, but one that is has to do something
                self.assertTrue((5e-5 if name in wanted else 0) <= far < .05, f'{part} {name}: {far * 1000:.2f} mm')
                self.assertLess(np.abs(np.linalg.norm(n + turn, axis=1) - 1).max(), .05, f'{part} {name}: normals')

    def eye(self, face, side):
        """The middle of the pupil and a grid over the eye as far as it is open."""
        v, _ = face.at('Eyes')
        v = v[v[:, 0] * side > 0]
        pupil = v[v[:, 2].argmax()]
        return pupil, pupil + np.array([[x * .001, y * .001, -.008] for x in range(-7, 8, 2) for y in range(-9, 8)])

    @every
    def test_lids_shut_and_open(self, face):
        for side in (1, -1):
            pupil, grid = self.eye(face, side)
            self.assertFalse(in_front(pupil[None], *face.at('Skin'))[0], 'the pupil is hidden')
            self.assertTrue(in_front(grid, *face.at('Skin', blink=1)).all(), 'a gap between shut lids')
            self.assertFalse(in_front(pupil[None], *face.at('Skin', focus=1))[0], 'nobody fights with shut eyes')
        self.assertGreater(face.mesh['Skin']['extras']['closed']['blink'], .97)

    @every
    def test_the_ball_never_comes_through_a_lid(self, face):
        """Half way through a blink, too."""
        for w in (.25, .5, .75, 1):
            v, t = face.at('Skin', blink=w)
            ball, _ = face.at('Eyes', blink=w)
            for side in (1, -1):
                b = ball[ball[:, 0] * side > 0]
                fit = np.linalg.lstsq(np.c_[2 * b, np.ones(len(b))], (b ** 2).sum(1), rcond=None)[0]       # the sphere through them
                m, radius = fit[:3], np.sqrt(fit[3] + (fit[:3] ** 2).sum())
                far = np.linalg.norm(v - m, axis=1)
                lid = far[(far < .03) & (v[:, 2] > m[2] + .3 * radius)]
                rest = np.linalg.norm(face.at('Skin')[0] - m, axis=1)
                rest = rest[(rest < .03) & (v[:, 2] > m[2] + .3 * radius)]
                self.assertGreater(lid.min(), min(rest.min(), radius) - .0004, w)

    @every
    def test_lips_are_closed_and_part(self, face):
        teeth, _ = face.at('Mouth')
        front = teeth[teeth[:, 2] > np.percentile(teeth[:, 2], 60)]
        self.assertTrue(in_front(front - [0, 0, .0008], *face.at('Skin')).mean() > .99, 'teeth between closed lips')
        for name, open_ in (('focus_mouth', 0), ('smirk_mouth', 0), ('pain_mouth', .006), ('effort_mouth', .018)):
            v, t = face.at('Skin', **{name: 1})
            m, _ = face.at('Mouth', **{name: 1})
            x = np.median(front[:, 0])
            column = np.array([[x, y, m[:, 2].min()] for y in np.arange(m[:, 1].min(), m[:, 1].max(), .001)])
            gap = .001 * (~in_front(column, v, t)).sum()
            self.assertGreaterEqual(gap + 1e-9, open_, name)
            if not open_:
                self.assertLess(gap, .004, name)

    def rim(self, face, m, v):
        """How far back the corners of the lips are: where the inside of the mouth is sewn to the skin."""
        a, b = face.at('Mouth')[0], face.at('Skin')[0]
        near = np.linalg.norm(a[:, None] - b[None], axis=2).min(1) < 2e-4
        return m[near, 2].min()

    @every
    def test_nothing_comes_through_the_cheeks(self, face):
        for name in (None, *HALVES):
            w = {name: 1} if name else {}
            v, t = face.at('Skin', **w)
            m, _ = face.at('Mouth', **w)
            # from both sides nothing of the mouth is to be seen; from the front only what lies between the corners of the lips
            f = self.rim(face, m, v)
            for turn in ([[0, 0, -1], [0, 1, 0], [1, 0, 0]], [[0, 0, 1], [0, 1, 0], [-1, 0, 0]]):
                turn = np.array(turn, float).T
                clear = ~in_front(m @ turn - [0, 0, .003], v @ turn, t) & (m[:, 2] < f - .002)          # behind the corners of the lips
                self.assertEqual(clear.sum(), 0, f'{name}: comes out at the side')
            clear = m[~in_front(m - [0, 0, .001], v, t)]
            self.assertLess(np.ptp(clear[:, 0]) if len(clear) else 0, .075, f'{name}: beside the lips')

    @every
    def test_expressions_differ(self, face):
        """Brows go down in a fight and the jaw opens in a shout; a smirk lifts one corner of the mouth."""
        brows = lambda **w: face.at('Brows', **w)[0]
        still = brows()
        inner = np.abs(still[:, 0]) < np.percentile(np.abs(still[:, 0]), 25)
        self.assertLess((brows(focus=1) - still)[inner, 1].mean(), -.002)
        skin, _ = face.at('Skin')
        d = face.at('Skin', smirk_mouth=1)[0] - skin
        left, right = (np.linalg.norm(d[skin[:, 0] * s > .01], axis=1).max() for s in (1, -1))
        self.assertGreater(left, 2.5 * right)


if __name__ == '__main__':
    unittest.main()
