"""Checks glb_pack.py with a tiny two-bone character whose right answers are known. Needs only Python and numpy:

  python3 game_ready/tests/test_pack.py
"""
import json
import os
import struct
import sys
import tempfile
import unittest

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
import glb_pack as G                                              # noqa: E402

H = .5 ** .5


def turn(degrees):
    """Rotations about Z, one per angle, as x y z w."""
    a = np.radians(np.asarray(degrees, float)) / 2
    return np.c_[0 * a, 0 * a, np.sin(a), np.cos(a)]


def read(path):
    with open(path, 'rb') as f:
        return f.read()


def tiny(path):
    """What Blender would write: a hip at 1 m with an arm 1 m above it, and one triangle that hangs on both."""
    w = G.Writer()
    at = dict(POSITION=w.accessor(np.array([[0, 1, 0], [0, 2, 0], [0, 3, 0]], np.float32), 'VEC3', G.VERTICES, bounds=True),
              JOINTS_0=w.accessor(np.array([[0, 1, 0, 0]] * 3, np.uint16), 'VEC4', G.VERTICES),
              WEIGHTS_0=w.accessor(np.array([[1, 0, 0, 0], [.5, .5, 0, 0], [0, 1, 0, 0]], np.float32), 'VEC4', G.VERTICES),
              TEXCOORD_0=w.accessor(np.array([[0, 0], [1, .25], [.5, 1]], np.float32), 'VEC2', G.VERTICES),
              TEXCOORD_1=w.accessor(np.array([[0, 0], [7, 0], [0, 9]], np.float32), 'VEC2', G.VERTICES))
    bind = np.array([np.eye(4)] * 2, np.float32)
    bind[0, 3, 1], bind[1, 3, 1] = -1, -2                         # column by column, as glTF stores it
    w.save(path, {'asset': {'version': '2.0'}, 'scene': 0, 'scenes': [{'nodes': [0, 2]}],
                  'nodes': [{'name': 'hip', 'translation': [0, 1, 0], 'children': [1]}, {'name': 'arm', 'translation': [0, 1, 0]},
                            {'name': 'Body', 'mesh': 0, 'skin': 0}],
                  'meshes': [{'name': 'Body', 'primitives': [{'attributes': at, 'indices': w.accessor(np.array([0, 1, 2], np.uint32), 'SCALAR', G.INDICES)}]}],
                  'skins': [{'joints': [0, 1], 'inverseBindMatrices': w.accessor(bind.reshape(2, 16), 'MAT4')}]})


def clip(name, hip, arm, lift=0.):
    n = max(len(hip), len(arm))
    grow = lambda q: np.broadcast_to(q, (n, 4)) if len(q) == 1 else q
    return dict(name=name, rotation=dict(hip=grow(hip), arm=grow(arm)),
                translation=dict(hip=np.array([[0, 1 + lift * i, 0] for i in range(n)]), arm=np.array([[0, 1, 0]] * n)), extras=dict(frames=n))


class Pack(unittest.TestCase):
    def pack(self, *clips):
        with tempfile.TemporaryDirectory() as d:
            tiny(os.path.join(d, 'a.glb'))
            g = G.pack(os.path.join(d, 'a.glb'), os.path.join(d, 'b.glb'), list(clips))
            self.raw = read(os.path.join(d, 'b.glb'))
        return g

    def tracks(self, g, i=0):
        a = g.j['animations'][i]
        return {(g.j['nodes'][c['target']['node']]['name'], c['target']['path']): a['samplers'][c['sampler']] for c in a['channels']}

    def test_file_is_well_formed(self):
        g = self.pack(clip('wave', turn([0, 45, 90]), turn([0, 0, 0])))
        size = struct.unpack_from('<I', self.raw, 8)[0]
        n = struct.unpack_from('<I', self.raw, 12)[0]
        self.assertEqual((size, n % 4, self.raw[16:20], self.raw[24 + n:28 + n]), (len(self.raw), 0, b'JSON', b'BIN\0'))
        self.assertEqual(json.loads(self.raw[20:20 + n]), g.j)
        for a in g.j['accessors']:
            step = np.dtype(G.KIND[a['componentType']]).itemsize
            v = g.j['bufferViews'][a['bufferView']]
            self.assertEqual((v['byteOffset'] % 4, a.get('byteOffset', 0) % step), (0, 0))
            self.assertLessEqual(a.get('byteOffset', 0) + a['count'] * G.SIZE[a['type']] * step, v['byteLength'])
        self.assertNotIn('extensionsUsed', g.j)

    def test_turning_the_hip_carries_the_arm(self):
        g = self.pack(clip('wave', turn([0, 45, 90]), turn([0, 0, 0])))
        w = G.play(g, 'wave')
        np.testing.assert_allclose(w[:, 1, :3, 3], [[0, 2, 0], [-H, 1 + H, 0], [-1, 1, 0]], atol=1e-4)
        np.testing.assert_allclose(G.skinned(g, w[2]), [[0, 1, 0], [-1, 1, 0], [-2, 1, 0]], atol=1e-4)
        np.testing.assert_allclose(G.skinned(g, G.play(g)[0]), [[0, 1, 0], [0, 2, 0], [0, 3, 0]], atol=1e-6)

    def test_thirty_frames_a_second_from_zero(self):
        g = self.pack(clip('wave', turn(np.linspace(0, 90, 46)), turn([0])))
        t = g.array(self.tracks(g)['hip', 'rotation']['input'])[:, 0]
        np.testing.assert_allclose(t, np.arange(46) / 30, atol=1e-6)
        a = g.j['accessors'][self.tracks(g)['hip', 'rotation']['input']]
        self.assertEqual((a['min'], round(a['max'][0], 6)), ([0.], 1.5))

    def test_still_bones_cost_one_key_or_none(self):
        g = self.pack(clip('wave', turn([0, 45, 90]), turn([30, 30, 30])), clip('other', turn([0, 45, 90]), turn([0, 0, 0])))
        self.assertEqual(g.j['accessors'][self.tracks(g)['arm', 'rotation']['output']]['count'], 1)
        self.assertNotIn(('arm', 'translation'), self.tracks(g))
        self.assertIn(('arm', 'rotation'), self.tracks(g, 1))      # it moves in the first clip, so the second must say where it is
        g = self.pack(clip('wave', turn([0, 45, 90]), turn([0, 0, 0])))
        self.assertNotIn(('arm', 'rotation'), self.tracks(g))

    def test_the_hip_may_travel(self):
        g = self.pack(clip('step', turn([0, 0, 0]), turn([0, 1, 2]), lift=.1))
        np.testing.assert_allclose(G.play(g, 'step')[:, 0, 1, 3], [1, 1.1, 1.2], atol=1e-6)

    def test_no_change_of_sign_on_the_way(self):
        q = turn([0, 40, 80])
        q[1] *= -1
        v = self.array_of(self.pack(clip('wave', q, turn([0]))), 'hip')
        self.assertTrue(((v[1:] * v[:-1]).sum(1) > 0).all())

    def test_a_full_turn_stays_a_full_turn(self):
        g = self.pack(clip('spin', turn(np.linspace(0, 360, 31)), turn([0])))
        v = self.array_of(g, 'hip')
        self.assertTrue(((v[1:] * v[:-1]).sum(1) > 0).all())
        np.testing.assert_allclose(G.play(g, 'spin')[15, 1, :3, 3], [0, 0, 0], atol=1e-3)

    def array_of(self, g, bone):
        return g.array(self.tracks(g)[bone, 'rotation']['output'])

    def test_two_names_share_one_motion(self):
        a, b = clip('one', turn(np.linspace(0, 90, 46)), turn([0])), clip('two', turn(np.linspace(0, 90, 46)), turn([0]))
        alone = len(self.pack(a).bin)
        g = self.pack(a, b)
        self.assertEqual(self.tracks(g, 0), self.tracks(g, 1))
        self.assertEqual(len(g.bin), alone)
        self.assertEqual([x['name'] for x in g.j['animations']], ['one', 'two'])

    def test_weights_add_up_exactly(self):
        w = G.whole(np.random.default_rng(1).random((500, 4)))
        self.assertEqual(set(w.astype(int).sum(1)), {65535})

    def test_mesh_numbers_survive(self):
        g = self.pack(clip('wave', turn([0, 45, 90]), turn([0])))
        at = g.j['meshes'][0]['primitives'][0]['attributes']
        kinds = {k: g.j['accessors'][i]['componentType'] for k, i in at.items()}
        self.assertEqual(kinds, dict(POSITION=5126, JOINTS_0=5121, WEIGHTS_0=5123, TEXCOORD_0=5123, TEXCOORD_1=5126))
        np.testing.assert_allclose(g.array(at['TEXCOORD_0']), [[0, 0], [1, .25], [.5, 1]], atol=1e-5)
        np.testing.assert_allclose(g.array(at['TEXCOORD_1']), [[0, 0], [7, 0], [0, 9]])           # beyond the picture: kept as it is

    def test_a_cut_off_file_is_refused(self):
        with tempfile.TemporaryDirectory() as d:
            p = os.path.join(d, 'a.glb')
            tiny(p)
            with open(p, 'r+b') as f:
                f.truncate(os.path.getsize(p) - 10)
            self.assertRaises(ValueError, G.Glb, p)


if __name__ == '__main__':
    unittest.main(argv=[sys.argv[0]])
