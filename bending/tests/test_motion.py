"""Does the motion solver keep its promises?   python3 bending/tests/test_motion.py      (Python and numpy, no Blender)"""
import os
import sys
import unittest

for _v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS'):
    os.environ.setdefault(_v, '1')
import numpy as np                                                # noqa: E402

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'source'))
import rig                                                        # noqa: E402
import checks                                                     # noqa: E402
import clips                                                      # noqa: E402
import motion                                                     # noqa: E402,F401
from motion.clip import Clip                                      # noqa: E402
from motion.gait import gait                                      # noqa: E402
from motion.solve import match, ready, solve                      # noqa: E402
from moves import _tests                                          # noqa: E402


class Skeleton(unittest.TestCase):
    def test_rest_pose(self):
        self.assertEqual(len(rig.BONES), 65)
        W = rig.pose_world(rig.REST_Q[None])[0]
        self.assertLess(np.abs(W @ rig.IBM - np.eye(4)).max(), 1e-9)
        P = rig.motion_joints()
        self.assertGreater(P['hand_l'][0], .5)                    # left is +X
        self.assertLess(P['ball_l'][1], P['foot_l'][1])           # it looks along -Y
        self.assertTrue(1.6 < P['Head'][2] < 1.9)                 # +Z is up

    def test_quaternions(self):
        q = np.random.default_rng(1).normal(size=(500, 4))
        m = rig.quat_matrix(q)
        self.assertLess(np.abs(rig.quat_matrix(rig.matrix_quat(m)) - m).max(), 1e-12)

    def test_tracks_there_and_back(self):
        s = clips.get('Example_Jab')
        P, D = rig.tracks_to_motion(s.rot, s.loc)
        rot, loc = rig.solver_to_tracks(D, P)
        self.assertLess(np.abs(np.abs((rot * s.rot).sum(2)) - 1).max(), 1e-9)
        self.assertLess(max(np.abs(loc[b] - s.loc[b]).max() for b in loc), 1e-9)


class Solver(unittest.TestCase):
    def test_every_trial_clip_keeps_the_limits(self):
        for name in [*_tests.CLIPS, 'Example_Jab']:
            with self.subTest(clip=name):
                self.assertEqual(checks.check(clips.get(name))['bad'], [])

    def test_a_jump_is_a_parabola(self):
        s = solve(Clip('Hop', 40).guard(40).leap(12, 28, L=(*Clip('x', 9).home('L'),), R=(*Clip('x', 9).home('R'),)))
        a = np.diff(s.com[12:27, 2], 2) * rig.FPS ** 2
        self.assertLess(np.abs(a + 9.81).max(), .4)
        side = np.diff(s.com[12:27, :2], 2, axis=0) * rig.FPS ** 2
        self.assertLess(np.abs(side).max(), .3)

    def test_it_ends_exactly_in_the_guard(self):
        q, p = ready()
        s = clips.get('Example_Jab')
        for i in (0, -1):
            keep = np.arange(65) != rig.INDEX['root']
            self.assertGreater(np.abs((s.rot[i] * q).sum(1))[keep].min(), 1 - 1e-9)
            self.assertLess(np.abs(s.loc['pelvis'][i] - p).max(), 1e-9)

    def test_the_other_side_is_a_mirror_image(self):
        def one(mirrored):
            m = Clip('Side', 30).step('L', 4, 10, (.40, .20, 10)).step('L', 18, 25, Clip('x', 9).home('L'))
            m.k(12, sink=.15, handL=(.30, .45, .10), chest=(20, 8, 4))
            m.guard(30)
            return m.mirror('Side') if mirrored else m
        a, b = solve(one(False)), solve(one(True))
        for bone, other in (('hand_l', 'hand_r'), ('foot_l', 'foot_r'), ('Head', 'Head'), ('lowerarm_r', 'lowerarm_l')):
            self.assertLess(np.abs(a.P[bone] * [-1, 1, 1] - b.P[other]).max(), .004, bone)

    def test_a_step_right_at_the_start_does_not_jerk(self):
        """Found while making the dodge: the body used to jump 13 cm on frames 2 and 3."""
        m = Clip('Fast', 26).step('L', 2, 7.5, (.55, .20, 0), lift=.05).step('L', 14, 20, Clip('x', 9).home('L'))
        s = match(solve(m.k(6, sink=.12).guard(26)), ready(), ready())
        v = np.linalg.norm(np.diff(s.P['pelvis'], axis=0), axis=1)
        self.assertLess(v[:3].max(), .035)                        # metres a frame: the first push of a fast step, no more

    def test_a_walk_keeps_up_with_the_ground(self):
        m = Clip('Walk', 31, loop=True)
        gait(m, (0, 1.4))
        s = solve(m)
        for k in 'lr':
            on = s.planted[k][:-1] & s.planted[k][1:]
            v = np.diff(s.P[f'ball_{k}'], axis=0)[on] * rig.FPS     # a standing foot runs back with the ground: motion y is backward
            self.assertGreater(on.sum(), 10)
            self.assertLess(np.abs(np.median(v[:, 1]) - 1.4), .02)
        self.assertLess(checks.check(s)['slide'], 5)

    def test_hands_stay_out_of_the_robe(self):
        """Hands that are asked to go into the belly, or into the small of the back, come to rest on the robe without a jump."""
        front = Clip('Fold', 48).k(16, handL=(.02, .20, -.22), handR=(-.02, .20, -.34)).k(32, handL=(.02, .20, -.32), handR=(-.02, .20, -.34))
        rear, lay = Clip('Behind', 48), dict(pointL=(-.9, 0, -.4), palmL=(0, -1, 0), pointR=(.9, 0, -.4), palmR=(0, -1, 0))
        for f, l, r in ((12, (.42, .02, -.42), (-.42, .02, -.42)), (22, (.10, -.16, -.40), (-.10, -.16, -.40)), (38, (.42, .02, -.42), (-.42, .02, -.42))):
            rear.k(f, handL=l, handR=r, **(lay if f == 22 else {}))
        for m in (front, rear):
            r = checks.check(match(solve(m.guard(48)), ready(), ready()))
            self.assertLessEqual(r['arm'], checks.LIMIT['arm'], m.name)
            self.assertLess(r['turn'], 90, m.name)


if __name__ == '__main__':
    unittest.main(verbosity=1)
