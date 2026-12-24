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
from motion import drape                                          # noqa: E402
from motion.clip import Clip                                      # noqa: E402
from motion.gait import gait                                      # noqa: E402
from motion.solve import match, ready, solve                      # noqa: E402
sys.path.insert(0, os.path.join(rig.HERE, 'qa'))
import bodywork                                                   # noqa: E402
from strikes import bend                                          # noqa: E402
from moves import _tests                                          # noqa: E402


class Skeleton(unittest.TestCase):
    def test_rest_pose(self):
        self.assertEqual((len(rig.BODY), len(rig.BONES), rig.BONES[:65]), (65, 65 + len(rig.DRAPE), rig.BODY))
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


class Cloth(unittest.TestCase):
    """The cloth bones: they swing away from the body, come to rest, and leave everything else alone."""
    def angles(self, name):
        s = clips.get(name)
        return s, {b: np.array([drape.angles_of(q, rig.INDEX[b]) for q in s.rot[:, rig.INDEX[b]]]) for b in drape.CLOTH}

    def test_which_way_is_out(self):
        for b, sign in (('skirt_front_l', 1), ('skirt_back_l', -1)):                 # forward is +Z in the file
            rot = rig.REST_Q[None].copy()
            c = drape.CLOTH[b]
            drape.write(rot, rig.INDEX[b], np.array([[c.pitch[0] or c.pitch[1], c.side[0] or c.side[1]]], float))
            M = rig.pose_world(rot)[0] @ rig.IBM
            p = np.array([.11, .5, 0, 1])
            moved = (M[rig.INDEX[b]] @ p - p)[:3]
            self.assertGreater(moved[2] * sign, .05, b + ' swings into the legs')
            self.assertGreater(moved[0], .02, b + ' swings into the other leg')

    def test_never_into_the_leg_and_never_too_far(self):
        for name in ('Example_Jab', 'Earth_Slab_Shot_Quick', 'Jog_Forward'):
            _, a = self.angles(name)
            for b, c in drape.CLOTH.items():
                for i, (low, high) in enumerate((c.pitch, c.side)):
                    self.assertGreaterEqual(a[b][:, i].min(), low - 1e-6, f'{name} {b}')
                    self.assertLessEqual(a[b][:, i].max(), high + 1e-6, f'{name} {b}')
            self.assertGreater(np.ptp(a['skirt_back_l'][:, 0]), 3., 'the skirt does not move')

    def test_it_stops_at_the_floor(self):
        flat, a = np.eye(3)[None].repeat(20, 0), np.tile([-12., 0.], (20, 1))
        level = flat @ np.array([[1, 0, 0], [0, .2, -.98], [0, .98, .2]])            # a thigh nearly level: swinging out means swinging down
        for turned, height in ((flat, .9), (level, .9), (level, .2)):
            P = np.tile([0., 0., height], (20, 1))
            share = drape.on_the_floor('skirt_front_l', a, P, turned)
            end = np.array([.05, -.12, -drape.END])
            hung, swung = (turned[0] @ end + P[0])[2], (turned[0] @ drape.rot((1., 0, 0), a[0, 0] * share[0, 0]) @ end + P[0])[2]
            self.assertGreaterEqual(swung, min(hung, drape.NEAR) - .01)
            self.assertTrue(height < .5 or share.min() > .99, 'it is held back in the air')

    def test_it_hangs_the_same_in_every_guard_and_flows_round_a_loop(self):
        q, _ = ready()
        s, _ = self.angles('Earth_Slab_Shot_Quick')
        for b in drape.CLOTH:
            for i in (0, -1):
                self.assertGreater(abs(s.rot[i, rig.INDEX[b]] @ q[rig.INDEX[b]]), 1 - 1e-9)
        _, a = self.angles('Jog_Forward')
        for b, v in a.items():
            self.assertLess(np.abs(v[0] - v[-1]).max(), 1e-4, b)          # degrees
            self.assertLess(np.abs((v[1] - v[0]) - (v[-1] - v[-2])).max(), 4., b)


class Life(unittest.TestCase):
    def test_wind_up_and_follow_through(self):
        def chest(life):
            m = Clip('Throw', 40).k(14, chest=(-27, 6.4, 0)).k(20, chest=(30, 6.4, 0)).k(30, chest=(30, 6.4, 0))
            m.life = life
            return m.guard(40).fine()[2]['chest'][:, 0]
        dead, live = chest(0.), chest(1.)
        self.assertLess(live[13 * 8 - 20:13 * 8 + 12].min(), dead[13 * 8 - 20:13 * 8 + 12].min() - 1., 'no wind-up')
        self.assertGreater(live[18 * 8:24 * 8].max(), dead[18 * 8:24 * 8].max() + 1., 'no follow-through')
        self.assertLess(np.abs(live - dead)[[0, -1]].max(), 1e-9)

    def test_the_frozen_stay_frozen(self):
        m = Clip('Ice', 40)
        m.quiet = ((-9, 20),)
        still, t, _ = m.guard(40).fine()
        n = Clip('Ice', 40)
        n.life = 0
        self.assertLess(np.abs(still['chest'] - n.guard(40).fine()[0]['chest'])[:20].max(), 1e-9)


class Carriage(unittest.TestCase):
    """How a body carries itself: gaits, stances, the take-off and the landing (numbers of qa/bodywork.py)."""
    def numbers(self, name):
        s = clips.get(name)
        return bodywork.measure(name, s.P, s.D)

    def test_runners_lean_swing_against_the_hips_and_hold_the_head_still(self):
        for name, lean in (('Walk_Forward', (5, 11)), ('Jog_Forward', (13, 24)), ('Sprint_Loop', (24, 36))):
            with self.subTest(clip=name):
                r = self.numbers(name)
                self.assertTrue(lean[0] < r['lean'] < lean[1], r['lean'])
                self.assertGreater(r['hips'], 10)
                self.assertLess(r['against'], -.9, 'the shoulders do not turn against the hips')
                self.assertLess(r['cross'], -.8, 'an arm swings with the leg of its own side')
                self.assertLess(r['head'], 1.5, 'the head turns with the shoulders')
                self.assertGreater(r['gaze'], .7, 'the face tips up while the head rises')

    def test_whoever_stands_breathes_and_shifts_his_weight(self):
        for name in bodywork.STANCES:
            with self.subTest(clip=name):
                r = self.numbers(name)
                self.assertTrue(1. < r['breath'] < 3.5, r['breath'])            # cm
                self.assertTrue(3.5 < r['shift'] < 20, r['shift'])

    def test_the_legs_are_open_before_they_leave_the_ground(self):
        s = clips.get('Jump_Start')
        off = next(e['frame'] for e in s.clip.events if e['name'] == 'leap') - 1
        for k in 'lr':
            self.assertLess(bend(s.P, f'thigh_{k}', f'calf_{k}', f'foot_{k}')[off], 25)
        self.assertGreater(self.numbers('Jump_Start')['dip'], 20)

    def test_a_landing_runs_up_through_the_body(self):
        s, r = clips.get('Land_Soft'), self.numbers('Land_Soft')
        trunk = s.P['neck_01'] - s.P['pelvis']
        folded = int(np.arctan2(-trunk[:, 1], trunk[:, 2]).argmax()) + 1
        self.assertGreaterEqual(folded, r['at'] + 2, 'hips and back give at the same moment')
        self.assertGreater(r['dip'], 45)
        self.assertLess(r['soft'], 3.5)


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
            keep = np.arange(len(rig.BONES)) != rig.INDEX['root']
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

    def test_flips_turn_the_way_bodies_in_the_air_do(self):
        """The middle of the body flies on a parabola, its momentum stays the same, and the turn swells and fades without a jerk around a wide open body."""
        from moves.acrobatics import AXIS, turning
        for name, axis, sign in (('DoubleJump_FrontFlip', 1, 1), ('DoubleJump_BackFlip', 1, -1), ('DoubleJump_SideFlip_Left', 2, 1), ('DoubleJump_SideFlip_Right', 2, -1)):
            with self.subTest(clip=name):
                s = clips.get(name)
                rate, inertia = turning(s, AXIS[axis])
                aloft = slice(10, 21)                             # wound up, and still well away from the floor
                momentum = (rate * inertia * sign)[aloft]
                self.assertGreater(momentum.min(), 0)
                self.assertLess(np.ptp(momentum) / momentum.mean(), .20)
                spin = np.diff(s.clip.sheet()['tumble'][:, axis]) * rig.FPS * sign
                self.assertLess(np.abs(np.diff(spin)[:36]).max(), 110, 'the turn starts or stops with a jerk')      # degrees a second, from one frame to the next
                self.assertLess(spin[:36].max(), 620, 'a cramped ball')
                reach = np.mean([np.linalg.norm(s.P[b] - s.com, axis=1) for b in ('hand_l', 'hand_r', 'foot_l', 'foot_r')], 0)
                self.assertGreater(reach[aloft].min(), .70, 'a cramped ball')                                       # hands and feet, metres from the middle
                fall = np.diff(s.com[3:27, 2], 2) * rig.FPS ** 2
                self.assertLess(np.abs(fall + 9.81).max(), 2.5)                # m/s2 between single frames: 3 mm

    def test_flips_are_bodies_and_not_boards(self):
        """Soft knees that never lock or snap, one leg ahead of the other, a back that bends both ways, hips before chest, and knees that take the landing."""
        from motion.vec import back
        from qa.strikes import bend
        for name, side, land in (('DoubleJump_FrontFlip', False, 29), ('DoubleJump_BackFlip', False, 29), ('DoubleJump_SideFlip_Left', True, 28), ('DoubleJump_SideFlip_Right', True, 29)):
            with self.subTest(clip=name):
                s = clips.get(name)
                knee = np.array([bend(s.P, f'thigh_{k}', f'calf_{k}', f'foot_{k}') for k in 'lr'])
                air = knee[:, :land - 1]
                self.assertGreater(air.min(), 20, 'a locked knee')                      # degrees
                self.assertLess(air[:, 5:].max(), 102, 'a cramped ball')
                self.assertLess(np.abs(np.diff(air[:, 5:], axis=1)).max(), 21, 'a knee snaps')     # from one frame to the next, up to the floor
                self.assertGreater(np.abs(air[0] - air[1])[7:22].max(), 15, 'both legs do the same')
                self.assertGreater(knee[:, land:land + 7].max(), 105, 'a stiff landing')
                R = back(s.D['pelvis']) @ s.D['spine_03']
                spine = np.degrees(np.arcsin(np.clip(R[:, 0, 2] if side else -R[:, 1, 2], -1, 1)))[2:land]
                self.assertGreater(np.ptp(spine), 45, 'a stiff back')
                self.assertGreater(min(spine.max(), -spine.min()), 12, 'the back only bends one way')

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
