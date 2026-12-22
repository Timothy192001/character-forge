"""The maths behind the checks, the cameras, the comparison and the pose solver, against known answers (numpy only)."""
import copy
import importlib.util
import json
import os
import sys
import unittest
from unittest import mock

import support

if 'bpy' not in sys.modules and importlib.util.find_spec('bpy') is None:       # outside Blender the scripts only have to load
    sys.modules.update({m: mock.MagicMock() for m in ('bpy', 'blf', 'mathutils', 'mathutils.bvhtree')})

import numpy as np                                                # noqa: E402

import compare_bending                                            # noqa: E402
import good_motion                                                # noqa: E402
import motion_quality as mq                                       # noqa: E402
import qa_cameras as cams                                         # noqa: E402
import qa_diff                                                    # noqa: E402
import qa_limits as lim                                           # noqa: E402
import qa_metrics as met                                          # noqa: E402
import qa_report                                                  # noqa: E402
import run_bending_qa as qa                                       # noqa: E402
import showcase                                                   # noqa: E402
import ws_channels                                                # noqa: E402
import ws_moves                                                   # noqa: E402
import ws_rig                                                     # noqa: E402
import ws_solver as sol                                           # noqa: E402
from good_motion import X, Y, Z, rot                              # noqa: E402

BODY = os.path.join(support.ROOT, 'assets', 'ubc', 'Base Characters', 'Godot - UE', 'Superhero_Male_FullBody.gltf')
N = 30
F = np.arange(1, N + 1, dtype=float)                              # frame numbers
still = lambda n=N: np.tile(np.eye(3), (n, 1, 1))
turns = lambda deg, axis=Z: np.array([rot(axis, a) for a in deg])
glide = lambda t0, size=1., width=1.4: size / (1 + np.exp(-(F - t0) / width))      # fastest at exactly t0
along = lambda v, axis=X: np.asarray(v, float)[:, None] * axis


def rest_joints():
    """Rest positions of the 65 joints in world metres, read straight from the body file in this repository."""
    with open(BODY, encoding='utf-8') as f:
        nodes = json.load(f)['nodes']
    up = {c: i for i, n in enumerate(nodes) for c in n.get('children', ())}

    def matrix(i):
        n = nodes[i]
        x, y, z, w = n.get('rotation', (0, 0, 0, 1))
        m = np.eye(4)
        m[:3, :3] = np.array([[1-2*(y*y+z*z), 2*(x*y-z*w), 2*(x*z+y*w)], [2*(x*y+z*w), 1-2*(x*x+z*z), 2*(y*z-x*w)],
                              [2*(x*z-y*w), 2*(y*z+x*w), 1-2*(x*x+y*y)]]) * n.get('scale', (1, 1, 1))
        m[:3, 3] = n.get('translation', (0, 0, 0))
        return matrix(up[i]) @ m if i in up else m
    at = {n.get('name'): matrix(i)[:3, 3] for i, n in enumerate(nodes) if n.get('name') in ws_rig.PARENT}
    return {b: np.array([at[b][0], -at[b][2], at[b][1]]) * ws_rig.SCALE + (0, 0, ws_rig.LIFT) for b in ws_rig.BONES}


class Timing(unittest.TestCase):
    """motion_quality.py"""

    def test_speeds(self):
        self.assertTrue(np.allclose(mq.turn_speed({'b': turns(3 * F)}, 'b'), 3))
        P = {'b': along(.02 * F), 'c': along(.05 * F)}
        self.assertTrue(np.allclose(mq.move_speed(P, 'b'), 20))
        self.assertTrue(np.allclose(mq.move_speed(P, 'c', 'b'), 30))

    def test_peak_between_frames(self):
        between = np.arange(1, N) + .5                            # speeds sit half-way between two frames
        t, size = mq.peak(100 - (between - 12.8) ** 2, 5, 25)
        self.assertAlmostEqual(t, 12.8, 6)
        self.assertGreater(size, 99)
        self.assertAlmostEqual(mq.peak(between, 5, 10)[0], 10.5)  # still rising at the end of the window

    def test_crossing(self):
        self.assertAlmostEqual(mq.crossing(F, 1, N, 12.25), 12.25)
        self.assertAlmostEqual(mq.crossing(-F, 1, N, -12.25, rising=False), 12.25)
        self.assertEqual(mq.crossing(F, 14, N, 12.25), 14)        # already past it when the window opens
        self.assertIsNone(mq.crossing(F, 1, 10, 12.25))

    def strike(self, hips, chest, wrist, tips, **ev):
        D = {'pelvis': turns(glide(hips, 40)), 'spine_03': turns(glide(chest, 60))}
        P = {'spine_03': np.zeros((N, 3))}
        for s in 'lr':
            late = 0 if s == 'l' else -6                          # the right hand only swings back, too early
            P['hand_' + s] = along(glide(wrist + late, .5))
            P['middle_04_leaf_' + s] = P['hand_' + s] + along(glide(tips + late, .15))
        return mq.whip(P, D, {'frame': 16, 'name': 'HIT', 'strike': 4, **ev})

    def test_whip_order(self):
        r = self.strike(10, 12, 14, 16)
        self.assertEqual((r['faults'], r['hand']), ([], 'l'))     # of two hands the better one counts
        self.assertAlmostEqual(r['lag_frames'], 6, 1)
        for name, t in r['peak_frames'].items():
            self.assertAlmostEqual(t, dict(hips=10, chest=12, hand=14, fingertips=16)[name], delta=.1)

    def test_whip_faults(self):
        self.assertIn('chest peak before hips', self.strike(13, 10, 14, 16)['faults'])
        self.assertIn('hand peak before chest', self.strike(9, 14, 11, 16)['faults'])
        self.assertTrue(any('hips to fingertips' in x for x in self.strike(5, 8, 12, 16.5)['faults']))
        self.assertTrue(any('hips to fingertips' in x for x in self.strike(14, 14, 14, 14)['faults']))
        self.assertTrue(self.strike(10, 12, 14, 16, hand='r')['faults'])

    def cue(self, kind, f, P=None, **k):
        P = {'pelvis': np.zeros((N, 3)), 'spine_03': np.zeros((N, 3)), 'middle_04_leaf_l': np.zeros((N, 3)), **(P or {})}
        track, lane = k.pop('track', None), k.pop('lane', None)
        return mq.cue_time(P, {}, {'frame': f, 'cue': kind, 'name': 'E', 'hand': 'l', 'foot': 'l', **k}, track, lane)

    def test_hand_cues(self):
        ramp = np.clip((F - 10) / 10, 0, 1)                       # knuckles move out from frame 10 to 20
        self.assertAlmostEqual(self.cue('reach', 19, {'middle_01_l': along(ramp, -Y)}), 19.6, 2)      # 95 % of frames 12 to 20
        self.assertAlmostEqual(self.cue('snap', 14, {'middle_04_leaf_l': along(glide(15.3))}), 15.3, 1)
        brake = np.where(F < 15, F, np.where(F < 19, 15 + (F - 15) - (F - 15) ** 2 / 8, 17))          # full speed until 15, 0 at 19
        self.assertAlmostEqual(self.cue('stop', 17, {'middle_04_leaf_l': along(brake)}), 18, 1)
        self.assertIsNone(self.cue('stop', 9, {'middle_04_leaf_l': along(F)}))

    def test_foot_and_hip_cues(self):
        down = {'ball_l': along(np.where(F == 1, 0, np.clip(16 - F, 0, 6) * .01), Z)}                 # 10 mm per frame, down at 16
        self.assertAlmostEqual(self.cue('plant', 15, down), 15.6, 3)
        up = {'ball_l': along(np.clip(F - 10, 0, None) * .005, Z)}
        self.assertAlmostEqual(self.cue('lift', 12, up), 10.8, 3)
        flat = {'ball_l': np.zeros((N, 3))}
        self.assertIsNone(self.cue('lift', 12, flat))
        self.assertIsNone(self.cue('plant', 12, flat))
        dip = along(.9 + (F - 15) ** 2 / 1000, Z)
        self.assertAlmostEqual(self.cue('low', 14, {'pelvis': dip}), 13, 3)                           # 4 mm above the lowest point
        self.assertAlmostEqual(self.cue('high', 14, {'pelvis': 2 * .9 * Z - dip}), 13, 3)

    def test_platform_and_dodge_cues(self):
        go = along(np.where(F < 12, 0, .01 * (F - 12) ** 2 / 2))                                      # speeds up steadily from 12
        self.assertAlmostEqual(self.cue('go', 13, track=go), 12 + .06 * 17.5, 1)
        self.assertAlmostEqual(self.cue('arrive', 18, track=go[::-1]), N + 1 - 12 - .06 * 17.5, 1)
        self.assertAlmostEqual(self.cue('clear', 14, lane=40 * (F - 13.25)), 13.25, 6)
        self.assertAlmostEqual(self.cue('apex', 14, lane=100 - 5 * (F - 15) ** 2), 14, 6)             # within 5 mm of the furthest
        self.assertIsNone(self.cue('clear', 14, lane=-np.ones(N)))
        with self.assertRaises(ValueError):
            self.cue('sparkle', 5)

    def test_standstill_and_turns(self):
        turn = np.where(F < 10, 0, np.where(F < 20, 3 * (F - 10), 30.))
        D = {b: turns(turn) for b in mq.LOOSE}
        self.assertEqual(mq.stall(D, 10, 20), 0)
        self.assertEqual(mq.stall(D, 1, 20), 9)
        self.assertEqual(mq.longest([0, 1, 1, 0, 1]), 2)
        self.assertEqual(mq.runs_of([1, 1, 0, 1]), [(0, 2), (3, 4)])
        self.assertEqual(mq.run_of([0, 0]), (0, 0))
        whole = {'spine_03': turns(np.linspace(0, 400, N))}
        self.assertAlmostEqual(np.ptp(mq.yaw(whole, 'spine_03')), 400, 6)
        away = mq.away({'spine_03': turns([0, 99, 101, 180, 259, 261, 360])})
        self.assertEqual(away.tolist(), [False, False, True, True, True, False, False])

    def test_way_home(self):
        P = {'root': along(.1 * F), 'hand': along(.1 * F) + np.array([0, 0, 1.])}
        P['hand'][-1] += (0, 0, .007)
        D = {'root': still(), 'hand': turns(np.append(np.zeros(N - 1), 4))}
        mm, deg, speed = mq.recovery(P, D, P['root'][-1] - P['root'][0])
        self.assertAlmostEqual(mm, 7, 6)
        self.assertAlmostEqual(deg, 4, 6)
        self.assertAlmostEqual(speed, np.hypot(100, 7), 6)

    def test_skid(self):
        """A foot of two points, heel (y = 0.2) and toe (y = 0), 10 samples; planted from sample 6 on."""
        planted = np.arange(10) >= 6
        foot = lambda x, heel, toe: np.stack([np.stack([x, x * 0 + y, z], -1) for y, z in ((.2, heel), (0., toe))], 1)
        still, flat = np.zeros(10), np.zeros(10)
        slide = np.where(planted, 0, .010 * (6 - np.arange(10.)))                       # 10 mm nearer with every sample
        mm = lambda x, heel, toe, on=planted: (mq.skim(foot(x, heel, toe), on) * 1000).round(6).tolist()
        self.assertEqual(mm(slide, flat + .003, flat + .003), [60, 50, 40, 30, 20, 10, 0, 0, 0, 0])
        self.assertEqual(mm(slide, flat + .007, flat + .007), [0] * 10)                  # high enough
        self.assertEqual(mm(slide, np.where(np.arange(10) < 4, .02, 0), flat + .02), [0, 0, 0, 0, 20, 10, 0, 0, 0, 0])
        toes = np.where(planted, 0, .08)                                                 # first the heel, then the toes
        self.assertEqual(mm(still, flat, toes), [0] * 10)
        lift = np.where(np.arange(10) <= 3, 0, .010 * (np.arange(10.) - 3))              # leaves the floor after sample 3
        self.assertEqual(mm(lift, flat, flat, np.arange(10) <= 3), [0, 0, 0, 0, 10, 20, 30, 40, 50, 60])
        brush = np.where((np.arange(10) > 2) & (np.arange(10) < 6), .001, .03)           # only touches in mid-step
        self.assertEqual(mm(slide, brush, brush, np.zeros(10, bool)), [0, 0, 0, 0, 10, 20, 0, 0, 0, 0])
        self.assertEqual(max(mm(np.where(planted, .05, slide * 0), flat, flat, planted | (np.arange(10) < 3))), 50)       # from print to print

    def test_feet_from_the_motion(self):
        ball = along(np.clip(F - 10, 0, 6) * .08)                 # stands, steps from 10 to 16, stands
        low = np.where((F > 10) & (F < 16), .05, 0)
        self.assertEqual(mq.contacts_from_motion(low, ball), [[1, 10], [16, N]])
        self.assertEqual(mq.contacts_from_motion(np.zeros(N), along(.08 * F)), [])                    # slides along: never planted


class Checks(unittest.TestCase):
    """qa_metrics.py and qa_limits.py"""

    def test_rotations(self):
        for axis, deg in ((Z, 30), (X, -75), ((1, 1, 0), 120)):
            want = np.asarray(axis, float) / np.linalg.norm(axis) * deg
            self.assertTrue(np.allclose(met.rotvec_deg(rot(axis, deg)[None])[0], want, atol=1e-6))

    def test_distances(self):
        a, b = np.array([[0, 0, 0.]]), np.array([[1, 0, 0.]])
        self.assertAlmostEqual(met.seg_dist(a, b, a + (.5, -1, .3), b + (-.5, 1, .3))[0], .3)         # they cross
        self.assertAlmostEqual(met.seg_dist(a, b, a + (2, 0, 0), b + (2, 0, 0))[0], 1)                # end to end
        square = [(0, 0), (1, 0), (1, 1), (0, 1), (.5, .5)]
        self.assertEqual(met.hull_gap((.3, .6), square), 0)
        self.assertAlmostEqual(met.hull_gap((1.5, .5), square), .5)
        self.assertAlmostEqual(met.hull_gap((2, 2), square), 2 ** .5)

    def test_centre_of_gravity(self):
        com = met.mass_centre(rest_joints())
        self.assertAlmostEqual(com[0], 0, 3)
        self.assertTrue(1.05 < com[2] < 1.20, com)                # a little higher than in life, because the arms are spread

    def test_outline(self):
        grid = lambda x0, x1, z0, z1: np.array([(x, 0, z) for x in np.arange(x0, x1, .01) for z in np.arange(z0, z1, .01)])
        trunk, arm = grid(-.15, .15, .8, 1.5), grid(.30, .60, 1.2, 1.3)
        pct = met.silhouette(np.concatenate([trunk, arm]), np.arange(len(trunk) + len(arm)) >= len(trunk))
        self.assertEqual(pct['+0°'], 100)
        self.assertEqual(pct['+90°'], 0)                          # from the side the arm is in front of the trunk

    def test_colour_and_verdict_agree(self):
        """The graph turns red exactly when the check fails."""
        for c in lim.LIMITS.values():
            for v in np.linspace(-2, 3, 41) * (c.limit or 40):
                self.assertEqual(lim.used(c.rule, c.limit, v) <= 1 + 1e-9, lim.verdict(c, v), (c.label, v))

    def test_which_checks_apply(self):
        meta = lambda action, code, **k: {'action': action, 'code': code, **k}
        of = lambda name, code, **k: lim.limits_for(meta(f'BendWS_{code}_{name}_v02', code, **k))
        jet, ride, dodge, spin, idle = (of(*x) for x in (('WaterJet', 'W01'), ('StoneRide', 'S03'), ('DodgeMirror', 'S04'),
                                                         ('DodgeSpinMirror', 'S04'), ('CombatIdle', 'I00')))
        self.assertTrue({'strikes', 'cues'} <= jet.keys())
        self.assertFalse({'chest_turn_deg', 'com_low_pct', 'loop_jump_mm'} & jet.keys())
        self.assertEqual([jet[k].limit for k in ('foot_slide_mm', 'ground_penetration_mm', 'cue_error_frames', 'whip_faults',
                                                 'stall_frames', 'recovery_mm', 'recovery_deg', 'end_speed_mm', 'turned_away_frames')],
                         [20, 5, 1, 0, 3, 5, 1, 4, 0])
        for q, turn, low in ((ride, 350, 84), (dodge, 180, 86), (spin, 350, 88)):
            self.assertEqual((q['chest_turn_deg'].limit, q['com_low_pct'].limit, q['turned_away_frames'].limit), (turn, low, 14))
        self.assertFalse(set(lim.IDLE_SKIPS) & idle.keys())
        self.assertIn('loop_jump_mm', idle)
        other = lim.limits_for(meta('Bend_E01_RockPunch', '', detected=True))
        self.assertEqual({k for k, c in other.items() if c.gate}, set(lim.UNIVERSAL))
        self.assertFalse(set(lim.NEED_AUTHOR) & other.keys())
        self.assertFalse(jet['garment_exposure_pct'].gate)
        self.assertTrue(lim.limits_for(meta('BendWS_W01_WaterJet_v02', 'W01'), True)['garment_exposure_pct'].gate)

    def test_numbers_as_text(self):
        for v, unit, text in ((12.34, 'mm', '12.3 mm'), (-.01, 'mm', '0 mm'), (350, 'deg', '350°'), (2, 'f', '2 frames'),
                              (99.6, '%', '99.6 %'), (1234.5, 'mm', '1234 mm'), (3, 'mm/f', '3 mm/frame')):
            self.assertEqual(lim.show(v, unit), text)


class Cameras(unittest.TestCase):
    """qa_cameras.py"""

    def tearDown(self):
        cams.use(cams.LAYOUTS['reel'])

    def test_layouts_fill_the_screen(self):
        for name, views in cams.LAYOUTS.items():
            box = list(cams.arrange(views).values())
            self.assertGreater(sum(w * h for *_, w, h in box), .96 * cams.W * (cams.H - cams.TOP - cams.BAND), name)
            for i, (x, y, w, h) in enumerate(box):
                self.assertTrue(x >= 0 and x + w <= cams.W and y >= cams.BAND and y + h <= cams.H - cams.TOP, name)
                self.assertTrue(all(x + w <= u or u + p <= x or y + h <= v or v + q <= y for u, v, p, q in box[:i]), name)

    def test_nobody_leaves_the_picture(self):
        """A walk with a jump, seen by every camera: head, hands and feet stay inside, and the camera moves calmly."""
        n = 90
        t = np.linspace(0, 1, n)[:, None]
        path = t * (1.2, -1.5, 0) + 1.1 * np.sin(np.pi * t) ** 2 * Z
        outer = np.array([(0, 0, 1.75), (.7, -.2, 1.3), (-.7, -.2, 1.3), (.2, -.2, .05), (-.2, .2, .05)])
        points, pelvis = path[:, None] + outer, path + (0, 0, 1.0)
        for name, views in cams.LAYOUTS.items():
            cams.use(views)
            for v in views:
                if v == 'hands':
                    continue
                at = cams.track(v, pelvis, points, np.full(5, .1))
                for f in (0, 20, 45, 70, n - 1):
                    eye, lens = cams.place(v, at[f])
                    fwd = (at[f] - eye) / np.linalg.norm(at[f] - eye)
                    right = np.cross(fwd, Z) / np.linalg.norm(np.cross(fwd, Z))
                    d = points[f] - eye
                    w, h = cams.PANES[v][2:]
                    half = cams.SENSOR / 2 / lens
                    self.assertLess(np.abs(d @ np.cross(right, fwd) / (d @ fwd)).max() / half, 1, (name, v, f))
                    self.assertLess(np.abs(d @ right / (d @ fwd)).max() / (half * w / h), 1, (name, v, f))
                jerk = np.linalg.norm(np.diff(at, 2, axis=0), axis=1).max()
                self.assertLess(jerk, .012, (name, v))


class Comparison(unittest.TestCase):
    """qa_diff.py and the options of compare_bending.py"""

    def test_same_move(self):
        self.assertEqual([qa_diff.stem(x) for x in ('BendWS_W01_WaterJet_v02', 'BendWS_W01_WaterJet_v01.001', 'Punch')],
                         ['BendWS_W01_WaterJet', 'BendWS_W01_WaterJet', 'Punch'])
        self.assertEqual(qa_diff.pair(['A_v3', 'B_v3'], ['B_v1', 'A_v1', 'A_v2', 'C_v1']), [('A_v3', 'A_v2'), ('B_v3', 'B_v1')])
        self.assertEqual(qa_diff.pair(['A_v3'], ['Other']), [('A_v3', 'Other')])
        self.assertEqual(qa_diff.pair(['A_v3', 'B_v3'], ['A_v3', 'B_v3']), [])

    def test_in_step(self):
        self.assertEqual(qa_diff.align(40, 50), (50, 0, 0))
        self.assertEqual(qa_diff.align(40, 50, 20, 26), (50, 6, 0))
        self.assertEqual(qa_diff.align(40, 38, 21, 10), (49, 0, 11))
        self.assertEqual([qa_diff.seconds(x) for x in ('41.5', '1:03.2', '1:00:01')], [41.5, 63.2, 3601])

    def test_better_or_worse(self):
        row = lambda v, rule='max', limit=20.: {'value': v, 'rule': rule, 'limit': limit, 'pass': v <= limit if rule == 'max' else v >= limit}
        for old, new, want in ((30, 10, 'fixed'), (10, 30, 'broken'), (18, 4, 'better'), (4, 18, 'worse'), (4, 5, 'same'), (60, 40, 'better')):
            self.assertEqual(qa_diff.verdict(row(old), row(new)), want, (old, new))
        self.assertEqual(qa_diff.verdict(row(40, 'min', 30.), row(120, 'min', 30.)), 'better')
        self.assertEqual((qa_diff.verdict(None, row(1)), qa_diff.verdict(row(1), None)), ('added', 'dropped'))

    def test_summary(self):
        old, new = report(), report()
        m = new['actions'][0]['metrics']
        m['foot_slide_mm'].update(value=30., **{'pass': False})
        m['hood_margin_mm'].update(value=60.)
        rows = qa_diff.compare(old['actions'][0], new['actions'][0])
        self.assertEqual(rows['foot_slide_mm']['change'], 'broken')
        self.assertEqual(qa_diff.notable(rows, 1), ['foot_slide_mm'])
        self.assertIn('1 now failing', qa_diff.tally(rows))
        self.assertEqual({r['change'] for r in qa_diff.compare(None, new['actions'][0]).values()}, {'added'})

    def test_values_per_move(self):
        t = compare_bending.per_move(['W01=3.2', 'Dodge=1:05', 'JET_ON'], 'sync')
        self.assertEqual(t, {'W01': '3.2', 'Dodge': '1:05', None: 'JET_ON'})
        find = lambda action, code: compare_bending.for_move(t, {'action': action, 'code': code})
        self.assertEqual([find('BendWS_W01_WaterJet_v02', 'W01'), find('BendWS_S04_Dodge_v02', 'S04'), find('X', '')], ['3.2', '1:05', 'JET_ON'])
        with self.assertRaises(ws_rig.RigError):
            compare_bending.per_move(['=3'], 'start')


def report():
    """A small but complete report.json."""
    keys = ('foot_slide_mm', 'hood_margin_mm', 'joint_violations')
    rows = {k: {'value': v, 'limit': lim.LIMITS[k].limit, 'rule': lim.LIMITS[k].rule, 'unit': lim.LIMITS[k].unit, 'gate': True,
                'pass': True, 'frame': 2, 'label': lim.LIMITS[k].label, 'why': ''} for k, v in zip(keys, (4., 120., 0.))}
    act = {'action': 'BendWS_W01_WaterJet_v02', 'code': 'W01', 'title': 'Water Jet', 'frames': 3, 'fps': 30, 'contacts': 'declared by the action',
           'pass': True, 'problems': ['none really'], 'notes': ['a note'], 'metrics': rows, 'events': [{'name': 'JET_ON', 'frame': 2}],
           'info': {'joints_over_limit_by_frame': {'3': ['knee_l bend']}}, 'per_frame': {'foot_slide_mm': [0., 4., 1.]}}
    return {'schema': qa_report.SCHEMA, 'rig': 'R', 'rig_status': 'matches', 'standin': True, 'blender': '4.3.2', 'file': '',
            'existing_data_unchanged': True, 'passed': True, 'actions': [act, {**copy.deepcopy(act), 'pass': False, 'title': 'Other'}]}


class Report(unittest.TestCase):
    """qa_report.py"""

    def test_format_is_enforced(self):
        self.assertEqual(qa_report.validate(report()), [])
        for spoil, word in ((lambda r: r.pop('rig'), 'rig is missing'), (lambda r: r.update(extra=1), 'extra is not described'),
                            (lambda r: r['actions'][0].update(frames=True), 'is bool, expected int'),
                            (lambda r: r['actions'][0]['metrics']['foot_slide_mm'].update(value='4'), 'is str, expected number')):
            r = report()
            spoil(r)
            self.assertTrue(any(word in x for x in qa_report.validate(r)), word)

    def test_page_is_up_to_date(self):
        path = os.path.join(support.QA, 'REPORT_FORMAT.md')
        with open(path, encoding='utf-8') as f:
            self.assertEqual(f.read(), qa_report.format_page(), 'run: python3 qa/bending_qa/run_tests.py --write-docs')

    def test_for_people_and_spreadsheets(self):
        r = report()
        r['actions'][1]['metrics']['foot_slide_mm'].update(value=31., why='left foot', **{'pass': False})
        text = qa_report.markdown(r)
        for word in ('1 of 2 clips pass', 'PASS ✅', 'FAIL ❌', '31 mm at frame 2 (left foot); it should be at most 20 mm', 'Water Jet'):
            self.assertIn(word, text)
        rows = list(qa_report.csv_rows(r))
        self.assertEqual(len(rows), 1 + 3 + 3)
        self.assertEqual(rows[3][:5], ['BendWS_W01_WaterJet_v02', 3, .0667, '', 'knee_l bend'])
        self.assertEqual({len(x) for x in rows}, {len(rows[0])})


class Reel(unittest.TestCase):
    """Order, shares and labels in showcase.py and run_bending_qa.py"""

    def clips(self):
        class Act:
            def __init__(self, name):
                self.name = name
        info = (('Idle', 'I00', 81), ('DodgeMirror', 'S04', 31), ('Jet', 'W01', 43), ('Dodge', 'S04', 31), ('DodgeSpin', 'S04', 38), ('Tide', 'W04', 61))
        return [(Act(n), {'code': c, 'mirrored': 'Mirror' in n, 'frames': [1, f]}) for n, c, f in info]

    def test_order(self):
        self.assertEqual([a.name for a, _ in qa.in_order(self.clips())], ['Jet', 'Dodge', 'Tide', 'DodgeSpin', 'DodgeMirror', 'Idle'])

    def test_shares(self):
        c = self.clips()
        parts = [showcase.share_of(c, f'{k}/3') for k in (1, 2, 3)]
        self.assertEqual(sorted(a.name for p in parts for a, _ in p), sorted(a.name for a, _ in c))
        frames = [sum(m['frames'][1] for _, m in p) for p in parts]
        self.assertLess(max(frames) - min(frames), 35)
        for wrong in ('0/3', '4/3', '1', 'a/b', '1/2/3'):
            with self.assertRaises(ws_rig.RigError):
                showcase.share_of(c, wrong)

    def test_event_names_do_not_overlap(self):
        width = lambda s: 7. * len(s)
        marks = [(x, name) for x, name in ((10, 'Water gather'), (60, 'Jet on'), (75, 'Peak'), (300, 'Jet off'), (398, 'Recovered'))]
        spots = showcase.rows_for_labels(marks, 0, 400, width)
        self.assertEqual(len(spots), 5)
        boxes = [(r, x, x + width(marks[i][1])) for i, (r, x) in spots.items()]
        for i, (r, a, b) in enumerate(boxes):
            self.assertTrue(0 <= a and b <= 400)
            self.assertTrue(all(r != q or b <= c or d <= a for q, c, d in boxes[:i]))


class Kit(unittest.TestCase):
    """ws_channels.py and ws_solver.py of the animation kit"""

    @classmethod
    def setUpClass(cls):
        cls.P0 = rest_joints()
        cls.solver = sol.Solver(cls.P0, ws_rig.PARENT)

    def test_rest_pose(self):
        for name, at in ws_rig.JOINTS.items():
            self.assertLess(np.linalg.norm(self.P0[name] - np.array(at) * ws_rig.SCALE - (0, 0, ws_rig.LIFT)), .008, name)
        D = {b: np.eye(3) for b in ws_rig.BONES}
        P = self.solver.fk(D, self.P0['pelvis'])
        self.assertLess(max(np.linalg.norm(P[b] - self.P0[b]) for b in P), 1e-9)
        self.assertTrue(np.allclose(self.solver.com(P), met.mass_centre(self.P0)))

    def test_keys(self):
        x, y = [1, 10, 20, 30], np.array([[0.], [5.], [5.], [2.]])
        for f, v in zip(x, y):
            self.assertAlmostEqual(float(ws_channels.pchip(x, y, f)[0]), v[0])
        between = [float(ws_channels.pchip(x, y, f)[0]) for f in np.linspace(1, 30, 200)]
        self.assertTrue(-1e-9 < min(between) and max(between) < 5 + 1e-9)               # never shoots past a key
        self.assertEqual([float(ws_channels.ease(t)) for t in (-1, 0, .5, 1, 2)], [0, 0, .5, 1, 1])

    def test_hand_directions_survive(self):
        point, palm = ws_channels.quat_axes(ws_channels.hand_quat((.2, 1., .3), (.1, 0., -1.)))
        self.assertTrue(np.allclose(point, np.array((.2, 1., .3)) / np.linalg.norm((.2, 1., .3))))
        self.assertAlmostEqual(float(point @ palm), 0)
        self.assertLess(palm[2], -.9)

    def test_rotations(self):
        for axis, deg in ((Z, 40), ((1, 2, 3), 170), (X, -.001)):
            m = sol.rot(axis, deg)
            self.assertTrue(np.allclose(m @ m.T, np.eye(3)) and np.linalg.det(m) > 0)
            self.assertTrue(np.allclose(m, rot(axis, deg)))       # the tests have their own version of this
            self.assertTrue(np.allclose(np.degrees(sol.rotvec(m)), np.asarray(axis, float) / np.linalg.norm(axis) * deg, atol=1e-6))
        swing, twist = sol.swing_twist(sol.rot(X, 35) @ sol.rot(Z, 50), Z)
        self.assertAlmostEqual(twist, 50)
        self.assertTrue(np.allclose(swing, sol.rot(X, 35)))

    def test_two_bone_limb(self):
        hip, foot = np.zeros(3), np.array([0, 0, -.8])
        knee, end = sol.two_bone(hip, foot, .47, .50, -Y, 3., 140.)
        self.assertTrue(np.allclose(end, foot))
        self.assertAlmostEqual(np.linalg.norm(knee), .47)
        self.assertAlmostEqual(np.linalg.norm(end - knee), .50)
        self.assertLess(knee[1], -.05)                            # bends towards the pole
        self.assertLess(np.linalg.norm(sol.two_bone(hip, foot * 3, .47, .50, -Y, 3., 140.)[1]), .97)  # too far: stays bent a little

    def test_metadata_has_every_clip(self):
        """One file per clip, and none left over from an older version. (test_clips.py compares what is in them.)"""
        there = {f[:-5] for f in os.listdir(os.path.join(support.KIT, 'metadata')) if f.endswith('.json')}
        self.assertEqual(there, {m.action for m in ws_moves.library()})

    def test_standing_still_is_still(self):
        m = ws_channels.Move('T00', 'Still', 30, 'Still', 'Nothing moves', [])
        m.guard(30)
        out = sol.solve_move(m, self.P0, ws_rig.PARENT)
        for b in ws_rig.BONES:
            p = np.array([f['P'][b] for f in out])
            self.assertLess(np.linalg.norm(p - p[0], axis=1).max(), .0005, b)

    def test_a_real_move_keeps_its_bones(self):
        """Solve one clip: no bone changes its length, every rotation is a clean one, planted feet stay where they are."""
        move = ws_moves.pick(ws_moves.library(), {'Dodge'})[0]
        out = sol.solve_move(move, self.P0, ws_rig.PARENT)
        self.assertEqual(len(out), move.frames)
        for b, p in ws_rig.PARENT.items():
            D = np.array([f['D'][b] for f in out])
            self.assertTrue(np.allclose(np.einsum('tij,tkj->tik', D, D), np.eye(3), atol=1e-6), b)
            if p and p != 'root':
                size = np.linalg.norm([f['P'][b] - f['P'][p] for f in out], axis=1)
                self.assertLess(np.ptp(size), 1e-6, b)
        for s, c in move.contacts().items():
            for a, z in c['planted']:
                at = np.array([f['P'][f'ball_{s}'][:2] for f in out[a-1:z]])
                self.assertLess(np.linalg.norm(at - at[0], axis=1).max(), .001, (s, a, z))


class TestMotions(unittest.TestCase):
    """good_motion.py, so that the controls rest on sound motion"""

    def test_limbs_reach(self):
        body = good_motion.Body(rest_joints(), ws_rig.PARENT)
        m = good_motion.strike(body)
        for b, p in ws_rig.PARENT.items():
            if p and p != 'root':
                size = [np.linalg.norm(P[b] - P[p]) for _, P in m.frames]
                self.assertLess(np.ptp(size), 1e-9, b)
        balls = np.array([P['ball_l'] for _, P in m.frames])
        self.assertLess(np.ptp(balls, axis=0).max(), .003)
        target = body.P0['spine_03'] + (.20, -.15, -.10)
        m.reach(body, 'l', lambda D, P: target)
        self.assertLess(max(np.linalg.norm(P['hand_l'] - target) for _, P in m.frames), 1e-6)


if __name__ == '__main__':
    support.main(__name__)
