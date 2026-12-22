"""Checks game_clips.py on the free test body. Runs inside Blender 4.3.2 and saves nothing:

  blender -b --factory-startup -P game_ready/tests/test_clips.py
"""
import os
import re
import sys
import unittest

sys.dont_write_bytecode = True
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))

import bpy                                                        # noqa: E402
import numpy as np                                                # noqa: E402

import game_clips as G                                            # noqa: E402
import build_water_stone                                          # noqa: E402
import standin                                                    # noqa: E402
import ws_moves                                                   # noqa: E402
import ws_rig                                                     # noqa: E402
from v68kit import bake, contract, moves as kit_moves             # noqa: E402

KIT = {m.action: m for m in kit_moves.library()}
OWN = {m.action: m for m in ws_moves.library()}
CARRIED = {'Bend_S03_StoneRide_v01': (11, 63), 'Bend_S04_Dodge_v01': (4, 21), 'Bend_W04_TidalRush_v01': (27, 40)}
FEET = [ws_rig.BONES.index('ball_' + s) for s in 'lr']            # CARRIED: frames in which the game moves the character


def quiet(*_):
    pass


def test_body():
    """The free test body in an otherwise empty file."""
    bpy.ops.wm.read_factory_settings(use_empty=True)
    return standin.build(robe=False)


def joints(arm, action, frames):
    """Where the action puts the joints, in world metres: (frames, 65, 3)."""
    with ws_rig.Playback(arm) as p:
        p.play(action)
        out = []
        for f in frames:
            p.frame(f)
            out.append([arm.matrix_world @ arm.pose.bones[b].head for b in ws_rig.BONES])
    return np.array(out)


def in_game(arm, clip):
    """The same as the game shows it before it adds its own travel: the position of the root is thrown away."""
    J = joints(arm, clip.action, range(1, clip.frames + 1))
    return J - J[:, :1]


def state(arm):
    """Everything that collect() has to leave alone."""
    scene = bpy.context.scene
    out = {**contract.fingerprint(arm, skip_prefix='-'), **ws_rig.fingerprint(arm)}
    for a in bpy.data.actions:
        out['keys of ' + a.name] = ([(c.data_path, c.array_index, [(*k.co, *k.handle_left, *k.handle_right, k.interpolation)
                                                                   for k in c.keyframe_points]) for c in a.fcurves],
                                    tuple(a.frame_range), [(m.name, m.frame) for m in a.pose_markers], dict(a.items()))
    out['scene'] = scene.frame_current, scene.render.fps, sorted(o.name for o in bpy.data.objects)
    out['pose'] = arm.animation_data.action.name, [tuple(v for r in p.matrix_basis for v in r) for p in arm.pose.bones]
    return out


class Clips(unittest.TestCase):
    """The file already holds an idle clip, the kit's own Water Jet under the game's name, and one polished clip."""

    @classmethod
    def setUpClass(cls):
        cls.arm = arm = test_body()
        cls.kit_jet, _ = bake.bake(arm, KIT['Bend_W01_WaterJet_v01'], *bake.solver_for(arm))
        (cls.own_jet, _), = build_water_stone.build(arm, {'WaterJet'}, log=quiet)
        idle = bpy.data.actions.new('My idle')
        idle.fcurves.new('pose.bones["Head"].location', index=0).keyframe_points.insert(3, .01)
        arm.animation_data_create().action = idle
        bpy.context.scene.frame_set(7)
        cls.before = state(arm)
        cls.clips = G.collect(arm, quiet)
        cls.after = state(arm)
        cls.game = [c for c in cls.clips if c.for_game]

    def test_names_and_lengths(self):
        self.assertEqual([c.name for c in self.clips], [*G.MOVES, *OWN])
        self.assertEqual([c.name for c in self.game], list(G.MOVES))
        self.assertEqual((len(G.MOVES), len(OWN)), (13, 12))
        for c in self.clips:
            self.assertEqual(c.frames, (OWN if c.name in OWN else KIT)[c.name].frames, c.name)
            self.assertTrue(set(c.events) <= set(range(1, c.frames + 1)) and c.source, c.name)

    def test_the_effect_frames_are_those_the_kit_was_made_for(self):
        added = {'Bend_W04_TidalRush_v01': {8}}                   # the ball of water is the game's own idea
        for name, (_, events) in G.MOVES.items():
            self.assertEqual(set(events) - {e['frame'] for e in KIT[name].events}, added.get(name, set()), name)

    def test_every_bone_has_a_key_on_every_frame_and_nothing_else_is_keyed(self):
        for c in self.clips:
            seen = {}
            for curve in c.action.fcurves:
                bone, what = re.fullmatch(r'pose\.bones\["(\w+)"\]\.(\w+)', curve.data_path).groups()
                seen.setdefault(what, set()).add(bone)
                at = [k.co.x for k in curve.keyframe_points]
                self.assertLessEqual(set(range(1, c.frames + 1)), set(at), c.name)
                self.assertEqual((at[0], at[-1]), (1, c.frames), c.name)
            self.assertEqual(seen, {'rotation_quaternion': set(ws_rig.BONES), 'location': {'root', 'pelvis'}}, c.name)

    def test_rotations_of_the_game_clips_never_change_sign(self):
        for c in self.game:
            for b in ws_rig.BONES:
                q = np.array([[c.action.fcurves.find(f'pose.bones["{b}"].rotation_quaternion', index=i).evaluate(f)
                               for i in range(4)] for f in range(1, c.frames + 1)])
                self.assertGreater((q[1:] * q[:-1]).sum(1).min(), 0, f'{c.name} {b}')

    def test_no_jump_when_the_game_cuts_from_and_to_its_guard(self):
        guard_rot, guard_loc = G.read(self.arm, bpy.data.actions[G.GUARD], [1])
        for c in self.game:
            rot, loc = G.read(self.arm, c.action, [1, c.frames])
            turn = max(np.degrees(2 * np.arccos(np.clip(np.abs(rot[b] @ guard_rot[b][0]), 0, 1))).max() for b in rot)
            self.assertLess(turn, .1, f'{c.name}: degrees')
            self.assertLess(np.abs(loc['pelvis'] - guard_loc['pelvis']).max(), 5e-5, f'{c.name}: hips')

    def test_standing_feet_stay_put_in_the_game(self):
        floor = in_game(self.arm, self.game[0])[0, FEET, 2]
        for c in self.game:
            J = in_game(self.arm, c)
            start, end = CARRIED.get(c.name, (c.frames, c.frames))
            for foot, z in zip(FEET, floor):
                place = None
                for f, p in enumerate(J[:, foot], 1):
                    if abs(p[2] - z) > .003 or start < f < end:
                        place = None
                        continue
                    place = p if place is None else place
                    self.assertLess(np.linalg.norm(p - place) * 1000, 5, f'{c.name} frame {f}: millimetres')

    def test_fitted_clips_move_like_the_polished_ones(self):
        for name, how in G.POLISHED.items():
            if 'times' in how:
                continue
            copy = next(c for c in self.game if c.name == name)
            a, b = (joints(self.arm, x, range(1, copy.frames + 1))[:, 1:] for x in (copy.action, bpy.data.actions[how['clip']]))
            off = np.abs(a - b).max((1, 2)) * 1000                # millimetres on each frame, the root left out
            self.assertLess(off[len(G.FADE):-len(G.FADE) - 1].max(), .05, name)
            self.assertLess(np.abs(np.diff(off)).max(), off[0] * 2 / 3, f'{name} snaps into the guard instead of easing')

    def test_fitted_clips_come_to_rest(self):
        for c in self.game:
            if c.name in G.POLISHED:
                a, b = joints(self.arm, c.action, (c.frames - 1, c.frames))
                self.assertLess(np.linalg.norm(b - a, axis=1).max() * 1000, 4, f'{c.name}: millimetres a frame')     # as the QA

    def test_break_free_cracks_and_bursts_when_the_game_does(self):
        how = G.POLISHED['Bend_R01_BreakFree_v01']
        own = {e['name']: e['frame'] for e in OWN[how['clip']].events}
        at = G.spline(list(how['times']), list(how['times'].values()), range(1, 55))[:, 0]
        self.assertGreater(np.diff(at).min(), .5)                 # always forward, never slower than half speed
        self.assertAlmostEqual(at[16 - 1], own['ICE_CRACK'], delta=.5)
        self.assertAlmostEqual(at[26 - 1], own['ICE_BURST'], delta=.5)
        self.assertEqual((round(at[0], 6), round(at[-1], 6)), (1, OWN[how['clip']].frames))

    def test_what_was_in_the_file_is_used_and_unchanged(self):
        self.assertEqual([k for k in self.before if self.before[k] != self.after[k]], [])
        by_name = {c.name: c.action for c in self.clips}
        self.assertEqual(by_name['BendWS_W01_WaterJet_v02'], self.own_jet)
        self.assertNotEqual(by_name['Bend_W01_WaterJet_v01'], self.kit_jet)      # the game gets the polished one
        self.assertEqual(bpy.data.actions['Bend_W01_WaterJet_v01'], self.kit_jet)

    def test_a_second_call_builds_nothing(self):
        before = state(self.arm)
        again = G.collect(self.arm, quiet)
        self.assertEqual([c.action for c in again], [c.action for c in self.clips])
        self.assertEqual(before, state(self.arm))

    def test_a_clip_of_the_wrong_length_stops_it(self):
        for name in ('Bend_E03_SlabShot_v01', 'BendWS_S05_BreakFree_v02'):
            good = bpy.data.actions[name]
            good.name = 'put aside'
            short = bpy.data.actions.new(name)
            for f in (1, 10):
                short.fcurves.new('location', index=f // 10).keyframe_points.insert(f, 0)
            with self.assertRaisesRegex(ws_rig.RigError, name + ' runs from frame 1 to 10'):
                G.collect(self.arm, quiet)
            bpy.data.actions.remove(short)
            good.name = name


class OtherRotations(unittest.TestCase):
    def test_bones_that_turn_with_euler_angles_move_the_same(self):
        shown = []
        for mode in ('QUATERNION', 'XYZ'):
            arm = test_body()
            for b in ('pelvis', 'spine_02', 'upperarm_l', 'thigh_r'):
                arm.pose.bones[b].rotation_mode = mode
            bake.bake(arm, KIT[G.GUARD], *bake.solver_for(arm))
            build_water_stone.build(arm, {'TidalRush'}, log=quiet)
            shown.append(joints(arm, G.fitted(arm, 'Bend_W04_TidalRush_v01'), range(1, 62)))
        self.assertLess(np.abs(shown[0] - shown[1]).max() * 1000, .05, 'millimetres')


if __name__ == '__main__':
    result = unittest.main(argv=[sys.argv[0]], exit=False, verbosity=2).result
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(0 if result.wasSuccessful() and result.testsRun else 1)          # blender -b would report success anyway
