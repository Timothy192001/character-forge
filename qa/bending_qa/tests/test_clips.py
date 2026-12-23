"""Every clip of the kit, one test each (runs inside Blender 4.3.2): it passes every check, fades into the combat idle
without a swing, plays just as well on a rig whose bones use other rotation modes, and its metadata file is up to date."""
import itertools
import json
import os
import sys
import unittest
from unittest import mock

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import support                                                    # noqa: E402

import bpy                                                        # noqa: E402
import numpy as np                                                # noqa: E402

import build_water_stone as builder                               # noqa: E402
import run_bending_qa as qa                                       # noqa: E402
import ws_moves                                                   # noqa: E402
import ws_rig                                                     # noqa: E402
import ws_solver                                                  # noqa: E402

FADE = 8                                                          # frames of a cross-fade
quiet = lambda *_: None


class Clips(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.arm, _ = support.standin()
        solve, solved = ws_solver.solve_move, {}

        def once(move, *rest):                                    # solving is slow and does not depend on rotation modes
            if move.name not in solved:
                solved[move.name] = solve(move, *rest)
            return solved[move.name]
        saver = mock.patch.object(ws_solver, 'solve_move', once)
        saver.start()
        cls.addClassCleanup(saver.stop)

    def build(self, name):
        return builder.build(self.arm, {name}, log=quiet)[0]

    def alike(self, old, new, where):
        """Equal, apart from the rounding of the last digit."""
        if isinstance(new, (dict, list)):
            self.assertEqual((type(old), len(old)), (type(new), len(new)), where)
            for k in new if isinstance(new, dict) else range(len(new)):
                self.alike(old[k], new[k], f'{where} {k}')
        elif isinstance(new, float):
            self.assertAlmostEqual(old, new, delta=.02 if 'deg' in where else 2e-4, msg=where)
        else:
            self.assertEqual(old, new, where)

    def passes(self, clip, see):
        r, = qa.run(self.arm, [clip], log=quiet, see=see)
        self.assertEqual(r['problems'], [])
        self.assertTrue(r['pass'])

    def turns(self, frames):
        """World rotation of every bone: (frames, bones, 3, 3)"""
        out = []
        for f in frames:
            bpy.context.scene.frame_set(int(f), subframe=float(f % 1))
            e = self.arm.evaluated_get(bpy.context.evaluated_depsgraph_get())
            out.append([p.matrix.to_3x3().normalized() for p in e.pose.bones])
        return np.array(out)

    def swing(self, act):
        """Degrees that the worst bone turns beyond both clips while the NLA fades from the end of act into the idle."""
        idle = (act if act.name.startswith('BendWS_I00_') else self.build('CombatIdle')[0]).copy()
        end = act.frame_range[1]
        for c in idle.fcurves:
            if c.data_path == 'pose.bones["root"].location':      # the idle goes on where the clip has arrived
                off = act.fcurves.find(c.data_path, index=c.array_index).evaluate(end) - c.evaluate(1)
                for k in c.keyframe_points:
                    k.co.y += off
                c.update()
        meshes = [o for o in ws_rig.deform_meshes(self.arm) if not o.hide_viewport]
        ad = self.arm.animation_data
        ad.action = None
        first, then = ad.nla_tracks.new(), ad.nla_tracks.new()
        try:
            for o in meshes:                                      # faster
                o.hide_viewport = True
            a, b = first.strips.new('clip', 1, act), then.strips.new('idle', int(end) - FADE, idle)
            a.extrapolation = b.extrapolation = 'NOTHING'
            at = np.arange(end - FADE, end + .01, .25)
            then.mute = True
            clip = self.turns(at)
            first.mute, then.mute = True, False
            rest = self.turns(at)
            first.mute, b.blend_in = False, FADE
            both = self.turns(at)
        finally:
            ad.nla_tracks.remove(first)
            ad.nla_tracks.remove(then)
            bpy.data.actions.remove(idle)
            for o in meshes:
                o.hide_viewport = False
        angle = lambda p, q: np.degrees(np.arccos(np.clip((np.einsum('...ij,...ij', p, q) - 1) / 2, -1, 1)))
        self.assertGreater(angle(both, clip)[-2].max(), .01)      # it does fade
        return (np.minimum(angle(both, clip), angle(both, rest)) - angle(clip, rest)).max()

    def modes(self, names):
        """Give the bones these rotation modes in turn; root and pelvis, which carry whole turns, get the awkward ones."""
        for p, m in zip(self.arm.pose.bones, itertools.cycle(names)):
            p.rotation_mode = m
        if len(names) > 1:
            self.arm.pose.bones['root'].rotation_mode, self.arm.pose.bones['pelvis'].rotation_mode = 'XYZ', 'AXIS_ANGLE'

    def check(self, move):
        self.modes(['QUATERNION'])
        clip = self.build(move.name)
        self.passes(clip, True)
        with open(os.path.join(support.KIT, 'metadata', move.action + '.json'), encoding='utf-8') as f:
            self.alike(json.load(f), json.loads(json.dumps(clip[1])), f'metadata/{move.action}.json is out of date:')
        if not move.mirrored:
            self.assertLess(self.swing(clip[0]), 1.)
        self.modes(['XYZ', 'AXIS_ANGLE', 'QUATERNION', 'ZYX', 'YXZ'])
        self.passes(self.build(move.name), False)


for _m in ws_moves.library():
    setattr(Clips, 'test_' + _m.name, lambda self, m=_m: self.check(m))

if __name__ == '__main__':
    support.main(__name__)
