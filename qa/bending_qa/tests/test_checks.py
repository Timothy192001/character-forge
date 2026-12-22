"""Good motion passes every check, and motion broken on purpose fails the matching one (runs inside Blender).

  blender -b --factory-startup -P qa/bending_qa/tests/test_checks.py
"""
import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import support                                                    # noqa: E402

import bpy                                                        # noqa: E402
import numpy as np                                                # noqa: E402

import good_motion                                                # noqa: E402
import run_bending_qa as qa                                       # noqa: E402
import ws_rig                                                     # noqa: E402
from good_motion import READY, X, Y, Z, rot                       # noqa: E402
from qa_limits import LIMITS                                      # noqa: E402

ramp = lambda f, a, b: float(np.clip((f - a) / (b - a), 0, 1))


# ---------------------------------------------------------------- ways to spoil a motion: fn(motion, body)

def skid(m, b):
    m.meta['contacts']['l']['planted'] = [[1, 8], [34, m.meta['frames'][1]]]
    m.move(lambda f: (.06 * ramp(f, 10, 30), 0, 0))


def stiff_back(m, b):
    for d, _ in m.frames:
        d['spine_01'] = d['spine_02'] = d['spine_03'] = d['pelvis']


def lean(m, b):
    m.turn(b, 'spine_01', lambda f: rot(X, 80))


def hands_over_face(m, b):
    for s, sg in (('l', 1), ('r', -1)):
        m.reach(b, s, lambda D, P, sg=sg: P['Head'] + (sg * .05, -.24, -.10), (sg, .2, -.6), (0, 0, 1))


def hands_inside_body(m, b):
    for s, sg in (('l', 1), ('r', -1)):
        m.reach(b, s, lambda D, P, sg=sg: P['pelvis'] + (sg * .03, -.03, .06), (0, .2, 0), (0, 0, -1))


def hands_together(m, b):
    for s, sg in (('l', 1), ('r', -1)):
        m.reach(b, s, lambda D, P, sg=sg: P['spine_03'] + (sg * .03, -.40, -.05), fingers=(0, -1, 0))


def hand_at(place, **k):
    return lambda m, b: m.reach(b, 'l', place, **k)


def legs_apart(m, b):
    m.turn(b, 'thigh_l', lambda f: rot(Y, -48))
    m.turn(b, 'thigh_r', lambda f: rot(Y, 48))


def no(key):
    def fn(m, b):
        for e in m.meta['events']:
            e.pop(key, None)
    return fn


def late_effects(m, b):
    for e in m.meta['events']:
        e['frame'] += 4


def late_hips(m, b):
    D = [d['pelvis'] for d, _ in m.frames]
    for i, (d, _) in enumerate(m.frames):
        d['pelvis'] = D[max(i - 7, 0)]


def end_shifted(m, b):
    n = m.meta['frames'][1]
    m.move(lambda f: (0, 0, .02 * ramp(f, n - 14, n - 1)), [j for j in b.P0 if j != 'root'])


def end_turned(m, b):
    n = m.meta['frames'][1]
    m.turn(b, 'hand_r', lambda f: rot(Z, 5 * ramp(f, n - 14, n)))


def tilt(m, b):
    n = m.meta['frames'][1]
    m.turn(b, 'root', lambda f: rot(X, 9 * np.sin(np.pi * (f - 1) / (n - 1))))


# {check: [(good motion, how it is spoiled, words the report must use for the cause)]}
CONTROLS = {
    'foot_slide_mm': [('strike', lambda m, b: m.move(lambda f: (.06 * ramp(f, 5, 20), 0, 0)), 'foot')],
    'skid_mm': [('strike', skid, '')],
    'ground_penetration_mm': [('strike', lambda m, b: m.move(lambda f: (0, 0, -.02)), ''),
                              ('dodge', lambda m, b: m.move(lambda f: (0, 0, -.03 * np.sin(f / 18.))), 'through the world floor'),
                              ('dodge', tilt, 'through the world floor'),
                              ('dodge', lambda m, b: m.move(lambda f: (0, 0, -.03), [j for j in b.P0 if j != 'root']), 'through the')],
    'foot_hover_mm': [('strike', lambda m, b: m.move(lambda f: (0, 0, .04)), '')],
    'joint_violations': [('strike', lambda m, b: m.turn(b, 'calf_l', lambda f: rot(X, 70)), 'knee_l')],
    'pop_deg': [('strike', lambda m, b: m.turn(b, 'hand_l', lambda f: rot(X, 60. * (f == 20))), 'hand_l')],
    'balance_mm': [('strike', lean, '')],
    'com_shift_mm': [('strike', lambda m, b: m.freeze(), '')],
    'hip_chest_deg': [('strike', stiff_back, '')],
    'eye_angle_deg': [('strike', lambda m, b: m.meta.update(gaze_target=[[-4., 0., 1.62]] * m.meta['frames'][1]), '')],
    'face_visible_pct': [('strike', hands_over_face, '')],
    'silhouette_pct': [('strike', hands_inside_body, '')],
    'hood_margin_mm': [('strike', hand_at(lambda D, P: P['Head'] + (.17, -.06, .10)), '')],
    'hand_below_eyes_mm': [('strike', hand_at(lambda D, P: P['Head'] + (.30, -.22, .12)), '')],
    'skirt_margin_mm': [('strike', hand_at(lambda D, P: P['thigh_l'] + (.02, -.08, -.10), fingers=(0, 0, -1)), '')],
    'torso_margin_mm': [('strike', hand_at(lambda D, P: P['spine_03'] + (-.02, -.12, -.06), fingers=(-1, 0, 0)), '')],
    'arms_margin_mm': [('strike', hands_together, '')],
    'hem_span_mm': [('strike', legs_apart, '')],
    'knee_flex_deg': [('strike', lambda m, b: m.turn(b, 'calf_r', lambda f: rot(X, -80)), '')],
    'cues': [('strike', no('cue'), ''), ('strike', lambda m, b: m.meta['events'].clear(), '')],
    'cue_error_frames': [('strike', late_effects, 'really happens at frame'),
                         ('strike', lambda m, b: m.meta['events'][0].update(foot='l', cue='plant'), 'never happens')],
    'strikes': [('strike', no('strike'), '')],
    'whip_faults': [('strike', late_hips, 'HIT: ')],
    'stall_frames': [('strike', lambda m, b: m.freeze(11, 19), '')],
    'chest_turn_deg': [('dodge', lambda m, b: m.freeze(), '')],
    'com_low_pct': [('dodge', lambda m, b: m.freeze(), '')],
    'turned_away_frames': [('strike', lambda m, b: m.turn(b, 'root', lambda f: rot(Z, 180)), '')],
    'dodge_clearance_mm': [('dodge', lambda m, b: m.freeze(), ''),
                           ('dodge', lambda m, b: m.freeze() or m.meta['events'].clear(), '')],
    'recovery_mm': [('strike', end_shifted, '')],
    'recovery_deg': [('strike', end_turned, '')],
    'end_speed_mm': [('strike', lambda m, b: m.cut(32), '')],
    'loop_jump_mm': [('idle', lambda m, b: m.cut(11), '')],
    'garment_exposure_pct': [('vest', lambda m, b: stiff_vest(), '')],
}


# ---------------------------------------------------------------- a real garment: a vest, 25 mm outside the trunk

def vest(arm):
    body = ws_rig.deform_meshes(arm)[0]
    names = {g.index: g.name for g in body.vertex_groups}
    trunk = [bool(v.groups) and names[max(v.groups, key=lambda g: g.weight).group].startswith(('pelvis', 'spine'))
             for v in body.data.vertices]
    out = {}                                                      # the skin is doubled along texture seams: one normal per place
    for v in body.data.vertices:
        out.setdefault(tuple(round(x, 4) for x in v.co), []).append(v.normal)
    out = {k: sum(n[1:], n[0].copy()).normalized() * .025 for k, n in out.items()}
    me = bpy.data.meshes.new('Test_Vest')
    me.from_pydata([v.co + out[tuple(round(x, 4) for x in v.co)] for v in body.data.vertices], [],
                   [tuple(p.vertices) for p in body.data.polygons if all(trunk[i] for i in p.vertices)])
    o = bpy.data.objects.new('Test_Vest', me)
    bpy.context.scene.collection.objects.link(o)
    o.parent, o.matrix_world = arm, body.matrix_world.copy()
    for g in body.vertex_groups:
        o.vertex_groups.new(name=g.name)
    for v in body.data.vertices:
        for g in v.groups:
            o.vertex_groups[g.group].add([v.index], g.weight, 'REPLACE')
    o.modifiers.new('Armature', 'ARMATURE').object = arm
    return o


def stiff_vest():
    """The vest no longer follows the chest: all of it hangs from the pelvis."""
    o = bpy.data.objects['Test_Vest']
    o.vertex_groups.clear()
    o.vertex_groups.new(name='pelvis').add(range(len(o.data.vertices)), 1., 'REPLACE')


class Checks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.arm, cls.body = support.standin()
        cls.good = {}

    def measure(self, motion, **options):
        """Bake a motion on the rig, play it in Blender and return its results."""
        act = ws_rig.write_action(self.arm, motion.meta['action'], motion.frames)
        try:
            return qa.run(self.arm, [(act, motion.meta)], log=lambda *_: None, **options)[0]
        finally:
            bpy.data.actions.remove(act)

    def make(self, name):
        return getattr(good_motion, 'strike' if name == 'vest' else name)(self.body)

    def spoil(self, check):
        """Undamaged the motion must pass this check; damaged it must fail it, for the right reason."""
        for name, damage, why in CONTROLS[check]:
            see = check in ('face_visible_pct', 'garment_exposure_pct')
            options = {'see': see}
            if name == 'vest':
                self.addCleanup(bpy.data.objects.remove, vest(self.arm))
                options.update(garments=['Test_Vest'], gate_garment=True)
            key = name, see
            if key not in self.good:
                self.good[key] = self.measure(self.make(name), **options)
            fine = self.good[key]['metrics'][check]
            self.assertTrue(fine['pass'], f'{check} already fails on the good motion {name}: {fine}')
            m = self.make(name)
            damage(m, self.body)
            r = self.measure(m, **options)
            bad = r['metrics'][check]
            print(f"\n      {name}: {fine['value']:g} -> {bad['value']:g} {bad['unit']} (limit {bad['limit']:g}) {bad['why']}", end=' ')
            self.assertFalse(bad['pass'], f'{check} did not notice the damage: {bad}')
            self.assertIn(why, bad['why'])
            self.assertFalse(r['pass'])
            self.assertTrue(any(x.startswith(LIMITS[check].label + ':') for x in r['problems']), r['problems'])

    def test_every_check_has_a_control(self):
        self.assertEqual(sorted(CONTROLS), sorted(LIMITS))

    def test_good_motions_pass_everything(self):
        for name in ('strike', 'dodge', 'idle'):
            r = self.measure(self.make(name))
            self.assertEqual(r['problems'], [])
            self.assertTrue(all(x['pass'] for x in r['metrics'].values()), name)

    def test_reads_feet_from_the_motion(self):
        """Without any notes the same planted feet are found, and a late first frame makes no difference."""
        m = self.make('strike')
        act = ws_rig.write_action(self.arm, 'BendWS_Late', m.frames)
        act.use_frame_range = False
        for c in act.fcurves:
            for k in c.keyframe_points:
                k.co.x += 40
            c.update()
        meta = qa.read_meta(act)
        self.assertEqual((meta['first_frame'], meta['frames']), (41, m.meta['frames']))
        r = qa.run(self.arm, [(act, meta)], log=lambda *_: None, see=False)[0]
        bpy.data.actions.remove(act)
        self.assertEqual({s: c['planted'] for s, c in meta['contacts'].items()}, {s: [m.meta['frames']] for s in 'lr'})
        self.assertTrue(r['pass'], r['problems'])
        self.assertTrue(r['contacts'].startswith('detected'))


for _k in CONTROLS:
    setattr(Checks, 'test_' + _k, lambda self, k=_k: self.spoil(k))

if __name__ == '__main__':
    support.main(__name__)
