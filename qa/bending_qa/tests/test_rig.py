"""Actions play back exactly, nothing that exists is touched, unsuitable files are refused, and every Blender function used
in the scripts exists (runs inside Blender 4.3.2)."""
import argparse
import ast
import builtins
import collections
import glob
import importlib
import inspect
import io
import json
import os
import re
import shlex
import sys
import tempfile
import unittest
from contextlib import closing, redirect_stderr, redirect_stdout

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import support                                                    # noqa: E402

import blf                                                        # noqa: E402
import bpy                                                        # noqa: E402
import mathutils                                                  # noqa: E402
import numpy as np                                                # noqa: E402

import build_water_stone as builder                               # noqa: E402
import compare_bending                                            # noqa: E402
import good_motion                                                # noqa: E402
import qa_capture                                                 # noqa: E402
import qa_stage                                                   # noqa: E402
import run_bending_qa as qa                                       # noqa: E402
import ws_rig                                                     # noqa: E402

SCRIPTS = sorted(f for d in (support.KIT, support.QA) for f in glob.glob(os.path.join(d, '*.py')) if not f.endswith('run_tests.py'))


def call(module, *words):
    """Run a script's main() inside this Blender, as if it had been started with these options. Returns (code, output)."""
    old, out = sys.argv, io.StringIO()
    sys.argv = ['blender', '--', *words]
    try:
        with redirect_stdout(out):
            return module.main(), out.getvalue()
    finally:
        sys.argv = old


class Playback(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.arm, cls.body = support.standin()

    def test_what_is_written_is_what_plays(self):
        """In every rotation mode a rig may use, and with a different mode on every bone."""
        m = good_motion.dodge(self.body)
        modes = {'QUATERNION': ['QUATERNION'], 'XYZ': ['XYZ'], 'AXIS_ANGLE': ['AXIS_ANGLE'], 'mixed': ['ZXY', 'AXIS_ANGLE', 'QUATERNION', 'YZX']}
        rest = {b: np.array((self.arm.matrix_world @ self.arm.data.bones[b].matrix_local).to_3x3().normalized()) for b in ws_rig.BONES}
        for name, mode in modes.items():
            for i, p in enumerate(self.arm.pose.bones):
                p.rotation_mode = mode[i % len(mode)]
            act = ws_rig.write_action(self.arm, 'BendWS_T00_RoundTrip', m.frames)
            mm = deg = 0.
            with ws_rig.Playback(self.arm) as play:
                play.play(act)
                for f in range(1, len(m.frames) + 1, 7):
                    e = self.arm.evaluated_get(play.frame(f))
                    D, P = m.frames[f - 1]
                    for b in ws_rig.BONES:
                        got = e.matrix_world @ e.pose.bones[b].matrix
                        turn = np.array(got.to_3x3().normalized()) @ rest[b].T @ D[b].T
                        mm = max(mm, 1000 * np.linalg.norm(np.array(got.translation) - P[b]))
                        deg = max(deg, np.degrees(np.arccos(np.clip((np.trace(turn) - 1) / 2, -1, 1))))
            bpy.data.actions.remove(act)
            self.assertLess(mm, .05, name)
            self.assertLess(deg, .06, name)
        for p in self.arm.pose.bones:
            p.rotation_mode = 'QUATERNION'

    def test_only_its_own_names(self):
        for name in ('Bend_E01_RockPunch', 'Idle'):
            with self.assertRaises(ValueError):
                ws_rig.write_action(self.arm, name, [])


class WhoIsWho(unittest.TestCase):
    """Which mesh is the body and which ones are clothes. V68 calls them Body and S1Fit_Outfit, and the robe has more points."""

    def setUp(self):
        self.arm, _ = support.standin()
        self.body, self.robe = bpy.data.objects['SuperHero_Male'], bpy.data.objects['STANDIN_Robe']
        self.more(2 * len(self.body.data.vertices), 'pelvis')
        for m in self.robe.data.materials:
            m.name = 'Material'

    def more(self, count, bone):
        """Give the robe more points that hang on this bone."""
        n = len(self.robe.data.vertices)
        self.robe.data.vertices.add(count)
        (self.robe.vertex_groups.get(bone) or self.robe.vertex_groups.new(name=bone)).add(range(n, n + count), 1., 'REPLACE')

    def found(self, **options):
        names = qa_capture.Meshes(self.arm, **options).names
        return names['body'], names['garments'], names['hidden']

    def test_names(self):
        for body, robe in (('SuperHero_Male', 'S1Fit_Outfit'), ('Body', 'Coat'), ('Mesh.001', 'Mesh.002')):
            self.body.name, self.robe.name = body, robe
            self.assertEqual(self.found(), (body, [robe], []))
        self.assertEqual(self.found(body='Mesh.001', garments=['Eyes']), ('Mesh.001', ['Eyes'], []))

    def test_marks(self):
        """A suit with hood, boots and gloves could be a body, but for V68's marks on it."""
        self.robe.name = 'Mesh.002'
        for bone in sorted(qa_capture.OWN_SKIN):
            self.more(2, bone)
        self.assertEqual(self.found()[0], 'Mesh.002')
        self.robe.data.attributes.new('S1Part', 'INT', 'FACE')
        self.assertEqual(self.found(), ('SuperHero_Male', ['Mesh.002'], []))

    def test_hidden_meshes_stay_out(self):
        for name, hide in (('Jersey', lambda o: o.hide_set(True)), ('Body', lambda o: setattr(o, 'hide_viewport', True)),
                           ('Body_LOD1', lambda o: setattr(o, 'hide_render', True))):
            o = self.robe.copy()
            o.name = name
            bpy.context.scene.collection.objects.link(o)
            hide(o)
        body, garments, hidden = self.found()
        self.assertEqual((body, garments, sorted(hidden)), ('SuperHero_Male', ['STANDIN_Robe'], ['Body', 'Body_LOD1', 'Jersey']))
        with closing(qa_stage.Stage(self.arm, argparse.Namespace(engine='CYCLES', samples=1, denoise=False))) as stage:
            self.assertEqual([n for n in hidden if n in stage.scene.objects], [])
        self.body.hide_set(True)
        with self.assertRaisesRegex(ws_rig.RigError, 'If the real body is hidden, show it'):
            self.found()


def inventory():
    """Every data block in the file with its number of users, apart from the actions this package makes."""
    out = {}
    for p in bpy.data.bl_rna.properties:
        if p.type == 'COLLECTION':
            out[p.identifier] = sorted((x.name, x.users) for x in getattr(bpy.data, p.identifier)
                                       if not (p.identifier == 'actions' and x.name.startswith(ws_rig.PREFIX)))
    return out


def state(arm):
    """What the person who opens the file would notice."""
    ad, sc = arm.animation_data, bpy.context.scene
    return {'action': ad.action and ad.action.name, 'nla on': ad.use_nla, 'strips': [(s.name, s.frame_start, s.mute) for t in ad.nla_tracks for s in t.strips],
            'scene': (sc.name, sc.frame_current, sc.frame_start, sc.frame_end, sc.render.fps, sc.render.filepath, sc.render.engine, sc.camera),
            'hidden': [(o.name, o.hide_viewport, o.hide_render) for o in sc.objects], 'pose mode': arm.data.pose_position,
            'pose': [[round(v, 5) for r in p.matrix_basis for v in r] for p in arm.pose.bones]}


class Safety(unittest.TestCase):
    """The promise to Tim's file: existing actions, NLA, bind pose, weights, shapes and settings stay as they are."""

    @classmethod
    def setUpClass(cls):
        cls.arm, body = support.standin()
        act = ws_rig.write_action(cls.arm, 'BendWS_T00_Old', good_motion.strike(body).frames)
        act.name = 'Bend_E01_Old'                                 # stands for a clip that was in the file already
        act.pose_markers.new('HIT').frame = 21
        track = cls.arm.animation_data_create().nla_tracks.new()
        track.strips.new('Old', 1, act)
        cls.arm.animation_data.action = act
        mesh = ws_rig.deform_meshes(cls.arm)[0]
        mesh.shape_key_add(name='Basis')
        key = mesh.shape_key_add(name='Eyes shut')
        for i in range(50):
            key.data[i].co.z += .01
        cls.arm.pose.bones['hand_l'].constraints.new('COPY_ROTATION').mute = True
        bpy.context.scene.frame_set(17)
        cls.out = tempfile.TemporaryDirectory()

    @classmethod
    def tearDownClass(cls):
        cls.out.cleanup()

    def test_full_run_leaves_no_trace(self):
        """Build a clip, test it, render pictures of it and write a rig file; then the file is as it was."""
        before = inventory(), state(self.arm), ws_rig.fingerprint(self.arm)
        rig = os.path.join(self.out.name, 'rig.blend')
        code, text = call(qa, '--only', 'Dodge', '--out', self.out.name, '--stills', '--views', 'side', 'hands', '--samples', '1', '--save-rig', rig)
        self.assertEqual(code, 0, text)
        self.assertTrue(os.path.getsize(rig) > 1e5)
        self.assertGreater(len(glob.glob(os.path.join(self.out.name, 'stills', '*', 'hands_*.png'))), 3)
        with open(os.path.join(self.out.name, 'report.json'), encoding='utf-8') as f:
            self.assertTrue(json.load(f)['existing_data_unchanged'])
        after = inventory(), state(self.arm), ws_rig.fingerprint(self.arm)
        for a, b in zip(before, after):
            self.assertEqual([k for k in a if a[k] != b.get(k)], [], [(a[k], b.get(k)) for k in a if a[k] != b.get(k)][:2])

    def test_other_clips_are_only_read(self):
        before = inventory(), state(self.arm), ws_rig.fingerprint(self.arm)
        code, text = call(qa, '--match', 'Bend_E0*', '--out', self.out.name)
        self.assertIn(code, (0, 1), text)
        self.assertIn('Bend E01 Old', text)
        self.assertEqual(before, (inventory(), state(self.arm), ws_rig.fingerprint(self.arm)))
        with open(os.path.join(self.out.name, 'report.md'), encoding='utf-8') as f:
            self.assertIn('found from the motion itself', f.read())

    def test_the_guard_notices_changes(self):
        """The fingerprint really reacts to every kind of damage it stands guard against."""
        arm, act, mesh = self.arm, bpy.data.actions['Bend_E01_Old'], ws_rig.deform_meshes(self.arm)[0]
        key, strip, group = act.fcurves[5].keyframe_points[3], arm.animation_data.nla_tracks[0].strips[0], mesh.data.vertices[9].groups[0]
        bone, shape = arm.pose.bones['Head'], mesh.data.shape_keys.key_blocks[1].data[60]
        before = ws_rig.fingerprint(arm)
        for what, thing, name, value in (('action Bend_E01_Old', key, 'co', key.co + mathutils.Vector((0, .01))), ('nla', strip, 'frame_end', strip.frame_end + 5),
                                         ('pose setup', bone, 'rotation_mode', 'XYZ'), ('mesh ' + mesh.name, group, 'weight', group.weight * .5),
                                         ('mesh ' + mesh.name, shape, 'co', shape.co * 1.1)):
            old = getattr(thing, name)
            old = old.copy() if hasattr(old, 'copy') else old
            setattr(thing, name, value)
            now = ws_rig.fingerprint(arm)
            self.assertEqual([k for k in before if before[k] != now[k]], [what], name)
            setattr(thing, name, old)
        self.assertEqual(before, ws_rig.fingerprint(arm))


class Refusals(unittest.TestCase):
    """Files and options that cannot work are refused with a sentence that helps, before anything slow or harmful."""

    @classmethod
    def setUpClass(cls):
        cls.arm, cls.body = support.standin()
        cls.tmp = tempfile.TemporaryDirectory()

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def refused(self, words, *options, module=qa):
        with self.assertRaises((ws_rig.RigError, SystemExit)) as e:
            call(module, '--out', self.tmp.name, *options)
        self.assertIn(words, str(e.exception))

    def test_unsuitable_rigs(self):
        arm = self.arm
        for name, bad, good, words in (('scale', (1.09, 1.09, 1.0), arm.scale.copy(), 'differ'), ('rotation_euler', (0, 0, .2), (0, 0, 0), 'rotat'),
                                       ('location', (0, 0, .5), arm.location.copy(), 'differ')):
            setattr(arm, name, bad)
            bpy.context.view_layer.update()
            with self.subTest(name), self.assertRaises(ws_rig.RigError) as e:
                arm.rotation_mode = 'XYZ'
                bpy.context.view_layer.update()
                call(qa, '--only', 'Dodge', '--out', self.tmp.name)
            self.assertIn(words, str(e.exception))
            setattr(arm, name, good)
            bpy.context.view_layer.update()

    def test_missing_or_double_rig(self):
        twin = self.arm.copy()
        bpy.context.scene.collection.objects.link(twin)
        self.refused('--armature')
        self.refused("named 'Nobody'", '--armature', 'Nobody')
        bpy.data.objects.remove(twin)
        bone = self.arm.data.bones['ball_l']
        bone.name = 'toe_l'
        self.refused('65 Athlete V68 bones')
        bone.name = 'ball_l'

    def test_wrong_names(self):
        with redirect_stderr(io.StringIO()) as err:
            self.refused('2', '--only', 'W99')
        self.assertIn("invalid choice: 'W99'", err.getvalue())
        self.refused('No action on this rig matches Nope*', '--match', 'Nope*')
        self.refused("called Cape", '--only', 'Dodge', '--garments', 'Cape')
        self.refused("called Skin. There is: SuperHero_Male", '--only', 'Dodge', '--body', 'Skin')

    def test_wrong_options(self):
        self.refused('--frames-dir', '--compose-only')
        self.refused('--frames-dir', '--share', '1/4')
        self.refused('something like 1/4', '--share', '5/4', '--frames-dir', self.tmp.name)
        self.refused('.blend', '--save-rig', 'film.mp4')
        self.refused('missing or show another version', '--only', 'Dodge', '--compose-only', '--frames-dir', os.path.join(self.tmp.name, 'empty'))

    def test_comparison(self):
        no = lambda words, *o: self.refused(words, *o, module=compare_bending)
        no('File not found', '--with', 'gone.blend', '--only', 'Dodge')
        no('File not found', '--with', 'gone.mp4', '--only', 'Dodge', '--start', 'Dodge=1')
        no('Nothing to compare', '--with', 'Nope*', '--only', 'Dodge')
        no('at most four', '--with', 'x.blend', '--views', 'hero', 'side', 'back', 'top', 'front')
        movie = os.path.join(self.tmp.name, 'film.mp4')
        open(movie, 'w').close()
        no('--start W01=3.2', '--with', movie, '--only', 'Dodge')

    def test_never_over_the_open_file(self):
        path = os.path.join(self.tmp.name, 'open.blend')
        bpy.ops.wm.save_as_mainfile(filepath=path)
        try:
            self.refused('the file that is open', '--save-rig', path)
            self.refused('the file that is open', '--out', path, module=builder)
        finally:
            bpy.ops.wm.read_factory_settings()
            type(self).arm, type(self).body = support.standin()


class Pages(unittest.TestCase):
    def test_readme_commands_are_understood(self):
        """Every command in the README goes through the real option parser of its script."""
        parsers = {'run_bending_qa.py': qa.options, 'compare_bending.py': compare_bending.options}
        with open(os.path.join(support.QA, 'README.md'), encoding='utf-8') as f:
            text = f.read().replace('\\\n', ' ')
        found = collections.Counter()
        for line in re.findall(r'^.*-P qa/bending_qa/\w+\.py.*$', text, re.M):
            script, _, options = line.split(' &')[0].partition('-P qa/bending_qa/')[2].partition(' -- ')
            parsers[script.strip()]().parse_args(shlex.split(options))        # leaves with an error if it does not fit
            found[script.strip()] += 1
        self.assertGreater(found['run_bending_qa.py'], 2)
        self.assertGreater(found['compare_bending.py'], 0)


# ---------------------------------------------------------------- every Blender function and property in the scripts exists

def chain(node):
    """bpy.data.actions.new -> ['bpy', 'data', 'actions', 'new']; None if it does not start with a plain name."""
    out = []
    while isinstance(node, ast.Attribute):
        out.append(node.attr)
        node = node.value
    return [node.id, *out[::-1]] if isinstance(node, ast.Name) else None


class BlenderFunctions(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.trees = {}
        for f in SCRIPTS:
            with open(f, encoding='utf-8') as s:
                cls.trees[os.path.basename(f)] = ast.parse(s.read(), f)
        cls.calls, cls.fields = collections.defaultdict(list), set()
        for name in dir(bpy.types):
            rna = getattr(getattr(bpy.types, name), 'bl_rna', None)
            if rna:
                cls.fields |= {p.identifier for p in rna.properties} | set(dir(getattr(bpy.types, name)))
                if 'cycles' in rna.properties:                    # settings that the Cycles renderer adds
                    cls.fields |= set(rna.properties['cycles'].fixed_type.properties.keys())
                for f in rna.functions:
                    cls.fields.add(f.identifier)
                    cls.calls[f.identifier].append({p.identifier for p in f.parameters})

    def test_paths_from_bpy(self):
        """bpy.something.something exists, as far as it can be followed without calling anything."""
        seen = 0
        for name, tree in self.trees.items():
            for n in ast.walk(tree):
                c = chain(n) if isinstance(n, ast.Attribute) else None
                if not c or c[0] not in ('bpy', 'blf'):
                    continue
                x = {'bpy': bpy, 'blf': blf}[c[0]]
                if c[1:2] == ['ops']:
                    if len(c) == 4:
                        getattr(getattr(bpy.ops, c[2]), c[3]).get_rna_type()                  # KeyError if there is none
                        seen += 1
                    continue
                for part in c[1:]:
                    self.assertTrue(hasattr(x, part), f'{name}:{n.lineno}: {".".join(c)}')
                    x = getattr(x, part)
                    seen += 1
                    if x is None:
                        break
        self.assertGreater(seen, 60)

    def test_words_given_to_functions(self):
        """The named arguments of operators and of functions of Blender's own objects exist."""
        own = {n.name for t in self.trees.values() for n in ast.walk(t) if isinstance(n, (ast.FunctionDef, ast.ClassDef))} | set(dir(np))
        seen = 0
        for name, tree in self.trees.items():
            for n in ast.walk(tree):
                if not (isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute)):
                    continue
                words, c = {k.arg for k in n.keywords if k.arg}, chain(n.func) or ['']
                if c[:2] == ['bpy', 'ops']:
                    known = [set(getattr(getattr(bpy.ops, c[2]), c[3]).get_rna_type().properties.keys())]
                elif n.func.attr in self.calls and n.func.attr not in own:
                    known = self.calls[n.func.attr]
                else:
                    continue
                self.assertTrue(any(words <= k for k in known), f'{name}:{n.lineno}: {n.func.attr}({", ".join(words)})')
                seen += bool(words)
        self.assertGreater(seen, 10)

    def test_every_attribute(self):
        """Every .name in the scripts belongs to something: Blender's objects, numpy, Python or these scripts."""
        known = set(self.fields)
        for x in (*vars(builtins).values(), *vars(mathutils).values(), mathutils.bvhtree.BVHTree, blf, io.TextIOWrapper, type(re.match('', '')), os.path,
                  np, np.ndarray, np.linalg, np.random, np.random.Generator, bpy, bpy.types, bpy.app, bpy.utils, bpy.path, bpy.ops, bpy.ops.wm,
                  bpy.ops.render, bpy.ops.import_scene, bpy.types.bpy_prop_collection):
            known |= set(dir(x))
        for tree in self.trees.values():
            for n in ast.walk(tree):
                if isinstance(n, (ast.Import, ast.ImportFrom)):
                    for a in n.names:
                        if isinstance(n, ast.Import):
                            mod = importlib.import_module(a.name)
                            known |= set(dir(mod)) | {a.name.split('.')[-1]}
                            for x in vars(mod).values():
                                known |= set(dir(x)) if inspect.isclass(x) else set()
                elif isinstance(n, (ast.FunctionDef, ast.ClassDef)):
                    known |= {n.name, *(a.arg for a in getattr(getattr(n, 'args', None), 'args', ()))}
                elif isinstance(n, ast.Attribute) and isinstance(n.ctx, ast.Store) and isinstance(n.value, ast.Name) and n.value.id in ('self', 'a', 'cls'):
                    known.add(n.attr)
                elif isinstance(n, ast.Assign) and isinstance(n.targets[0], ast.Name):
                    known.add(n.targets[0].id)
                elif isinstance(n, ast.Call):
                    name = getattr(n.func, 'attr', getattr(n.func, 'id', ''))
                    texts = [x.value for x in [*n.args, *(k.value for k in n.keywords)] if isinstance(x, ast.Constant) and isinstance(x.value, str)]
                    if name == 'add_argument':                    # options become attributes
                        known |= {x.lstrip('-').replace('-', '_') for x in texts}
                    elif name == 'namedtuple':
                        known |= {w for x in texts for w in x.split()}
        asks_first = {id(n) for t in self.trees.values() for i in ast.walk(t) if isinstance(i, ast.If)
                      and getattr(getattr(i.test, 'func', None), 'id', '') == 'hasattr' for part in i.body for n in ast.walk(part)}
        bad = [f'{name}:{n.lineno}: .{n.attr}' for name, tree in self.trees.items() for n in ast.walk(tree)
               if isinstance(n, ast.Attribute) and n.attr not in known and id(n) not in asks_first]
        self.assertEqual(bad, [], '\n' + '\n'.join(bad))

    def test_modifier_names(self):
        """The list of modifiers that add or remove points names real ones, and not the one that moves the body."""
        real = set(bpy.types.Modifier.bl_rna.properties['type'].enum_items.keys())
        self.assertEqual(set(qa_capture.ADDS_POINTS) - real, set())
        self.assertFalse({'ARMATURE', 'CORRECTIVE_SMOOTH', 'SURFACE_DEFORM'} & set(qa_capture.ADDS_POINTS))

    def test_version(self):
        self.assertEqual(bpy.app.version[:2], (4, 3), 'the kit is written for Blender 4.3.2')


if __name__ == '__main__':
    support.main(__name__)
