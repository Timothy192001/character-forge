"""Shared by the tests: where things are, and how a test file runs on its own or inside Blender."""
import os
import sys
import unittest

TESTS = os.path.dirname(os.path.abspath(__file__))
QA = os.path.dirname(TESTS)
ROOT = os.path.normpath(os.path.join(QA, '..', '..'))
KIT = os.path.join(ROOT, 'animations', 'water_stone')
for _p in (TESTS, QA, KIT):
    if _p not in sys.path:
        sys.path.insert(0, _p)


def main(module):
    """Run the tests of a file. After '--' in Blender, or as plain arguments: names of tests, or part=2/3 for a third of all."""
    words = sys.argv[sys.argv.index('--') + 1:] if '--' in sys.argv else [] if 'bpy' in sys.modules else sys.argv[1:]
    part, names = [w[5:] for w in words if w.startswith('part=')], [w for w in words if not w.startswith('part=')]
    loader, mod = unittest.TestLoader(), sys.modules[module]
    tests = list(flat(loader.loadTestsFromNames(names, mod) if names else loader.loadTestsFromModule(mod)))
    if part:
        k, n = (int(x) for x in part[0].split('/'))
        tests = tests[k - 1::n]
    result = unittest.TextTestRunner(stream=sys.stdout, verbosity=2).run(unittest.TestSuite(tests))
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(0 if result.wasSuccessful() and result.testsRun else 1)       # blender -b would always return 0


def flat(suite):
    for t in suite:
        yield from flat(t) if isinstance(t, unittest.TestSuite) else (t,)


def standin():
    """An empty scene with the test body. Returns (armature, body for good_motion)."""
    import bpy
    import good_motion
    import standin as kit
    import ws_rig
    for o in list(bpy.context.scene.objects):
        bpy.data.objects.remove(o)
    arm = kit.build()
    return arm, good_motion.Body(ws_rig.rest_world(arm), ws_rig.PARENT)
