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
    """Run the tests of a file, or only those named after '--' (inside Blender) or on the command line."""
    names = sys.argv[sys.argv.index('--') + 1:] if '--' in sys.argv else [] if 'bpy' in sys.modules else sys.argv[1:]
    loader, mod = unittest.TestLoader(), sys.modules[module]
    suite = loader.loadTestsFromNames(names, mod) if names else loader.loadTestsFromModule(mod)
    result = unittest.TextTestRunner(stream=sys.stdout, verbosity=2).run(suite)
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(0 if result.wasSuccessful() and result.testsRun else 1)       # blender -b would always return 0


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
