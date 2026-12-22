"""Shared start-up for the command-line scripts (works in `blender -b` and with the `bpy` Python module)."""
import argparse
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)


def parser(doc):
    p = argparse.ArgumentParser(description=doc, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--blend', help='file to open (or put it before -P on the Blender command line)')
    p.add_argument('--stand-in', action='store_true', help='use the built-in V68-proportioned test body instead of a .blend')
    p.add_argument('--armature', help='armature name, only needed if the file has several V68 rigs')
    p.add_argument('--out', default=os.path.join(HERE, 'output'), help='output folder')
    return p


def args(p):
    a = p.parse_args(sys.argv[sys.argv.index('--') + 1:] if '--' in sys.argv else
                     ([] if os.path.basename(sys.argv[0]).lower().startswith('blender') else sys.argv[1:]))
    a.out = os.path.abspath(a.out)
    os.makedirs(a.out, exist_ok=True)
    return a


def open_rig(a, outfit=True):
    """Open the file (or build the stand-in) and return its armature, after checking the rig contract."""
    import bpy
    from v68kit import contract, refrig
    if bpy.app.version < (4, 2, 0):
        raise SystemExit(f'Blender {bpy.app.version_string} is too old; this kit is written for 4.3.2.')
    if a.stand_in:
        bpy.ops.wm.read_factory_settings(use_empty=True)
        arm = refrig.build(outfit)
    else:
        if a.blend:
            bpy.ops.wm.open_mainfile(filepath=os.path.abspath(a.blend))
        if not bpy.data.filepath:
            raise SystemExit('No .blend given. Use: blender -b YourFile.blend -P <script> -- ...   (or add --stand-in to test without one)')
        arm = contract.find_armature(a.armature)
    bad = contract.check(arm)
    print('Rig contract:', 'matches V68' if not bad else 'DIFFERENCES: ' + '; '.join(bad))
    a.stand_in = a.stand_in or 'PROXY_Skirt' in bpy.data.objects
    return arm


def save(path, a):
    """Save a copy; never overwrites the file that was opened."""
    import bpy
    path = os.path.abspath(path)
    if bpy.data.filepath and os.path.exists(path) and os.path.samefile(path, bpy.data.filepath):
        raise SystemExit('Refusing to overwrite the opened file. Choose another --save name.')
    os.makedirs(os.path.dirname(path), exist_ok=True)
    bpy.ops.wm.save_as_mainfile(filepath=path, copy=True)
    print('Saved', path)


def run(main):
    """Run main() and make failures visible to the shell (Blender itself would exit with 0)."""
    import traceback
    code = 0
    try:
        code = main() or 0
    except SystemExit as e:
        if isinstance(e.code, str):
            print('ERROR:', e.code)
            code = 1
        else:
            code = e.code or 0
    except Exception:
        traceback.print_exc()
        code = 1
    sys.stdout.flush()
    sys.stderr.flush()
    if code:
        os._exit(code)
