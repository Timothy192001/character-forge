"""Put the whole V68 look on the open file: skin, eyes, lashes, brows, hair, robe, strap, belt and wraps.

In Blender: open the V68 .blend, open this file in the Text Editor, press Run.
Command line (never overwrites the file it opened):
    blender -b V68.blend -P lookdev/apply_all.py -- --save V68_lookdev.blend
    blender -b V68_lookdev.blend -P lookdev/apply_all.py -- --revert --save V68_clean.blend
"""
import argparse
import os
import sys

import bpy

_t = getattr(getattr(bpy.context, 'space_data', None), 'text', None)
for _d in (os.path.dirname(os.path.abspath(__file__)), os.path.dirname(bpy.path.abspath(_t.filepath)) if _t else ''):
    if os.path.isfile(os.path.join(_d, 'common.py')) and _d not in sys.path:
        sys.path.insert(0, _d)
import common as C  # noqa: E402
import eyes_hair  # noqa: E402
import robe_materials  # noqa: E402
import skin_shader  # noqa: E402

PARTS = {'skin': skin_shader, 'eyes': eyes_hair, 'robe': robe_materials}


def script_args():
    return sys.argv[sys.argv.index('--') + 1:] if '--' in sys.argv else []


def add_arguments(p):
    p.add_argument('--armature', help='armature name, if the file holds several')
    p.add_argument('--body', help='body mesh name, if it is not "Body"')
    for mod in PARTS.values():
        mod.add_arguments(p)


def apply(a, only=None):
    """Apply the look and prove that the character itself was not altered."""
    ch = C.find_character(a.armature, a.body)
    before = C.fingerprint(ch)
    for name, mod in PARTS.items():
        if only in (None, name):
            mod.apply(ch, **mod.options_from(a))
    bpy.context.view_layer.update()
    if C.compare(before, C.fingerprint(ch)):
        raise SystemExit('[lookdev] Stopped: the character data changed, nothing was saved.')
    return ch


def safe_save(path):
    path = os.path.abspath(path)
    if bpy.data.filepath and os.path.realpath(path) == os.path.realpath(bpy.data.filepath):
        raise SystemExit('[lookdev] --save must be a new file name, so the original V68 file is kept.')
    bpy.ops.wm.save_as_mainfile(filepath=path, copy=True)
    C.log('saved', path)


def main(only=None):
    p = argparse.ArgumentParser(prog='lookdev')
    add_arguments(p)
    p.add_argument('--revert', action='store_true', help='take the look off again')
    p.add_argument('--save', help='write the result to a new .blend')
    a = p.parse_args(script_args())
    if a.revert:
        C.revert()
    else:
        apply(a, only)
    if a.save:
        safe_save(a.save)


if __name__ == '__main__':
    main()
