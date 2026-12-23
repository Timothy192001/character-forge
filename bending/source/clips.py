"""Look at, check and build the clips.

  python3 bending/source/clips.py show Earth_Splitstone [--views quarter,side] [--count 12 | --frames 1,8,20] [--trail hand_l] ...
        solves the clip, prints what the checks say, and draws a contact sheet (all options of preview/shoot.mjs work)
  python3 bending/source/clips.py check [NAMES ...] [--pack fire]       only the checks, as a table
  python3 bending/source/clips.py build                                 all packs and animation-manifest.json
"""
import argparse
import importlib
import os
import subprocess
import sys

for _v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS'):              # many small sums: one core per clip is fastest
    os.environ.setdefault(_v, '1')
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import rig                                                        # noqa: E402
import catalog                                                    # noqa: E402
import motion                                                     # noqa: E402,F401  (sets the search path)
import packs                                                      # noqa: E402
from motion.drape import hang                                     # noqa: E402
from motion.solve import match, ready, refresh, solve             # noqa: E402

OUT = os.path.join(rig.ROOT, 'bending')
_solved = {}


def module(pack):
    return importlib.import_module('moves.' + pack)


def find(name):
    """The function that makes a clip, by its name."""
    home = catalog.source_of(name)
    for pack in ([home] if home else ['_examples', '_tests', 'game', *catalog.PACKS]):
        try:
            table = module(pack).CLIPS
        except ModuleNotFoundError as e:
            if not e.name.startswith('moves'):
                raise
            continue
        if name in table:
            return table[name]
    raise KeyError(f'{name} is not written yet')


def get(name, log=None):
    """A finished clip: solved, and fitted to the poses it begins and ends in. Each clip is only worked out once."""
    if name not in _solved:
        made = find(name)()
        if not hasattr(made, 'rot'):                              # a clip, not frames that were made another way
            from motion import chain
            joins = [what if isinstance(what, tuple) else None for what in (made.starts, made.finishes)]
            made.root_seat = tuple(have if have is not None or j is None else chain.seat(*j) for have, j in zip(made.root_seat, joins))
            for side, j in enumerate(joins):                      # it passes through that pose at that clip's speed
                if j and not made.still[side] and (made.enter, made.leave)[side] == (0., 0.):
                    setattr(made, ('enter', 'leave')[side], chain.speed(*j))
        s = made if hasattr(made, 'rot') else solve(made, log=log)
        s.clip.name = name
        ends = []
        for side, what in (('start', getattr(s.clip, 'starts', 'guard')), ('end', getattr(s.clip, 'finishes', 'guard'))):
            if what == 'guard' and not s.clip.loop:
                ends.append(ready())
            elif isinstance(what, tuple):                         # (clip, frame): exactly that pose
                o = get(what[0])
                ends.append((o.rot[what[1] - 1].copy(), o.loc['pelvis'][what[1] - 1].copy()))
            else:                                                 # a pose of its own
                ends.append(None)
        s = match(s, *ends) if any(e is not None for e in ends) else s
        _solved[name] = refresh(hang(s, *(e[0] if e else None for e in ends)))
    return _solved[name]


sys.modules.setdefault('clips', sys.modules[__name__])              # so that chained clips find the ones already solved


def show(names, rest):
    import checks
    folder = os.environ.get('FORGE_TMP') or os.path.join('/tmp', 'forge_clips')
    os.makedirs(folder, exist_ok=True)
    for name in names:
        s = get(name, print)
        checks.table([checks.check(s)])
        pack = os.path.join(folder, f'{name}.glb')
        packs.write_pack(pack, [packs.as_track(s)])
        out = [] if '--out' in rest else ['--out', os.path.join(folder, f'{name}.png')]
        subprocess.run(['node', os.path.join(rig.HERE, 'preview', 'shoot.mjs'), '--pack', pack, '--clip', name, *out, *rest], check=False)


def main():
    p = argparse.ArgumentParser(prog='clips.py')
    p.add_argument('what', choices=('show', 'check', 'build'))
    p.add_argument('names', nargs='*')
    p.add_argument('--pack')
    p.add_argument('--to', default=OUT)                           # build: another folder than bending/
    a, rest = p.parse_known_args()
    names = a.names or (catalog.PACKS[a.pack][1] if a.pack else list(catalog.PACK_OF))
    if a.what == 'show':
        return show(names, rest)
    if a.what == 'check':
        import checks
        import manifest
        return checks.table([row for _, _, row in manifest.solve_all(names).values()])
    import manifest
    return manifest.build(a.to)[1]


if __name__ == '__main__':
    sys.exit(1 if main() else 0)
