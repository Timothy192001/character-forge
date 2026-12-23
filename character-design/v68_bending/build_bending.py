"""Deliverable 1: bake the bending library as new Bend_* actions, plus one JSON of contacts and effect events each.

  blender -b V68.blend -P build_bending.py -- --save V68_bending.blend
"""
import os
import sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import kitcli


def main():
    p = kitcli.parser(__doc__)
    p.add_argument('--save', help='write a copy of the file with the new actions')
    p.add_argument('--only', nargs='*', help='move ids, for example E01_Splitstone W01_WaterJet')
    a = kitcli.args(p)
    arm = kitcli.open_rig(a)
    from v68kit import bake, contract
    before = contract.fingerprint(arm)
    built = bake.build_all(arm, os.path.join(a.out, 'metadata'), a.only)
    if not built:
        raise SystemExit('No move matches --only.')
    changed = [k for k, v in contract.fingerprint(arm).items() if before.get(k) != v]
    if changed:
        raise SystemExit('Existing data changed, nothing saved: ' + ', '.join(changed))
    print(f'{len(built)} actions baked; {len(before)} existing items verified unchanged. Metadata: {os.path.join(a.out, "metadata")}')
    if a.save:
        kitcli.save(a.save, a)


kitcli.run(main)
