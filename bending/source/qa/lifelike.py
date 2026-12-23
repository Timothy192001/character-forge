"""How alive does a move look, in numbers?   python3 bending/source/qa/lifelike.py [--old FOLDER] [NAMES ...]

Reads finished packs (bending/, and with --old another version of it to compare with) and prints for each clip:
  open    how far the chest leans back or rises (degrees) in the first sixth of the clip, before the effort: the wind-up
  twist   the largest angle between hips and shoulders, seen from above
  sway    the way the hips travel in all, in cm: how much the weight moves
  still   share of the frames in which chest and hips turn less than 6 degrees a second
"""
import argparse
import json
import os
import sys

import numpy as np

sys.path[:0] = [os.path.dirname(os.path.abspath(__file__)), os.path.dirname(os.path.dirname(os.path.abspath(__file__)))]
import rig                                                        # noqa: E402
import motion                                                     # noqa: E402,F401
from delivered import HOME, read_clip                             # noqa: E402
from glb_pack import Glb                                          # noqa: E402
from motion.vec import rotvec                                     # noqa: E402

CORE = '''Earth_Block Earth_Slab_Shot_Quick Earth_Slab_Shot_Charged Stone_Mountain_Spikes_Twin_Fist Stone_Mountain_Spikes_Line Stone_Gauntlets_Equip
Stone_Gauntlets_Uppercut Stone_Gauntlets_Hook Stone_Gauntlets_Double_Hammer Earth_Stone_Wall Earth_Splitstone Stone_Ride_Mount Stone_Ride_Dismount
Stone_Aerial_Kick Water_Jet_Burst Water_Jet_Sweep Water_Tidal_Rush Water_Spout Ice_Wall Ice_Spikes_Thrust Ice_Spikes_Barrage Ice_Prison Break_Free_Dash
Match_Intro Dodge_Torso_Spin'''.split()


def measure(g, name, frames):
    bones = {n['name'] for n in g.j['nodes']}
    rot, loc = read_clip(g, name, frames)
    P, D = rig.tracks_to_motion(rot, loc)
    assert set(rig.BODY) <= bones
    first = slice(0, max(6, frames // 6 + 1))
    pitch = np.degrees(np.arctan2(D['spine_03'][:, 2, 1], D['spine_03'][:, 2, 2]))
    way = lambda b: np.unwrap(np.arctan2(D[b][:, 1, 0], D[b][:, 0, 0]))
    apart = np.degrees(way('spine_03') - way('pelvis'))
    apart = (apart + 180) % 360 - 180
    speed = lambda b: np.degrees(np.linalg.norm(rotvec(np.swapaxes(D[b][:-1], 1, 2) @ D[b][1:]), axis=1)) * rig.FPS
    return dict(open=float((pitch[0] - pitch)[first].max()), twist=float(np.abs(apart).max()),
                sway=float(100 * np.linalg.norm(np.diff(P['pelvis'], axis=0), axis=1).sum()),
                still=float(100 * ((speed('spine_03') < 6) & (speed('pelvis') < 6)).mean()))


def main():
    p = argparse.ArgumentParser()
    p.add_argument('names', nargs='*')
    p.add_argument('--old')
    a = p.parse_args()
    rows = {}
    for label, home in (('old', a.old), ('new', HOME)):
        if home:
            with open(os.path.join(home, 'animation-manifest.json')) as f:
                m = json.load(f)
            clips, packs = {**m['clips'], **m['extra_clips']}, {}
            for n in a.names or CORE:
                c = clips[n]
                g = packs.setdefault(c['file'], None) or Glb(os.path.join(home, c['file']))
                packs[c['file']] = g
                rows.setdefault(n, []).append(measure(g, n, c['frames']))
    keys = 'open', 'twist', 'sway', 'still'
    print(f'{"":34}' + ''.join(f'{k:>15}' for k in keys))
    show = lambda v: ''.join(f'{" -> ".join(f"{r[k]:.0f}" for r in v):>15}' for k in keys)
    for n, v in rows.items():
        print(f'{n:34}{show(v)}')
    print(f'{"mean":34}' + show([{k: np.mean([v[i][k] for v in rows.values()]) for k in keys} for i in range(len(next(iter(rows.values()))))]))


if __name__ == '__main__':
    main()
