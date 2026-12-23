"""How does the body carry itself, in numbers?   python3 bending/source/qa/bodywork.py [--old FOLDER] [NAMES ...]

Reads finished packs (bending/, and with --old another version of it to compare with). No limits here. Degrees and cm, at size 1.96 m.
  Gaits    lean     of the trunk, hips to neck, against the vertical: the mean          hips, chest   how far each turns to and fro, seen from above
           against  how well the shoulders turn against the hips: -1 = exactly the other way, 1 = with them
           arm      how far the wrist travels forward and back, seen from the shoulder  cross     -1 = each arm swings with the opposite leg
           bob      up and down of the hips           head      how far the head turns to and fro: small = steady
           gaze     1 = the face tips down exactly as the head rises, which keeps the eyes on one place; -1 = the wrong way round
  Stances  breath   up and down of the shoulders against the hips    shift     sideways way of the hips         sink  up and down of the hips
           head     turning and nodding of the head together
  Jumps    dip      hips below the first frame before the take-off (jump), or below the touch (landing)         at    the frame of the deepest point
           knee     bend of the knees there         fold      lean of the trunk there         soft    hardest upward push on the hips, in g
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
from strikes import bend, heading                                 # noqa: E402

GAITS = 'Walk_Forward Walk_Back Walk_Left Walk_Right Jog_Forward Jog_Back Jog_Left Jog_Right Sprint_Loop'.split()
STANCES = [f'{a}_{e}' for a in ('Idle', 'Guard') for e in ('Earth', 'Stone', 'Water', 'Fire', 'Air') if (a, e) != ('Guard', 'Stone')]
JUMPS = 'Jump_Start Land_Soft'.split()
KEYS = {'gait': ('lean', 'hips', 'chest', 'against', 'arm', 'cross', 'bob', 'head', 'gaze'), 'stance': ('breath', 'shift', 'sink', 'head'), 'jump': ('dip', 'at', 'knee', 'fold', 'soft')}


def alike(a, b):
    a, b = a - a.mean(), b - b.mean()
    return float((a * b).sum() / max(np.sqrt((a * a).sum() * (b * b).sum()), 1e-9))


def measure(name, P, D):
    trunk = P['neck_01'] - P['pelvis']
    lean = np.degrees(np.arctan2(-trunk[:, 1], trunk[:, 2]))
    nod = np.degrees(np.arctan2(D['Head'][:, 2, 1], D['Head'][:, 2, 2]))
    head = float(np.hypot(np.ptp(heading(D, 'Head')), np.ptp(nod)))
    z = 100 * P['pelvis'][:, 2]
    if name in GAITS:
        hips, chest = heading(D, 'pelvis'), heading(D, 'spine_03')
        fwd = lambda a, b: -(P[a] - P[b])[:, 1]
        arm = {s: fwd(f'hand_{s}', f'upperarm_{s}') for s in 'lr'}
        leg = {s: fwd(f'foot_{s}', f'thigh_{s}') for s in 'lr'}
        return dict(lean=float(lean.mean()), hips=float(np.ptp(hips)), chest=float(np.ptp(chest)), against=alike(hips, chest), arm=100 * float(np.mean([np.ptp(v) for v in arm.values()])),
                    cross=float(np.mean([alike(arm[s], leg[s]) for s in 'lr'])), bob=float(np.ptp(z)),
                    head=float(np.ptp(heading(D, 'Head'))), gaze=alike(nod, P['Head'][:, 2]))
    if name in STANCES:
        up = 100 * (P['upperarm_l'] + P['upperarm_r'])[:, 2] / 2 - z
        return dict(breath=float(np.ptp(up)), shift=100 * float(np.ptp(P['pelvis'][:, 0])), sink=float(np.ptp(z)), head=head)
    push = np.gradient(np.gradient(z / 100)) * rig.FPS ** 2 / 9.81
    i = int(z[:14].argmin())
    return dict(dip=float(z[0] - z[i]), at=i + 1, knee=float(np.mean([bend(P, f'thigh_{s}', f'calf_{s}', f'foot_{s}')[i] for s in 'lr'])), fold=float(lean[i]), soft=float(push[1:16].max()))


def main():
    p = argparse.ArgumentParser()
    p.add_argument('names', nargs='*')
    p.add_argument('--old')
    a = p.parse_args()
    names, table = a.names or [*GAITS, *STANCES, *JUMPS], {}
    for label, home in (('old', a.old), ('new', HOME)):
        if home:
            with open(os.path.join(home, 'animation-manifest.json')) as f:
                clips = json.load(f)['clips']
            packs = {}
            for n in names:
                g = packs.get(clips[n]['file']) or packs.setdefault(clips[n]['file'], Glb(os.path.join(home, clips[n]['file'])))
                table.setdefault(n, []).append(measure(n, *rig.tracks_to_motion(*read_clip(g, n, clips[n]['frames']))))
    for what, group in (('gait', GAITS), ('stance', STANCES), ('jump', JUMPS)):
        rows = [n for n in names if n in group]
        if rows:
            print(f'\n{what:16}' + ''.join(f'{k:>16}' for k in KEYS[what]))
            for n in rows:
                print(f'{n:16}' + ''.join(f'{" > ".join(f"{v[k]:.{2 if k in ("against", "cross", "gaze") else 1}f}" for v in table[n]):>16}' for k in KEYS[what]))


if __name__ == '__main__':
    main()
