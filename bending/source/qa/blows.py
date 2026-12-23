"""Does the power of a move come from the ground?   python3 bending/source/qa/blows.py [--old FOLDER] [NAMES ...]

Reads finished packs (bending/, and with --old another version of it to compare with). For every blow (or, in a move without one, its main effect):
  hips, chest, hand   how many frames before the blow each of them is at its fastest: a chain that starts at the hips counts down (4 2 1)
  top                 highest speed of the hand or foot that strikes, m/s
  load                how far the hips go back or down beforehand, against the way they take into the blow, cm
  drive               how far the hips travel from there to the blow, cm
  hold                the longest rest of the striking hands in the 9 frames from the blow on, in frames: slower than 0.8 m/s against the ground or the chest
  slip                how far a standing foot creeps in the whole clip, mm
"""
import argparse
import json
import os
import sys

import numpy as np

sys.path[:0] = [os.path.dirname(os.path.abspath(__file__)), os.path.dirname(os.path.dirname(os.path.abspath(__file__)))]
import rig                                                        # noqa: E402
import motion                                                     # noqa: E402,F401
import checks                                                     # noqa: E402
from delivered import HOME, read_clip                             # noqa: E402
from glb_pack import Glb                                          # noqa: E402
from motion.vec import rotvec                                     # noqa: E402

BEFORE, AFTER = 9, 2                                              # frames round a blow in which its chain is looked for
ELEMENTS = 'Earth', 'Stone', 'Water', 'Ice'


def blows(c):
    """[(frame, the bones that strike)] of a clip of the manifest."""
    out = []
    for h in sorted(c['hitboxes'], key=lambda h: h['start']):
        if not out or h['start'] - out[-1][0] > 3:
            out.append((h['start'], [h['bone']] if h.get('bone') in rig.BONES else ['hand_l', 'hand_r']))
    if not out and not c['loop']:
        marks = [f for f in c['fx'] if not f.get('cue') and f['frame'] > BEFORE]
        out = [(marks[-1 if len(marks) < 2 else len(marks) // 2]['frame'], ['hand_l', 'hand_r'])] if marks else []
    return out


def measure(g, name, c):
    n = c['frames']
    P, D = rig.tracks_to_motion(*read_clip(g, name, n))
    turning = lambda b: np.r_[0, np.degrees(np.linalg.norm(rotvec(np.swapaxes(D[b][:-1], 1, 2) @ D[b][1:]), axis=1)) * rig.FPS]
    speed = lambda p: np.r_[0, np.linalg.norm(np.diff(p, axis=0), axis=1)] * rig.FPS
    hips, chest, pel = turning('pelvis'), turning('spine_03'), P['pelvis']
    slip = 0.
    t = np.arange(1, n + 1)
    if not c.get('rides'):
        for s in 'lr':
            on = np.any([(t >= a) & (t <= b) for a, b in c['contacts'][s]] or [np.zeros(n, bool)], 0)
            slip = max(slip, 1000 * checks.slide(checks.sole_points(D, P, s), on, (0, 0), c['loop'])[0])
    rows = []
    for f, bones in blows(c):
        i = f - 1
        a, b = max(i - BEFORE, 1), min(i + AFTER, n - 1)
        limb = np.max([speed(P[k]) for k in bones], 0)
        first = lambda v: f - (a + 1 + int(v[a:b + 1].argmax()))
        way = pel[i] - pel[a:i + 1]                               # from where the hips turn round to the blow
        far = np.linalg.norm(way, axis=1)
        k = a + int(far.argmax())
        to = way[k - a] / max(far.max(), 1e-6)
        back = max(float(((pel[max(k - 9, 0):k + 1] - pel[k]) @ to).max()), 0.)
        still = np.max([np.minimum(speed(P[h]), speed(np.einsum('tji,tj->ti', D['spine_03'], P[h] - P['spine_03'])))
                        for h in (bones if bones[0].startswith('hand') else ('hand_l', 'hand_r'))], 0) < .8
        run = best = 0                                            # a blow may still press on for a moment before it stands
        for k in range(i, min(i + 9, n)):
            run = run + 1 if still[k] else 0
            best = max(best, run)
        hold = best
        rows.append(dict(frame=f, hips=first(hips), chest=first(chest), hand=first(limb), top=float(limb[a:b + 1].max()), load=100 * back, drive=100 * float(far.max()), hold=hold))
    return rows, slip


def main():
    p = argparse.ArgumentParser()
    p.add_argument('names', nargs='*')
    p.add_argument('--old')
    a = p.parse_args()
    seen = {}
    for label, home in (('old', a.old), ('new', HOME)):
        if not home:
            continue
        with open(os.path.join(home, 'animation-manifest.json')) as f:
            m = json.load(f)
        packs = {}
        for n, c in {**m['clips'], **m['extra_clips']}.items():
            if n in a.names or not a.names and n.startswith(ELEMENTS):
                g = packs.setdefault(c['file'], None) or Glb(os.path.join(home, c['file']))
                packs[c['file']] = g
                seen.setdefault(n, []).append(measure(g, n, c))
    print(f"{'':36}{'blow':>9}{'hips chest hand':>27}{'top m/s':>12}{'load cm':>12}{'drive cm':>12}{'hold':>10}{'slip mm':>12}")
    arrow = lambda v: ' > '.join(v if len(v) < 2 or v[0] != v[-1] else v[:1])
    for n, versions in seen.items():
        for i in range(max(len(r) for r, _ in versions) or 1):
            r = [v[0][i] for v in versions if i < len(v[0])]
            col = lambda k, w, d=0: f"{arrow([f'{x[k]:.{d}f}' for x in r]):>{w}}"
            chain = arrow([f"{x['hips']} {x['chest']} {x['hand']}" for x in r])
            print(f"{n if not i else '':36}" + (f"{col('frame', 9)}{chain:>27}{col('top', 12)}{col('load', 12)}{col('drive', 12)}{col('hold', 10)}" if r else ' ' * 82)
                  + (f"{arrow([f'{s:.0f}' for _, s in versions]):>12}" if not i else ''))


if __name__ == '__main__':
    main()
