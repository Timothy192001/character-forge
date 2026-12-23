"""How good is the fighting form, in numbers?   python3 bending/source/qa/strikes.py [--old FOLDER] [NAMES ...]

Reads finished packs (bending/, and with --old another version of it to compare with). No limits here: these are the things a trainer looks at.
  Kicks    fold    bend of the knee before the foot goes out (degrees; the chamber), and `back` after it: the leg folds again before it comes down
           long    bend that is left at the blow (0 = straight)          hips    how far the hips turn in the 12 frames up to the blow (degrees)
           speed   of the foot at its fastest, in m/s                    late    frames from that peak to the first frame that hits (0 = it lands at full speed)
           guard   how far below the chin the higher hand is at the blow, cm
  Punches  order   frames by which the hips are at their fastest before the fist is
           back    how much of the reach the fist has given up 6 frames after the blow, %
           cover   how far the shoulder is from the chin at the blow, cm         guard   the same for the other fist
  Flights  tuck    how small the body gets, hips to feet, as a share of the leg   sink    how far the hips go down after the landing, cm
           shock   hardest upward push on the hips in the landing, in g           feet    fastest sinking of a foot in the frame before it stands, m/s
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

FPS, UP = rig.FPS, np.array([0, 0, 1.])
KICK, PUNCH, FLIGHT = ('fold', 'long', 'back', 'hips', 'speed', 'late', 'guard'), ('hips', 'order', 'speed', 'late', 'long', 'back', 'cover', 'guard'), ('tuck', 'sink', 'shock', 'feet')
size = lambda v: np.linalg.norm(v, axis=-1)


def bend(P, a, b, c):
    """Degrees between two bones of a limb on every frame: 0 = straight."""
    u, v = P[b] - P[a], P[c] - P[b]
    return np.degrees(np.arccos(np.clip((u * v).sum(-1) / size(u) / size(v), -1, 1)))


def heading(D, b):
    return np.degrees(np.unwrap(np.arctan2(D[b][:, 1, 0], D[b][:, 0, 0])))


def measure(P, D, clip):
    """Rows (what, label, numbers) of one clip."""
    n, out = clip['frames'], []
    chin = P['Head'] + D['Head'] @ np.array([0, -.09, .02])
    speed = lambda p: np.r_[0, size(np.diff(p, axis=0))] * FPS
    turn = lambda b: np.r_[0, np.abs(np.diff(heading(D, b)))]
    for h in clip['hitboxes']:
        bone = h.get('bone') or ''
        if bone[:4] not in ('hand', 'foot'):
            continue
        a, s = h['start'] - 1, bone[-1]
        before, other = slice(max(a - 11, 0), a + 2), 'lr'[s == 'l']
        v = speed(P[bone] - P['pelvis'])
        top = before.start + int(v[before].argmax())
        near = slice(a, h['end'] if bone[0] == 'f' else min(h['end'], a + 4))
        yaw = heading(D, 'pelvis')
        row = dict(hips=float(np.ptp(yaw[before])), speed=float(v[slice(before.start, near.stop)].max()), late=a - top)
        if bone[0] == 'f':
            k = bend(P, f'thigh_{s}', f'calf_{s}', f'foot_{s}')
            i = near.start + int(k[near].argmin())
            hands = max(P['hand_l'][i, 2], P['hand_r'][i, 2])
            row.update(fold=float(k[before].max()), long=float(k[near].min()), back=float(k[i:i + 9].max()), guard=100 * float(chin[i, 2] - hands))
            out.append(('kick', h.get('label', ''), row))
        else:
            e = bend(P, f'upperarm_{s}', f'lowerarm_{s}', f'hand_{s}')
            i = near.start + int(e[near].argmin())
            far = size(P[bone] - P[f'upperarm_{s}'])
            row.update(order=top - (before.start + int(turn('pelvis')[before].argmax())), long=float(e[near].min()), back=100 * float(1 - far[i:i + 7].min() / far[i]),
                       cover=100 * float(size(P[f'upperarm_{s}'][i] - chin[i])), guard=100 * float(size(P[f'hand_{other}'][i] - chin[i])))
            out.append(('punch', h.get('label', ''), row))
    stands = {s: np.any([(np.arange(1, n + 1) >= a) & (np.arange(1, n + 1) <= b) for a, b in clip['contacts'][s]] or [np.zeros(n, bool)], 0) for s in 'lr'}
    air = ~(stands['l'] | stands['r'])
    if not clip.get('rides') and air.sum() > 6 and not clip['loop']:
        spans = np.split(np.flatnonzero(air), np.flatnonzero(np.diff(np.flatnonzero(air)) > 1) + 1)
        f = max(spans, key=len)                                   # the real jump, not two steps that overlap
        z = P['pelvis'][:, 2]
        small = min(float((size(P[f'foot_{s}'] - P[f'thigh_{s}'])[f]).min()) for s in 'lr') / .86
        if f[-1] + 1 < n:
            b = f[-1] + 1
            push = np.gradient(np.gradient(z)) * FPS ** 2 / 9.81
            foot = 'l' if stands['l'][b] else 'r'
            out.append(('flight', '', dict(tuck=small, sink=100 * float(z[b] - z[b:b + 12].min()), shock=float(push[b - 1:b + 8].max()),
                                           feet=float(-np.diff(P[f'ball_{foot}'][:, 2])[b - 1] * FPS))))
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument('names', nargs='*')
    p.add_argument('--old')
    a = p.parse_args()
    table = {}
    for label, home in (('old', a.old), ('new', HOME)):
        if home:
            with open(os.path.join(home, 'animation-manifest.json')) as f:
                m = json.load(f)
            packs = {}
            for n, c in {**m['clips'], **m['extra_clips']}.items():
                if (n in a.names) if a.names else c['pack'] in ('fire', 'air', 'defence', 'acrobatics', 'locomotion'):
                    g = packs.get(c['file']) or packs.setdefault(c['file'], Glb(os.path.join(home, c['file'])))
                    P, D = rig.tracks_to_motion(*read_clip(g, n, c['frames']))
                    for i, (what, title, row) in enumerate(measure(P, D, c)):
                        table.setdefault(what, {}).setdefault((n, i, title), {})[label] = row
    for what, keys in (('kick', KICK), ('punch', PUNCH), ('flight', FLIGHT)):
        rows = table.get(what, {})
        if not rows:
            continue
        print(f'\n{what:44}' + ''.join(f'{k:>13}' for k in keys))
        digits = lambda k: 2 if k == 'tuck' else 1 if k in ('speed', 'shock', 'feet') else 0
        for (n, _, title), v in rows.items():
            print(f'{n + (" (" + title + ")" if title not in ("", "strike") else ""):44}' + ''.join(f'{" > ".join(f"{v[x][k]:.{digits(k)}f}" for x in ("old", "new") if x in v):>13}' for k in keys))
        both = [v for v in rows.values() if len(v) == (2 if a.old else 1)]
        print(f'{"mean":44}' + ''.join(f'{" > ".join(f"{np.mean([v[x][k] for v in both]):.{digits(k)}f}" for x in ("old", "new") if x in both[0]):>13}' for k in keys))


if __name__ == '__main__':
    main()
