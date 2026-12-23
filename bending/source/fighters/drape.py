"""Which cloth hangs loose: hands part of the weight of skirts, sash ends, hoods and coat sleeves from the bone they lie on to the cloth
bone that hangs there (rig.DRAPE). At rest both stand in the same place, so the clothes look exactly as they were sewn; in a move
motion/drape.py lets the cloth bones swing. Everything here is in the rest pose, file axes: x left, y up, z forward.
"""
import numpy as np

import rig

N = rig.INDEX
SKIRT = 'Coat', 'SashEnds', 'Pendant', 'Cape'                             # parts whose hanging end belongs to the skirt
HIP, HEAD, SHOULDER = (rig.JOINT[b] for b in ('thigh_l', 'Head', 'upperarm_l'))


def step(x):
    x = np.clip(x, 0, 1)
    return x * x * (3 - 2 * x)


def loosen(part):
    """The part with its loose cloth on the cloth bones (joints and weights replaced)."""
    if not part.name.startswith((*SKIRT, 'Hood')):
        return part
    p, n = np.asarray(part.points, float), len(part.points)
    w = np.zeros((n, len(rig.BONES)))
    for k in range(4):
        np.add.at(w, (np.arange(n), part.joints[:, k]), part.weights[:, k])

    def give(bone, cloth, share):
        moved = w[:, N[bone]] * share
        w[:, N[bone]] -= moved
        w[:, N[cloth]] += moved

    if part.name.startswith(SKIRT):
        below = step((HIP[1] + .03 - p[:, 1]) / .14)              # the waist stays where the belt holds it
        front = step((p[:, 2] - HIP[2] + .02) / .16 + .5)         # at the side seam the two pulls cancel out
        for s in 'lr':
            for bone, name in (('thigh', 'skirt'), ('calf', 'hem')):
                whole = w[:, N[f'{bone}_{s}']].copy()
                for side, share in (('front', front), ('back', 1 - front)):
                    moved = whole * below * share
                    w[:, N[f'{bone}_{s}']] -= moved
                    w[:, N[f'{name}_{side}_{s}']] += moved
    if part.name.startswith('Coat'):
        out = np.abs(p[:, 0]) - SHOULDER[0]
        under = step((SHOULDER[1] - p[:, 1]) / .07 + .15)         # the top of a sleeve lies on the arm, its underside hangs
        loose = under * step((out - .05) / .13)
        for s in 'lr':
            give(f'upperarm_{s}', f'sleeve_{s}', loose)
            give(f'lowerarm_{s}', f'cuff_{s}', loose)
    if part.name.startswith('Hood'):
        give('Head', 'hood', step((HEAD[2] + .05 - p[:, 2]) / .13))       # the rim keeps its place round the face
    order = np.argsort(-w, axis=1, kind='stable')[:, :4]
    top = np.take_along_axis(w, order, 1)
    top[top < .004] = 0
    part.joints, part.weights = order.astype(np.uint8), top / top.sum(1, keepdims=True)
    return part
