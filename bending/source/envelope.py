"""The outside of the dressed fighters in a few numbers, so that the solver can keep hands out of robes and backs off the floor.

  python3 bending/source/envelope.py bending/fighters/*.glb       measure the fighters again -> envelope.npz

Two things are stored, both for the rest pose in motion axes at V68 size:
  * how far the torso with its clothes reaches at every height and in every direction, the largest of all fighters;
  * a few hundred points that lie outermost on each bone, to find the lowest point of a body that lies or rolls.
"""
import os
import sys

import numpy as np

import rig

FILE = os.path.join(rig.HERE, 'envelope.npz')
TORSO = ('pelvis', 'spine_01', 'spine_02', 'spine_03')
CENTRES = np.array([1.03, 1.20, 1.36, 1.52])                      # the height at which each of them speaks alone
LOW, STEP, HIGH = .88, .025, 1.60                                 # heights of the rings
RINGS = np.arange(LOW, HIGH + 1e-6, STEP)
SECTORS = 36
NOT_TORSO = ('Hood', 'Hair', 'Eyes', 'Brows', 'Lashes', 'Mouth', 'Mantle', 'Pendant', 'Cape', 'Mask', 'Headband')


def meshes(path):
    """Points in motion axes at V68 size, joints and weights of every mesh of a fighter file: [(name, p, j, w)]."""
    from glb_pack import Glb
    g = Glb(path)
    order = [rig.INDEX[g.j['nodes'][n]['name']] for n in g.j['skins'][0]['joints']]
    out = []
    for m in g.j['meshes']:
        for p in m['primitives']:
            a = p['attributes']
            pts = (g.array(a['POSITION']).astype(float) @ rig.AXES + np.array([0, 0, rig.SOLE])) * rig.SCALE
            out.append((m.get('name', ''), pts, np.array(order)[g.array(a['JOINTS_0']).astype(int)], g.array(a['WEIGHTS_0']).astype(float)))
    return out


def spine_y(z):
    """The middle of the body (motion y) at a height, along the spine."""
    P = rig.motion_joints()
    at = [P[b] for b in ('pelvis', 'spine_01', 'spine_02', 'spine_03', 'neck_01')]
    return np.interp(z, [p[2] for p in at], [p[1] for p in at])


def measure(paths, margin=0., save=True):
    """Build the table from fighter files; margin is added to the radius (for bodies without clothes)."""
    torso = [rig.INDEX[b] for b in TORSO]
    table = np.zeros((len(RINGS), SECTORS))
    points, joints, weights = [], [], []
    for path in paths:
        for name, p, j, w in meshes(path):
            share = np.where(np.isin(j, torso), w, 0).sum(1)
            if not name.startswith(NOT_TORSO):
                q = p[(share > .8) & (p[:, 2] > LOW - STEP) & (p[:, 2] < HIGH + STEP)]
                d = q[:, :2] - np.column_stack([0 * q[:, 2], spine_y(q[:, 2])])
                ring = np.round((q[:, 2] - LOW) / STEP).astype(int).clip(0, len(RINGS) - 1)
                sector = np.round((np.degrees(np.arctan2(d[:, 1], d[:, 0])) % 360) / (360 / SECTORS)).astype(int) % SECTORS
                np.maximum.at(table, (ring, sector), np.linalg.norm(d, axis=1) + margin)
            strongest = j[np.arange(len(j)), w.argmax(1)]
            for b in np.unique(strongest):                        # the outermost points of each bone in 26 directions
                i = np.flatnonzero(strongest == b)
                dirs = np.array([(x, y, z) for x in (-1, 0, 1) for y in (-1, 0, 1) for z in (-1, 0, 1) if x or y or z], float)
                k = i[np.unique((p[i] @ dirs.T).argmax(0))]
                points.append(p[k]), joints.append(j[k]), weights.append(w[k])
    for _ in range(4):                                            # fill gaps from the neighbours, then smooth a little
        near = np.stack([np.roll(table, 1, 1), np.roll(table, -1, 1), np.vstack([table[:1], table[:-1]]), np.vstack([table[1:], table[-1:]])])
        known = near >= .05
        table = np.where(table < .05, np.where(known, near, 0).sum(0) / np.maximum(known.sum(0), 1), table)
    table = np.maximum(table, (np.roll(table, 1, 1) + table + np.roll(table, -1, 1)) / 3)
    if save:
        np.savez_compressed(FILE, table=table.astype(np.float32), points=np.vstack(points).astype(np.float32),
                            joints=np.vstack(joints).astype(np.uint8), weights=np.vstack(weights).astype(np.float32))
    return table


class Envelope:
    def __init__(self, table=None):
        with np.load(FILE) as f:
            self.table, self.points, self.joints, self.weights = (f[k].astype(float) for k in ('table', 'points', 'joints', 'weights'))
        self.joints = self.joints.astype(int)
        self.table = self.table if table is None else table
        self.P0 = rig.motion_joints()
        self.rest = np.array([self.P0[b] for b in rig.BONES])
        self.seen = {None: (np.zeros(2), self.table)}
        for s, sg in (('l', 1), ('r', -1)):
            self.seen[s] = np.array([-sg * .05, .05]), self._from(np.array([-sg * .05, .05]))

    def _from(self, place):
        """The table seen from another place inside the body: how far it is from there to the outside in every direction."""
        a = np.radians(np.arange(SECTORS) * 360 / SECTORS)
        edge = self.table[..., None] * np.stack([np.cos(a), np.sin(a)], -1) - place                 # (rings, sectors, 2)
        e = np.roll(edge, -1, 1) - edge
        out = np.zeros_like(self.table)
        for i, w in enumerate(np.stack([np.cos(a), np.sin(a)], -1)):
            side = edge[..., 0] * w[1] - edge[..., 1] * w[0]
            along = e[..., 0] * w[1] - e[..., 1] * w[0]
            t = np.where(np.abs(along) > 1e-9, -side / np.where(np.abs(along) > 1e-9, along, 1), -1)
            hit = (t >= -1e-9) & (t <= 1 + 1e-9)
            far = (edge + e * t[..., None]) @ w
            out[:, i] = np.where(hit, far, 0).max(1)
        return out

    def skin(self, D, P, keep=None):
        """The outermost points in every frame, (frames, points, 3)."""
        i = slice(None) if keep is None else keep
        out = 0
        for k in range(4):
            j, w = self.joints[i][:, k], self.weights[i][:, k]
            R = np.stack([D[b] for b in rig.BONES], 1)
            T = np.stack([P[b] for b in rig.BONES], 1)
            out = out + w[None, :, None] * (np.einsum('fvij,vj->fvi', R[:, j], self.points[i] - self.rest[j]) + T[:, j])
        return out

    def depth(self, p, D, P, arm=None):
        """How deep points (frames, k, 3) are inside the dressed torso, in metres (below 0: outside). arm: 'l' or 'r' measures from a place
        nearer to the other side of the body, so that an arm that is deep inside comes out at the front or on its own side."""
        total, deep = 0, 0
        place, table = self.seen[arm]
        for b, mid in zip(TORSO, CENTRES):
            q = np.einsum('fji,fkj->fki', D[b], p - P[b][:, None]) + self.P0[b]
            z = q[..., 2]
            w = np.clip(1 - np.abs(z - mid) / .17, 0, 1)
            w = np.where((b == 'pelvis') & (z < mid) | (b == 'spine_03') & (z > mid), 1., w)
            x, y = q[..., 0] - place[0], q[..., 1] - spine_y(z) - place[1]
            r = np.hypot(x, y)
            a = (np.degrees(np.arctan2(y, x)) % 360) / (360 / SECTORS)
            h = np.clip((z - LOW) / STEP, 0, len(RINGS) - 1.001)
            a0, h0 = np.floor(a).astype(int), np.floor(h).astype(int)
            fa, fh = a - a0, h - h0
            a0, a1 = a0 % SECTORS, (a0 + 1) % SECTORS
            R = ((table[h0, a0] * (1 - fa) + table[h0, a1] * fa) * (1 - fh)
                 + (table[h0 + 1, a0] * (1 - fa) + table[h0 + 1, a1] * fa) * fh)
            out = np.maximum(np.maximum(LOW - z, z - HIGH), 0)    # above the shoulders and below the hips it tapers off
            total, deep = total + w, deep + w * (R - r - 2 * out)
        return np.where(total > .05, deep / np.maximum(total, .05), -1.)


_known = None


def get():
    global _known
    _known = _known or Envelope()
    return _known


if __name__ == '__main__':
    t = measure(sys.argv[1:])
    print(f'{len(sys.argv) - 1} fighters: waist {t[12].max() * 100:.0f} cm at most, chest {t[22].max() * 100:.0f} cm -> {FILE}')
