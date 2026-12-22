"""Which bones move the clothes (numpy).

All layers take their weights from ONE soft field around the body, so that a coat, the tunic below it and the trunk move alike and cannot
cross. On top of that come a few rules of tailoring: the belt is a ring that does not stretch, a sleeve hangs on the arm and never on the
chest beside it, the halves of the skirt go with the thigh of their side, the rim of a hood goes only with the head, metal does not bend.

Everything happens in the design pose. The result is (points, 65) weights in rig.BONES order.
"""
import numpy as np

from body import smooth
from garments_cut import N, mix, smooth01, unit

LIMB = {'l': 1, 'r': -1}


class Field:
    """The soft weights of a person's skin, for points near it."""

    def __init__(self, form, belt):
        self.form, self.body, self.belt = form, form.body, belt
        self.soft = smooth(self.body.full_weights, 24)
        self.soft /= self.soft.sum(1, keepdims=True)
        r, p = self.body.regions, self.body.design
        side = lambda s: p[:, 0] * LIMB[s] > 0
        self.masks = {'trunk': r['torso'] | r['neck'], 'all': ~r['head'] & ~r['hand'], 'legs': r['thigh'] | r['shin'] | r['foot'] | (r['torso'] & (p[:, 1] < 1.12))}
        for s in 'lr':
            self.masks['arm_' + s] = (r['arm'] | r['forearm'] | r['hand']) & side(s)
            self.masks['leg_' + s] = (r['thigh'] | r['shin'] | r['foot'] | (r['torso'] & (p[:, 1] < 1.12))) & (p[:, 0] * LIMB[s] > -.01)
        ring = r['torso'] & (np.abs(p[:, 1] - (belt[0] + belt[1]) / 2) < .03)
        self.girth = self.soft[ring].mean(0)                      # the belt moves as one piece
        self.girth /= self.girth.sum()

    def near(self, points, part, spread=20):
        """Weights from the nearest skin of one part of the body, the closer the stronger."""
        ok = np.where(self.masks[part])[0]
        src, w = self.body.design[ok].astype(np.float32), self.soft[ok]
        out, points = np.empty((len(points), len(N))), np.asarray(points, np.float32)
        s2 = (src * src).sum(1)
        for a in range(0, len(points), 1024):
            q = points[a:a + 1024]
            d = np.maximum((q * q).sum(1)[:, None] + s2[None] - 2 * q @ src.T, 0)
            k = np.argpartition(d, spread, 1)[:, :spread]
            d = np.take_along_axis(d, k, 1)
            far = d.max(1, keepdims=True) * 1.05 + 1e-9
            v = (1 - d / far) ** 2 / (d + 2e-4)
            out[a:a + 1024] = np.einsum('nk,nkb->nb', v / v.sum(1, keepdims=True), w[k])
        return out

    def belted(self, points, w, soft=.055, share=1.):
        """Whatever lies under the belt moves with it. share: how much of each point belongs to the trunk (a sleeve hangs beside it)."""
        y = points[:, 1]
        k = smooth01((y - self.belt[0] + soft) / soft) * smooth01((self.belt[1] + soft - y) / soft) * share
        return mix(w, self.girth, k[:, None])

    def upper(self, c, x, e):
        """A tunic or the upper half of a coat: the trunk with its seams at the armholes, the sleeves on the arms."""
        w, trunk = self.near(x, 'trunk'), np.ones(len(x))
        for s in 'lr':
            hole = x[c.lines['hole_' + s]]
            sleeve = np.zeros(len(x), bool)
            sleeve[np.unique(e['sleeve_' + s])] = True
            half = x[:, 0] * LIMB[s] > 0
            d = np.full(len(x), 1.)
            for a in range(0, len(x), 2048):
                d[a:a + 2048] = np.sqrt(((x[a:a + 2048, None] - hole[None]) ** 2).sum(2).min(1))
            k = np.where(sleeve, 1 - .5 * smooth01(1 - d / .07), .5 * smooth01(1 - d / .07) * half)
            on = k > 0
            w[on] = mix(w[on], self.near(x[on], 'arm_' + s), k[on][:, None])
            trunk -= k
        return self.belted(x, w, share=trunk)

    def trousers(self, c, x, e):
        w = self.near(x, 'legs')
        for s in 'lr':
            i = np.unique(e['leg_' + s][:-6])
            w[i] = self.near(x[i], 'leg_' + s)
        return self.belted(x, w, .03)

    def skirt(self, x, half=None):
        """From the belt to the thigh of its side. half: -1 / 1 = belongs to the right / left half, 0 = the closed middle of the back."""
        y, one = x[:, 1], np.zeros((len(x), len(N)))
        hip, knee = self.form.j['thigh_l'][1], self.form.j['calf_l'][1]
        thigh = smooth01((self.belt[0] - y) / (self.belt[0] - mix(hip, knee, .42)))
        calf = .55 * smooth01((knee + .11 - y) / .24)
        left = smooth01(x[:, 0] / .12 + .5) if half is None else np.where(half == 0, smooth01(x[:, 0] / .12 + .5), half > 0)
        for s, share in (('l', left), ('r', 1 - left)):
            one[:, N['thigh_' + s]] = thigh * (1 - calf) * share
            one[:, N['calf_' + s]] = thigh * calf * share
        return one + (1 - thigh)[:, None] * self.girth

    def hood(self, x, e):
        """Head, neck and shoulders. The rim around the face goes with the head alone."""
        w = self.mantle(x)
        level = np.zeros(len(x))
        level[e['grid'].ravel()] = np.repeat(e['level'], e['columns'])
        hr, nr = e['head_rows'], e['neck_rows']
        k = np.clip((level - (hr - 3)) / (nr + 5), 0, 1)
        if e.get('down'):
            w[level < hr + nr] = self.near(x[level < hr + nr], 'trunk', 40)
            return w
        head = 1 - smooth01(k * 1.25)
        neck = .45 * np.sin(np.pi * k) ** 2
        head *= 1 - neck
        w = w * (1 - head - neck)[:, None]
        w[:, N['Head']] += head
        w[:, N['neck_01']] += neck
        return w

    def mantle(self, x):
        """Lies on the shoulders and falls over the arms."""
        w = self.near(x, 'trunk')
        for s in 'lr':
            j, along = self.form.j['upperarm_' + s], unit(self.form.j['lowerarm_' + s] - self.form.j['upperarm_' + s])
            t = (x - j) @ along
            k = smooth01((t + .07) / .14) * (x[:, 0] * LIMB[s] > 0)
            on = k > 0
            w[on] = mix(w[on], self.near(x[on], 'arm_' + s), k[on][:, None])
        return w

    def limb(self, x, part):
        return self.near(x, part)

    def foot(self, x, side, shaft=.13):
        """Boots: stiff around the foot, bending at the ball of the foot and softly at the ankle."""
        w = self.near(x, 'leg_' + side)
        j, stiff = self.form.j, np.zeros((len(x), len(N)))
        ahead = unit((j['ball_' + side] - j['foot_' + side]) * [1, 0, 1])
        toe = smooth01(((x - j['ball_' + side]) @ ahead + .022) / .044)
        stiff[:, N['foot_' + side]], stiff[:, N['ball_' + side]] = 1 - toe, toe
        k = smooth01((x[:, 1] - (shaft - .055)) / .075)
        return mix(stiff, w, k[:, None])

    def rigid(self, x, w=None):
        """One and the same weights for a hard piece: those at its middle."""
        w = self.near(x.mean(0, keepdims=True), 'all') if w is None else w.mean(0, keepdims=True)
        return np.repeat(w, len(x), 0)
