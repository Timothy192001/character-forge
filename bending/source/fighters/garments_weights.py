"""Which bones move the clothes (numpy).

All layers take their weights from ONE soft field around the body, spread evenly over the cloth, so that a coat and the trunk
below it move alike. On top of that come a few rules of tailoring: the belt is a ring that does not stretch, a sleeve hangs on the
arm and never on the chest beside it, the halves of the skirt go with the thigh of their side, the rim of a hood goes only with
the head, metal does not bend. Layers that lie under others finally copy the weights of those (Wardrobe.follow), which is what
keeps them inside.

Everything happens in the design pose. The result is (points, 65) weights in rig.BONES order.
"""
import numpy as np

from body import smooth
from garments_cloth import nearest
from garments_cut import N, mix, smooth01, unit

LIMB = {'l': 1, 'r': -1}


def soften(cut, w, rounds, amount=.5):
    """Spread values (points, k) evenly over a cloth, along its threads."""
    e = cut.threads()[0]
    i, j = np.r_[e[:, 0], e[:, 1]], np.r_[e[:, 1], e[:, 0]]
    order = np.argsort(i, kind='stable')
    i, j = i[order], j[order]
    many = np.bincount(i, minlength=len(w))
    beside = np.tile(np.arange(len(w))[:, None], (1, many.max()))                # short rows are filled up with the point itself
    beside[i, np.arange(len(i)) - np.repeat(np.cumsum(many) - many, many)] = j
    use = np.flatnonzero(w.any(0))
    v = w[:, use]
    for _ in range(rounds):
        v = v + amount * (v[beside].mean(1) - v)
    out = np.zeros_like(w)
    out[:, use] = v
    return out


class Field:
    """The soft weights of a person's skin, for points near it."""

    def __init__(self, form, belt):
        self.form, self.body, self.belt = form, form.body, belt
        self.soft, self.firm = [q / q.sum(1, keepdims=True) for q in (smooth(self.body.full_weights, n) for n in (24, 4))]
        r, p = self.body.regions, self.body.design
        side = lambda s: p[:, 0] * LIMB[s] > 0
        hips = r['torso'] & (p[:, 1] < 1.12)
        self.masks = {'trunk': r['torso'] | r['neck'], 'legs': r['thigh'] | r['shin'] | r['foot'] | hips}
        for s in 'lr':
            self.masks['arm_' + s] = (r['arm'] | r['forearm'] | r['hand']) & side(s)
            self.masks['leg_' + s] = self.masks['legs'] & (p[:, 0] * LIMB[s] > -.01)
        ring = r['torso'] & (np.abs(p[:, 1] - (belt[0] + belt[1]) / 2) < .03)
        self.girth = self.soft[ring].mean(0)                      # the belt moves as one piece
        self.girth /= self.girth.sum()

    def near(self, points, part, spread=20, firm=False):
        """Weights from the nearest skin of one part of the body, the closer the stronger. firm: hardly softened."""
        ok = np.where(self.masks[part])[0]
        src, w = self.body.design[ok].astype(np.float32), (self.firm if firm else self.soft)[ok]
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
        """Whatever lies under the belt moves with it. share: how much of each point belongs to the trunk (a sleeve hangs beside
        it)."""
        y = points[:, 1]
        k = smooth01((y - self.belt[0] + soft) / soft) * smooth01((self.belt[1] + soft - y) / soft) * share
        return mix(w, self.girth, k[:, None])

    def upper(self, c, x, e):
        """A tunic or the upper half of a coat: the trunk, and the sleeves on the arms, joined softly around the armholes."""
        w = np.c_[self.near(x, 'trunk'), np.ones(len(x))]
        for s in 'lr':
            i = np.unique(e['sleeve_' + s][1:])
            w[i] = np.c_[self.near(x[i], 'arm_' + s), np.zeros(len(i))]
        w = soften(c, w, 26)
        if 'collar' in e:                                         # a tight collar goes with the skin right behind it, the higher the more
            i = e['collar'][:, :-1]
            k, share, _ = nearest(self.body.design, self.body.tris, x[i.ravel()])
            skin = (self.body.full_weights[self.body.tris[k]] * share[..., None]).sum(1)
            up = np.repeat(smooth01(np.linspace(0, 1.3, len(i))), i.shape[1])[:, None]
            w[i.ravel()] = np.c_[mix(w[i.ravel(), :-1], skin, up), w[i.ravel(), -1]]
        return self.belted(x, w[:, :-1], share=w[:, -1])

    def trousers(self, c, x, e):
        """Each leg goes with its own thigh. Only between the legs, above the knees, the cloth stays with both of them, as wide
        trousers do; in a long stride it would otherwise come out through the back of the coat."""
        w = self.near(x, 'legs', firm=True)
        for s in 'lr':
            i = np.unique(e['leg_' + s][:-2])
            w[i] = self.near(x[i], 'leg_' + s, firm=True)
            own, other = N['thigh_' + s], N['thigh_' + 'lr'.replace(s, '')]
            thigh = w[i, own] + w[i, other]
            w[i, other] = thigh * (1 - smooth01(x[i, 0] * LIMB[s] / .12 + .5)) * smooth01((x[i, 1] - .50) / .12)
            w[i, own] = thigh - w[i, other]
        return self.belted(x, soften(c, w, 3), .03)

    def skirt(self, c, x, e):
        """From the belt to the thigh of its side; in the middle of the back both halves share."""
        half = np.zeros(len(x))
        half[np.unique(e['skirt_l'])], half[np.unique(e['skirt_r'])] = 1, -1
        half[np.intersect1d(e['skirt_l'], e['skirt_r'])] = 0
        back = np.exp(-(x[:, 0] / .07) ** 2) * (x[:, 2] < -.02)
        return self.belted(x, mix(self.hanging(x, half, swing=e['swing']), self.hanging(x, seam=.06, swing=e['swing']),
                                  back[:, None]), .02)

    def hanging(self, x, half=None, seam=.12, swing=0.):
        """Something that hangs from the belt over the thighs. half: 1 / -1 = it belongs to the left / right one, 0 = to both.
        seam: in the middle both share a strip this wide. swing: from how much further up (metres) the back and the sides are
        thrown about by the lower leg, too."""
        y, one = x[:, 1], np.zeros((len(x), len(N)))
        hip, knee = self.form.j['thigh_l'][1], self.form.j['calf_l'][1]
        # a lifted thigh carries the front from just below the hip, the back later
        ahead = smooth01((x[:, 2] + .02) / .16 + .5)
        thigh = smooth01((self.belt[0] - y) / (self.belt[0] - mix(hip, knee, mix(.46, .26, ahead))))
        # a bent knee pushes the calf against the back and the sides of the cloth
        front = smooth01((x[:, 2] - .04) / .10 + .5)
        calf = mix(1., .45, front) * smooth01((knee + .13 + swing * (1 - front) - y) / (.20 + .5 * swing))
        both = smooth01(x[:, 0] / seam + .5)
        left = both if half is None else np.where(half == 0, both, half > 0)
        for s, share in (('l', left), ('r', 1 - left)):
            one[:, N['thigh_' + s]] = thigh * (1 - calf) * share
            one[:, N['calf_' + s]] = thigh * calf * share
        return one + (1 - thigh)[:, None] * self.girth

    def hood(self, c, x, e, p, t, w):
        """Head, neck and shoulders. The mantle goes with what lies below it: the mesh p, t with its weights w. The rim around the
        face goes with the head alone."""
        k, share, _ = nearest(p, t, x)
        w = soften(c, (w[t[k]] * share[..., None]).sum(1), 24)
        if e['down']:
            return w
        level = np.zeros(len(x))
        level[e['grid'].ravel()] = np.repeat(e['level'], e['columns'])
        k = np.clip((level - (e['head_rows'] - 3)) / (e['neck_rows'] + 5), 0, 1)
        head = 1 - smooth01(k * 1.25)
        neck = .45 * np.sin(np.pi * k) ** 2
        if e['lag']:                                              # loose cloth: the further behind the rim, the later it follows
            back = np.zeros(len(x))
            back[e['grid'].ravel()] = np.tile(np.linspace(0, 1, e['columns']), len(e['grid']))
            neck = np.maximum(neck, e['lag'] * smooth01((back - .30) / .55))
        head *= 1 - neck
        w = w * (1 - head - neck)[:, None]
        w[:, N['Head']] += head
        w[:, N['neck_01']] += neck
        return w

    def foot(self, x, side, shaft=.13):
        """Boots: stiff around the foot, bending at the ball of the foot and softly at the ankle."""
        w = self.near(x, 'leg_' + side)
        j, stiff = self.form.j, np.zeros((len(x), len(N)))
        ahead = unit((j['ball_' + side] - j['foot_' + side]) * [1, 0, 1])
        toe = smooth01(((x - j['ball_' + side]) @ ahead + .022) / .044)
        stiff[:, N['foot_' + side]], stiff[:, N['ball_' + side]] = 1 - toe, toe
        k = smooth01((x[:, 1] - (shaft - .055)) / .075)
        return mix(stiff, w, k[:, None])
