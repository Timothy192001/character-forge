"""The patterns: how trousers, tunic, coat, hood and mantle are cut and where they are hung up on the body (numpy).

Every garment is cut to measure: a `Form` takes the measures of a person in the design pose (arms hanging in a relaxed A), and
each function returns a `Cut` (see garments_cloth.py) whose panels lie close around the body. Draping turns that into folds.

Panels are grids: rows run upward, columns run from the front around the character's left side to the back. The right side is the
mirror image. x = the character's left, y up, z forward, in metres, size 1.
"""
import numpy as np

from garments_cloth import Cut, Space, rays                      # (also makes ../rig.py importable)
import rig                                                        # noqa: E402

N = {b: i for i, b in enumerate(rig.BONES)}
unit = lambda v: v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-12)
smooth01 = lambda x: np.clip(x, 0, 1) ** 2 * (3 - 2 * np.clip(x, 0, 1))
mix = lambda a, b, t: a + (b - a) * t
FLIP = np.array([-1., 1, 1])


def resample(line, n, power=1.):
    """n points evenly spread along a line of points (or closer together near its start, with power > 1)."""
    line = np.asarray(line, float)
    s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(line, axis=0), axis=1))]
    t = np.linspace(0, 1, n) ** power * s[-1]
    return np.stack([np.interp(t, s, line[:, k]) for k in range(line.shape[1])], -1)


def curve(knots, n):
    """A soft line (Catmull-Rom) through the knots, n even points."""
    k = np.asarray(knots, float)
    k = np.concatenate([[2 * k[0] - k[1]], k, [2 * k[-1] - k[-2]]])
    out = []
    for a, b, c, d in zip(k[:-3], k[1:-2], k[2:-1], k[3:]):
        t = np.linspace(0, 1, 24, endpoint=False)[:, None]
        out.append(.5 * (2 * b + (c - a) * t + (2 * a - 5 * b + 4 * c - d) * t ** 2 + (3 * b - a - 3 * c + d) * t ** 3))
    return resample(np.concatenate(out + [k[-2:-1]]), n)


def fill(bottom, top, first, last):
    """The surface between four lines: bottom and top (columns, k), first and last column (rows, k)."""
    nr, nc = len(first), len(bottom)
    r, c = np.linspace(0, 1, nr)[:, None, None], np.linspace(0, 1, nc)[None, :, None]
    b, t, f, l = bottom[None], top[None], first[:, None], last[:, None]
    return ((1 - r) * b + r * t + (1 - c) * f + c * l
            - (1 - r) * (1 - c) * bottom[0] - (1 - r) * c * bottom[-1] - r * (1 - c) * top[0] - r * c * top[-1])


def even(grid, hold, rounds=30, amount=.5):
    """Spread the points of a grid (rows, columns, 3) evenly; `hold` (rows, columns) bool stays where it is."""
    g = grid.copy()
    for _ in range(rounds):
        a = g.copy()
        a[1:-1, 1:-1] = (g[:-2, 1:-1] + g[2:, 1:-1] + g[1:-1, :-2] + g[1:-1, 2:]) / 4
        a[1:-1, [0, -1]] = (g[:-2][:, [0, -1]] + g[2:][:, [0, -1]]) / 2
        a[[0, -1], 1:-1] = (g[[0, -1], :-2] + g[[0, -1], 2:]) / 2
        g = np.where(hold[..., None], g, g + amount * (a - g))
    return g


def bulge(r, ang):
    """Tight cloth does not follow hollows: radii (..., n) around a centre -> those of the band pulled around them."""
    c = np.cos(ang[:, None] - ang[None])
    support = (r[..., :, None] * c).max(-2)                       # how far the shape reaches in every direction
    with np.errstate(divide='ignore'):
        return np.where(c > .08, support[..., None, :] / np.maximum(c, .08), np.inf).min(-1)


class Form:
    """A person on the dress stand: joints and surfaces in the design pose."""

    def __init__(self, body):
        self.body, self.p = body, body.design
        self.j = {b: body.design_world[N[b], :3, 3] for b in rig.BONES}
        self.mark = body.landmarks
        r, t = body.regions, body.tris
        w = body.full_weights
        limb = 'upperarm', 'lowerarm', 'hand', 'thumb', 'index', 'middle', 'ring', 'pinky'
        arm = w[:, [N[b] for b in rig.BONES if b.startswith(limb)]].sum(1)
        self.tris = {'all': t, 'trunk': t[~r['head'][t].any(1)], 'head': t[r['head'][t].any(1)]}
        for s, sg in (('l', 1), ('r', -1)):
            side = (self.p[t][..., 0] * sg > 0).all(1)
            self.tris['arm_' + s] = t[(arm[t] > .02).all(1) & side]
            self.tris['leg_' + s] = t[(r['thigh'] | r['shin'] | r['foot'])[t].any(1) & side]
        self.space = Space().add(self.p, t, solid=True)
        self.spine = [np.array([0, .60, -.02]), self.j['pelvis'] * [0, 1, 0] + [0, 0, -.02],
                      self.j['spine_03'] * [0, 1, 0] + [0, 0, -.015], self.j['neck_01'] + [0, -.015, 0]]

    def ring(self, centre, axis, ref, n, part='all', last=False, reach=.5):
        """Distances from `centre` to the skin, all around in the plane across `axis`: angle 0 looks along `ref`, then turns
        toward axis x ref. Returns (radii, directions (n, 3)); gaps in the skin are bridged."""
        axis = unit(np.asarray(axis, float))
        ref = unit(np.asarray(ref, float) - axis * (axis @ ref))
        a = np.linspace(0, 2 * np.pi, n, endpoint=False)
        way = np.cos(a)[:, None] * ref + np.sin(a)[:, None] * np.cross(axis, ref)
        r, _ = rays(self.p, self.tris[part], centre, way, reach, last)
        ok = ~np.isnan(r)
        if not ok.all():
            known, turn = (r[ok], a[ok]) if ok.any() else (np.array([.05]), np.zeros(1))
            r = np.interp(a, np.r_[turn - 2 * np.pi, turn, turn + 2 * np.pi], np.r_[known, known, known])
        return r, way

    def onto(self, q, gap, part='trunk'):
        """Points somewhere in or near the trunk -> straight out of the spine and collar bones to the skin, plus a gap."""
        q = np.asarray(q, float)
        flat = q.reshape(-1, 3)
        side = np.sign(flat[:, 0])
        chain = [np.broadcast_to(a, flat.shape) for a in self.spine]
        bones = list(zip(chain[:-1], chain[1:]))
        tip = np.where(side[:, None] >= 0, self.j['upperarm_l'], self.j['upperarm_r'])
        root = np.broadcast_to(self.spine[-1] - [0, .05, 0], flat.shape)
        bones.append((root, mix(root, tip, .95)))
        best, frm = np.full(len(flat), 1e9), np.zeros_like(flat)
        for a, b in bones:
            d = b - a
            t = np.clip(((flat - a) * d).sum(1) / (d * d).sum(1), 0, 1)
            c = a + t[:, None] * d
            e = np.linalg.norm(flat - c, axis=1)
            frm = np.where((e < best)[:, None], c, frm)
            best = np.minimum(best, e)
        way = unit(flat - frm)
        r, _ = rays(self.p, self.tris[part], frm, way, .6, last=False)
        r = np.where(np.isnan(r), np.linalg.norm(flat - frm, axis=1), r)
        return (frm + way * (r[:, None] + np.asarray(gap).reshape(-1, 1))).reshape(q.shape)

    def settle(self, grid, hold, gap, rounds=25, space=None):
        """Even out a grid that lies on the body, always keeping the gap."""
        g, s = grid, space or self.space
        for _ in range(rounds):
            g = even(g, hold, 3)
            q = s.push(g.reshape(-1, 3), gap, 2).reshape(g.shape)
            g = np.where(hold[..., None], g, q)
        return g


# ------------------------------------------------------------------------------------------------ sleeves

def arm_path(form, side, over=0.):
    """The line through the arm: shoulder, elbow, wrist."""
    j = form.j
    return [j[f'upperarm_{side}'] + [0, over, 0], j[f'lowerarm_{side}'], j[f'hand_{side}']]


def sleeve(form, side, rows, columns, reach, gap, tilt=.28, sag=0.):
    """Rings around the arm from the armhole (row 0) to the cuff: (rows, columns, 3). reach: 0 shoulder, 1 elbow, 2 wrist; gap(s)
    in metres. Columns start under the arm and run over the front (character's front) to the top and the back."""
    a, b, c = arm_path(form, side)
    sg = 1 if side == 'l' else -1
    up, low = np.linalg.norm(b - a), np.linalg.norm(c - b)
    d1, d2 = (b - a) / up, (c - b) / low
    s = np.linspace(0, reach, rows)
    n0 = unit(np.array([sg, -tilt, 0.]))
    out = np.zeros((rows, columns, 3))
    for i, x in enumerate(s):
        p = mix(a, b, x) if x < 1 else mix(b, c, x - 1)
        p = p + unit(d2 - d1) * -.012 * np.exp(-((x - 1) / .18) ** 2)     # the bend of the elbow is rounded
        along = unit(mix(d1, d2, smooth01((x - .72) / .56)))
        along = unit(mix(n0, along, smooth01(x / .55)))
        ref = np.array([0, 1., 0]) - along * along[1]
        r, way = form.ring(p, along, ref, columns, 'all' if x < .5 else f'arm_{side}', reach=.2)
        ang = np.linspace(0, 2 * np.pi, columns, endpoint=False)
        r = np.minimum(r, np.median(r) * 1.9)
        r = np.array([r, np.roll(r, 1), np.roll(r, -1)]).mean(0)
        under = np.clip(-np.cos(ang), 0, 1)
        out[i] = p + way * (r + gap(x) + sag * under * np.sin(np.pi * min(x / reach, 1)))[:, None]
    # angle 0 is the top; it turns toward along x up: the front for the left arm is found by looking
    k = columns // 2
    out = np.roll(out, -k, 1)                                     # start under the arm
    if out[0, columns // 4, 2] < out[0, 3 * columns // 4, 2]:
        out = np.concatenate([out[:, :1], out[:, :0:-1]], 1)
    return out


# ------------------------------------------------------------------------------------------------ tunic and coat, above the belt

def top(form, gap=.008, belt=1.075, body_rows=24, hole=22, columns=24, nape_columns=9, cross=(.115, .045), neck=(.076, .012),
        armhole=.014, tilt=.28,
        ease=(1.02, 1.03), sleeve_rows=46, reach=1.93, sleeve_gap=(.016, .016, .012), sleeve_ease=(1.08, 1.12), sag=.008,
        over=.012, band=(.044, .040), band_columns=5, stand=.012, cuff=0, flare=0., vee=(.40, .74, .93)):
    """Crossed fronts (the left one on top), a back, set-in sleeves and a collar band that runs up one front edge, around the neck
    and down the other. Rows start under the belt. neck: (half width, gap) of the neckline. sleeve_gap: at shoulder, elbow and
    wrist. cross: how far the left and the right front reach past the middle at the belt. vee: how high up (0 belt, 1 collar)
    their edges turn toward the neck. band: its width on the chest and at the back of the neck,
    stand: how far it stays away from the neck. cuff: rows of a trim at the end of the sleeve, flare: how much wider it is cut
    there. Returns the Cut and the numbers of its edges."""
    c, j = Cut(), form.j
    rows = body_rows + 1 + hole
    cy, edge = -.02, {}
    gap_at = lambda x: (np.interp(x, [0, 1, 2], sleeve_gap) if x > .4
                        else mix(armhole, np.interp(.4, [0, 1, 2], sleeve_gap), x / .4))
    around = lambda deg, extra=0.: form.onto(np.array([[np.sin(a) * .2, belt, cy + np.cos(a) * .2]
                                                       for a in np.atleast_1d(np.radians(deg))]), gap + extra)
    nape = form.onto(np.array([[0, j['neck_01'][1] + .012, j['neck_01'][2] - .06]]), neck[1])[0]
    spine = form.onto(np.linspace(around(180)[0], nape, rows) + [0, 0, -.03], gap)
    spine[0], spine[-1] = around(180)[0], nape
    spine = resample(spine * [0, 1, 1], rows)
    spine_ids = None
    for s, sg in (('l', 1), ('r', -1)):
        ring = sleeve(form, s, sleeve_rows, 2 * hole, reach, gap_at, tilt, sag)
        loop, side = ring[0], around(90 * sg)[0]
        collar = form.onto(np.array([[sg * neck[0], j['neck_01'][1] + .02, j['neck_01'][2] + .004]]), neck[1])[0]
        seam = form.onto(np.linspace(collar, loop[hole], columns) + [0, .02, 0], gap)     # shoulder seam, neck -> arm
        # no peak on the shoulder
        loop[hole] = (seam[-3] + ring[2, hole]) / 2 + (seam[-3] - seam[-5] + ring[2, hole] - ring[4, hole]) / 4
        seam[0], seam[-1] = collar, loop[hole]
        flank = form.onto(np.linspace(side, loop[0], body_rows + 1), gap)
        flank[0], flank[-1] = side, loop[0]
        flank = resample(flank, body_rows + 1)
        # front: from its slanting edge to the side seam and the armhole
        past = cross[0] if s == 'l' else cross[1]
        way = curve([[-sg * past, belt, .1], [-sg * past * .32, mix(belt, collar[1], vee[0]), .1],
                     [sg * .034, mix(belt, collar[1], vee[1]), .06],
                     [sg * .066, mix(belt, collar[1], vee[2]), .03], collar], rows)
        lift = over if s == 'l' else 0.
        first = form.onto(way, gap + lift)
        first[-1] = collar
        first = resample(first, rows)
        start = -np.degrees(np.arctan2(past, .11))
        bottom = around(np.linspace(start, 90, columns) * sg)
        bottom[0], bottom[-1] = first[0], side
        g = fill(bottom, seam, first, np.concatenate([flank, loop[1:hole + 1]]))
        g[1:-1, 1:-1] = form.onto(g[1:-1, 1:-1], gap)
        hold = np.zeros(g.shape[:2], bool)
        hold[[0, -1]] = hold[:, [0, -1]] = True
        extra = lift * smooth01((.10 - sg * g[..., 0]) / .06)
        g = form.settle(g, hold, gap)
        front_p = g = g + unit(g - [0, 0, cy] - g * [0, 1, 0]) * extra[..., None]
        front = c.panel('front_' + s, g, across=ease[0], along=ease[1], flip=s == 'r')
        # back: side seam and armhole -> centre of the back; its top is the shoulder seam and the neckline
        neckline = curve([collar, mix(collar, nape, .5) + [sg * .012, .004, -.004], nape], nape_columns + 1)
        upper = np.concatenate([seam[::-1], neckline[1:]])
        lower = around(np.linspace(90, 180, len(upper)) * sg)
        lower[0], lower[-1] = side, spine[0]
        g = fill(lower, upper, np.concatenate([flank, loop[:hole - 1:-1]]), spine)
        g[1:-1, 1:-1] = form.onto(g[1:-1, 1:-1], gap)
        hold = np.zeros(g.shape[:2], bool)
        hold[[0, -1]] = hold[:, [0, -1]] = True
        g = form.settle(g, hold, gap)
        ids = np.full(g.shape[:2], -1)
        ids[:body_rows + 1, 0] = front[:body_rows + 1, -1]
        ids[-1, :columns] = front[-1, ::-1]
        if spine_ids is not None:
            ids[:, -1] = spine_ids
        back = c.panel('back_' + s, g, ids, across=ease[0], along=ease[1], flip=s == 'r')
        spine_ids = back[:, -1]
        # collar band: from the belt up the edge of the front and around the neck to the nape
        line = np.concatenate([front_p[:, 0], neckline[1:]])
        inside = np.concatenate([front_p[:, 2], g[-3, columns:]])
        out = unit(line - inside)
        for _ in range(12):
            out[1:-1] = unit(out[:-2] + 2 * out[1:-1] + out[2:])
        out[-1] = unit(out[-1] * [0, 1, 1])
        k = np.linspace(0, 1, band_columns + 1)[None, :, None]
        high = smooth01((line[:, 1] - line[-1, 1] + .10) / .09)
        wide = mix(band[0], band[1], high)
        g = line[:, None] + (out * wide[:, None])[:, None] * k
        g[:, 1:] = form.onto(g[:, 1:], (gap + lift + .002 + stand * high[:, None] * k[0, 1:, 0]).ravel())
        for _ in range(10):
            g[1:-1, 1:] = (g[:-2, 1:] + 2 * g[1:-1, 1:] + g[2:, 1:]) / 4
        g[-1, :, 0] = 0
        ids = np.full(g.shape[:2], -1)
        ids[:, 0] = np.r_[front[:, 0], back[-1, columns:]]
        if s == 'r':
            ids[-1, 1:] = edge['band_l'][-1, -2::-1]
        hug = mix(1., .965, np.linspace(0, 1, band_columns + 1))
        strip = c.panel('band_' + s, g[:, ::-1], ids[:, ::-1], along=hug[None, ::-1], flip=s == 'r')
        c.trim('band_' + s, 1)
        # sleeve
        hole_ids = np.r_[front[body_rows:, -1], back[-2:body_rows:-1, 0]]
        ids = np.full((sleeve_rows, 2 * hole + 1), -1)
        ids[0, :-1], ids[0, -1] = hole_ids, hole_ids[0]
        closed = np.concatenate([ring, ring[:, :1]], 1)
        at = np.linspace(0, reach, sleeve_rows)[:, None]
        wider = smooth01((at - .06) / .5)                         # no puffed shoulders
        across = mix(.99, sleeve_ease[0], wider) + flare * smooth01((at - .55) / max(reach - .55, .3))
        arm = _tube(c, 'sleeve_' + s, closed, ids, (across, mix(.99, sleeve_ease[1], (wider[1:] + wider[:-1]) / 2)),
                    flip=s == 'l')
        if cuff:
            c.trim('sleeve_' + s, 2, rows=slice(sleeve_rows - 1 - cuff, None), edge='last row')
        edge.update({'front_' + s: front, 'back_' + s: back, 'sleeve_' + s: arm, 'band_' + s: strip})
        c.line('side_' + s, front[:body_rows + 1, -1])
        c.line('shoulder_' + s, front[-1])
        c.line('hole_' + s, hole_ids)
        c.line('under_' + s, arm[:, 0])
        c.line('cuff_' + s, arm[-1])
        if cuff:
            c.line('trim_' + s, arm[-1 - cuff])
        c.line('edge_' + s, strip[:, 0])
        c.line('collar_' + s, strip[:, -1])
    c.line('spine', edge['back_l'][:, -1])
    c.line('belt', np.r_[edge['front_l'][0], edge['front_r'][0], edge['back_l'][0], edge['back_r'][0]])
    return c, edge


# ------------------------------------------------------------------------------------------------ a fitted shirt

def shirt(form, gap=.005, belt=1.075, body_rows=24, hole=22, columns=22, neck_columns=9, neck=(.066, .007), dip=.030, armhole=.007,
          tilt=.28, ease=(1.0, 1.01), sleeve_rows=46, reach=1.93, sleeve_gap=(.006, .007, .005), sleeve_ease=(1.02, 1.03),
          collar=.040, collar_rows=6, collar_gap=.006, yoke=.66, flank=5):
    """A closed shirt that lies close to the body, as fighters wear it under armour: one front, one back, set-in sleeves and a collar
    that stands around the neck. Rows start under the belt; columns run from the side seam to the middle. neck: (half width, gap) of
    the neckline, dip: how far it sinks in front, collar: its height. Panels of a second cloth: over chest and shoulders (yoke: from
    this share of the way up), down the sides (flank: columns). Returns the Cut and the numbers of its edges."""
    c, j, cy, edge = Cut(), form.j, -.02, {}
    rows, nc = body_rows + 1 + hole, columns + neck_columns
    around = lambda deg: form.onto(np.array([[np.sin(a) * .2, belt, cy + np.cos(a) * .2] for a in np.atleast_1d(np.radians(deg))]), gap)
    gap_at = lambda x: (np.interp(x, [0, 1, 2], sleeve_gap) if x > .4
                        else mix(armhole, np.interp(.4, [0, 1, 2], sleeve_gap), x / .4))
    y, z = j['neck_01'][1:]
    ends = {'front': form.onto(np.array([[0, y - dip, z + .07]]), neck[1])[0] * [0, 1, 1],
            'back': form.onto(np.array([[0, y + .012, z - .06]]), neck[1])[0] * [0, 1, 1]}
    middle, lines = {}, {}
    note = lambda name, ids: lines.setdefault(name, []).append(np.ravel(ids))     # left and right share a line: there may be 30
    for part, turn in (('front', 0), ('back', 180)):
        low = around(turn)[0] * [0, 1, 1]
        line = form.onto(np.linspace(low, ends[part], rows), gap) * [0, 1, 1]
        line[0], line[-1] = low, ends[part]
        middle[part] = resample(line, rows)
    centre = {}
    for s, sg in (('l', 1), ('r', -1)):
        ring = sleeve(form, s, sleeve_rows, 2 * hole, reach, gap_at, tilt, .002)
        loop, side = ring[0], around(90 * sg)[0]
        corner = form.onto(np.array([[sg * neck[0], y + .016, z + .002]]), neck[1])[0]
        seam = form.onto(np.linspace(corner, loop[hole], columns) + [0, .02, 0], gap)
        loop[hole] = (seam[-3] + ring[2, hole]) / 2 + (seam[-3] - seam[-5] + ring[2, hole] - ring[4, hole]) / 4
        seam[0], seam[-1] = corner, loop[hole]
        flank_ = form.onto(np.linspace(side, loop[0], body_rows + 1), gap)
        flank_[0], flank_[-1] = side, loop[0]
        flank_ = resample(flank_, body_rows + 1)
        for part, turn, half in (('front', 0, loop[1:hole + 1]), ('back', 180, loop[:hole - 1:-1])):
            end = ends[part]
            bend = [sg * .012, .004, -.004] if part == 'back' else [sg * .016, -.010, .006]
            neckline = curve([corner, mix(corner, end, .5) + bend, end], neck_columns + 1)
            upper = np.concatenate([seam[::-1], neckline[1:]])
            lower = around(np.linspace(90, turn, len(upper)) * sg)
            lower[0], lower[-1] = side, middle[part][0]
            g = fill(lower, upper, np.concatenate([flank_, half]), middle[part])
            g[1:-1, 1:-1] = form.onto(g[1:-1, 1:-1], gap)
            hold = np.zeros(g.shape[:2], bool)
            hold[[0, -1]] = hold[:, [0, -1]] = True
            g = form.settle(g, hold, gap)
            ids = np.full(g.shape[:2], -1)
            if part == 'back':
                ids[:body_rows + 1, 0] = edge['front_' + s][:body_rows + 1, 0]
                ids[-1, :columns] = edge['front_' + s][-1, :columns]
            if part in centre:
                ids[:, -1] = centre[part]
            name = f'{part}_{s}'
            ids = edge[name] = c.panel(name, g, ids, across=ease[0], along=ease[1], flip=(s == 'l') == (part == 'front'))
            centre[part] = ids[:, -1]
            top = int(rows * (yoke if part == 'front' else yoke + .06))
            c.mark(name, 2, columns=slice(0, flank + 1))
            c.mark(name, 1, rows=slice(top, None))
            note('yoke_' + part, ids[top])
            note('flank_' + part, ids[:top + 1, flank])
        front, back = edge['front_' + s], edge['back_' + s]
        hole_ids = np.r_[front[body_rows:, 0], back[-2:body_rows:-1, 0]]
        ids = np.full((sleeve_rows, 2 * hole + 1), -1)
        ids[0, :-1], ids[0, -1] = hole_ids, hole_ids[0]
        at = np.linspace(0, reach, sleeve_rows)
        wider = smooth01((at[:, None] - .06) / .5)
        arm = _tube(c, 'sleeve_' + s, np.concatenate([ring, ring[:, :1]], 1), ids,
                    (mix(1., sleeve_ease[0], wider), mix(1., sleeve_ease[1], (wider[1:] + wider[:-1]) / 2)), flip=s == 'l')
        edge['sleeve_' + s] = arm
        # over the shoulder the yoke runs on down the arm
        k = int(np.searchsorted(at, .30))
        c.mark('sleeve_' + s, 1, rows=slice(0, k + 1))
        for n, line in dict(cap=arm[k], hole=hole_ids, cuff=arm[-1], under=arm[:, 0], side=front[:body_rows + 1, 0],
                            shoulder=front[-1, :columns]).items():
            note(n, line)
    for n, ids in lines.items():
        c.line(n, np.concatenate(ids))
    # the collar: from the neckline up, all around the neck, beginning at the nape so that its seam lies behind
    k = columns - 1
    ids0 = np.r_[edge['back_l'][-1, k:][::-1], edge['front_l'][-1, k + 1:], edge['front_r'][-1, k:-1][::-1], edge['back_r'][-1, k + 1:-1]]
    base = c.points[ids0]
    up = unit(j['Head'] - j['neck_01'])
    grid = [base]
    for i in range(1, collar_rows):
        t = i / (collar_rows - 1)
        p = base + up * collar * t - [0, .008 * t, 0] * (base[:, 2:] > z)
        axis = j['neck_01'] + up * ((p - j['neck_01']) @ up)[:, None]
        way = unit(p - axis)
        r, _ = rays(form.p, form.tris['all'], axis, way, .2)
        own = np.linalg.norm(p - axis, axis=1)
        r = np.where(np.isnan(r), own, r) + collar_gap
        grid.append(axis + way * mix(own, r, smooth01(t * 1.6))[:, None])
    grid = np.array(grid)
    for _ in range(3):
        grid[1:] = (np.roll(grid[1:], 1, 1) + 2 * grid[1:] + np.roll(grid[1:], -1, 1)) / 4
    grid = np.concatenate([grid, grid[:, :1]], 1)
    ids = np.full(grid.shape[:2], -1)
    ids[0, :-1], ids[0, -1] = ids0, ids0[0]
    edge['collar'] = _tube(c, 'collar', grid, ids, (1., 1.), flip=False)
    c.trim('collar', 3, edge='last row', stiff=6.)
    c.line('neckline', ids0)
    c.line('collar', edge['collar'][-1])
    c.line('spine', edge['back_l'][:, -1])
    c.line('belt', np.r_[[edge[f'{a}_{b}'][0] for a in ('front', 'back') for b in 'lr']].ravel())
    return c, edge


def ties(cut, edge, x, rows, length=.004, reach=.05):
    """The crossed fronts are tied together inside: the edge of the left one to the nearest place on the right one."""
    a = edge['band_l'][rows, 0]
    b = np.unique(np.r_[edge['front_r'].ravel(), edge['band_r'].ravel()])
    d = np.linalg.norm(x[a][:, None] - x[b][None], axis=2)
    k = d.argmin(1)
    ok = d.min(1) < reach
    return a[ok], b[k[ok]], np.maximum(d.min(1)[ok] * .6, length)


def _tube(c, name, closed, ids, ease, flip, along=None):
    """A closed tube as one panel whose last column is its first one."""
    nr, nc = closed.shape[:2]
    first = np.full((nr, nc - 1), -1)
    first[:] = ids[:, :-1]
    part = first < 0
    first[part] = np.arange(c.count, c.count + part.sum())
    c.count += int(part.sum())
    c.p.append(closed[:, :-1][part])
    return c.panel(name, closed, np.c_[first, first[:, 0]], across=ease[0], along=ease[1] if along is None else along, flip=flip)


# ------------------------------------------------------------------------------------------------ trousers

def trousers(form, hem=.36, belt=1.075, gap=(.007, .016, .022, .004), rows=58, hip_rows=20, half=30, inner=8, ease=(1.06, 1.08),
             tight=.05):
    """Two legs that meet in a crotch seam, gathered at the shin. gap: at belt, thigh, knee and hem (which disappears in the
    boot). tight: up to which height above the hem they lie close to the leg. Columns start on the inside of the leg and run over
    the front to the outside and the back."""
    c, j, edge = Cut(), form.j, {}
    cr = form.mark['crotch']
    n = 2 * half
    cy = -.02
    front0, back0 = [form.onto(np.array([[0, cr[1] + .055, cy + s * .2]]), gap[1])[0] * [0, 1, 1] for s in (1, -1)]
    under = np.array([0, cr[1] - gap[1], (front0[2] + back0[2]) / 2 + .01])
    crotch = curve([back0, mix(back0, under, .55) + [0, -.018, -.004], under, mix(front0, under, .55) + [0, -.018, .004], front0],
                   2 * inner + 1)
    mid = None
    for s, sg in (('l', 1), ('r', -1)):
        hip, knee, foot = j['thigh_' + s], j['calf_' + s], j['foot_' + s]
        # the upper rim of the leg: the crotch seam inside, a slanting ring outside
        outer = np.linspace(np.radians(0), np.radians(180), n - 2 * inner + 1)
        rim = form.onto(np.stack([sg * np.sin(outer) * .2, cr[1] + .055 + .03 * np.sin(outer), cy + np.cos(outer) * .2], -1),
                        gap[1])
        rim[0], rim[-1] = front0, back0
        loop = np.concatenate([crotch[inner:-1], rim, crotch[1:inner]])            # from under the crotch: front, outside, back
        grid = np.zeros((rows, n, 3))
        for i, t in enumerate(np.linspace(0, 1, rows)):
            y = mix(hem, cr[1] - .05, t)
            a, b = (foot, knee) if y < knee[1] else (knee, hip)
            p = mix(a, b, (y - a[1]) / (b[1] - a[1]))
            r, way = form.ring(p, [0, 1, 0], [-sg, 0, 0], n, 'leg_' + s, reach=.25)
            if way[n // 4, 2] < 0:
                r, way = np.roll(r[::-1], 1), np.roll(way[::-1], 1, 0)
            g = np.interp(y, [hem, hem + tight - .05, hem + tight, knee[1], cr[1] - .05],
                          [gap[3], gap[3], gap[2] * .9, gap[2], gap[1]])
            grid[i] = p + way * (r + g)[:, None]
        top = rows - 1
        for i in range(rows):                                     # the last hand's breadth leans over to the slanting rim
            k = smooth01((i - (top - 16)) / 16)
            grid[i] = mix(grid[i], loop + (grid[max(top - 16, 0)] - loop) * (1 - k), k)
        grid[-1] = loop
        hold = np.zeros(grid.shape[:2], bool)
        hold[[0, -1]] = True
        g = np.concatenate([grid[:, -3:], grid, grid[:, :3]], 1)
        g = form.settle(g, np.concatenate([hold[:, -3:], hold, hold[:, :3]], 1), min(gap[1], .01), 12)
        grid = np.where(hold[..., None], grid, g[:, 3:-3])
        ids = np.full((rows, n + 1), -1)
        if mid is not None:
            ids[-1, list(range(0, inner + 1)) + list(range(n - inner, n))] = mid
        leg = _tube(c, 'leg_' + s, np.concatenate([grid, grid[:, :1]], 1), ids, ease, flip=s == 'r')
        if mid is None:
            mid = leg[-1, list(range(0, inner + 1)) + list(range(n - inner, n))]
        # hips: from the rim up to the belt
        way = np.stack([sg * np.sin(outer) * .2, np.full(len(outer), belt), cy + np.cos(outer) * .2], -1)
        waist = form.onto(way, gap[0])
        waist[[0, -1], 0] = 0
        a, b = [resample(form.onto(np.linspace(rim[i], waist[i], hip_rows), gap[1]) * [0, 1, 1], hip_rows) for i in (0, -1)]
        g = fill(rim, waist, a, b)
        hold = np.zeros(g.shape[:2], bool)
        hold[[0, -1]] = hold[:, [0, -1]] = True
        g[1:-1, 1:-1] = form.onto(g[1:-1, 1:-1], gap[1])
        g = form.settle(g, hold, gap[1])
        ids = np.full(g.shape[:2], -1)
        ids[0] = leg[-1, inner:n - inner + 1]
        if s == 'r':
            ids[:, 0], ids[:, -1] = edge['hip_l'][:, 0], edge['hip_l'][:, -1]
        hips = c.panel('hip_' + s, g, ids, across=ease[0], along=1.02, flip=s == 'r')
        edge.update({'leg_' + s: leg, 'hip_' + s: hips})
        c.line('rim_' + s, leg[-1])
        c.line('inseam_' + s, leg[:, 0])
        c.line('hem_' + s, leg[0])
    c.line('front', edge['hip_l'][:, 0])
    c.line('back', edge['hip_l'][:, -1])
    c.line('belt', np.r_[edge['hip_l'][-1], edge['hip_r'][-1]])
    return c, edge


# ------------------------------------------------------------------------------------------------ the coat below the belt

def waves(columns, count, seed):
    """An uneven row of folds, -1 .. 1: no two are the same."""
    r = np.random.default_rng(seed)
    k = np.linspace(0, 1, count + 2)
    phase = np.cumsum(np.interp(np.linspace(0, 1, columns), k, r.uniform(.55, 1.6, count + 2)))
    return np.sin(2 * np.pi * count * (phase - phase[0]) / (phase[-1] - phase[0]) + r.uniform(0, 6))


def skirt(form, space, belt=1.085, hem=.50, opening=(8., 20.), columns=116, rows=60, full=(1.45, 2.7), folds=(9, 17), gap=.010,
          flare=.05, seed=1, front_drop=0., trim=(.040, 4), hem_rows=3, depth=(.007, .020)):
    """Two halves, gathered under the belt, open at the front and sewn together at the back. full: how much wider than the body
    the cloth is cut at the belt and at the hem. opening: half the opening at the belt and at the hem, in degrees. trim: width and
    columns of the band along the front edges, hem_rows: rows of the one along the hem."""
    c, edge, cy = Cut(), {}, -.02
    y = np.linspace(hem, belt, rows)
    fine = 3 * columns
    parts = form.p[~(form.body.regions['arm'] | form.body.regions['forearm'] | form.body.regions['hand'] |
                     form.body.regions['head'])]
    t = ((belt - y) / (belt - hem))[:, None]
    for s, sg in (('l', 1), ('r', -1)):
        along = np.linspace(0, 1, fine)[None]
        a = np.radians(mix(mix(opening[0], opening[1], t), 180., along))
        way = np.stack([sg * np.sin(a), np.cos(a)], -1)           # (rows, fine, 2)
        flat = [parts[np.abs(parts[:, 1] - h) < .02][:, [0, 2]] - [0, cy] for h in y]
        reach = np.array([(q @ w.T).max(0) for q, w in zip(flat, way)])
        reach = np.maximum.accumulate(reach[::-1])[::-1]          # cloth hangs down from the widest place
        big, small = waves(fine, folds[0], seed + (s == 'r')), waves(fine, folds[1], seed + 7 + (s == 'r'))
        taut = reach + gap
        r = taut + flare * t + mix(depth[0], depth[1], t) * big + .4 * mix(depth[0], depth[1], t) * small
        drop = front_drop * t * np.cos(a / 2) ** 2
        g = np.stack([r * way[..., 0], np.broadcast_to(y[:, None], r.shape) - drop, cy + r * way[..., 1]], -1)
        run = np.concatenate([np.zeros((rows, 1)), np.cumsum(np.linalg.norm(np.diff(g, axis=1), axis=2), 1)], 1)
        at = np.array([np.r_[np.linspace(0, trim[0], trim[1] + 1), np.linspace(trim[0], k, columns - trim[1])[1:]]
                       for k in run[:, -1]])
        g = np.stack([np.stack([np.interp(q, l, line[:, d]) for d in range(3)], -1) for q, l, line in zip(at, run, g)])
        g = space.push(g.reshape(-1, 3), gap * .8, 8).reshape(g.shape)
        if s == 'l':
            back = g[:, -1] * [0, 1, 1]
        g[:, -1] = back
        l = np.linalg.norm(np.diff(g, axis=1), axis=2)
        body = np.linalg.norm(np.diff(taut[..., None] * way, axis=1), axis=2).sum(1)
        want = body[-1] * mix(full[0], full[1], t[:, 0])
        k = trim[1]
        rest = (want - trim[0]) / l[:, k:].sum(1)
        across = np.concatenate([(trim[0] / k) / l[:, :k], np.repeat(rest[:, None], columns - 1 - k, 1)], 1)
        ids = np.full(g.shape[:2], -1)
        if s == 'r':
            ids[:, -1] = edge['skirt_l'][:, -1]
        name = 'skirt_' + s
        edge[name] = c.panel(name, g, ids, across=across, along=1., flip=s == 'r')
        if hem_rows:
            c.trim(name, 3, rows=slice(0, hem_rows + 1), columns=slice(k, None), edge='first row')
        c.trim(name, 2, columns=slice(0, k + 1), edge='first column')
        c.line('front_' + s, edge[name][:, 0])
        c.line('inner_' + s, edge[name][:, k])
        c.line('hem_' + s, edge[name][0])
        c.line('above_' + s, edge[name][hem_rows])
    c.line('back', edge['skirt_l'][:, -1])
    c.line('belt', np.r_[edge['skirt_l'][-1], edge['skirt_r'][-1]])
    return c, edge


# ------------------------------------------------------------------------------------------------ hood and mantle

def face_edge(form, n, width=.034, top=.020, front=.0, low=.034, brim=None):
    """The hood's opening, from the middle of the forehead down the left side to the middle under the chin: (n, 3). It stays clear
    of the face: `width` beside the temples, `top` above the brow line, `low` under the chin. brim: a deep hood instead, pulled down
    to this height above the eyes and standing `front` ahead of them, so that no hair shows and the face lies in its shadow."""
    m = form.mark
    eye, ear, chin, crown = m['eye_l'], m['ear_l'], m['chin'], m['crown']
    if brim is not None:
        z = eye[2] + front
        return curve([[0, eye[1] + brim, z + .010], [ear[0] * .42, eye[1] + brim - .002, z + .005],
                      [ear[0] * .86, eye[1] + brim * .72, z - .012], [ear[0] + width * .72, eye[1] - .004, z - .024],
                      [ear[0] + width * .52, mix(eye[1], chin[1], .60), z - .030], [ear[0] * .80, chin[1] - low * .36, z - .024],
                      [ear[0] * .38, chin[1] - low * .90, z - .016], [0, chin[1] - low, z - .012]], n)
    knots = [[0, crown[1] + top - .012, eye[2] + front + .006], [ear[0] * .50, crown[1] + top - .022, eye[2] + front - .002],
             [ear[0] + width * .62, mix(eye[1], crown[1], .52), eye[2] + front - .026],
             [ear[0] + width * .86, eye[1] - .010, eye[2] + front - .042],
             [ear[0] + width * .62, mix(eye[1], chin[1], .66), eye[2] + front - .040],
             [ear[0] * .80, chin[1] - low * .42, eye[2] + front - .020],
             [ear[0] * .38, chin[1] - low * .92, eye[2] + front + .002], [0, chin[1] - low, eye[2] + front + .008]]
    return curve(knots, n)


def hood(form, points, tris, head_rows=30, neck_rows=9, mantle_rows=26, columns=50, gap=.020, back=.022, reach=(.150, .235, .235),
         opening=None, cowl=(1.22, 1.12), full=1.15, neck_gap=.024, peak=.006, trim=(.022, 3), hem_rows=2, throat=.092, down=False, lag=0.):
    """Hood and mantle in one piece, sewn over the crown, down the back of the head and under the chin. points, tris: what it lies
    on. reach: how far the mantle runs down in front, over the arm and behind. cowl: spare cloth around and along the neck. trim:
    width and columns of the band around the face. throat: how wide the neck of the mantle is, outside of any collar. down: the
    hood is pushed back and starts as a bag behind the neck. opening: options of `face_edge`. lag: how much of its crown and back stays
    behind when the head turns or nods."""
    c, m, j = Cut(), form.mark, form.j
    middle = np.array([0, m['eye_l'][1] + .012, m['ear_l'][2] - .008])
    face = face_edge(form, head_rows, **(opening or {}))
    skull = form.tris['head']
    # back seam: from the back of the crown down to the nape
    up = np.radians(np.linspace(62, -52, head_rows))
    way = np.stack([0 * up, np.sin(up), -np.cos(up)], -1)
    r, _ = rays(form.p, skull, middle, way, .4, last=True)
    r = np.where(np.isnan(r), .1, r)
    r = np.maximum(r, np.interp(up, [np.radians(-52), 0], [.105, .100]))
    seam = middle + way * (r + back + peak * np.exp(-((np.degrees(up) - 40) / 22) ** 2))[:, None]
    fine = 4 * columns
    t = np.linspace(0, 1, fine)
    head = np.zeros((head_rows, columns, 3))
    share = np.zeros(columns)
    for i in range(head_rows):
        a, b = face[i] - middle, seam[i] - middle
        la, lb = np.linalg.norm(a), np.linalg.norm(b)
        a, b = a / la, b / lb
        w = np.arccos(np.clip(a @ b, -1, 1))
        d = (np.sin((1 - t) * w)[:, None] * a + np.sin(t * w)[:, None] * b) / np.sin(w)
        s, _ = rays(form.p, skull, middle, d, .4, last=True)
        s = np.where(np.isnan(s), 0, s) + gap
        fade = smooth01(t / .22) * smooth01((1 - t) / .12)
        line = middle + d * (mix(la, lb, t) * (1 - fade) + np.maximum(s, mix(la, lb, t) * .92) * fade)[:, None]
        run = np.r_[0, np.cumsum(np.linalg.norm(np.diff(line, axis=0), axis=1))]
        at = np.r_[np.linspace(0, trim[0], trim[1] + 1), np.linspace(trim[0], run[-1], columns - trim[1])[1:]]
        share += at / run[-1] / head_rows
        head[i] = np.stack([np.interp(at, run, line[:, k]) for k in range(3)], -1)
    for _ in range(3):                                            # a lined hood is smooth: no ears, no brow
        q = head.copy()
        q[1:-1, 1:-1] = (head[:-2, 1:-1] + head[2:, 1:-1] + head[1:-1, :-2] + head[1:-1, 2:]) / 4
        head[:, trim[1] + 1:] = q[:, trim[1] + 1:]
    # the mantle: straight down from the neck over the shoulders, in upright planes around the neck
    ang = np.pi * share
    core = np.array([0, j['neck_01'][1] - .115, -.032])
    length = np.interp(np.degrees(ang), [0, 40, 90, 135, 180], [reach[0], mix(*reach[:2], .55), reach[1], reach[2], reach[2]])
    tilt = np.radians(np.linspace(84, -75, 70))
    mantle = np.zeros((mantle_rows, columns, 3))
    for k, a in enumerate(ang):
        d = np.stack([np.cos(tilt) * np.sin(a), np.sin(tilt), np.cos(tilt) * np.cos(a)], -1)
        s, _ = rays(points, tris, core, d, .5, last=True)
        ok = ~np.isnan(s)
        line = core + d[ok] * (s[ok] + .010)[:, None]
        out = np.hypot(line[:, 0], line[:, 2] - core[2])
        low = j['neck_01'][1] - np.interp(np.degrees(a), [0, 60, 120, 180], [.085, .030, .030, .040])
        # from where the neck turns into the shoulder
        line = line[np.argmax((out > throat + .012 * np.cos(a) ** 2) | (line[:, 1] < low)):]
        run = np.r_[0, np.cumsum(np.linalg.norm(np.diff(line, axis=0), axis=1))]
        at = np.minimum(np.linspace(0, length[k], mantle_rows), run[-1])
        mantle[:, k] = np.stack([np.interp(at, run, line[:, q]) for q in range(3)], -1)
    for _ in range(14):                                           # cloth bridges the hollows of collar bones and shoulders
        q = mantle.copy()
        q[:, 1:-1] = (mantle[:, :-2] + mantle[:, 2:]) / 2
        q[1:-1] = (q[1:-1] + (mantle[:-2] + mantle[2:]) / 2) / 2
        q[:, [0, -1], 0] = 0
        mantle[1:] = np.maximum(mantle[1:], q[1:]) * [0, 1, 0] + q[1:] * [1, 0, 1]

    def neck_part(last):
        """From under the chin to the shoulders, wide enough to slump."""
        k = (np.arange(neck_rows) + 1)[:, None, None] / (neck_rows + 1)
        g = mix(last[None], mantle[0][None], k)
        return g + unit((g - [0, 0, core[2]]) * [1, 0, 1]) * neck_gap * np.sin(np.pi * k) * .8

    half = np.concatenate([head, neck_part(head[-1]), mantle])    # crown .. hem of the mantle
    half[head_rows - 1:, 0, 0] = half[:, -1, 0] = half[0, :, 0] = 0
    rows = len(half)
    fold = lambda h: np.concatenate([h[::-1], h[1:] * FLIP])      # left hem .. crown .. right hem
    level = np.r_[np.arange(rows)[::-1], np.arange(1, rows)]      # rows from the crown
    left = np.arange(rows * columns).reshape(rows, columns)
    # the right half shares the seams in front, behind and over the crown
    right = left.copy()
    new = np.ones((rows, columns), bool)
    new[0], new[:, -1], new[head_rows - 1:, 0] = False, False, False
    right[new] = rows * columns + np.arange(new.sum())
    ids = np.concatenate([left[::-1], right[1:]])
    c.count = ids.max() + 1

    def spread(h):
        flat = np.zeros((c.count, 3))
        flat[ids[::-1].ravel()] = fold(h)[::-1].reshape(-1, 3)
        return flat

    c.p.append(spread(half))
    small = .92 if down else 1.
    base = head_rows + neck_rows                                  # where the neck turns into the mantle
    around = small * np.interp(level, [0, head_rows - 6, head_rows + 1, base, base + 6, rows],
                               [1.02, 1.04, cowl[0], cowl[0], full, full])
    along = small * np.interp(level, [0, head_rows - 6, head_rows + 1, base - 1, base + 5, rows],
                              [1.0, 1.02, cowl[1], cowl[1], 1.03, 1.0])
    c.panel('hood', fold(half), ids, across=around[:, None], along=((along[1:] + along[:-1]) / 2)[:, None])
    k = trim[1]
    c.trim('hood', 2, rows=slice(rows - head_rows, rows + head_rows - 1), columns=slice(0, k + 1), edge='first column')
    if hem_rows:
        c.trim('hood', 3, rows=slice(0, hem_rows + 1), edge='first row')
        c.trim('hood', 3, rows=slice(2 * rows - 2 - hem_rows, None), edge='last row')
    head_level = level < head_rows
    c.line('face', ids[head_level, 0])
    c.line('inner', ids[head_level, k])
    c.line('front', ids[level >= head_rows - 1, 0])
    c.line('back', ids[:, -1])
    c.line('hem', ids[level == rows - 1])
    c.line('above', ids[level == rows - 1 - hem_rows])
    c.line('crown', ids[rows - 1])
    c.line('neck', ids[level == head_rows + neck_rows])
    out = dict(grid=ids, face=ids[head_level, 0], level=level, head_rows=head_rows, neck_rows=neck_rows, rows=rows,
               columns=columns, dome=spread(half), down=down, lag=lag)
    if down:
        sheet, nape = bag(mantle, share, head_rows)
        out['start'] = spread(np.concatenate([sheet, neck_part(nape), mantle]))
    return c, out


def bag(mantle, share, rows, deep=.215, wide=.040, roll=.030):
    """Where the head of a hood starts when it is pushed back: half a flat bag that hangs behind the neck, clear of the mantle and
    of itself. Its rim (column 0) lies around the neck like a collar, its back seam (last column) runs from the bottom up to the
    nape. Returns the bag (rows from the crown to the neck) and its last row."""
    ring, back = mantle[0], mantle[:, -1]
    turn = np.pi * share[:, None]
    behind = smooth01((1 - np.cos(turn)) / 2)
    out = unit((ring - ring.mean(0) * [0, 0, 1]) * [1, 0, 1])
    nape = ring + out * (.010 + .016 * behind) + [0, 1, 0] * (.014 + .024 * behind)
    nape[:, 0] *= np.sin(turn[:, 0]) > 1e-6
    y, z = nape[-1, 1], nape[-1, 2]
    down = y - np.linspace(.02, deep, 12)
    lying = np.interp(-down, -back[:, 1], back[:, 2]) - .020      # just off the mantle
    lying = np.minimum(np.minimum.accumulate(lying), z - roll)
    seam = curve(np.r_[[[0, y, z], [0, y + .016, z - .55 * roll]], np.c_[0 * down, down, lying]], rows)[::-1]
    # the rim: once around the neck, just above and outside of the roll
    a = np.linspace(np.pi, 0, rows)[:, None]
    rim = np.stack([np.interp(a[:, 0], turn[:, 0], nape[:, k]) for k in range(3)], -1)
    rim = rim + np.c_[np.sin(a), 0 * a, np.cos(a)] * (.012 + .008 * np.sin(a) ** 2) + [0, .012, 0]
    # behind the ears it runs level, without peaks
    calm = smooth01((np.pi * .72 - np.abs(a - np.pi)) / (np.pi * .3))
    rim[:, 1:2] = mix(rim[:, 1:2], (rim[:, 1:2] * calm).sum() / calm.sum(), .65 * calm)
    bottom, top = seam[0], rim[0]
    outer = curve([top, top + [0, -.012, -.022], [0, mix(top[1], bottom[1], .5), min(top[2], lying[5]) - wide],
                   [0, bottom[1] + .02, bottom[2] - wide * .7], bottom], len(share))
    grid = fill(outer, nape, rim, seam)
    i, t = np.linspace(0, 1, rows)[:, None], share[None]
    grid[..., 0] += (.050 * np.sin(np.pi * np.clip(t, 0, 1)) ** .8 * np.sin(np.pi * np.clip(i, 0, 1) ** .8)
                     + .040 * np.sin(np.pi * t) * (1 - i) ** 2)
    return grid, nape
