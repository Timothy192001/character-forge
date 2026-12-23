"""What the later outfits have that no other one needs: a chest wrap, prayer beads, a band around the upper arm, a plate carrier (numpy).

They are garments like those of garments_wear.py (w: Wardrobe, spec: options from a recipe's "wear"), shaped onto what is worn already.
"""
import numpy as np

import garments_cut as cut
import garments_gear as gear
from garments_armour import ARMS, Barrel, bead, panel, plated, stiff
from garments_cut import mix, smooth01, unit
from garments_tailor import AXIS, WAIST
from garments_weights import LIMB


def trunk(w):
    """The trunk without its arms, with the shirt on it if there is one."""
    r, own = w.body.regions, w.body.tris
    p, t = w.body.design, own[(r['torso'] & (w.body.full_weights[:, ARMS].sum(1) < .3))[own].all(1)]
    if 'tunic' not in w.cloth:
        return p, t
    _, x, e = w.cloth['tunic']
    arm = np.zeros(len(x), bool)
    for s in 'lr':
        arm[np.unique(e['sleeve_' + s][3:])] = True
    q = w.layers['tunic'][1]
    return np.concatenate([x, p]), np.concatenate([q[~arm[q].any(1)], t + len(x)])


def held(w, at):
    """The rule of a stiff thing that is sewn to the shirt at one place."""
    return lambda p: np.repeat(w.grip(at[None], ('tunic',)), len(p), 0)


def band(w, spec):
    """Long bandages wound around the chest: they lie flat and firm, every turn over the edge of the one below. low, high: from where to
    where."""
    low, high, wide, turns, columns = spec.get('low', 1.200), spec.get('high', 1.362), .040, spec.get('turns', 7), 44
    r = np.random.default_rng(spec.get('seed', 2))
    b = Barrel(*trunk(w), low - .04, high + .04, spec.get('gap', .0040))
    n = turns * columns + 1
    a, at = np.linspace(0, 2 * np.pi * turns, n) + np.pi * .8, np.linspace(0, turns, n)
    y = mix(low + wide / 2, high - wide / 2, np.clip((at - .5) / (turns - 1), 0, 1)) + np.interp(at, np.arange(turns + 1), r.uniform(-.0028, .0028, turns + 1))
    y = y + .004 * np.sin(a * 1. + 1)
    lift = np.interp(at, np.arange(turns + 1), r.uniform(0, .0012, turns + 1))
    k = wide / 2
    across, out = np.array([-k, -k - .0002, 0., k - .004, k]), np.array([0, .0019, .0026, .0030, .0006])
    g = np.stack([b.at(y + s, a, lift + o) for s, o in zip(across, out)])
    u = np.r_[0, np.cumsum(np.linalg.norm(np.diff(g[2], axis=0), axis=1))]
    centre = np.repeat((AXIS * [1, 0, 1] + np.c_[0 * y, y, 0 * y])[None], len(across), 0).reshape(-1, 3)
    m = gear.orient(gear.grid_mesh(g, np.stack(np.broadcast_arrays(u[None], (across + k)[:, None]), -1)), centre)
    w.piece('ChestWrap', m, spec.get('material', 'wrap'), lambda p: w.field.near(p, 'trunk'), layer='band')


def beads(w, spec):
    """A long string of wooden beads around the neck, down to the breastbone; the lowest one is larger."""
    many, size, low = spec.get('count', 40), spec.get('size', .0078), spec.get('low', 1.285)
    neck = w.form.j['neck_01']
    half = np.array([[0, neck[1] - .012, neck[2] - .08], [.050, neck[1] + .004, neck[2] - .055], [.080, neck[1] + .004, neck[2] + .004],
                     [.078, neck[1] - .042, neck[2] + .06], [.052, mix(neck[1] - .05, low, .55), .09], [.020, low + .010, .10], [0, low, .10]])
    line = cut.curve(np.concatenate([half, half[-2:0:-1] * [-1, 1, 1], half[:1]]), 240)
    for _ in range(6):
        line = w.form.onto(line, size + .003)
        line = w.space.push(line, size + .0025, 12)
        line = (np.roll(line, 1, 0) + 2 * line + np.roll(line, -1, 0)) / 4
    line = w.space.push(line, size + .0015, 12)
    line = cut.resample(np.r_[line, line[:1]], many + 1)[:-1]
    ball = np.linspace(0, np.pi, 6)[1:-1]
    turn = np.linspace(0, 2 * np.pi, 8)
    g = np.stack([np.sin(ball)[:, None] * np.cos(turn), np.sin(ball)[:, None] * np.sin(turn), np.repeat(np.cos(ball)[:, None], 8, 1)], -1)
    g = np.concatenate([np.broadcast_to([0, 0, 1.], (1, 8, 3)), g, np.broadcast_to([0, 0, -1.], (1, 8, 3))])
    uv = np.stack(np.broadcast_arrays(turn[None] * .004, np.linspace(0, .02, 6)[:, None]), -1)
    lowest = int(np.argmin(line[:, 1]))
    weights = w.field.near(line, 'trunk')
    for _ in range(2):                                            # neighbours stay together
        weights = (np.roll(weights, 1, 0) + 2 * weights + np.roll(weights, -1, 0)) / 4
    for k, at in enumerate(line):
        one = gear.orient(gear.grid_mesh(g * size * (1.45 if k == lowest else 1.) + at, uv, True), at)
        one['n'] = unit(one['p'] - at)
        ok = np.linalg.norm(np.cross(one['p'][one['t'][:, 1]] - one['p'][one['t'][:, 0]], one['p'][one['t'][:, 2]] - one['p'][one['t'][:, 0]]), axis=1) > 1e-10
        w.piece('Beads', {**one, 't': one['t'][ok]}, 'leather', stiff(weights[k]), **({'dark': .8} if k % 9 else {}))


def armband(w, spec):
    """A tight band around the upper arm. at: how far down it (0 shoulder .. 1 elbow)."""
    at, wide, material = spec.get('at', .50), spec.get('width', .024), spec.get('material', 'trim')
    for s in spec.get('sides', 'lr'):
        a, b = w.form.j['upperarm_' + s], w.form.j['lowerarm_' + s]
        m, line, ways = gear.belt(w.form.p, w.form.tris['arm_' + s], mix(a, b, at), None, wide, thick=.0032, n=26, gap=.0022, axis=unit(b - a))
        own = w.field.near(line, 'arm_' + s).mean(0)
        w.piece('Armband', m, material, stiff(own / own.sum()), **({'strip': 'strap'} if material == 'trim' else {}))


def vest(w, spec):
    """A plate carrier: a thick bag for the plate on the chest and one on the back with rows of webbing, a wide band around the ribs,
    padded shoulder straps, magazine pouches, a radio and a first-aid pouch. cloth: its material."""
    cloth, deep = spec.get('cloth', 'guard'), dict(front=spec.get('deep', .013), back=.005)      # one rolls over the back
    p, t = trunk(w)
    _, x, e = w.cloth['tunic']
    f, neck = w.form, w.form.j['neck_01'][1]
    low = spec.get('low', WAIST[1] + .012)
    holes = {k: np.concatenate([x[e[f'{k}_{s}'][24:, 0]] * [LIMB[s], 1, 1] for s in 'lr']) for k in ('front', 'back')}
    pit = min(h[:, 1].min() for h in holes.values()) - .024
    b = Barrel(p, t, low - .03, neck + .02, .0040)
    middle = lambda y: AXIS * [1, 0, 1] + [0, y, 0]
    grids = {}
    # the band around the ribs, in three laps
    y, a = np.linspace(low + .010, low + .125, 6), np.linspace(-np.pi, np.pi, 57)
    g = b.at(y[:, None], a[None], .0030 + .0016 * np.abs(np.linspace(-1, 1, 6))[:, None] ** 4)
    w.piece('Vest', panel(g, middle(y[2]), .0030, True, lips='all'), cloth, plated(w, g[3, :-1]), layer='vest_band')
    w.pieces[-1]['uv'] = w.pieces[-1]['uv'] * [1, .115]
    web = lambda q, line, rule: w.piece('Vest', q, cloth, rule, dark=.5)      # woven like the vest
    for part, turn, top, wide in (('front', 0, neck - .070, 40.), ('back', np.pi, neck - .040, 46.)):
        h = holes[part]
        order = np.argsort(h[:, 1])
        aside = np.abs(np.arctan2(h[:, 0], (h[:, 2] - AXIS[2]) * (1 if part == 'front' else -1)))[order]
        reach = lambda y: np.minimum(np.interp(y, h[order, 1], aside) - np.radians(10), np.radians(np.interp(y, [low, pit, top], [50, 54, wide])))
        rows, columns = 13, 23
        y, s = np.linspace(low - .004, top, rows), np.linspace(-1, 1, columns)
        a = s[None] * reach(y)[:, None]
        v = np.linspace(-1, 1, rows)[:, None]
        puff = (np.clip(1 - np.abs(s)[None] ** 7, 0, 1) * np.clip(1 - np.abs(v) ** 9, 0, 1)) ** .5
        up = np.repeat(y[:, None], columns, 1) - (.020 if part == 'front' else .006) * smooth01((v + .1) / 1.1) * (1 - np.abs(s)[None] ** 2.2)
        g = b.at(up, turn + a, (.0062 if deep[part] > .01 else .0045) + deep[part] * puff)
        rule = plated(w, g[rows // 2], .8)
        m = panel(g, middle(y[rows // 2]), .0036, lips='all', tuck=.006)
        m['uv'] = m['uv'] * [1, y[-1] - y[0]]
        w.piece('Vest', m, cloth, rule, layer='vest_' + part)
        grids[part] = g
        n = unit(g - middle(0) - g * [0, 1, 0])
        for share in (np.array([.50, .62, .74]) if part == 'front' else np.array([.20, .34, .48, .62, .76])):    # webbing
            i = share * (rows - 1)
            k0, k = int(i), i - int(i)
            line, way = [mix(q[k0], q[k0 + 1], k)[3:-3] for q in (g, n)]
            band_ = np.stack([line + way * o + [0, z, 0] for z, o in ((-.0125, .0004), (-.0120, .0026), (0, .0030), (.0120, .0026), (.0125, .0004))])
            u = np.r_[0, np.cumsum(np.linalg.norm(np.diff(line, axis=0), axis=1))]
            q = gear.orient(gear.grid_mesh(band_, np.stack(np.broadcast_arrays(u[None], np.linspace(0, 1, 5)[:, None]), -1)), middle(line[0, 1]))
            web(q, line, rule)
    # padded straps over the shoulders, from plate to plate
    for s, sg in LIMB.items():
        c0, c1 = [grids[k][-1] for k in ('front', 'back')]
        i, j = [int(np.argmin(np.abs(c[:, 0] - sg * .078))) for c in (c0, c1)]
        a, d = grids['front'][-3, i], grids['back'][-3, j]
        line = cut.curve([a, c0[i], [sg * .092, neck + .010, c0[i][2] * .55], [sg * .098, neck + .014, f.j['neck_01'][2] - .004],
                          [sg * .092, neck + .008, mix(c1[j][2], -.02, .4)], c1[j], d], 22)
        body, share = slice(3, -3), np.sin(np.linspace(0, np.pi, 22))[:, None] ** .5
        near = f.onto(line, .0075)                                # it lies on the shoulder
        line = mix(line, near, share)
        for _ in range(5):
            line[body] = w.space.push(line[body], .0045, 12)
            line[1:-1] = (line[:-2] + 2 * line[1:-1] + line[2:]) / 4
        way = unit(np.gradient(line, axis=0))
        ups = unit(line - [sg * .06, neck - .14, -.02])
        ups = unit(ups - way * (ups * way).sum(1, keepdims=True))
        prof = np.array([[-.024, -.001], [-.0255, .0035], [-.018, .0080], [0, .0092], [.018, .0080], [.0255, .0035], [.024, -.001]])
        m = gear.orient(gear.sweep(line, ups, prof, prof[:, 0]), [sg * .07, neck - .14, -.02])
        rule = lambda p_, line=line, n=len(prof): np.tile(w.field.belted(line, w.grip(line, ('tunic',)), .05), (n, 1))
        w.piece('Vest', m, cloth, rule, layer='vest_strap_' + s)
        at, way_ = line[4] + ups[4] * .0098, unit(way[4])
        buckle = gear.place(gear.buckle(.034, .040, .0036), at, way_, ups[4])
        w.piece('Vest', buckle, 'metal', held(w, line[4]))
    # what hangs on it
    front, rule = grids['front'], None
    size, apart, y = tuple(spec.get('pouch', (.060, .098, .019))), spec.get('apart', 24), low + .098
    for turn in (-apart, 0, apart):
        a = np.radians(turn)
        out = np.array([np.sin(a), 0, np.cos(a)])
        k = int(np.argmin(np.abs(np.arctan2(front[6, :, 0], front[6, :, 2] - AXIS[2]) - a)))
        r = (front[1:9, k] - AXIS) @ out
        bag, flap, stud = gear.pouch(size)
        origin = AXIS * [1, 0, 1] + [0, y, 0] + out * (r.max() - .001)
        one = held(w, origin)
        side = np.cross([0, 1, 0], out)
        w.piece('Vest', gear.place(bag, origin, side, out), cloth, one, dark=.85)
        w.piece('Vest', gear.place(flap, origin, side, out), cloth, one)
        head = gear.rivet(.0045, .0024)
        w.piece('Vest', gear.place({**head, 'p': head['p'] + stud}, origin, side, out), 'metal', one)
    if spec.get('radio', True):
        i, k = 9, int(np.argmin(np.abs(front[9, :, 0] - .078)))
        out = unit((front[i, k] - AXIS) * [1, 0, 1])
        bag, flap, _ = gear.pouch((.046, .076, .020))
        origin = front[i, k] + out * .001 + [0, .010, 0]
        one, side = held(w, origin), np.cross([0, 1, 0], out)
        for m in (bag, flap):
            w.piece('Vest', gear.place(m, origin, side, out), cloth, one, dark=.9)
        rod = np.array([[.014, 0, .012], [.014, .035, .013], [.0145, .075, .012]])
        rod = origin + rod[:, :1] * side + rod[:, 1:2] * np.array([0, 1., 0]) + rod[:, 2:] * out
        w.piece('Vest', gear.tube(rod, .0028, 6, ups=np.repeat(out[None], 3, 0)), 'leather', one, dark=.5)
