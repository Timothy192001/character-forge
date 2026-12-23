"""The wardrobe: every garment and piece of gear a recipe can name under "wear", from the skin outward.

Each function puts one of them on (w: Wardrobe, spec: its options from recipes.json). Cloth is cut (garments_cut.py), hung up and
draped over what is worn already, leather and metal are shaped onto it (garments_gear.py). A `rule` tells how a piece gets its
bones.
"""
from dataclasses import replace

import numpy as np

import garments_armour as armour
import garments_cut as cut
import garments_gear as gear
import garments_outfits as more
from garments_cloth import Fabric, border, nearest, rays, thin_out
from garments_cut import N, mix, smooth01, unit
from garments_tailor import AXIS, WAIST, beneath, tagged, tailor
from garments_weights import soften
from parts import vertex_normals

WOOL = Fabric(limp=5e-5, thick=.004, apart=.007)
LINEN = Fabric(limp=1e-4, thick=.0035, apart=.008)
COTTON = Fabric(limp=2e-4, thick=.0035, apart=.007)
FABRICS = dict(wool=WOOL, felt=WOOL, linen=LINEN, twill=LINEN, cotton=COTTON, gauze=COTTON)


# ------------------------------------------------------------------------------------------------ how pieces find their bones

def bone(name):
    """All of it goes with one bone."""
    one = np.eye(len(N))[N[name]]
    return lambda p: np.repeat(one[None], len(p), 0)


def rigid(w, share=None):
    """A hard piece: all of it moves like the cloth at its middle. share: (bones' weights, how much of them) mixed in."""
    def rule(p):
        own = w.grip(p.mean(0, keepdims=True))
        own = own if share is None else mix(own, share[0], share[1])
        return np.repeat(own, len(p), 0)
    return rule


def girth(w):
    return lambda p: np.repeat(w.field.girth[None], len(p), 0)


def across(w, line, count, how=None):
    """A band of `count` points across moves the same over its width, so that it does not shear: like the cloth along its middle
    line."""
    def rule(p):
        own = w.field.belted(line, w.grip(line) if how is None else how(line), .10)
        own = np.concatenate([own, own[:1]]) if len(p) == (len(line) + 1) * count else own
        return np.tile(own, (count, 1))
    return rule


# ------------------------------------------------------------------------------------------------ cloth

def stick(w, layer, c, start, limbs, close, within):
    """Sleeves or trouser legs that end inside of something: they lie on the skin where `close` (one number per row) is above 0,
    and nobody sees them where `within` is. Returns the points to hold."""
    inside = np.unique([g[close > 0] for g in limbs])
    start[inside] = w.form.space.push(c.points[inside], .0035, 20)
    w.within[layer] = np.unique([g[within > 0] for g in limbs])
    first = int(np.argmin(np.where(close > 0, close, np.inf)))
    for k in range(-2, 3):                                        # where it opens these rows stay when it is thinned out
        if 0 <= first + k < len(close):
            c.line(f'mouth_{k}', [g[first + k] for g in limbs])
    return inside


def trousers(w, spec):
    """Straight into the boots, or gathered under the bandages around the shins, over which they then hang a little."""
    spec = {'hem': .385, 'fabric': 'linen', 'triangles': 2900, **spec}
    fabric, goal, top = FABRICS[spec.pop('fabric')], spec.pop('triangles'), w.shins or spec['hem'] + .022
    panels = spec.pop('panels', None)                             # knees and side seams of another material: {1: .., 2: ..}
    close = top + (.012 if w.shins else .020)                     # up to here they lie close to the leg
    c, e = cut.trousers(w.form, **{'tight': close - spec['hem'] + (.030 if w.shins else .060),
                                   'ease': (1.06, 1.08 if w.shins else 1.01), **spec})
    start = w.space.push(c.points, fabric.thick, 20)
    y = c.points[e['leg_l'][:, 0], 1]
    finish = dict(name='Trousers', goal=goal, material='under')
    if panels:
        panels = {int(k): v for k, v in panels.items()}
        fortify(w, c, e, y, panels)
        finish |= dict(trims=tuple(panels), sewn=panels, lift={1: .0030, 2: .0008})
    inside = stick(w, 'trousers', c, start, [e['leg_' + s] for s in 'lr'], close - y, top - .004 - y)
    w.hang('trousers', c, e, fabric, 1.3, [inside, e['hip_l'][-2:], e['hip_r'][-2:]], start, finish=finish)


def fortify(w, c, e, y, panels):
    """What work trousers have beyond plain ones: a stiff second cloth over the knees, and a stripe down the outer seam."""
    knee, half = w.form.j['calf_l'][1], (e['leg_l'].shape[1] - 1) // 2
    a, b = np.searchsorted(y, (knee - .078, knee + .090))
    seam = half - 1, half + 2
    for name, ids in (('knee_a', lambda g: g[a]), ('knee_b', lambda g: g[b]), ('knee_c', lambda g: g[a:b + 1, 4]),
                      ('knee_d', lambda g: g[a:b + 1, seam[0]]), ('seam_a', lambda g: g[:, seam[0]]), ('seam_b', lambda g: g[:, seam[1]])):
        c.line(name, [ids(e['leg_' + s]) for s in 'lr'])
    for s in 'lr':
        if 2 in panels:
            c.mark('leg_' + s, 2, columns=slice(seam[0], seam[1] + 1))
            c.mark('hip_' + s, 2, columns=slice(seam[0] - 8, seam[1] - 7))
        if 1 in panels:
            c.mark('leg_' + s, 1, rows=slice(a, b + 1), columns=slice(4, seam[0] + 1))


def upper(w, layer, spec, **finish):
    """A tunic or the upper half of a coat. Sleeves that reach under a bracer or a wrap disappear in it (loose: they hang over
    it). fitted: no loose folds between the belt and the chest."""
    fitted = spec.pop('fitted', False)
    w.fitted |= fitted
    fabric, loose, finish['goal'] = FABRICS[spec.pop('fabric')], spec.pop('loose', False), spec.pop('triangles')
    c, e = cut.top(w.form, **spec)
    e['reach'] = spec['reach']
    hold = [np.where(c.points[:, 1] < WAIST[1])[0]]
    hold += [e['back_' + s][-1, 23:] for s in 'lr'] + [e['band_' + s][-9:] for s in 'lr']
    start = w.space.push(c.points, fabric.thick, 20)
    if w.snug and not loose:                                      # close to the skin from a finger's breadth before the rim on
        at = np.linspace(0, spec['reach'], spec['sleeve_rows']) - 1 - w.snug
        hold += [stick(w, layer, c, start, [e['sleeve_' + s] for s in 'lr'], at + .05, at)]
    pits = [w.form.j['upperarm_' + s] + np.array([.02 if s == 'l' else -.02, -.12, -.03]) for s in 'lr']

    # in the armpits, and a little where the cloth bulges over the belt
    def calm(p):
        pit = np.min([np.linalg.norm(p - q, axis=1) for q in pits], 0)
        return np.maximum(1 - smooth01((pit - .10) / .06), .7 * (1 - smooth01((p[:, 1] - WAIST[1] - .04) / .04)))

    x = w.hang(layer, c, e, fabric, 1.4, hold, start, sewn=[cut.ties(c, e, start, slice(2, 26, 2))], layer=False, finish=finish,
               calm=calm)
    if fitted:
        trunk = np.ones(len(x))
        trunk[np.unique([e['sleeve_' + s][1:] for s in 'lr'])] = 0
        trunk[np.concatenate(hold[:1])] = 0
        k = .85 * (1 - smooth01((x[:, 1] - 1.27) / .08)) * trunk
        for many in (40, 25, 15, 10):                             # what lies below must not show through as dents
            x[:] = w.space.push(x + (soften(c, x, many) - x) * k[:, None], fabric.thick)
        x += (soften(c, x, 6) - x) * k[:, None]
    t, tag = tagged(c)                                            # the right front lies under the left one
    order = list(c.panels)
    over = np.isin(tag // 8, [order.index('front_l'), order.index('band_l')])
    i = np.unique(np.r_[e['front_r'].ravel(), e['band_r'][:-9].ravel()])
    i = i[x[i, 1] < x[e['band_l'][-1, 0], 1] - .10]
    x[i] = beneath(x[i], x, t[over], .009, unit((x[i] - AXIS) * [1, 0, 1]))
    w.layer(layer, x, t)


def tunic(w, spec):
    w.collar_turns = spec.pop('collar_turns', False)
    upper(w, 'tunic', {'fabric': 'linen', 'triangles': 2700, 'gap': .006, 'sleeve_rows': 46, 'reach': 1.93, 'armhole': .010,
                       'sleeve_gap': (.011, .013, .006), 'ease': (1., .98), 'sleeve_ease': (1.05, 1.05), 'band': (.036, .034),
                       'stand': .004, 'vee': (.56, .86, .97), **spec},
          name='Tunic', material='under', trims=(1,))


def shirt(w, spec):
    """A close shirt with a collar, closed in front, with panels of a second cloth; made to be seen, with nothing over it but armour."""
    spec = {'fabric': 'cotton', 'triangles': 5600, 'sleeve_rows': 46, 'reach': 1.93, **spec}
    fabric, goal = FABRICS[spec.pop('fabric')], spec.pop('triangles')
    panels = {int(k): v for k, v in spec.pop('panels', {1: 'under', 2: 'under'}).items()}
    calmer = spec.pop('calm', .12)                                # how much of its folds is ironed out: it stretches
    w.solid = False                                               # guards swing above it when an arm goes up: it goes on below them
    c, e = cut.shirt(w.form, **spec)
    e['reach'] = spec['reach']
    hold = [np.where(c.points[:, 1] < WAIST[1] - .01)[0], e['collar']]
    start = w.space.push(c.points, .0025, 20)
    if w.snug:
        at = np.linspace(0, spec['reach'], spec['sleeve_rows']) - 1 - w.snug
        hold += [stick(w, 'tunic', c, start, [e['sleeve_' + s] for s in 'lr'], at + .05, at)]
    pits = [w.form.j['upperarm_' + s] + np.array([.02 if s == 'l' else -.02, -.12, -.03]) for s in 'lr']

    def calm(p):
        pit = np.min([np.linalg.norm(p - q, axis=1) for q in pits], 0)
        return np.maximum(calmer, 1 - smooth01((pit - .08) / .07))

    w.hang('tunic', c, e, replace(fabric, thick=.0025), 1.2, hold, start, calm=calm, rounds=6,
           finish=dict(name='Tunic', goal=goal, material='coat', trims=(1, 2, 3), sewn=panels, strips={3: 'collar'},
                       lift={1: .0012, 2: .0008, 3: .0010}, tuck=.010, thick=.0022))


def coat(w, spec):
    upper(w, 'coat', {'fabric': 'wool', 'triangles': 3700, 'gap': .015, 'neck': (.088, .020), 'sleeve_rows': 26, 'reach': 1.06,
                      'armhole': .018, 'sleeve_gap': (.018, .018, .020), 'sleeve_ease': (1.10, 1.06), 'ease': (1.01, .985),
                      'cuff': 2, 'band': (.044, .030), 'stand': .012, **spec}, name='Coat', material='coat', trims=(1, 2))


def skirt(w, spec):
    spec = {'fabric': 'wool', 'triangles': 5200, **spec}
    fabric, goal, swing = FABRICS[spec.pop('fabric')], spec.pop('triangles'), spec.pop('swing', 0.)
    c, e = cut.skirt(w.form, w.space, **spec)
    e['swing'] = swing
    calm = lambda p: (1 - smooth01((np.abs(p[:, 0]) - .035) / .05)) * (p[:, 2] < -.04)      # no folds where the legs part
    w.hang('skirt', c, e, fabric, 1.8, [e['skirt_l'][-2:], e['skirt_r'][-2:]],
           finish=dict(name='Coat', goal=goal, material='coat', trims=(2, 3)), calm=calm, rounds=60)


def hood(w, spec):
    spec = {'fabric': 'wool', 'triangles': 5000, **spec}
    fabric, goal, w.lining = FABRICS[spec.pop('fabric')], spec.pop('triangles'), spec.pop('lining', None)
    c, e = cut.hood(w.form, *w.worn(), **spec)
    finish = dict(name='Hood', goal=goal, material='coat', trims=(2, 3), tuck=.012)
    if e['down']:                                                 # a thick double cloth: few, round folds
        heavy = replace(fabric, limp=2e-5, thick=.006, apart=.011)
        w.hang('hood', c, e, heavy, 2.2, [e['face']], w.space.push(e['start'], .004, 20), finish=finish,
               calm=lambda p: 1 - smooth01((np.linalg.norm(p - p[e['face'][-1]], axis=1) - .06) / .06))
        return
    level, hr, g, space = e['level'], e['head_rows'], e['grid'], w.space.copy()
    i = g[level < hr - 5][:, 4:]                                  # the head of the hood lies on its lining
    q = np.stack([i[:-1, :-1], i[:-1, 1:], i[1:, 1:], i[1:, :-1]], -1).reshape(-1, 4)
    space.add(e['dome'] - vertex_normals(e['dome'], c.tris()[0]) * .006, np.r_[q[:, [0, 1, 2]], q[:, [0, 2, 3]]])
    start, head = w.space.push(c.points, .004, 20), np.unique(g[level < hr])
    start[head] = c.points[head]
    w.hang('hood', c, e, fabric, 1.6, [e['face']], start, space=space, finish=finish)


# ------------------------------------------------------------------------------------------------ belts, sashes, straps

def plumb(w, turn, top, bottom, count, gap, wide=0.):
    """A line hanging down just outside of everything worn, `turn` degrees from the front to the left. Returns it and the way
    out. wide: outside of everything that lies this far across, too."""
    a = np.radians(turn)
    out = np.array([np.sin(a), 0, np.cos(a)])
    y = np.linspace(top, bottom, count)
    c = AXIS * [1, 0, 1] + np.c_[0 * y, y, 0 * y]
    aside = np.cross([0, 1, 0], out)
    r = np.max([np.nan_to_num(rays(*w.worn(), c + aside * q, out, .4, last=True)[0])
                for q in (np.linspace(-.5, .5, 9) * wide if wide else (0.,))], 0)
    r = np.maximum.accumulate(r)
    for _ in range(5):
        r[1:-1] = np.maximum((r[:-2] + r[2:]) / 2, r[1:-1])
    return c + out * (r + gap)[:, None], out


def beside_skirt(w, turn, strip=None):
    """What hangs on one half of the skirt (turn: on which side of the front) moves as the cloth just below it does. strip: rows
    of points down a band of cloth, which then stays a flat band: each row moves as one, and nearly as the next."""
    def band(p):                                                  # (asked once the skirt has its own weights)
        rows = rule(strip.reshape(-1, 3)).reshape(*strip.shape[:2], -1).mean(1)
        for _ in range(12):
            rows[1:-1] = (rows[:-2] + 2 * rows[1:-1] + rows[2:]) / 4
        down = strip.mean(1)[:, 1]                                # from the hem up
        return np.stack([np.interp(p[:, 1], down, q) for q in rows.T], 1)

    def rule(p):
        x, t = w.layers['skirt']
        t = t[np.isin(t, w.cloth['skirt'][2]['skirt_l' if turn > 0 else 'skirt_r']).all(1)]
        k, share, _ = nearest(x, t, p, 1.)
        return (w.weights['skirt'][t[k]] * share[..., None]).sum(1)
    return rule if strip is None else band


def sash(w, spec):
    """A cloth wound around the waist. ends: hanging ends as [angle from the front to the left in degrees, length]; with a knot
    above them."""
    lump = spec.pop('knot', (.046, .052, .034))
    clear = spec.pop('clear', False)                              # the ends hang in front of the folds, not in them
    ends, material, width = spec.pop('ends', ()), spec.pop('material', 'under'), spec.pop('end_width', .062)
    m = gear.sash(*w.worn(), AXIS, *WAIST, **spec)
    w.piece('Sash', m, material, lambda p: w.field.belted(p, w.field.near(p, 'trunk')), layer='sash')
    for k, (turn, long) in enumerate(ends):                       # a strip of cloth, gathered in the knot, that really falls
        line, out = plumb(w, turn, WAIST[0] + .012, WAIST[0] - long, 40, .012 + .006 * k, width if clear else 0.)
        side, across_ = np.cross([0, 1, 0], out), np.linspace(-.5, .5, 9)
        wide = width * mix(.42, 1, cut.smooth01(np.linspace(0, 6, 40)))
        fold = .007 * np.cos(across_ * 2 * np.pi * (2 + k))[None] * mix(1, .45, np.linspace(0, 1, 40))[:, None]
        g = line[:, None] + side * (wide[:, None] * across_)[..., None] + out * fold[..., None]
        c = cut.Cut()
        ids = c.panel('end', g[::-1], across=(width / 8 / np.linalg.norm(np.diff(g[::-1], axis=1), axis=2)))
        c.line('hem', ids[0])
        x = c.points if clear else w.hang(f'end_{k}', c, {'end': ids}, COTTON, 1.3, [ids[-3:]], w.space.push(c.points, .004, 10),
                                          layer=False)
        w.cloth.pop(f'end_{k}', 0), w.goals.pop(f'end_{k}', 0)
        for m in tailor(c, x, 190, thick=.0016).values():
            middle = np.repeat(x[ids[:, 4]], 9, 0)[np.argsort(ids.ravel())][m.pop('id')]
            w.piece('SashEnds', m, material, beside_skirt(w, turn, x[ids]) if 'skirt' in w.cloth else lambda p, at=middle: w.field.belted(
                at, w.field.hanging(at, np.full(len(at), np.sign(turn))), .02))
        w.space.add(x, c.tris()[0])
    if ends:
        a = np.radians(np.mean([e[0] for e in ends]))
        out = np.array([np.sin(a), 0, np.cos(a)])
        centre = AXIS * [1, 0, 1] + [0, mix(*WAIST, .45), 0]
        r = np.nanmax(rays(*w.worn(), centre, out, .4, last=True)[0])
        knot = gear.place(gear.blob(lump), centre + out * (r + .004), np.cross([0, 1, 0], out), out)
        w.piece('Sash', knot, material, girth(w))


def belt(w, spec):
    """The belt with its buckle in front, the free end passed through and hanging down."""
    width = spec.get('width', .050)
    p, t = w.worn()
    m, line, ways = gear.belt(p, t, AXIS, mix(*WAIST, .48), width)
    w.piece('Belt', m, 'trim', girth(w), strip='belt', layer='belt')
    p, t = w.worn()
    m = gear.place(gear.buckle(*spec.get('buckle', (.058, .066))), line[0] + ways[0] * .0052, [1, 0, 0], ways[0])
    w.piece('Belt', m, 'metal', girth(w))
    if not spec.get('end', True):
        return
    k = 7                                                         # the end: along the belt to his left, then down
    line_, out = plumb(w, np.degrees(np.arctan2(ways[k, 0], ways[k, 2])), WAIST[0] - .010, WAIST[0] - spec.get('long', .20), 12,
                       .004)
    line_ += np.cross([0, 1, 0], out) * (.012 * np.linspace(0, 1, 12) ** 1.5)[:, None]
    path = np.r_[line[2:k - 1] + ways[2:k - 1] * .0065, line_]
    path = cut.curve(path, 22)
    up = unit(mix(np.repeat(ways[3:4], 22, 0), out, np.clip(np.linspace(0, 2.4, 22), 0, 1)[:, None]))
    prof, v = gear.strap_profile(width * .80, .0036)
    m = gear.orient(gear.sweep(path, up, prof, v), AXIS)
    w.piece('Belt', m, 'trim', across(w, path, len(prof), lambda p: w.field.hanging(p, np.sign(p[:, 0]))), strip='strap')


def strap(w, spec):
    """From the left shoulder over the chest to the right hip and back over the shoulder blade."""
    f = w.form
    p, t = w.worn(*[n for n in w.layers if n != 'belt'])
    width = spec.get('width', .042)
    top = f.mark['shoulder_top_l'] * [spec.get('shoulder', .80), 1, 1]
    hip = np.array([-.17, mix(*WAIST, .30), 0.])
    n = 64
    a = np.linspace(0, 2 * np.pi, n, endpoint=False)              # a loop in a slanting plane through the shoulder and the hip
    centre = (top + hip) / 2 + [0, 0, -.012]
    run = unit(top - hip)
    d = np.cos(a)[:, None] * run + np.sin(a)[:, None] * np.array([0, 0, 1.])
    r = np.array([rays(p, t, centre + np.cross(run, [0, 0, 1.]) * q, d, .7, last=True)[0] for q in (-width / 2, 0, width / 2)])
    r = np.where(np.isnan(r), 0, r)
    r = cut.bulge((.5 * np.median(r, 0) + .5 * r.max(0))[None], a)[0]
    for _ in range(4):
        r = (np.roll(r, 1) + 2 * r + np.roll(r, -1)) / 4
    line = centre + d * (r + .0012)[:, None]
    ways = unit(np.cross(np.roll(line, -1, 0) - np.roll(line, 1, 0), np.cross(run, [0, 0, 1.])))
    ways *= np.sign((ways * d).sum(1).mean())
    prof, v = gear.strap_profile(width, .0045, inside=False)
    m = gear.orient(gear.sweep(line, ways, prof, v, closed=True), centre)
    w.piece('Strap', m, 'trim', across(w, line, len(prof)), strip='strap', layer='strap')
    k = int(np.argmin(np.abs(line[:, 1] - spec.get('buckle_height', 1.235)) + 9 * (line[:, 2] < 0)))
    m = gear.place(gear.buckle(.040, .056, .0036), line[k] + ways[k] * .005, line[(k + 1) % n] - line[k - 1], ways[k])
    w.piece('Strap', m, 'metal', rigid(w))


# ------------------------------------------------------------------------------------------------ hands and feet

def boots(w, spec):
    """top: how high they reach. straps: heights of buckled straps around the shaft."""
    straps, goal, laced, tread = spec.pop('straps', ()), spec.pop('triangles', 1300), spec.pop('laced', False), spec.pop('sole', {})
    for s in 'lr':
        g, info = gear.boot(w.form, s, **spec)
        closed = np.concatenate([g, g[:, :1]], 1)
        u = np.r_[0, np.cumsum(np.linalg.norm(np.diff(closed[8], axis=0), axis=1))]
        v = np.r_[0, np.cumsum(np.linalg.norm(np.diff(closed.mean(1), axis=0), axis=1))]
        uv = np.stack(np.broadcast_arrays(u[None], -v[:, None]), -1)
        inside = np.repeat(closed.mean(1, keepdims=True), closed.shape[1], 1).reshape(-1, 3)
        m = gear.orient(gear.grid_mesh(closed, uv, True), inside)
        rule = w.rules['boot_' + s] = lambda p, s=s: w.field.foot(p, s)
        w.layer('boot_' + s, m['p'], m['t'])
        ids, t, _ = thin_out(m['p'], m['t'], np.zeros(len(m['t'])), dict(rim=np.unique(border(m['t']))), goal)
        w.piece('Boots', {**{k: m[k][ids] for k in ('p', 'n', 'uv')}, 't': t}, 'leather', rule)
        w.piece('Boots', gear.sole(g, info, **tread), 'leather', rule, dark=.35)
        for part, material, dark in gear.laced(g, info) if laced else ():
            w.piece('Boots', part, material, rule, **({'dark': dark} if dark else {}))
        for y in straps:
            row = g[np.argmin(np.abs(g[:info['shaft_rows']].mean(1)[:, 1] - y))]
            b, line, ways = gear.belt(m['p'], m['t'], row.mean(0), y, .020, thick=.0032, n=20)
            w.piece('Boots', b, 'trim', across(w, line, len(b['p']) // 21, rule), strip='strap')
            k = int(np.argmax(ways @ np.array([1. if s == 'l' else -1., 0, .7])))
            b = gear.place(gear.buckle(.020, .027, .0022, True), line[k] + ways[k] * .0034, np.cross([0, 1, 0], ways[k]), ways[k])
            w.piece('Boots', b, 'metal', lambda p, rule=rule: np.repeat(rule(p.mean(0, keepdims=True)), len(p), 0))


def wraps(w, spec):
    """Bandages around the forearms (or the shins, with limb: 'shin'). What is put on later ends under them."""
    shin = spec.get('limb') == 'shin'
    part, first, last, turns = (('calf', 'foot'), .30, .93, 8) if shin else (('lowerarm', 'hand'), .47, .985, 7)
    first, wide = spec.get('start', first), spec.get('width', .030)
    a, b = (w.form.j[k + '_l'] for k in part)
    rim = first - wide / 2 / np.linalg.norm(b - a)
    if shin:
        w.shins = mix(a[1], b[1], rim)
    else:
        w.snug = rim
    for s in 'lr':
        if shin and spec.get('sock', True):                       # a stocking below them: nothing to look through between two turns
            frames = gear.along(w.form, part, s, first - .06, spec.get('end', last), 9)
            m, _ = gear.shell(*w.worn('boot_' + s), frames, np.linspace(0, 2 * np.pi, 19)[:-1], np.full(9, .0008), .0016, .003, closed=True)
            w.piece('ShinWraps', m, 'wrap', lambda p, on='leg_' + s: w.field.near(p, on), dark=.72)
        m = gear.wraps(w.form, *(w.worn('boot_' + s) if shin else w.skin), s, first, spec.get('end', last),
                       spec.get('turns', turns), wide, seed=5, part=part)
        w.piece('ShinWraps' if shin else 'Wraps', m, 'wrap', lambda p, on=('leg_' if shin else 'arm_') + s: w.field.near(p, on),
                layer=('shin_' if shin else 'wrap_') + s)


def mitts(w, spec):
    """Fingerless wraps around the hands."""
    for s in 'lr':
        m, weights = gear.palm(w.body, s)
        w.piece('HandWraps', m, spec.get('material', 'wrap'), lambda p, own=weights: own, layer='mitt_' + s)


def bracers(w, spec):
    """Leather tubes around the forearms, each held by two buckled straps."""
    spec = {'material': 'leather', 'straps': (.24, .74), 'start': .36, **spec}
    material, straps, w.snug = spec.pop('material'), spec.pop('straps'), spec['start']
    for s in 'lr':
        rule = bone('lowerarm_' + s)
        m, g = gear.bracer(w.form, *w.skin, s, **spec)
        w.piece('Bracers', m, material, rule, layer='bracer_' + s)
        w.weights['bracer_' + s] = rule(m['p'])
        axis, out = unit(g[-1].mean(0) - g[0].mean(0)), np.array([1. if s == 'l' else -1., .2, .5])
        for k in straps:
            b, line, ways = gear.belt(m['p'], m['t'], mix(g[0].mean(0), g[-1].mean(0), k), None, .014, thick=.0028, n=20,
                                      axis=axis)
            w.piece('Bracers', b, 'trim', rule, strip='strap')
            i = int(np.argmax(ways @ out))
            b = gear.place(gear.buckle(.015, .020, .0018, True), line[i] + ways[i] * .003, np.cross(axis, ways[i]), ways[i])
            w.piece('Bracers', b, 'metal', rule)


# ------------------------------------------------------------------------------------------------ guards, plates, small things

def plates(w, spec):
    """Plates on the outside of the forearms, each held by two straps. material: dull iron, or that of the guards."""
    material = spec.get('material', 'metal')
    for s in 'lr':
        # only what is on this arm: hips and fingers are near, too
        rule, (p, t) = bone('lowerarm_' + s), w.worn('bracer_' + s, skin=False) if 'bracer_' + s in w.layers else w.worn()
        frames = gear.along(w.form, ('lowerarm', 'hand'), s, spec.get('start', .44), spec.get('end', .90), 7)
        m, g = gear.plate(p, t, frames, spec.get('spread', 52), columns=8, **spec.get('shape', {}))
        for k in (1, 5):
            b, line, ways = gear.belt(p, t, frames[k][0], None, .013, thick=.0026, n=18, axis=frames[k][1])
            w.piece('Plates', b, 'trim', rule, strip='strap')
        w.piece('Plates', m, material, rule, layer='plate_' + s)
        for k, c in ((1, 1), (1, -2), (5, 1), (5, -2)):
            at, out = g[k, c], unit(g[k, c] - frames[k][0])
            w.piece('Plates', gear.place(gear.rivet(.0034, .0020, 6), at + out * .0004, frames[k][1], out), 'metal', rule)


def guard(w, spec):
    """A shoulder guard of overlapping plates. material: leather or lacquer ('guard'); rims: a metal bead along each lower
    edge."""
    side, material, rims = spec.pop('side', 'l'), spec.pop('material', 'leather'), spec.pop('rims', False)
    a = w.form.j['upperarm_' + side]
    for k, (m, g) in enumerate(gear.lames(w.form, *w.worn(), side, **spec)):
        rule = rigid(w)
        middle = g[len(g) // 2, g.shape[1] // 2]
        fixed = lambda p, rule=rule, middle=middle: np.repeat(rule(middle[None]), len(p), 0)
        w.piece('ShoulderGuard', m, material, fixed, layer=f"guard_{'r' if side == 'r' else ''}{k}")
        out = unit(g[-1] - mix(a, g[-1].mean(0), .5))
        if rims:
            bead = gear.tube(g[-1] - unit(g[-1] - g[-2]) * .001, .0026, 5, ups=out)
            w.piece('ShoulderGuard', bead, 'metal', fixed)
        for c in (1, g.shape[1] // 2, -2):
            at = mix(g[-1, c], g[-2, c], .55)
            stud = gear.place(gear.rivet(.0050, .0026, 7), at + out[c] * .0002, g[-1, c] - g[-2, c], out[c])
            w.piece('ShoulderGuard', stud, 'metal', fixed)


def pouches(w, spec):
    """Small bags on the belt. at: their places as angles from the front to the left, in degrees."""
    for turn in spec.get('at', (118,)):
        a = np.radians(turn)
        out, y = np.array([np.sin(a), 0, np.cos(a)]), WAIST[0] + .012
        c = AXIS * [1, 0, 1] + np.c_[np.zeros(5), np.linspace(y, y - .09, 5), np.zeros(5)]
        r = np.nanmax(rays(*w.worn(), c, out, .4, last=True)[0])
        bag, flap, stud = gear.pouch(spec.get('size', (.080, .092, .028)))
        origin, x = c[0] + out * (r + .001), np.cross([0, 1, 0], out)
        head = gear.rivet(.0048, .0026)
        for m, material in ((bag, 'leather'), (flap, 'leather'), ({**head, 'p': head['p'] + stud}, 'metal')):
            w.piece('Pouches', gear.place(m, origin, x, out), material, girth(w), **({'dark': .8} if m is bag else {}))


def pockets(w, spec):
    """Flat cargo pockets with a flap on the outside of the thighs. They are sewn on: every point goes with the cloth below it."""
    high, tall, wide = spec.get('top', .775), spec.get('tall', .150), spec.get('spread', 33)
    for s in spec.get('sides', 'lr'):
        for m, material, base in gear.cargo(w.form, *w.worn(), s, high, tall, wide, spec.get('deep', .013)):
            w.piece('Pockets', m, material, lambda p, base=base: w.grip(base, ('trousers',)))


def pendant(w, spec):
    """An amulet on two cords, hanging from the belt."""
    a = np.radians(spec.get('at', -32))
    out = np.array([np.sin(a), 0, np.cos(a)])
    top, long = mix(*WAIST, .2), spec.get('long', .115)
    y = np.linspace(top, top - long, 6)
    c = AXIS * [1, 0, 1] + np.c_[0 * y, y, 0 * y]
    r = rays(*w.worn(), c, out, .4, last=True)[0]
    line = c + out * (np.maximum.accumulate(np.where(np.isnan(r), 0, r)) + .005)[:, None]
    x = np.cross([0, 1, 0], out)
    hang = lambda p: np.repeat(w.field.hanging(line[-1:]), len(p), 0)
    for shift in (-.0035, .0035):
        cord = gear.tube(line + x * shift * np.linspace(1, .4, 6)[:, None], .0014, 4, ups=out)
        w.piece('Pendant', cord, 'trim', hang, strip='strap')
    w.piece('Pendant', gear.place(gear.medallion(spec.get('radius', .018)), line[-1] + out * .001, x, out), 'metal', hang)


WEAR = {f.__name__: f for f in (boots, trousers, tunic, shirt, coat, skirt, hood, sash, belt, strap, wraps, mitts, bracers, plates,
                                guard, pouches, pockets, pendant,
                                armour.cuirass, armour.tassets, armour.greaves, armour.sode, armour.kote,
                                more.band, more.beads, more.armband, more.vest)}
