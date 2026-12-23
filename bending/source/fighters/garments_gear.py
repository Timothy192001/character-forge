"""Leather, straps, wraps and metal: everything that is shaped rather than draped (numpy).

Each function returns meshes as dicts: p (points in the design pose), t (triangles), uv (metres, or places on a trim sheet), and
what they are made of. Edges are real: bands have a thickness and rounded rims.
"""
import numpy as np

from garments_cloth import border, rays, thin_out
from garments_cut import N, bulge, curve, mix, smooth01, unit
from garments_tailor import clip, finish_edges
from parts import vertex_normals

FLOOR = -.00953                                                   # where the soles stand, see rig.SOLE


def grid_mesh(g, uv, closed=False, flip=False):
    """(rows, columns, 3) and uv of the same shape -> points, triangles, uv. closed: the last column meets the first (repeat
    it)."""
    nr, nc = g.shape[:2]
    i = np.arange(nr * nc).reshape(nr, nc)
    q = np.stack([i[:-1, :-1], i[:-1, 1:], i[1:, 1:], i[1:, :-1]], -1).reshape(-1, 4)
    q = q[:, ::-1] if flip else q
    t = np.r_[q[:, [0, 1, 2]], q[:, [0, 2, 3]]]
    p = g.reshape(-1, 3)
    n = vertex_normals(p, t)
    if closed:                                                    # one smooth normal on both sides of the uv seam
        a, b = i[:, 0], i[:, -1]
        n[a] = n[b] = unit(n[a] + n[b])
    return dict(p=p, t=t, uv=uv.reshape(-1, 2), n=n)


def join(meshes):
    k, out = 0, {'p': [], 't': [], 'uv': [], 'n': []}
    for m in meshes:
        out['p'].append(m['p']), out['uv'].append(m['uv']), out['n'].append(m['n']), out['t'].append(m['t'] + k)
        k += len(m['p'])
    return {a: np.concatenate(b) for a, b in out.items()}


def sweep(path, ups, profile, uv_across, closed=False, scale=None, length0=0., stretch=1.):
    """A band along a line. path (n, 3), ups (n, 3): the way out of the body. profile (m, 2): (across, out) in metres, running so
    that the outside is on its left. uv: u along the band in metres, v = uv_across (m,). closed: a ring, whose first point is not
    repeated."""
    p = np.concatenate([path, path[:1]]) if closed else path
    up = np.concatenate([ups, ups[:1]]) if closed else ups
    if closed:
        way = np.roll(path, -1, 0) - np.roll(path, 1, 0)
        way = np.concatenate([way, way[:1]])
    else:
        way = np.gradient(p, axis=0)
    way = unit(way)
    up = unit(up - way * (up * way).sum(1, keepdims=True))
    side = np.cross(up, way)
    s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))] * stretch + length0
    k = np.ones(len(p)) if scale is None else np.r_[scale, scale[:1]] if closed else scale
    g = p[None] + side[None] * (profile[:, 0, None, None] * k[None, :, None]) + up[None] * profile[:, 1, None, None]
    uv = np.stack([np.broadcast_to(s, g.shape[:2]), np.broadcast_to(np.asarray(uv_across)[:, None], g.shape[:2])], -1)
    return grid_mesh(g, uv, closed)


def strap_profile(width, thick, crown=.0008, lip=.0022, inside=True):
    """Cross-section of a leather strap, from its lower to its upper edge over the outside: rounded edges, slightly domed. Returns
    the profile and where each point lies across the strap (0 .. 1)."""
    w = width / 2
    pts = [(-w + .001, 0), (-w - .0004, thick * .45), (-w + lip * .55, thick * .96), (-w * .45, thick + crown),
           (w * .45, thick + crown), (w - lip * .55, thick * .96), (w + .0004, thick * .45), (w - .001, 0)]
    p = np.array(pts if inside else pts[1:-1])
    return p, np.clip((p[:, 0] + w) / width, 0, 1)


# ------------------------------------------------------------------------------------------------ boots

def boot(form, side, top=.405, leather=.0055, columns=32, shaft_rows=20, heel_rows=10, foot_rows=10, slack=.004, mouth=.010,
         toe=.012):
    """The upper of a boot as rings from below the knee down the shaft, fanning around the heel, to the round toe cap: (rows,
    columns, 3). Column 0 runs down the back, under the heel and along the sole. slack: looseness of the shaft, mouth: extra width
    at its top."""
    j = form.j
    ankle, ball, knee = j['foot_' + side], j['ball_' + side], j['calf_' + side]
    sg = 1 if side == 'l' else -1
    foot = form.p[form.body.regions['foot'] & (form.p[:, 0] * sg > 0)]
    ahead = unit((ball - ankle) * [1, 0, 1])
    across = np.cross([0, 1, 0], ahead)
    f = (foot - ankle) @ ahead
    tip, base = f.max(), ankle * [1, 0, 1]
    drift = np.median(((foot - ankle) @ across)[f > tip * .75])
    leg = lambda y: mix(ankle, knee, (y - ankle[1]) / (knee[1] - ankle[1]))
    crease = base + ahead * .052 + [0, .108, 0]                   # the bend of the instep: every plane of the fan goes through it
    planes = [(leg(y), np.array([0, -1., 0]), -ahead) for y in np.linspace(top, crease[1] + .016, shaft_rows)]
    for a in np.radians(np.linspace(6, 90, heel_rows)):
        inward = -ahead * np.cos(a) - np.array([0, np.sin(a), 0])
        side_shift = across * drift * .15 * np.sin(a)
        planes.append((crease + inward * mix(.062, .050, a / (np.pi / 2)) + side_shift,
                       ahead * np.sin(a) - np.array([0, np.cos(a), 0]), inward))
    for t in np.linspace(0, 1, foot_rows + 1)[1:]:
        planes.append((base + ahead * mix(.052, tip - .012, t) + across * drift * mix(.15, 1, t) +
                       [0, mix(.050, .021, t ** .6), 0], ahead, np.array([0, -1., 0])))
    ang = np.linspace(0, 2 * np.pi, columns, endpoint=False)
    n0 = shaft_rows
    r, d = map(np.array, zip(*[form.ring(p, w, e, columns, 'leg_' + side, i >= n0, .17) for i, (p, w, e) in enumerate(planes)]))
    mid = np.array([p for p, _, _ in planes])
    r[n0:] = bulge(np.minimum(r[n0:], .16), ang)                  # leather spans the toes and the hollow of the foot
    for _ in range(3):
        r[1:-1] = (r[:-2] + 2 * r[1:-1] + r[2:]) / 4
        r = (np.roll(r, 1, 1) + 2 * r + np.roll(r, -1, 1)) / 4
    k = np.arange(len(r)) - n0 - heel_rows + 3                    # shoes have upright walls: boxy below the widest place
    for i in np.where(k > 0)[0]:
        deep = max(mid[i, 1] - FLOOR - .012, .012)
        wide = np.where(np.sin(ang) > 0, r[i, columns // 4], r[i, 3 * columns // 4]) * .98
        box = ((np.abs(np.sin(ang)) / wide) ** 5 + (np.abs(np.cos(ang)) / deep) ** 5) ** -.2
        r[i] = np.where(np.cos(ang) > 0, np.maximum(r[i], mix(r[i], box, min(1, k[i] / 3))), r[i])
    y = mid[:, 1]
    loose = slack * smooth01((y - .15) / .10) + mouth * smooth01((y - top + .10) / .10)
    r = r + leather + loose[:, None] * (np.arange(len(r)) < n0)[:, None]
    g = mid[:, None] + d * r[..., None]
    way, last = ahead, g[-1]
    high = np.clip((.040 - last[:, 1].max()), 0, .02)             # room above the toes
    g[-foot_rows:, :, 1] += (np.linspace(0, 1, foot_rows)[:, None] * high) * np.clip((g[-foot_rows:, :, 1] - .012) / .02, 0, 1)
    c = mid[-1] * [1, 0, 1] + [0, .016, 0]
    cap = [c + (g[-1] - c) * np.sqrt(1 - q ** 2) + way * (toe + .010) * q for q in (.40, .70, .90, .985)]
    g = np.concatenate([g, cap])
    for _ in range(4):                                            # keep the thickness of the leather everywhere, and no dents
        q = form.space.push(g.reshape(-1, 3), leather, 3).reshape(g.shape)
        q[n0:-1] = (q[n0 - 1:-2] + 2 * q[n0:-1] + q[n0 + 1:]) / 4
        g = (np.roll(q, 1, 1) + 2 * q + np.roll(q, -1, 1)) / 4
    g = form.space.push(g.reshape(-1, 3), leather, 6).reshape(g.shape)
    low = FLOOR + .0120
    g[..., 1] = np.maximum(g[..., 1], low)                        # flat on the sole
    return g, dict(shaft_rows=n0, ahead=ahead, ankle=ankle, side=side, crease=crease)


def sole(g, info, thick=.0135, lip=.003, columns=30, lugs=0.):
    """The sole: the outline of the boot from above, a little wider, with a welt and a rounded edge."""
    p = g[info['shaft_rows']:].reshape(-1, 3)
    p = p[p[:, 1] < .045]
    c = np.array([(p[:, 0].max() + p[:, 0].min()) / 2, 0, (p[:, 2].max() + p[:, 2].min()) / 2])
    f, s = info['ahead'], np.cross([0, 1, 0], info['ahead'])
    q = np.c_[(p - c) @ f, (p - c) @ s]
    a = np.linspace(0, 2 * np.pi, columns, endpoint=False)
    long, wide = np.ptp(q[:, 0]) / 2, np.ptp(q[:, 1]) / 2
    a = np.arctan2(np.sin(a) * wide, np.cos(a) * long)            # closer together at the toe and the heel
    off = (np.arctan2(q[:, 1], q[:, 0]) - a[:, None] + np.pi) % (2 * np.pi) - np.pi
    r = (np.where(np.abs(off) < .11, np.linalg.norm(q, axis=1) * np.cos(off), .03)).max(1)
    for _ in range(2):
        r = (np.roll(r, 1) + 2 * r + np.roll(r, -1)) / 4
    ring = lambda grow, y: c * [1, 0, 1] + (f * np.cos(a)[:, None] + s * np.sin(a)[:, None]) * (r + grow)[:, None] + [0, y, 0]
    m = np.array([ring(-.012, FLOOR + thick + .001), ring(lip * .7, FLOOR + thick + .001), ring(lip, FLOOR + thick - .003),
                  ring(lip * .8, FLOOR + .003), ring(0, FLOOR), ring(-r * .55, FLOOR), ring(-r * .999, FLOOR)])
    if lugs:                                                      # a tread: every other place of the edge is set back
        m[3:5] -= (unit((m[3:5] - c) * [1, 0, 1])) * lugs * (np.arange(columns) % 2)[None, :, None]
    m = np.concatenate([m, m[:, :1]], 1)
    u = np.r_[0, np.cumsum(np.linalg.norm(np.diff(m[1], axis=0), axis=1))]
    v = np.r_[0, np.cumsum(np.linalg.norm(np.diff(m[:, 0], axis=0), axis=1))]
    out = grid_mesh(m, np.stack(np.broadcast_arrays(u[None], v[:, None]), -1), True, flip=True)
    if (out['n'][out['p'][:, 1] < FLOOR + .0005][:, 1] > 0).any():
        out = grid_mesh(m, np.stack(np.broadcast_arrays(u[None], v[:, None]), -1), True)
    return out


def laced(g, info, pairs=7):
    """What makes a combat boot of a plain one: a padded rim, two facings down the front with eyelets, laces crossed between them, and
    a stitched cap over the toes. Returns [(mesh, material, how dark or None)]."""
    n0, columns = info['shaft_rows'], g.shape[1]
    centre = np.repeat(g.mean(1, keepdims=True), columns, 1)
    way = unit(g - centre)
    front, out = columns // 2, []
    rim = g[0] + way[0] * .001
    out.append((tube(np.array([.45 * rim[i - 1] + .55 * rim[i] for i in range(columns)]), .0055, 7, True, ups=way[0]), 'leather', .8))
    last = n0 + 6                                                 # the facings end on the instep
    rows = np.arange(1, last)
    for sg in (1, -1):
        k = front + sg * np.arange(2, 5)
        band = g[rows][:, k] + way[rows][:, k] * .0024
        out.append((sheet(band, centre[rows][:, k], .0022, .003), 'leather', .62))
    line = lambda sg, r: g[r, front + sg * 2] * .55 + g[r, front + sg * 3] * .45 + way[r, front + sg * 2] * .0034
    at = np.round(np.linspace(1, last - 2, pairs + 1)).astype(int)
    for i, r in enumerate(at):
        for sg in (1, -1):
            up = unit(way[r, front + sg * 2] + way[r, front + sg * 3])
            out.append((place(rivet(.0036, .0016, 6), line(sg, r), g[r - 1, front] - g[r + 1, front], up), 'metal', None))
            if i + 1 < len(at):
                a, b = line(sg, r), line(-sg, at[i + 1])
                mid = mix(a, b, .5)
                r_ = (r + at[i + 1]) // 2
                lift = max(0, (g[r_, front] - mid) @ way[r_, front]) + .0030 + .0012 * (sg > 0)
                path = curve([a, mix(a, b, .25) + way[r_, front] * lift * .75, mid + way[r_, front] * lift,
                              mix(a, b, .75) + way[r_, front] * lift * .75, b], 7)
                out.append((tube(path, .0017, 4, ups=way[r_, front]), 'leather', .30))
    toe = np.arange(len(g) - 7, len(g))
    k = np.arange(5, columns - 4)
    cap = g[toe][:, k] + unit(g[toe][:, k] - mix(g[-8].mean(0), g[-1].mean(0), .3)) * .0018
    cap[..., 1] = np.maximum(cap[..., 1], FLOOR + .0125)
    out.append((sheet(cap, np.broadcast_to(mix(g[-8].mean(0), g[-1].mean(0), .3), cap.shape), .0018, .002), 'leather', .72))
    return out


# ------------------------------------------------------------------------------------------------ bands on top of the clothes

def orient(m, centre):
    """Turn a mesh inside out if it looks toward `centre` (one point, or one per point of the mesh)."""
    if ((m['p'] - centre) * m['n']).sum(1).mean() < 0:
        return {**m, 't': m['t'][:, ::-1], 'n': -m['n']}
    return m


def sash(points, tris, centre, low, high, columns=52, seed=3, thick=.004, deep=.0042):
    """A long cloth wound around the waist: rolls that run slightly askew, one over the other."""
    r = np.random.default_rng(seed)
    rows = 13
    v = np.linspace(0, 1, rows)
    rr = np.array([around(points, tris, centre * [1, 0, 1] + [0, y, 0], [0, 1, 0], [0, 0, 1], columns)[0]
                   for y in mix(low, high, v)])
    _, d, a = around(points, tris, centre * [1, 0, 1] + [0, low, 0], [0, 1, 0], [0, 0, 1], columns)
    base = np.maximum(bulge(rr, a), 0)
    base = .35 * base + .65 * base.max(0)
    for _ in range(3):
        base = (np.roll(base, 1, 1) + 2 * base + np.roll(base, -1, 1)) / 4
    lean = .10 * np.sin(a + r.uniform(0, 6)) + .06 * np.sin(2 * a + r.uniform(0, 6)) + .03 * np.sin(5 * a + r.uniform(0, 6))
    x = (v[:, None] * 3.4 + lean[None] * 3.4 + .2) % 1            # each roll swells quickly and thins out toward the next one
    roll = np.sin(np.pi * np.clip(x / .30, 0, 1) / 2) * (1 - .75 * smooth01((x - .35) / .65))
    edge = np.sqrt(np.clip(1 - np.abs(2 * v - 1) ** 6, 0, 1))[:, None]
    g_r = base + thick + deep * roll * edge - .010 * (1 - edge)
    y = mix(low, high, v)[:, None] + .003 * np.sin(2 * a + 1)[None] * (2 * v[:, None] - 1)
    g = centre * [1, 0, 1] + d[None] * g_r[..., None] + np.array([0, 1, 0]) * y[..., None]
    g = np.concatenate([g, g[:, :1]], 1)
    u = np.r_[0, np.cumsum(np.linalg.norm(np.diff(g[rows // 2], axis=0), axis=1))]
    w = np.r_[0, np.cumsum(np.linalg.norm(np.diff(g.mean(1), axis=0), axis=1) + .002)]
    return orient(grid_mesh(g, np.stack(np.broadcast_arrays(w[:, None], u[None]), -1), True), centre)


def belt(points, tris, centre, y, width, thick=.0045, n=60, gap=.001, axis=(0, 1., 0)):
    """A leather belt pulled tight around the body (at height y) or a limb (at `centre`, across its axis). Returns the mesh, its
    middle line and the ways out."""
    centre = np.asarray(centre, float) if y is None else centre * [1, 0, 1] + [0, y, 0]
    line, ways = girdle(points, tris, centre, axis, [0, 0, 1], width, gap, n)
    prof, v = strap_profile(width, thick, inside=False)
    return orient(sweep(line, ways, prof, v, closed=True), centre), line, ways


def wraps(form, points, tris, side, start, end, turns, width=.030, thick=.0016, columns=18, seed=0, gap=.0070,
          part=('lowerarm', 'hand')):
    """A bandage wound around a limb from `start` to `end` (shares of the bone), every turn over the edge of the one before."""
    r = np.random.default_rng(seed + (side == 'r'))
    a, b = form.j[f'{part[0]}_{side}'], form.j[f'{part[1]}_{side}']
    axis = unit(b - a)
    ref = unit(np.cross(axis, [0, 0, 1.]))
    n = turns * columns + 1
    ang = np.linspace(0, 2 * np.pi * turns, n)
    s = mix(start, end, np.linspace(0, 1, n)) + np.interp(ang / 2 / np.pi, np.arange(turns + 2),
                                                          r.uniform(-.012, .012, turns + 2))
    d = np.cos(ang)[:, None] * ref + np.sin(ang)[:, None] * np.cross(axis, ref)
    centre = mix(a, b, s[:, None])
    rad, _ = rays(points, tris, centre, d, .12, last=True)
    rad = np.where(np.isnan(rad), np.nanmedian(rad), rad)
    for _ in range(6):
        rad[1:-1] = np.maximum((rad[:-2] + rad[2:]) / 2, rad[1:-1] * .6 + (rad[:-2] + rad[2:]) * .2)
    lift = np.interp(ang / 2 / np.pi, np.arange(turns + 2), r.uniform(0, .0014, turns + 2))
    mid = centre + d * (rad + gap + lift)[:, None]
    k = width / 2
    across = np.array([-k, -k - .0002, -k * .2, k])               # the loose edge lies outside, the other one below the next turn
    out = np.array([0, thick * 1.6, thick * 1.35, 0])
    g = mid[None] + axis * across[:, None, None] + d[None] * out[:, None, None]
    u = np.r_[0, np.cumsum(np.linalg.norm(np.diff(mid, axis=0), axis=1))]
    uv = np.stack(np.broadcast_arrays(u[None], (across + k)[:, None]), -1)
    return orient(grid_mesh(g, uv), np.repeat(centre[None], 4, 0).reshape(-1, 3))


def around(points, tris, centre, axis, ref, n, reach=.27):
    """A line around a limb or the waist, on the outermost surface: points and the way out."""
    axis = unit(np.asarray(axis, float))
    ref = unit(np.asarray(ref, float) - axis * (axis @ ref))
    a = np.linspace(0, 2 * np.pi, n, endpoint=False)
    d = np.cos(a)[:, None] * ref + np.sin(a)[:, None] * np.cross(axis, ref)
    r, _ = rays(points, tris, centre, d, reach, last=True)
    ok = ~np.isnan(r)
    r = np.interp(a, np.r_[a[ok] - 2 * np.pi, a[ok], a[ok] + 2 * np.pi], np.r_[r[ok], r[ok], r[ok]])
    return r, d, a


def girdle(points, tris, centre, axis, ref, height, gap, n=64, taut=1., soft=2):
    """The line of a tight belt around whatever is worn: (n, 3) points and (n, 3) outward directions. height: how tall the belt
    is."""
    axis = unit(np.asarray(axis, float))
    rr = []
    for h in np.linspace(-.5, .5, 5) * height * .9:
        r, d, a = around(points, tris, centre + axis * h, axis, ref, n)
        rr.append(r)
    r = np.max(rr, 0)
    r = mix(r, bulge(r[None], a)[0], taut)
    for _ in range(soft):
        r = (np.roll(r, 1) + 2 * r + np.roll(r, -1)) / 4
    line = centre + d * (r + gap)[:, None]
    way = np.roll(line, -1, 0) - np.roll(line, 1, 0)
    return line, unit(np.cross(way, axis))


def shell(points, tris, frames, angles, lift, thick=.003, tuck=.007, reach=.2, closed=False, dip=None):
    """A stiff sheet bent around a limb, over whatever is worn. frames: (centre, axis, way out) of every row; angles: its columns,
    turning around the axis from the way out; lift (rows,) or (rows, columns): how far it stands off; dip (columns,): moves the columns along the
    axis. Returns the mesh and the grid of its outside."""
    way = np.array([np.cos(angles)[:, None] * o + np.sin(angles)[:, None] * np.cross(a, o) for _, a, o in frames])
    centre, axis = np.array([f[0] for f in frames]), np.array([f[1] for f in frames])
    r, _ = rays(points, tris, centre[:, None], way, reach, last=True)
    for row in r:
        ok = ~np.isnan(row)
        row[:] = np.interp(angles, angles[ok], row[ok]) if ok.any() else np.nan
    r = np.where(np.isnan(r), np.nanmedian(r), r)
    r = bulge(r, angles)
    for _ in range(12):                                           # stiff: it spans hollows along the limb as well
        r[1:-1] = np.maximum(r[1:-1], (r[:-2] + r[2:]) / 2)
        r[:, 1:-1] = (r[:, :-2] + 6 * r[:, 1:-1] + r[:, 2:]) / 8
        if closed:
            r[:, [0, -1]] = (r[:, [0, -1]] * 6 + r[:, [-1, -2]] + r[:, [1, 0]]) / 8
    g = centre[:, None] + way * (r + thick + np.reshape(lift, (len(frames), -1)))[..., None]
    if dip is not None:
        g = g + axis[:, None] * dip[None, :, None]
    if closed:
        g = np.concatenate([g, g[:, :1]], 1)
    return sheet(g, np.repeat(centre[:, None], g.shape[1], 1), thick, tuck, closed), g


def sheet(g, centre, thick, tuck, closed=False):
    """A grid (rows, columns, 3) as a stiff sheet with rounded edges; its outside looks away from `centre` (the same shape)."""
    u = np.r_[0, np.cumsum(np.linalg.norm(np.diff(g[len(g) // 2], axis=0), axis=1))]
    v = np.r_[0, np.cumsum(np.linalg.norm(np.diff(g.mean(1), axis=0), axis=1))]
    m = orient(grid_mesh(g, np.stack(np.broadcast_arrays(u[None], v[:, None]), -1), closed), centre.reshape(-1, 3))
    i = np.arange(g.shape[0] * g.shape[1]).reshape(g.shape[:2])
    if closed:
        i[:, -1] = i[:, 0]
    m = finish_edges({**m, 'id': i.ravel()}, None, thick, tuck)
    m.pop('id')
    return m


def along(form, part, side, start, end, rows, out=None):
    """Frames down a limb, for `shell`: from `start` to `end` (shares of the bone). out: which way column 0 looks, the outside by
    default."""
    a, b = form.j[f'{part[0]}_{side}'], form.j[f'{part[1]}_{side}']
    axis = unit(b - a)
    out = np.array([1. if side == 'l' else -1., .25, 0]) if out is None else np.asarray(out, float)
    out = unit(out - axis * (axis @ out))
    return [(mix(a, b, s), axis, out) for s in (np.linspace(start, end, rows) if np.isscalar(start) else start)]


def bracer(form, points, tris, side, start=.36, end=.95, gap=.0075, thick=.003, bead=.0022, columns=18):
    """A tube of stiff leather around the forearm with thicker rims, a little wider at both ends."""
    k = np.array([0, .025, .05, .075, .28, .52, .76, .925, .95, .975, 1.])
    rims = np.interp(k, [0, .03, .062, .12, .88, .938, .97, 1], [bead * .8, bead, 0, 0, 0, 0, bead, bead * .8])
    lift = gap + rims + .0025 * np.abs(2 * k - 1) ** 6
    turn = np.linspace(0, 2 * np.pi, columns, endpoint=False)
    return shell(points, tris, along(form, ('lowerarm', 'hand'), side, mix(start, end, k), None, 0), turn, lift, thick, reach=.12,
                 closed=True)


def plate(points, tris, frames, spread, lift=.002, thick=.0028, columns=9, taper=.75, dish=.0012):
    """A curved metal plate on a limb, narrower toward its ends, with a raised rim."""
    a = np.radians(np.linspace(-spread, spread, columns))
    m, g = shell(points, tris, frames, a, np.full(len(frames), lift), thick)
    t = np.linspace(-1, 1, len(g))
    mid = g[:, columns // 2]
    g = mid[:, None] + (g - mid[:, None]) * mix(taper, 1, 1 - np.abs(t) ** 3)[:, None, None]
    out = np.array([f[2] for f in frames])
    rim = np.maximum(np.abs(np.linspace(-1, 1, columns))[None], np.abs(t)[:, None])
    g = g + out[:, None] * (dish * smooth01((rim - .72) / .2))[..., None]
    return sheet(g, np.repeat(np.array([f[0] for f in frames])[:, None], columns, 1), thick, .006), g


def lames(form, points, tris, side, count=3, start=-.052, long=.064, lap=.016, spread=76, gap=.004, thick=.0036, columns=13,
          rows=5, dip=.016, flare=.004, back=None, step=.0016, room=0.):
    """A shoulder guard: curved plates over the shoulder and down the arm, each lying over the next one. back: how far they reach
    behind, if not as far as in front (a roll goes over that spot);
    step: air between two plates; room: more air in front. Top plate first: [(mesh, grid)]."""
    a, sg = form.j['upperarm_' + side], 1. if side == 'l' else -1.
    down, level = unit(form.j['lowerarm_' + side] - a), unit(np.array([sg, -.12, 0]))
    behind, out = spread if back is None else back, []
    turn = np.radians(np.linspace(-behind, spread, columns) if side == 'l' else np.linspace(-spread, behind, columns))
    for i in range(count):
        s = start + i * (long - lap) + np.linspace(0, long, rows)
        frames = []
        for x in s:
            axis = unit(mix(level, down, smooth01((x + .05) / .13)))
            frames.append((a + (level if x < 0 else down) * x, axis, unit(np.array([0, 1., 0]) - axis * axis[1])))
        t = np.linspace(0, 1, rows)
        lift = gap + (count - 1 - i) * (thick + step) + flare * t ** 2
        if room:
            lift = lift[:, None] + room * smooth01(np.degrees(turn if side == 'l' else -turn) / 40)
        out.append(shell(points, tris, frames, turn, lift, thick, reach=.24, dip=-dip * np.abs(np.linspace(-1, 1, columns)) ** 2.2))
    return out


def pouch(size=(.082, .098, .030), columns=11, rows=8):
    """A small leather bag with a flap, hanging from y = 0: x along the belt, y up, z out. Returns the bag, the flap and where its
    stud sits."""
    w, h, d = size
    a = np.linspace(0, np.pi, columns)
    t = np.linspace(0, 1, rows)[:, None]
    wide, deep = w / 2 * (.92 + .10 * np.sin(np.pi * t ** 1.4)), d * (.62 + .40 * np.sin(np.pi * np.clip(t * .86 + .06, 0, 1)))
    shut = np.sqrt(np.clip(1 - np.clip((t - .80) / .2, 0, 1) ** 2, 0, 1)) * .8 + .2
    x = wide * np.sign(np.cos(a)) * np.abs(np.cos(a)) ** .55 * mix(1, shut, .25)
    g = np.stack([x, np.broadcast_to(-h * t, x.shape), deep * np.sin(a) ** .55 * shut], -1)
    g = np.concatenate([g, (g[-1:] * [1, 1, 0]) + [0, 0, .002]])
    bag = orient(grid_mesh(g, np.stack([g[..., 0] + g[..., 2] * np.sign(g[..., 0]), g[..., 1]], -1)), np.array([0, -h / 2, 0]))
    k = np.linspace(-1, 1, 9)
    path = np.array([[-.004, .004], [.004, d * .45], [-.002, d * .80], [-.20 * h, d * 1.10], [-.42 * h, d * 1.18],
                     [-.55 * h, d * 1.17]])
    path = curve(np.c_[path, 0 * path[:, 0]], 9)[:, :2]
    s = np.linspace(0, 1, len(path))[:, None]
    f = np.stack([k * w / 2 * (1.06 - .10 * s ** 3), path[:, :1] - .10 * h * s ** 2 * (1 - np.abs(k) ** 2.2) * 1.,
                  path[:, 1:] * (1 - .30 * np.abs(k) ** 5)], -1)
    return bag, sheet(f, np.broadcast_to([0, -h / 2, 0], f.shape), .0026, .005), np.array([0, f[-2, 4, 1] + .004, f[-2, 4, 2]])


def cargo(form, points, tris, side, top, tall, spread, deep, columns=11, rows=9):
    """A flat pocket on the outside of the thigh, over whatever is worn: [(mesh, material, the places on the cloth it is sewn to)]."""
    a, b = form.j['thigh_' + side], form.j['calf_' + side]
    share = lambda y: (a[1] - y) / (a[1] - b[1])
    out = []

    def cloth(y0, y1, wide, rows):
        """The surface below it: a grid from y0 down to y1, and the way out."""
        frames = along(form, ('thigh', 'calf'), side, share(y0), share(y1), rows, [1. if side == 'l' else -1., 0, -.12])
        turn = np.radians(np.linspace(-wide, wide, columns))
        _, g = shell(points, tris, frames, turn, np.zeros(rows), 0.)
        return g, unit(g - np.array([f[0] for f in frames])[:, None])

    edge = lambda n: np.clip((1 - np.abs(np.linspace(-1, 1, n))) / .16, 0, 1) ** .5
    g, way = cloth(top - .022, top - tall, spread, rows)
    puff = edge(columns)[None] * np.clip((1 - np.linspace(0, 1, rows)) / .10, 0, 1)[:, None] ** .5
    puff = puff * (1 + .18 * np.sin(np.linspace(0, np.pi, rows))[:, None])
    bag = g + way * (.0008 + deep * puff)[..., None]
    mid = np.repeat((g - way * .05), 1, 0)
    out.append((sheet(bag, mid, .002, .0), 'under', g))
    g, way = cloth(top, top - .062, spread + 3, 5)
    flap = g + way * (.003 + (deep + .0022) * edge(columns)[None] * np.array([.10, .75, 1.08, 1.12, 1.10])[:, None])[..., None]
    out.append((sheet(flap, g - way * .05, .0024, .003), 'under', g))
    for c in (2, -3):
        at, w = flap[-1, c] * .75 + flap[-2, c] * .25, way[-1, c]
        out.append((place(rivet(.0052, .0024, 8), at + w * .0004, [0, 1., 0], w), 'metal', g[-1:, c]))
    out = [(m, k, near_of(m['p'], g_.reshape(-1, 3))) for m, k, g_ in out]
    return out


def near_of(p, base):
    """For every point the nearest of the places `base`."""
    return base[np.linalg.norm(p[:, None] - base[None], axis=2).argmin(1)]


def blob(size, sides=10, rows=7):
    """A soft knot: a rounded lump around the origin."""
    a, b = np.linspace(0, 2 * np.pi, sides + 1), np.linspace(-np.pi / 2, np.pi / 2, rows)[:, None]
    soft = lambda q: np.sign(q) * np.abs(q) ** .75
    g = np.stack([soft(np.cos(b)) * soft(np.cos(a)), soft(np.cos(b)) * soft(np.sin(a)),
                  np.broadcast_to(np.sin(b), (rows, sides + 1))], -1)
    g = g[..., [0, 2, 1]] * np.asarray(size) / 2 * (1 + .06 * np.sin(5 * a + 4 * b))[..., None]
    return orient(grid_mesh(g, np.stack(np.broadcast_arrays(a * size[0] / 2, b * size[1] / 2), -1), True), np.zeros(3))


def medallion(radius=.017, thick=.0045, sides=16):
    """A small round amulet: a raised rim around a domed middle; it hangs from the origin, z out."""
    a = np.linspace(0, 2 * np.pi, sides + 1)
    ring = [(.92, 0), (1, thick * .5), (.94, thick), (.80, thick), (.72, thick * .55), (.40, thick * .95), (.001, thick * 1.2)]
    g = np.array([np.c_[np.cos(a) * radius * r, np.sin(a) * radius * r - radius, np.full(sides + 1, z)] for r, z in ring])
    return orient(grid_mesh(g, g[..., :2].copy(), True), np.array([0, -radius, -.02]))


def palm(body, side, lift=.0028, goal=260):
    """Fingerless hand wraps: a copy of the skin of the palm and the back of the hand, just above it, with that skin's weights."""
    j = {b: body.design_world[N[f'{b}_{side}'], :3, 3] for b in ('hand', 'thumb_01', 'thumb_02', 'index_01', 'middle_01',
                                                                 'ring_01', 'pinky_01')}
    p = body.design + body.design_normals * lift
    axis = unit(j['middle_01'] - j['hand'])
    spread = unit(j['pinky_01'] - j['index_01'])
    s = (p - j['hand']) @ axis
    knuckles = np.interp((p - j['index_01']) @ spread, [(j[b] - j['index_01']) @ spread
                                                        for b in ('index_01', 'middle_01', 'ring_01', 'pinky_01')],
                         [(j[b] - j['hand']) @ axis for b in ('index_01', 'middle_01', 'ring_01', 'pinky_01')])
    thumb = unit(j['thumb_02'] - j['thumb_01'])
    digit = body.full_weights[:, [N[b] for b in N if b.startswith('thumb') and b.endswith('_' + side)]].sum(1)
    left = .60 * np.linalg.norm(j['thumb_02'] - j['thumb_01']) - (p - j['thumb_01']) @ thumb
    f = np.minimum(np.minimum(knuckles - .003 - s, s + .030), np.where(digit > .25, left, 1))
    mine = (body.regions['hand'] | body.regions['forearm']) & (p[:, 0] * (1 if side == 'l' else -1) > 0)
    t, (p, n, w, s) = clip(body.tris[mine[body.tris].all(1)], f, p, body.design_normals, body.full_weights, s[:, None])
    ids, t, _ = thin_out(p, t, np.zeros(len(t)), dict(rim=np.unique(border(t))), goal)
    out = unit(np.cross(axis, [0, 0, 1.]))
    c = p[ids] - j['hand'] - s[ids] * axis
    uv = np.c_[np.arctan2(c @ np.cross(axis, out), c @ out) * .036, s[ids]]
    m = finish_edges(dict(p=p[ids], t=t, uv=uv, n=unit(n[ids]), id=np.arange(len(ids))), None, .0016, 0.)
    return {k: m[k] for k in ('p', 't', 'uv', 'n')}, w[ids[m['id']]]


def tube(line, radius, sides=6, closed=False, flat=1., ups=None, uv_scale=1.):
    """A rod or cord along a line."""
    p = np.concatenate([line, line[:1]]) if closed else np.asarray(line)
    way = unit(np.roll(line, -1, 0) - np.roll(line, 1, 0)) if closed else unit(np.gradient(p, axis=0))
    if closed:
        way = np.concatenate([way, way[:1]])
    ups = [0, 0, 1.] if ups is None else ups
    up = np.broadcast_to(ups, p.shape) if np.ndim(ups) == 1 else np.concatenate([ups, ups[:1]]) if closed else ups
    up = unit(up - way * (up * way).sum(1, keepdims=True))
    side = np.cross(way, up)
    a = np.linspace(0, 2 * np.pi, sides + 1)
    g = p[:, None] + (np.cos(a)[None, :, None] * up[:, None] * flat + np.sin(a)[None, :, None] * side[:, None]) * radius
    s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]
    uv = np.stack(np.broadcast_arrays(s[:, None], a[None] * radius), -1) * uv_scale
    m = grid_mesh(g, uv, True)
    if ((m['n'] * (m['p'] - np.repeat(p, sides + 1, 0))).sum(1) < 0).mean() > .5:
        m = grid_mesh(g, uv, True, flip=True)
    if not closed:                                                # caps
        k = len(m['p'])
        ends = []
        for r, d in ((0, -way[0]), (len(p) - 1, way[-1])):
            ring = m['p'][r * (sides + 1):(r + 1) * (sides + 1) - 1]
            t = np.array([(i, (i + 1) % sides, sides) if r else ((i + 1) % sides, i, sides) for i in range(sides)])
            n = np.r_[unit(ring - p[r] + d * radius * .8), [d]]
            ends.append(dict(p=np.r_[ring, [p[r] + d * radius * .4]], uv=np.zeros((sides + 1, 2)), n=n, t=t))
        m = join([m] + ends)
        for e, (r, d) in enumerate(((0, -way[0]), (len(p) - 1, way[-1]))):
            tri = m['t'][-2 * sides + e * sides:][:sides]
            f = np.cross(m['p'][tri[:, 1]] - m['p'][tri[:, 0]], m['p'][tri[:, 2]] - m['p'][tri[:, 0]])
            if (f @ d).mean() < 0:
                tri[:] = tri[:, ::-1]
    return m


def place(m, origin, x, z):
    """Put a small part (x along, y across, z out) onto the figure."""
    z = unit(np.asarray(z, float))
    x = unit(np.asarray(x, float) - z * (z @ np.asarray(x, float)))
    r = np.stack([x, np.cross(z, x), z], 1)
    return {**m, 'p': m['p'] @ r.T + origin, 'n': m['n'] @ r.T}


def buckle(width, height, bar=.0042, small=False):
    """A rectangular frame with rounded corners, a middle bar and a prong; x along the belt, y across, z out. small: with fewer
    triangles."""
    w, h, k, sides = width / 2, height / 2, min(width, height) * .22, 4 if small else 8
    turns = np.linspace(0, 90, 3 if small else 5)
    corner = lambda cx, cy, a0: [(cx + k * np.cos(a), cy + k * np.sin(a), 0) for a in np.radians(a0 + turns)]
    ring = np.array(corner(w - k, h - k, 0) + corner(-w + k, h - k, 90)
                    + corner(-w + k, -h + k, 180) + corner(w - k, -h + k, 270))
    ring[:, 2] = bar * .9
    parts = [tube(ring, bar, sides, True, flat=.8)]
    if small:
        return join(parts + [tube(np.array([(-w, 0, bar * 1.4), (w + bar * .7, 0, bar * 1.7)]), bar * .6, 4)])
    parts.append(tube(np.array([(-w * .1, -h, bar * .7), (-w * .1, 0, bar * .7), (-w * .1, h, bar * .7)]), bar * .75, sides))
    parts.append(tube(np.array([(-w * .1, 0, bar * 1.5), (w * .4, 0, bar * 2.1), (w + bar * .7, 0, bar * 1.7)]), bar * .6, 5))
    return join(parts)


def rivet(radius=.0045, height=.0022, sides=8):
    """A domed nail head."""
    a = np.linspace(0, 2 * np.pi, sides, endpoint=False)
    rim = np.c_[np.cos(a) * radius, np.sin(a) * radius, 0 * a]
    mid = np.c_[np.cos(a) * radius * .72, np.sin(a) * radius * .72, 0 * a + height * .75]
    p = np.r_[rim, mid, [[0, 0, height]]]
    t = []
    for i, j in ((i, (i + 1) % sides) for i in range(sides)):
        t += [(i, j, sides + j), (i, sides + j, sides + i), (sides + i, sides + j, 2 * sides)]
    t = np.array(t)
    return dict(p=p, t=t, uv=p[:, :2].copy(), n=unit(p * [1, 1, 1.6] + [0, 0, radius * .35]))
