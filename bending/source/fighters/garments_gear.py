"""Leather, straps, wraps and metal: everything that is shaped rather than draped (numpy).

Each function returns meshes as dicts: p (points in the design pose), t (triangles), uv (metres, or places on a trim sheet), and
what they are made of. Edges are real: bands have a thickness and rounded rims.
"""
import numpy as np

from garments_cloth import nearest, rays
from garments_cut import bulge, curve, mix, resample, smooth01, unit
from parts import vertex_normals

FLOOR = -.00953                                                   # where the soles stand, see rig.SOLE


def grid_mesh(g, uv, closed=False, flip=False):
    """(rows, columns, 3) and uv of the same shape -> points, triangles, uv. closed: the last column meets the first (repeat it)."""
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
    """A band along a line. path (n, 3), ups (n, 3): the way out of the body. profile (m, 2): (across, out) in metres, running so that the
    outside is on its left. uv: u along the band in metres, v = uv_across (m,). closed: a ring, whose first point is not repeated."""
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
    """Cross-section of a leather strap, from its lower to its upper edge over the outside: rounded edges, slightly domed. Returns the
    profile and where each point lies across the strap (0 .. 1)."""
    w = width / 2
    pts = [(-w + .001, 0), (-w - .0004, thick * .45), (-w + lip * .55, thick * .96), (-w * .45, thick + crown), (w * .45, thick + crown),
           (w - lip * .55, thick * .96), (w + .0004, thick * .45), (w - .001, 0)]
    p = np.array(pts if inside else pts[1:-1])
    return p, np.clip((p[:, 0] + w) / width, 0, 1)


# ------------------------------------------------------------------------------------------------ boots

def boot(form, side, top=.405, leather=.0055, columns=32, shaft_rows=20, heel_rows=10, foot_rows=10, slack=.004, mouth=.010, toe=.012):
    """The upper of a boot as rings from below the knee down the shaft, fanning around the heel, to the round toe cap: (rows, columns, 3).
    Column 0 runs down the back, under the heel and along the sole. slack: looseness of the shaft, mouth: extra width at its top."""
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
        planes.append((crease + inward * mix(.062, .050, a / (np.pi / 2)) + side_shift, ahead * np.sin(a) - np.array([0, np.cos(a), 0]), inward))
    for t in np.linspace(0, 1, foot_rows + 1)[1:]:
        planes.append((base + ahead * mix(.052, tip - .012, t) + across * drift * mix(.15, 1, t) + [0, mix(.050, .021, t ** .6), 0], ahead, np.array([0, -1., 0])))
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
    r = r + leather + (slack * smooth01((y - .15) / .10) + mouth * smooth01((y - top + .10) / .10))[:, None] * (np.arange(len(r)) < n0)[:, None]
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


def sole(g, info, thick=.0135, lip=.003, columns=36):
    """The sole: the outline of the boot from above, a little wider, with a welt and a rounded edge."""
    p = g[info['shaft_rows']:].reshape(-1, 3)
    p = p[p[:, 1] < .045]
    c = np.array([(p[:, 0].max() + p[:, 0].min()) / 2, 0, (p[:, 2].max() + p[:, 2].min()) / 2])
    f, s = info['ahead'], np.cross([0, 1, 0], info['ahead'])
    q = np.c_[(p - c) @ f, (p - c) @ s]
    a = np.linspace(0, 2 * np.pi, columns, endpoint=False)
    # support line of the outline, slightly drawn in at the arch
    way = np.c_[np.cos(a), np.sin(a)]
    long, wide = np.ptp(q[:, 0]) / 2, np.ptp(q[:, 1]) / 2
    ell = np.c_[np.cos(a) * long, np.sin(a) * wide]
    d = unit(ell)
    hull_a = np.arctan2(d[:, 1], d[:, 0])
    ra = np.array([((q @ np.array([np.cos(x), np.sin(x)]))[np.abs((np.arctan2(q[:, 1], q[:, 0]) - x + np.pi) % (2 * np.pi) - np.pi) < .14]).max(initial=.03) for x in hull_a])
    for _ in range(2):
        ra = (np.roll(ra, 1) + 2 * ra + np.roll(ra, -1)) / 4
    ring = lambda grow, y: c * [1, 0, 1] + (f * np.cos(hull_a)[:, None] + s * np.sin(hull_a)[:, None]) * (ra + grow)[:, None] + [0, y, 0]
    rows = [ring(-ra * .6, FLOOR + thick), ring(-.004, FLOOR + thick + .002), ring(lip * .7, FLOOR + thick + .001), ring(lip, FLOOR + thick - .003), ring(lip * .8, FLOOR + .003), ring(0, FLOOR), ring(-ra * .55, FLOOR),
            ring(-ra * .999, FLOOR)]
    m = np.array(rows)
    m = np.concatenate([m, m[:, :1]], 1)
    u = np.r_[0, np.cumsum(np.linalg.norm(np.diff(m[1], axis=0), axis=1))]
    v = np.r_[0, np.cumsum(np.linalg.norm(np.diff(m[:, 0], axis=0), axis=1))]
    out = grid_mesh(m, np.stack(np.broadcast_arrays(u[None], v[:, None]), -1), True, flip=True)
    if (out['n'][out['p'][:, 1] < FLOOR + .0005][:, 1] > 0).any():
        out = grid_mesh(m, np.stack(np.broadcast_arrays(u[None], v[:, None]), -1), True)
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
    rr = np.array([around(points, tris, centre * [1, 0, 1] + [0, y, 0], [0, 1, 0], [0, 0, 1], columns)[0] for y in mix(low, high, v)])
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


def belt(points, tris, centre, y, width, thick=.0045, n=60, gap=.001, tilt=0.):
    """A leather belt pulled tight. Returns the mesh, its middle line and the ways out of the body."""
    axis = unit(np.array([tilt, 1., 0]))
    line, ways = girdle(points, tris, centre * [1, 0, 1] + [0, y, 0], axis, [0, 0, 1], width, gap, n)
    prof, v = strap_profile(width, thick, inside=False)
    return orient(sweep(line, ways, prof, v, closed=True), centre), line, ways


def strap(points, tris, line, ways, width, thick=.0045, gap=.0006, smooth=40, inside=False):
    """A strap laid onto whatever is worn, along a rough line."""
    path = lay(points, tris, line, ways, gap, smooth)
    for _ in range(3):
        path[1:-1] = (path[:-2] + 2 * path[1:-1] + path[2:]) / 4
    prof, v = strap_profile(width, thick, inside=inside)
    m = sweep(path, ways, prof, v)
    return orient(m, np.repeat((path - ways * .05)[None], len(prof), 0).reshape(-1, 3)), path


def wraps(form, points, tris, side, start, end, turns, width=.030, thick=.0016, columns=18, seed=0, gap=.0012, part=('lowerarm', 'hand')):
    """A bandage wound around a limb from `start` to `end` (shares of the bone), every turn over the edge of the one before."""
    r = np.random.default_rng(seed + (side == 'r'))
    a, b = form.j[f'{part[0]}_{side}'], form.j[f'{part[1]}_{side}']
    axis = unit(b - a)
    ref = unit(np.cross(axis, [0, 0, 1.]))
    n = turns * columns + 1
    ang = np.linspace(0, 2 * np.pi * turns, n)
    s = mix(start, end, np.linspace(0, 1, n)) + np.interp(ang / 2 / np.pi, np.arange(turns + 2), r.uniform(-.012, .012, turns + 2))
    d = np.cos(ang)[:, None] * ref + np.sin(ang)[:, None] * np.cross(axis, ref)
    centre = mix(a, b, s[:, None])
    rad, _ = rays(points, tris, centre, d, .14, last=True)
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
    """The line of a tight belt around whatever is worn: (n, 3) points and (n, 3) outward directions. height: how tall the belt is."""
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


def lay(points, tris, line, ways, gap, smooth=6, lift=.12):
    """Put a line onto the outermost surface: every point is moved along its way until it rests on what is below, then pulled taut."""
    n = len(line)
    r, _ = rays(points, tris, line + ways * lift, -ways, lift * 2.2)
    d = lift - np.where(np.isnan(r), lift, r)
    need = d + gap
    h = need.copy()
    for _ in range(smooth):                                       # a strap spans hollows: rise to the straight line between its high places
        s = h.copy()
        s[1:-1] = (h[:-2] + h[2:]) / 2
        h = np.maximum(need, s)
    return line + ways * h[:, None]


def rounded_box(size, bevel, uv0=(0, 0)):
    """A small block with bevelled edges around the origin: x along, y across, z out."""
    x, y, z = np.array(size) / 2
    b = bevel
    rings = [(x - b * 0, y - b * 0, 0.), (x, y, 2 * z - b), (x - b, y - b, 2 * z)]
    k = [(1, -1), (1, 1), (-1, 1), (-1, -1)]
    p = np.array([[(sx * rx, sy * ry, rz) for sx, sy in k] for rx, ry, rz in rings]).reshape(-1, 3)
    t = []
    for r in range(2):
        for i in range(4):
            a, c = r * 4 + i, r * 4 + (i + 1) % 4
            t += [(a, c, c + 4), (a, c + 4, a + 4)]
    t += [(8, 9, 10), (8, 10, 11)]
    t = np.array(t)
    q = p[t].reshape(-1, 3)                                       # flat faces: every corner on its own
    t2 = np.arange(len(q)).reshape(-1, 3)
    return dict(p=q, t=t2, uv=q[:, :2] + uv0 + q[:, 2:], n=vertex_normals(q, t2))


def tube(line, radius, sides=6, closed=False, flat=1., ups=None, uv_scale=1.):
    """A rod or cord along a line."""
    p = np.concatenate([line, line[:1]]) if closed else np.asarray(line)
    way = unit(np.roll(line, -1, 0) - np.roll(line, 1, 0)) if closed else unit(np.gradient(p, axis=0))
    if closed:
        way = np.concatenate([way, way[:1]])
    up = np.zeros_like(p) + [0, 0, 1.] if ups is None else np.broadcast_to(ups, p.shape) if np.ndim(ups) == 1 else (np.concatenate([ups, ups[:1]]) if closed else ups)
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
            ends.append(dict(p=np.r_[ring, [p[r] + d * radius * .4]], uv=np.zeros((sides + 1, 2)), n=np.r_[unit(ring - p[r] + d * radius * .8), [d]],
                             t=np.array([(i, (i + 1) % sides, sides) if r else ((i + 1) % sides, i, sides) for i in range(sides)])))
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


def buckle(width, height, bar=.0042, prong=True):
    """A rectangular frame with rounded corners, a middle bar and a prong; x along the belt, y across, z out."""
    w, h, k = width / 2, height / 2, min(width, height) * .22
    corner = lambda cx, cy, a0: [(cx + k * np.cos(a), cy + k * np.sin(a), 0) for a in np.radians(np.linspace(a0, a0 + 90, 4))]
    ring = np.array(corner(w - k, h - k, 0) + corner(-w + k, h - k, 90) + corner(-w + k, -h + k, 180) + corner(w - k, -h + k, 270))
    ring[:, 2] = bar * .9
    parts = [tube(ring, bar, 6, True, flat=.8)]
    parts.append(tube(np.array([(-w * .1, -h, bar * .7), (-w * .1, 0, bar * .7), (-w * .1, h, bar * .7)]), bar * .75, 6))
    if prong:
        parts.append(tube(np.array([(-w * .1, 0, bar * 1.5), (w * .4, 0, bar * 2.1), (w + bar * .7, 0, bar * 1.7)]), bar * .6, 5))
    return join(parts)


def rivet(radius=.0045, height=.0022, sides=8):
    """A domed nail head."""
    a = np.linspace(0, 2 * np.pi, sides, endpoint=False)
    rim, mid = np.c_[np.cos(a) * radius, np.sin(a) * radius, 0 * a], np.c_[np.cos(a) * radius * .72, np.sin(a) * radius * .72, 0 * a + height * .75]
    p = np.r_[rim, mid, [[0, 0, height]]]
    t = [x for i in range(sides) for x in ((i, (i + 1) % sides, sides + (i + 1) % sides), (i, sides + (i + 1) % sides, sides + i), (sides + i, sides + (i + 1) % sides, 2 * sides))]
    t = np.array(t)
    return dict(p=p, t=t, uv=p[:, :2].copy(), n=unit(p * [1, 1, 1.6] + [0, 0, radius * .35]))
