"""Effect stand-ins (rock, water, ice) for timing and staging. Everything is keyed from the move's own events and
the baked joint positions, lives in its own FX_ collection and never touches the character."""
import bpy
import numpy as np
from mathutils import Matrix
from .solver import frame_from, unit, axis_rot

RNG = np.random.default_rng


def material(kind):
    m = bpy.data.materials.get('FX_' + kind)
    if m:
        return m
    m = bpy.data.materials.new('FX_' + kind)
    m.use_nodes = True
    t = m.node_tree
    b = t.nodes['Principled BSDF']
    p = dict(rock=dict(a=(.085, .068, .052), b=(.25, .205, .155), r=.92), ice=dict(a=(.34, .60, .74), b=(.80, .93, .98), r=.13),
             water=dict(a=(.035, .20, .34), b=(.32, .66, .80), r=.05), foam=dict(a=(.66, .82, .90), b=(.95, .98, 1.), r=.5))[kind]
    nz, rp, tc = t.nodes.new('ShaderNodeTexNoise'), t.nodes.new('ShaderNodeValToRGB'), t.nodes.new('ShaderNodeTexCoord')
    nz.inputs['Scale'].default_value, nz.inputs['Detail'].default_value = dict(rock=5, ice=4, water=6, foam=14)[kind], 7
    rp.color_ramp.elements[0].position, rp.color_ramp.elements[1].position = .33, .70
    rp.color_ramp.elements[0].color, rp.color_ramp.elements[1].color = (*p['a'], 1), (*p['b'], 1)
    t.links.new(tc.outputs['Object'], nz.inputs['Vector'])
    t.links.new(nz.outputs[0], rp.inputs[0])
    t.links.new(rp.outputs[0], b.inputs['Base Color'])
    bp = t.nodes.new('ShaderNodeBump')
    bp.inputs['Strength'].default_value, bp.inputs['Distance'].default_value = (.55, .03) if kind == 'rock' else (.25, .02)
    t.links.new(nz.outputs[0], bp.inputs['Height'])
    t.links.new(bp.outputs[0], b.inputs['Normal'])
    b.inputs['Roughness'].default_value = p['r']
    if kind in ('water', 'ice'):
        b.inputs['Alpha'].default_value = .68 if kind == 'water' else .80
        b.inputs['Coat Weight'].default_value = .6
        b.inputs['Emission Color'].default_value = (*p['b'], 1)
        b.inputs['Emission Strength'].default_value = .10
        if hasattr(m, 'surface_render_method'):
            m.surface_render_method = 'BLENDED'
    return m


class Stage:
    """Makes objects for one move and keys them on scene frames (move frame + offset)."""

    def __init__(self, move, joints, offset, scale=1.):
        self.m, self.J, self.o = move, joints, offset
        name = f'FX_{move.id}_{offset}'
        self.col = bpy.data.collections.new(name)
        bpy.context.scene.collection.children.link(self.col)
        self.n = 0

    def add(self, verts, faces, kind, smooth=False):
        self.n += 1
        me = bpy.data.meshes.new(f'{self.col.name}_{self.n}')
        me.from_pydata([tuple(map(float, v)) for v in verts], [], [tuple(map(int, f)) for f in faces])
        if smooth:
            me.polygons.foreach_set('use_smooth', [True] * len(me.polygons))
        me.materials.append(material(kind))
        o = bpy.data.objects.new(me.name, me)
        o.rotation_mode = 'QUATERNION'
        self.col.objects.link(o)
        return o

    def key(self, o, f, loc=None, R=None, scale=None):
        f = f + self.o
        if loc is not None:
            o.location = loc
            o.keyframe_insert('location', frame=f)
        if R is not None:
            q = Matrix(np.asarray(R).tolist()).to_quaternion()
            if o.rotation_quaternion.dot(q) < 0:
                q.negate()
            o.rotation_quaternion = q
            o.keyframe_insert('rotation_quaternion', frame=f)
        if scale is not None:
            o.scale = scale if np.ndim(scale) else (scale,) * 3
            o.keyframe_insert('scale', frame=f)

    def show(self, o, a, b):
        """Visible on frames a..b only."""
        for f, h in ((-10 ** 5, True), (a + self.o, False), (b + self.o + 1, True)):
            o.hide_render = o.hide_viewport = h
            o.keyframe_insert('hide_render', frame=f)
            o.keyframe_insert('hide_viewport', frame=f)

    def P(self, bone, f):
        return np.array(self.J[int(np.clip(round(f), 1, len(self.J))) - 1][bone])


# -- shapes -------------------------------------------------------------------------------------------
def rock(size, seed, sub=2, rough=.22):
    """Angular boulder: icosphere cut by random planes. size = full extents."""
    import bmesh
    b = bmesh.new()
    bmesh.ops.create_icosphere(b, subdivisions=sub, radius=1.)
    v = np.array([x.co[:] for x in b.verts])
    f = [[x.index for x in p.verts] for p in b.faces]
    b.free()
    r = RNG(seed)
    for i in range(16):
        n = unit(r.normal(size=3))
        d = r.uniform(.62, .90)
        over = v @ n - d
        v = v - np.where(over > 0, over, 0)[:, None] * n
    v = v * (1 + r.normal(0, rough * .12, len(v)))[:, None]
    return v / np.abs(v).max(0) * np.asarray(size) / 2, f


def slab(size, seed, nx=9, nz=7):
    """Broken-edged stone slab standing on z = 0."""
    r = RNG(seed)
    w, d, h = size
    V, F = [], []
    top = np.interp(np.linspace(0, 1, nx), np.linspace(0, 1, 5), r.uniform(.80, 1., 5))
    for s in (-1, 1):
        for i in range(nz):
            for k in range(nx):
                u, z = k / (nx - 1) * 2 - 1, i / (nz - 1)
                e = 1 - .5 * max(abs(u) ** 6, z ** 8)
                V.append((u * w / 2 * (1 + r.normal(0, .012)) + r.normal(0, .010) * w, s * d / 2 * e * (1 + r.normal(0, .09)), z * h * top[k]))
    q = nx * nz
    g = lambda s, i, k: s * q + i * nx + k
    for i in range(nz - 1):
        for k in range(nx - 1):
            F += [(g(0, i, k), g(0, i, k+1), g(0, i+1, k+1), g(0, i+1, k)), (g(1, i, k+1), g(1, i, k), g(1, i+1, k), g(1, i+1, k+1))]
        F += [(g(1, i, 0), g(0, i, 0), g(0, i+1, 0), g(1, i+1, 0)), (g(0, i, nx-1), g(1, i, nx-1), g(1, i+1, nx-1), g(0, i+1, nx-1))]
    for k in range(nx - 1):
        F.append((g(0, nz-1, k), g(0, nz-1, k+1), g(1, nz-1, k+1), g(1, nz-1, k)))
    return V, F


def spike(h, r0, seed, n=7, rings=5):
    r = RNG(seed)
    V, F = [], []
    bend = r.normal(0, .06, 2) * h
    for i in range(rings):
        t = i / (rings - 1)
        for k in range(n):
            a = 2 * np.pi * (k + .3 * i) / n
            q = r0 * (1 - t) ** .85 * r.uniform(.8, 1.15) + .004
            V.append((np.cos(a) * q + bend[0] * t * t, np.sin(a) * q + bend[1] * t * t, t * h))
    for i in range(rings - 1):
        for k in range(n):
            F.append((i*n + k, i*n + (k+1) % n, (i+1)*n + (k+1) % n, (i+1)*n + k))
    F.append(tuple(range((rings-1)*n, rings*n)))
    return V, F


def stream(length, r0, r1, seed, n=14, rings=22):
    """Rippled water rope along +Z from 0 to length."""
    r = RNG(seed)
    ph = r.uniform(0, 6.28, 4)
    V, F = [], []
    for i in range(rings):
        t = i / (rings - 1)
        q = (r0 + (r1 - r0) * t) * (.25 + .75 * min(t * 5, 1)) * (1 if t < .93 else (1 - t) / .07 * .8 + .2)
        for k in range(n):
            a = 2 * np.pi * k / n
            w = 1 + .16 * np.sin(a * 3 + t * 16 + ph[0]) + .10 * np.sin(a * 5 - t * 25 + ph[1])
            V.append((np.cos(a) * q * w + .02 * np.sin(t * 13 + ph[2]), np.sin(a) * q * w + .02 * np.sin(t * 11 + ph[3]), t * length))
    for i in range(rings - 1):
        for k in range(n):
            F.append((i*n + k, i*n + (k+1) % n, (i+1)*n + (k+1) % n, (i+1)*n + k))
    F += [tuple(range(n))[::-1], tuple(range((rings-1)*n, rings*n))]
    return V, F


def wave(width, height, seed, nu=34, nv=12):
    """Curling wave front; travels towards -Y, stands on z = 0, crest leans forward."""
    r = RNG(seed)
    ph = r.uniform(0, 6.28, 3)
    V, F = [], []
    for side in (0, 1):
        for i in range(nv):
            t = i / (nv - 1)
            for k in range(nu):
                u = k / (nu - 1) * 2 - 1
                h = height * (1 - .55 * abs(u) ** 2.4) * (1 + .08 * np.sin(u * 9 + ph[0]))
                y = .55 * u * u - .62 * t ** 3 + .28 * t - (0 if side == 0 else -(.62 * (1 - t) ** 1.2 + .05))
                V.append((u * width / 2, y + .03 * np.sin(u * 14 + t * 6 + ph[1]), h * (t - .16 * t ** 5) + .02 * np.sin(u * 21 + ph[2]) * t))
    q = nu * nv
    for s in (0, 1):
        for i in range(nv - 1):
            for k in range(nu - 1):
                a, b, c, d = s*q + i*nu + k, s*q + i*nu + k+1, s*q + (i+1)*nu + k+1, s*q + (i+1)*nu + k
                F.append((a, b, c, d) if s == 0 else (b, a, d, c))
    for k in range(nu - 1):
        F.append((q - nu + k, q - nu + k + 1, 2*q - nu + k + 1, 2*q - nu + k))
    return V, F


UPRIGHT = np.eye(3)


def along(d, up=(0, 0, 1)):
    """Rotation that takes +Z to direction d."""
    d = unit(d)
    up = np.array(up, float) if abs(np.dot(d, up)) < .95 else np.array([0, 1., 0])
    x = unit(np.cross(up, d))
    return np.column_stack([x, np.cross(d, x), d])


def debris(s, at, f0, count, speed, seed, size=.05, life=22, kind='rock', up=1.):
    """Chunks that fly on real gravity arcs, bounce flat and shrink away."""
    r = RNG(seed)
    for i in range(count):
        o = s.add(*rock(r.uniform(.5, 1.4, 3) * size, seed * 50 + i, 1), kind)
        v = np.array([r.normal(0, .55), r.normal(-.15, .55), abs(r.normal(.9, .3)) * up]) * speed
        p0 = np.asarray(at) + r.normal(0, .08, 3) * [1, 1, .3]
        p0[2] = max(p0[2], .02)
        ax = unit(r.normal(size=3))
        z0 = .012
        for k in range(0, life + 1, 2):
            t = k / 30
            p = p0 + v * t + np.array([0, 0, -4.905 * t * t])
            if p[2] < z0:
                p[2] = z0
            s.key(o, f0 + k, p, axis_rot(ax, k * 26 if p[2] > z0 else 0 + k * 6), 1. if k < life - 8 else (life - k) / 8 + 1e-3)
        s.show(o, f0, f0 + life)


def rise(s, o, at, h, f0, f1, d0, d1, R=UPRIGHT):
    """Push up out of the ground over f0..f1, stand, then sink over d0..d1."""
    a = np.asarray(at, float)
    lo = a - [0, 0, h * 1.08]
    s.key(o, f0, lo, R, 1.)
    s.key(o, f0 + (f1 - f0) * .6, a + [0, 0, .035 * h])
    s.key(o, f1, a)
    s.key(o, d0, a)
    s.key(o, d1, lo)
    s.show(o, f0, d1)


# -- builders -----------------------------------------------------------------------------------------
def build(move, joints, offset=0):
    """Create all effects of a move. Returns the collection."""
    s = Stage(move, joints, offset)
    W = lambda lat, fwd, up=0.: np.array([lat, -fwd, up], float)
    for i, e in enumerate(move.fx):
        k, on, off = e['kind'], e['on'], e.get('off')
        at = W(*e['at']) if len(e.get('at', ())) == 3 else None
        if k == 'wedge':
            for j, (dx, dy, h, lean) in enumerate(((0, 0, 1.25, 26), (-.24, .16, .85, 20), (.25, .13, .92, 22), (-.10, .32, .60, 14), (.14, .34, .55, 14))):
                o = s.add(*spike(h, .17 + .06 * (j == 0), 100 + j, 6), 'rock')
                R = axis_rot([1, 0, 0], lean) @ axis_rot([0, 0, 1], j * 40)
                p, d = at + [dx, dy, 0], R @ np.array([0, 0, 1.])
                s.key(o, on - 1, p - d * h * 1.05, R)
                s.key(o, on + 2 + j * .4, p + d * .06)
                s.key(o, on + 5, p)
                s.key(o, off - 6, p)
                s.key(o, off, p - d * h * 1.05)
                s.show(o, on - 1, off)
            debris(s, at, on, 12, 3.4, 7)
        elif k == 'wall':
            for j, x in enumerate((-.58, 0, .58)):
                o = s.add(*slab((.60, .26, 1.34 + .10 * (j == 1)), 20 + j), 'rock')
                rise(s, o, at + [x, .05 * abs(j - 1), 0], 1.45, on + abs(j - 1), on + 7 + abs(j - 1), off - 2, off + 6)
            debris(s, at + [0, .15, 0], on + 1, 10, 2.2, 9)
        elif k == 'block':
            o = s.add(*slab((.98, .30, 1.22), 31), 'rock')
            rise(s, o, at, 1.25, on - 2, on + 3, off, off + 5)
            for f, y in ((22, 0), (23, .035), (27, .0), (32, -.38), (off, -.42)):
                s.key(o, f, at + [0, y, 0])
            s.key(o, off + 5, at + [0, -.42, -1.35])
            debris(s, at + [0, -.18, .7], 22, 9, 2.4, 12, up=.5)
        elif k == 'gauntlets':
            for sd in 'lr':
                for j, (u, side, size) in enumerate(((.38, 0, (.19, .19, .19)), (.68, 1, (.185, .185, .18)), (.95, 2, (.18, .18, .16)), (1.24, 3, (.19, .155, .18)))):
                    o = s.add(*rock(size, 40 + j + (sd == 'r') * 9, 2), 'rock')
                    for f in range(on - 5, off + 6):
                        a, b, c = s.P(f'lowerarm_{sd}', f), s.P(f'hand_{sd}', f), s.P(f'middle_01_{sd}', f)
                        p = a + (b - a) * u if u <= 1 else b + (c - b) * (u - 1) * 3.0
                        R = along(b - a if u <= 1 else c - b) @ axis_rot([0, 0, 1], side * 50)
                        w = np.clip((f - on + 5 - j * .6) / 5, 0, 1) * np.clip((off + 5 - f) / 4, 0, 1)
                        w = w * w * (3 - 2 * w)
                        s.key(o, f, p * w + (p * [1, 1, 0] + [0, -.1, .02]) * (1 - w) if f < on else p, R, .15 + .85 * w)
                    s.show(o, on - 5, off + 4)
            debris(s, s.P('hand_r', 26), 26, 6, 2.0, 17, .035) if any(x['name'] == 'STRIKE_R' for x in move.events) else None
            debris(s, (s.P('hand_l', off) + s.P('hand_r', off)) / 2, off, 14, 1.5, 19, .05, up=.3)
        elif k == 'slab':
            o = s.add(*slab((.62, .16, .62), 51), 'rock')
            c = at + [0, 0, .98]
            tilt = axis_rot([0, 0, 1], 8)
            s.key(o, on, at - [0, 0, .7], tilt, 1.)
            s.key(o, on + 6, c + [0, 0, .05])
            s.key(o, on + 9, c)
            hit = e['hit']
            s.key(o, hit - 1, c)
            s.key(o, hit, c)
            for f in range(hit + 1, off + 1):
                t = (f - hit) / 30
                s.key(o, f, c + [0, -13 * t, .4 * t - 4.9 * t * t], axis_rot([1, 0, 0], (f - hit) * 5) @ tilt)
            s.show(o, on, off)
            debris(s, c + [0, .1, .25], hit, 9, 2.6, 13, .04, up=.5)
        elif k == 'spikes':
            r = RNG(60)
            for row in range(5):
                f0 = on + row * 1.3 if row < 3 else e['wave2'] + (row - 3) * 1.5
                for c in range(-2 - (row > 1), 3 + (row > 1)):
                    h = r.uniform(.55, .95) + .17 * row
                    p = at + [c * .38 + r.normal(0, .05), -row * .52 + .10 * abs(c) + r.normal(0, .05), 0]
                    o = s.add(*spike(h, .11 + .05 * h, 200 + row * 10 + c, 6), 'rock')
                    R = axis_rot([1, 0, 0], r.uniform(4, 20)) @ axis_rot([0, 1, 0], c * 5)
                    rise(s, o, p, h, f0, f0 + 4, off - 2 + row, off + 5 + row, R)
            debris(s, at, on, 14, 2.8, 21)
        elif k == 'platform':
            v, f_ = rock((.96, 1.30, .34), 71, 3, .1)
            v = np.array(v)
            v[:, 2] = np.where(v[:, 2] > 0, 0, v[:, 2])                   # flat top at the feet
            o = s.add(v, f_, 'rock')
            for f in range(on, off + 9):
                c = move.sample(min(max(f, 1), move.frames))['root']
                from .solver import ypr
                sink = np.clip((f - off) / 6, 0, 1) * .25
                s.key(o, f, W(*c[:3]) + [0, 0, .002 - sink], ypr(*c[3:]))
            s.show(o, on, off + 6)
            debris(s, W(0, .6), on + 1, 10, 1.8, 23)
            debris(s, W(0, 3.5), off, 10, 1.8, 24)
        elif k == 'threat':
            o = s.add(*rock((.30, .30, .28), 81), 'rock')
            for f in range(on, off + 1):
                t = (f - 11.5) / 30
                s.key(o, f, W(-.05, -9.5 * t, 1.60 - .4 * t), axis_rot(unit([1, .3, .2]), f * 21))
            s.show(o, on, off)
        elif k == 'orb':
            o = s.add(*stream(.36, .10, .10, 90 + i), 'water', True)
            for f in range(on, off + 2):
                p = (s.P('middle_01_l', f) + s.P('middle_01_r', f)) / 2 + [0, -.03, .06]
                d = s.P('middle_01_l', f) - s.P('middle_01_r', f)
                L = max(np.linalg.norm(d), .15)
                g = np.clip((f - on + 1) / 8, .05, 1) * np.clip((off + 2 - f) / 2, 0, 1)
                R = along(d) @ axis_rot([0, 0, 1], f * 31)
                s.key(o, f, p - R @ np.array([0, 0, L * .5 * g]), R, (g * .8, g * .8, max(L * g / .36, .02)))
            s.show(o, on, off + 1)
        elif k == 'jet':
            for j in range(3):
                o = s.add(*stream(1., .045 + .02 * j, .105 + .035 * j, 95 + j), 'water' if j < 2 else 'foam', True)
                for f in range(on, off + 9):
                    b = s.P('middle_02_l', min(f, off)) + [0, -.05, 0]
                    head = min((f - on + 1) / 30 * 14, 5.0)
                    tail = max(0, (f - off) / 30 * 14)
                    L = max(head - tail, .05)
                    R = along([.0, -1, .02]) @ axis_rot([0, 0, 1], f * (37 - 60 * (j == 1)))
                    w = (1 + .10 * np.sin(f * 1.9 + j)) * (1 if j < 2 else .55)
                    s.key(o, f, b + np.array([0, -tail, .02 * tail]), R, (w, w, L))
                s.show(o, on, off + int(5.0 / 14 * 30) - 1)
        elif k == 'tide':
            for j in range(2):
                o = s.add(*wave(2.7 - .5 * j, 1.30 - .30 * j, 110 + j), 'water' if j == 0 else 'foam', True)
                y0 = s.P('ball_l', on)[1] - .75
                for f in range(on - 2, off + 13):
                    u = max(0, f - on) / 30
                    g = np.clip((f - on + 3) / 5, .04, 1) * np.clip((off + 13 - f) / 13, 0, 1) ** .7
                    s.key(o, f, (0, y0 - 5.2 * u + .10 * j, 0), UPRIGHT, (.55 + .45 * min(g * 1.2, 1), 1., g * (1 + .05 * np.sin(f * .9))))
                s.show(o, on - 2, off + 12)
        elif k == 'icewall':
            for j, x in enumerate(np.linspace(-.82, .82, 8)):
                h = 1.42 - .42 * abs(x) ** 1.6 + .10 * (-1) ** j
                o = s.add(*slab((.27, .20, h), 120 + j, 5, 6), 'ice')
                w = s.add(*stream(h, .13, .10, 130 + j), 'water', True)
                p = at + [x, .16 * x * x + .03 * (-1) ** j, 0]
                rise(s, w, p, h, on + abs(x) * 2, 22, 22.5, 23)
                s.show(w, on, 23)
                s.key(o, 21, p, UPRIGHT, (.7, .7, .05))
                s.key(o, 24, p, scale=(1, .8, 1.))
                s.key(o, off - 2, p, scale=(1, .8, 1.))
                s.key(o, off + 5, p, scale=(.3, .3, .02))
                s.show(o, 22, off + 5)
            debris(s, at + [0, 0, .7], off - 1, 16, 1.6, 27, .06, kind='ice', up=.5)
        elif k == 'icespike':
            v, f_ = spike(.42, .045, 140 + i, 6)
            o = s.add(v, f_, 'ice')
            b0 = s.P(e['bone'].replace('hand', 'middle_03'), on)
            for f in range(on - 4, off + 1):
                hand = s.P(e['bone'].replace('hand', 'middle_01'), f) + [0, -.05, .08]
                R = along([0, -1, .02]) @ axis_rot([0, 0, 1], f * 24)
                if f <= on:
                    s.key(o, f, hand, R, np.clip((f - on + 5) / 4, .05, 1))
                else:
                    s.key(o, f, b0 + np.array([0, -.05 - 16 * (f - on) / 30, .08 + .3 * (f - on) / 30]), R, 1.)
            s.show(o, on - 4, off)
        elif k == 'column':
            lift = e['lift']
            for j in range(3):
                o = s.add(*stream(1., (.34 if not lift else .42) - .08 * j, (.26 if not lift else .46) - .06 * j, 150 + j, 18, 26), 'water' if j != 1 else 'foam', True)
                for f in range(on, off + 7):
                    if lift:
                        h = max(float(move.sample(min(f, move.frames))['root'][2]), .02)
                    else:
                        h = 2.6 * np.clip((f - on) / 8, .01, 1) * np.clip((off + 6 - f) / 7, .01, 1)
                    w = 1 + .06 * np.sin(f * 1.3 + j * 2)
                    s.key(o, f, at, axis_rot([0, 0, 1], f * (17 - 29 * (j == 1))), (w, w, h))
                s.show(o, on, off + 5)
            debris(s, at + [0, -.1, .2], on, 10, 2.2, 33, .04, kind='foam')
        elif k == 'shell':
            r = RNG(170)
            pts = []
            for row in range(6):                                          # overlapping plates, staggered like bricks
                pts += [((k + .5 * (row % 2) + r.uniform(-.12, .12)) * 6.283 / 7, .10 + row * .165 + r.uniform(-.02, .02)) for k in range(7)]
            base = s.P('pelvis', 1) * [1, 1, 0]
            for j, (a, z) in enumerate(pts):
                R0 = (.38 - .10 * abs(z - .5)) * r.uniform(.95, 1.10)
                p = base + [np.cos(a) * R0, np.sin(a) * R0 * .95, z * 1.42]
                o = s.add(*rock((r.uniform(.24, .36), .10, r.uniform(.34, .52)), 180 + j, 1), 'ice')
                R = axis_rot([0, 0, 1], np.degrees(a) + 90) @ axis_rot([0, 1, 0], r.uniform(-14, 14))
                burst = e['burst']
                for f in range(1, burst, 2):
                    q = .004 * np.clip((f - 4) / 20, 0, 1)
                    s.key(o, f, p + r.normal(0, 1, 3) * q, R, 1.)
                s.key(o, burst - 1, p, R, 1.)
                v = np.array([np.cos(a), np.sin(a), 0]) * r.uniform(2.2, 4.4) + [0, 0, r.uniform(.4, 2.6)]
                ax = unit(r.normal(size=3))
                for f in range(burst, off + 1):
                    t = (f - burst + 1) / 30
                    q = p + v * t + np.array([0, 0, -4.905 * t * t])
                    q[2] = max(q[2], .04)
                    s.key(o, f, q, axis_rot(ax, (f - burst) * 13 if q[2] > .05 else 90) @ R, np.clip((off - f) / 7, .001, 1))
                s.show(o, 1, off)
        else:
            raise ValueError(k)
    return s.col
