"""The studio for the showcase: a temporary scene with floor, lights and cameras, and simple preview effects.

The water, ice and stone shapes are props that follow the event markers. They only exist in the temporary scene.
"""
import math

import bpy
import numpy as np
from mathutils import Matrix, Vector

import qa_cameras as cams
from qa_capture import visible

SKY = (.30, .345, .39)                                           # linear colour of the backdrop


def mat(name, color, rough=.4, emit=0., alpha=1.):
    m = bpy.data.materials.new('WSQA_' + name)
    m.use_nodes = True
    b = next(n for n in m.node_tree.nodes if n.type == 'BSDF_PRINCIPLED')
    for k, v in (('Base Color', (*color, 1)), ('Roughness', rough), ('Alpha', alpha),
                 ('Emission Color', (*color, 1)), ('Emission Strength', emit)):
        b.inputs[k].default_value = v
    return m


def aim(o, at, frm):
    o.location = frm
    o.rotation_euler = (Vector(at) - Vector(frm)).to_track_quat('-Z', 'Y').to_euler()


class Stage:
    """A temporary scene that links the character and holds floor, lights, camera and props."""

    def __init__(self, arm, args, character=True):
        self.arm, self.args = arm, args
        self.home = bpy.context.scene
        self.made = []
        self.fit = getattr(args, 'fit_height', False)
        sc = self.scene = bpy.data.scenes.new('WSQA_Showcase')
        for o in [arm] + visible(arm) if character else ():
            sc.collection.objects.link(o)
        r = sc.render
        r.engine = args.engine
        r.fps, r.fps_base = 30, 1
        r.image_settings.file_format = 'PNG'
        r.image_settings.color_mode = 'RGB'
        r.image_settings.compression = 20
        r.use_persistent_data = True
        r.film_transparent = False
        if args.engine == 'CYCLES':
            sc.cycles.samples = args.samples
            sc.cycles.use_denoising = args.denoise
            sc.cycles.max_bounces = 3
            sc.cycles.diffuse_bounces = sc.cycles.glossy_bounces = 1
            sc.cycles.transparent_max_bounces = 6
        else:
            sc.eevee.taa_render_samples = max(args.samples, 16)
        sc.view_settings.view_transform = 'Standard'
        self.world = sc.world = self.sky()
        self.floor()
        # one sun and a soft sky: several lamps would each have to be sampled, which shows as noise in the shadows
        li = bpy.data.lights.new('WSQA_Key', 'SUN')
        li.energy, li.angle, li.color = 2.8, math.radians(1.), (1, .95, .88)
        aim(self.obj('Key', li), (0, 0, 0), (3.2, -3.4, 5.))
        self.cam = self.obj('Camera', bpy.data.cameras.new('WSQA_Camera'))
        sc.camera = self.cam

    def sky(self):
        """Plain behind the character; as light it is brighter from above and behind, which rounds off the back views."""
        w = bpy.data.worlds.new('WSQA_World')
        w.use_nodes = True
        w.cycles.sampling_method = 'NONE'
        nt = w.node_tree
        plain = next(n for n in nt.nodes if n.type == 'BACKGROUND')
        out = next(n for n in nt.nodes if n.type == 'OUTPUT_WORLD')
        plain.inputs[0].default_value, plain.inputs[1].default_value = (*SKY, 1), 1.
        at, dot = nt.nodes.new('ShaderNodeTexCoord'), nt.nodes.new('ShaderNodeVectorMath')
        dot.operation = 'DOT_PRODUCT'
        dot.inputs[1].default_value = (-.35, .70, .62)
        level = self._node(nt, 'ShaderNodeMapRange', {'From Min': -1., 'From Max': 1., 'To Min': .55, 'To Max': 1.05})
        light = self._node(nt, 'ShaderNodeBackground', {'Color': (.80, .90, 1., 1)})
        path, pick = nt.nodes.new('ShaderNodeLightPath'), nt.nodes.new('ShaderNodeMixShader')
        for a, b in ((at.outputs['Generated'], dot.inputs[0]), (dot.outputs['Value'], level.inputs['Value']),
                     (level.outputs['Result'], light.inputs['Strength']), (path.outputs['Is Camera Ray'], pick.inputs[0]),
                     (light.outputs[0], pick.inputs[1]), (plain.outputs[0], pick.inputs[2]), (pick.outputs[0], out.inputs['Surface'])):
            nt.links.new(a, b)
        return w

    def floor(self):
        """Half-metre squares, so any foot slide is easy to see; they fade into the sky further out."""
        m = mat('Floor', (.3, .3, .3), .9)
        self.mesh('Floor', [(-60, -60, 0), (60, -60, 0), (60, 60, 0), (-60, 60, 0)], [(0, 1, 2, 3)], m)
        nt = m.node_tree
        new = lambda kind, **v: self._node(nt, kind, v)
        shader = next(n for n in nt.nodes if n.type == 'BSDF_PRINCIPLED')
        out = next(n for n in nt.nodes if n.type == 'OUTPUT_MATERIAL')
        at = new('ShaderNodeTexCoord')
        ck = new('ShaderNodeTexChecker', Scale=2., Color1=(.22, .22, .215, 1), Color2=(.29, .29, .285, 1))
        far = new('ShaderNodeVectorMath')
        far.operation = 'LENGTH'
        fade = new('ShaderNodeMapRange', **{'From Min': 4., 'From Max': 15.})
        glow, blend = new('ShaderNodeEmission', Color=(*SKY, 1), Strength=1.), new('ShaderNodeMixShader')
        for a, b in ((at.outputs['Object'], ck.inputs['Vector']), (ck.outputs['Color'], shader.inputs['Base Color']),
                     (at.outputs['Object'], far.inputs[0]), (far.outputs['Value'], fade.inputs['Value']),
                     (fade.outputs['Result'], blend.inputs[0]), (shader.outputs[0], blend.inputs[1]),
                     (glow.outputs[0], blend.inputs[2]), (blend.outputs[0], out.inputs['Surface'])):
            nt.links.new(a, b)

    @staticmethod
    def _node(nt, kind, values):
        n = nt.nodes.new(kind)
        for k, v in values.items():
            n.inputs[k].default_value = v
        return n

    def obj(self, name, data):
        o = bpy.data.objects.new('WSQA_' + name, data)
        self.scene.collection.objects.link(o)
        self.made.append(o)
        return o

    def mesh(self, name, verts, faces, material=None, smooth=False):
        m = bpy.data.meshes.new('WSQA_' + name)
        m.from_pydata([tuple(map(float, v)) for v in verts], [], faces)
        if smooth:
            m.polygons.foreach_set('use_smooth', [True] * len(faces))
        o = self.obj(name, m)
        if material:
            m.materials.append(material)
        return o

    def look(self, view, focus):
        loc, lens = cams.place(view, focus)
        aim(self.cam, focus, loc)
        self.lens(self.cam.data, lens)
        r = self.scene.render
        r.resolution_x, r.resolution_y, r.resolution_percentage = *cams.PANES[view][2:], 100

    def lens(self, data, mm):
        data.lens = mm
        if self.fit:                                              # frame by height, whatever the shape of the picture
            data.sensor_fit, data.sensor_height = 'VERTICAL', cams.SENSOR

    def close(self):
        bpy.context.window.scene = self.home
        for o in self.made:
            d = o.data
            bpy.data.objects.remove(o)
            if d and not d.users:
                {bpy.types.Mesh: bpy.data.meshes, bpy.types.Camera: bpy.data.cameras}.get(
                    type(d), bpy.data.lights).remove(d)
        bpy.data.scenes.remove(self.scene)
        bpy.data.worlds.remove(self.world)
        for m in [m for m in bpy.data.materials if m.name.startswith('WSQA_')]:
            bpy.data.materials.remove(m)


# ---------------------------------------------------------------- preview effects

def ease(t):
    t = min(max(t, 0.), 1.)
    return t * t * (3 - 2 * t)


def ramp(f, a, b):
    return ease((f - a) / (b - a))


def tube(rings, seg=14):
    v = [(x + math.cos(2*math.pi*i/seg) * r, y, z + math.sin(2*math.pi*i/seg) * r) for x, y, z, r in rings for i in range(seg)]
    f = [(r*seg + i, r*seg + (i+1) % seg, (r+1)*seg + (i+1) % seg, (r+1)*seg + i)
         for r in range(len(rings) - 1) for i in range(seg)]
    return v, f + [tuple(range(seg)), tuple(range(len(v) - 1, len(v) - seg - 1, -1))]


def crystal(h, r, seg=6, tip=.35, seed=0):
    g = np.random.default_rng(seed)
    v, f = [], []
    for z, k in ((0, 1.), (h * (1 - tip), .82)):
        v += [(math.cos(2*math.pi*i/seg) * r * k * g.uniform(.85, 1.1), math.sin(2*math.pi*i/seg) * r * k * g.uniform(.85, 1.1), z)
              for i in range(seg)]
    v.append((0, 0, h))
    f = [(i, (i+1) % seg, seg + (i+1) % seg, seg + i) for i in range(seg)] + \
        [(seg + i, seg + (i+1) % seg, 2 * seg) for i in range(seg)]
    return v, f


class Effects:
    """Builds the props for one action. update(frame, hands) poses them."""

    def __init__(self, st, meta, threat_z=1.3):
        self.st, self.code, self.meta, self.threat_z = st, meta['code'], meta, threat_z
        self.e = {e['name']: e['frame'] for e in meta['events']}
        self.water = mat('Water', (.10, .45, .75), .08, .25, .72)
        self.ice = mat('Ice', (.62, .86, .97), .15, .12, .80)
        self.stone = mat('Stone', (.30, .25, .20), .95)
        self.parts = []
        fn = getattr(self, 'make_' + self.code, None)
        if fn and (not meta.get('mirrored') or self.code == 'S04'):
            try:
                fn()
            except KeyError as e:                                 # an event was renamed: show the motion without the prop
                self.clear()
                print(f"  no preview effect for {meta['title']}: it has no event called {e}")

    def clear(self):
        for o, *_ in self.parts:
            self.st.made.remove(o)
            m = o.data
            bpy.data.objects.remove(o)
            bpy.data.meshes.remove(m)
        self.parts = []

    def add(self, name, geo, m, fn, smooth=False, shape=None):
        """fn(frame, hands) -> place, scale, rotation; shape(frame) -> new corner points, for props that change form."""
        o = self.st.mesh(name, *geo, m, smooth)
        self.parts.append((o, fn, shape))
        return o

    def update(self, f, hands):
        for o, fn, shape in self.parts:
            loc, scale, rot = fn(f, hands)
            vis = min(scale) > .003
            o.hide_render = not vis
            if vis:
                o.matrix_world = Matrix.LocRotScale(Vector(loc), rot, Vector(scale))
                if shape:
                    o.data.vertices.foreach_set('co', shape(f).astype(np.float32).ravel())
                    o.data.update()

    def orb(self, a, b, hands='lr', r=.085):
        g = tube([(0, math.sin(t) * -r, 0, max(math.cos(t) * r, .002)) for t in np.linspace(-1.5, 1.5, 9)])
        for s in hands:
            self.add('Orb' + s, g, self.water, lambda f, h, s=s: (
                Vector(h[s]) + Vector((0, -.07, .07)), (ramp(f, a, a + 6) * (1 - ramp(f, b - 1, b + 2)),) * 3, None), True)

    def make_W01(self):
        """A stream that shoots out of the palm at its true size, and lets go of the hand when the jet ends."""
        on, off = self.e['JET_ON'], self.e['JET_OFF']
        self.orb(self.e['WATER_GATHER'] - 3, on - 1, 'l')
        n, seg, far, speed = 46, 14, 4.6, .75                     # rings, corners, reach in metres, metres per frame
        ring = np.linspace(0, 2 * math.pi, seg, endpoint=False)

        def flow(f):
            tip, tail = min(.40 + speed * (f - on), far), max(speed * (f - off), 0.)
            s = np.linspace(tail, max(tip, tail + .01), n)        # metres from the hand
            r = .030 + .018 * s + (.004 + .005 * s) * np.sin(7 * s - 2.1 * f)
            r = r * np.sqrt(np.clip((s[-1] - s) / .35, 0, 1)) * np.sqrt(np.clip((s - tail) / .30 + (tail == 0), 0, 1))
            x, z = .015 * s * np.sin(3.1 * s - 1.3 * f), .015 * s * np.sin(2.3 * s - 1.7 * f) - .012 * s * s
            return np.stack([x[:, None] + r[:, None] * np.cos(ring), np.repeat(-s[:, None], seg, 1),
                             z[:, None] + r[:, None] * np.sin(ring)], -1).reshape(-1, 3)
        self.add('Jet', tube([(0, -i, 0, .1) for i in range(n)], seg), self.water, lambda f, h: (
            Vector(h['l']) + Vector((0, -.10, .03)), (float(on <= f < off + far / speed),) * 3, None), True, flow)

    def make_W04(self):
        on, off = self.e['TIDE_ON'], self.e['TIDE_OFF']
        self.orb(self.e['WATER_GATHER'] - 2, on)
        n, prof = 30, [(.55, 0), (.30, .28), (.10, .62), (-.05, .95), (-.30, 1.12), (-.52, 1.05), (-.60, .88), (-.42, .92),
                       (-.28, .75), (-.25, .40), (-.30, 0)]
        v = [((i / (n - 1) - .5) * 2.8, y - .35 * (1 - (2*i/(n-1) - 1)**2), z * (1 - .75 * abs(2*i/(n-1) - 1)**3) + .03 * math.sin(i * 1.7) * (z > 0))
             for i in range(n) for y, z in prof]
        m = len(prof)
        fc = [(i*m + j, i*m + j + 1, (i+1)*m + j + 1, (i+1)*m + j) for i in range(n - 1) for j in range(m - 1)]
        self.add('Tide', (v, fc), self.water, lambda f, h: (
            (0, -1.05 - 2.2 * max(f - on, 0) / 20., 0),
            (ramp(f, on - 4, on + 5), 1., ramp(f, on - 4, on + 6) * (1 - ramp(f, off, off + 10))), None), True)

    def make_W02(self):
        a, b, c = self.e['WALL_RISE'], self.e['WALL_FREEZE'], self.e['WALL_RELEASE']
        g = np.random.default_rng(4)
        for i in range(9):
            x = (i - 4) * .235
            h = 1.32 - .16 * abs(i - 4) * .8 + g.uniform(-.06, .06)
            t0 = a - 6 + abs(i - 4) * .8
            self.add(f'Wall{i}', crystal(h, .165, tip=.18, seed=i), self.ice, lambda f, _, x=x, i=i, t0=t0: (
                (x, -1.22 - .10 * math.cos(x * 1.4), 0),
                (1, 1, ramp(f, t0, b - 2) * (1 - ramp(f, c + 1 + i * .3, c + 9))), None))

    def make_W03(self):
        a, off = self.e['SPIKES_ON'], self.e['SPIKES_OFF']
        g = np.random.default_rng(7)
        for i in range(15):
            k = i // 3
            y, x = -1.05 - .52 * k, (i % 3 - 1) * (.26 + .07 * k) + g.uniform(-.05, .05)
            h = (.45 + .16 * k) * g.uniform(.8, 1.1)
            q = Matrix.Rotation(math.radians(24), 3, 'X') @ Matrix.Rotation(math.radians(12 * (i % 3 - 1)), 3, 'Y')
            self.add(f'Spike{i}', crystal(h, .10 + .012 * k, 5, .8, i), self.ice, lambda f, _, x=x, y=y, k=k, q=q: (
                (x, y, -.02), (1, 1, ramp(f, a + 2 * k, a + 2 * k + 4) * (1 - ramp(f, off + k, off + k + 7))), q.to_quaternion()))

    def make_W05(self):
        g = np.random.default_rng(2)
        v, fc = tube([(.02 * g.normal(), 0, z, .56 + .035 * math.sin(z * 19) + .06 * (z < .08)) for z in np.linspace(0, 1, 26)], 30)
        v = [(x, (zz - round_z) * 1., round_z) for (x, _, zz), round_z in
             zip(v, np.repeat(np.linspace(0, 1, 26), 30))]        # rings laid flat instead of upright
        tr = self.meta['platform_track']
        self.add('Column', (v, fc), self.water, lambda f, _: (
            (0, 0, 0), (1, 1, max(tr[min(int(f), len(tr)) - 1][2] - .004, 0)), Matrix.Rotation(f * .22, 3, 'Z').to_quaternion()), True)

    def make_S05(self):
        lock, burst = self.e['ICE_LOCK'], self.e['ICE_BURST']
        g = np.random.default_rng(9)
        for i in range(34):
            a = 2 * math.pi * (i * .618 % 1)
            z = .30 + 1.02 * (i / 33.)
            d = Vector((math.sin(a), -math.cos(a), 0))
            c0 = Vector((0, -.04, z)) + d * (.42 if z < 1. else .40)
            vel = d * g.uniform(3., 5.) + Vector((0, 0, g.uniform(.5, 2.8)))
            ax = Vector(g.normal(size=3)).normalized()
            q = d.to_track_quat('Z', 'Y')

            def shard(f, _, c0=c0, vel=vel, ax=ax, q=q):
                t = max(f - burst + 1, 0) / 30.
                p = c0 + vel * t + Vector((0, 0, -4.9 * t * t))
                k = ramp(f, lock - 3, lock + 3) * (1 - ramp(f, burst + 14, burst + 22))
                p.z = max(p.z, .03)
                return p, (k,) * 3, Matrix.Rotation(t * 9, 3, ax).to_quaternion() @ q
            self.add(f'Shard{i}', crystal(.09, .15, 5, .5, i), self.ice, shard)

    def make_S03(self):
        g = np.random.default_rng(3)
        n = 14
        edge = [(math.cos(2*math.pi*i/n) * .52 * g.uniform(.92, 1.06), math.sin(2*math.pi*i/n) * .66 * g.uniform(.92, 1.06)) for i in range(n)]
        v = [(x, y, -.003) for x, y in edge] + [(x * .82, y * .82, -.17) for x, y in edge]
        fc = [tuple(range(n)), tuple(range(2*n - 1, n - 1, -1))] + [(i, n + i, n + (i+1) % n, (i+1) % n) for i in range(n)]
        self.slab = self.add('Slab', (v, fc), self.stone, lambda f, h: (h['root'][0], (1, 1, 1), h['root'][1]))
        t0 = self.e['SLAB_BREAK']
        for i in range(16):
            a = 2 * math.pi * i / 16
            d = Vector((math.cos(a) * .6, math.sin(a) * .75, 0))
            u = Vector((0, 0, g.uniform(1.2, 2.6)))

            def bit(f, _, d=d, u=u):
                t = max(f - t0, 0) / 30.
                p = d * (1 + t * 1.6) + u * t + Vector((0, 0, -4.9 * t * t))
                return (p.x, p.y, max(p.z, .02)), (float(f >= t0) * (1 - ramp(f, t0 + 24, t0 + 34)),) * 3, None
            self.add(f'Chip{i}', crystal(.07, .045, 5, .5, i), self.stone, bit)

    def make_S04(self):
        t0 = self.e['DODGE_APEX']
        z = self.threat_z
        g = tube([(0, math.sin(t) * -.09, 0, max(math.cos(t) * .06, .002)) for t in np.linspace(-1.5, 1.5, 7)], 8)
        self.add('Shot', g, self.stone, lambda f, _: ((0, -.05 + (f - t0) * .42, z), (float(abs(f - t0) < 13),) * 3, None))
