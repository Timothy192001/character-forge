"""Multi-angle MP4 demo reel with a metrics HUD, rendered headless in Blender 4.3.2.

Every action is rendered from three cameras into image sequences; Blender's own video editor then lays them out
with the HUD and writes an H.264 MP4, so no outside tools are needed. The water, ice and stone shapes are simple
preview props driven by the event markers. They only exist in temporary scenes and are removed afterwards.
"""
import math
import os
import shutil
import tempfile
import time

import bpy
import numpy as np
from mathutils import Matrix, Vector

import ws_rig

VIEWS = {'hero': (38, 5.4, .45, 50), 'side': (90, 5.6, .20, 50), 'back': (-140, 5.6, .90, 50)}   # yaw, dist, rise, mm
W, H = 1280, 720
PANES = {'hero': (0, 0, 860, 620), 'side': (864, 312, 416, 308), 'back': (864, 0, 416, 308)}      # x, y from bottom, w, h
TAIL = 24                                                         # frames to hold each result on screen


def options(p):
    p.add_argument('--video', action='store_true', help='render water_stone_showcase.mp4')
    p.add_argument('--stills', action='store_true', help='render key-frame stills instead of the full reel')
    p.add_argument('--no-fx', action='store_true', help='leave out the preview water, ice and stone')
    p.add_argument('--samples', type=int, default=8, help='Cycles samples per pixel (default 8)')
    p.add_argument('--denoise', action='store_true', help='denoise each frame (smoother, about three times slower)')
    p.add_argument('--engine', choices=('CYCLES', 'BLENDER_EEVEE_NEXT'), default='CYCLES',
                   help='CYCLES works everywhere; EEVEE is faster but needs a GPU or display')
    p.add_argument('--frames-dir', help='keep and reuse rendered frames here')
    p.add_argument('--render-only', action='store_true', help='render the frames but do not write the MP4')
    p.add_argument('--compose-only', action='store_true', help='write the MP4 from frames already in --frames-dir')


def mat(name, color, rough=.4, emit=0., alpha=1.):
    m = bpy.data.materials.new('WSQA_' + name)
    m.use_nodes = True
    b = next(n for n in m.node_tree.nodes if n.type == 'BSDF_PRINCIPLED')
    for k, v in (('Base Color', (*color, 1)), ('Roughness', rough), ('Alpha', alpha),
                 ('Emission Color', (*color, 1)), ('Emission Strength', emit)):
        b.inputs[k].default_value = v
    return m


class Stage:
    """A temporary scene that links the character and holds floor, lights, cameras and props."""

    def __init__(self, arm, args):
        self.arm, self.args = arm, args
        self.home = bpy.context.scene
        self.made = []
        sc = self.scene = bpy.data.scenes.new('WSQA_Showcase')
        for o in [arm] + ws_rig.deform_meshes(arm):
            sc.collection.objects.link(o)
        r = sc.render
        r.engine = args.engine
        r.fps, r.fps_base = 30, 1
        r.image_settings.file_format = 'PNG'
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
        w = bpy.data.worlds.new('WSQA_World')
        w.use_nodes = True
        bg = next(n for n in w.node_tree.nodes if n.type == 'BACKGROUND')
        bg.inputs[0].default_value, bg.inputs[1].default_value = (.42, .50, .60, 1), .50
        sc.world = self.world = w
        # checker floor, half-metre squares, so any foot slide would be easy to see
        fl = self.mesh('Floor', [(-30, -30, 0), (30, -30, 0), (30, 30, 0), (-30, 30, 0)], [(0, 1, 2, 3)],
                       mat('Floor', (.3, .3, .3), .9))
        nt = fl.data.materials[0].node_tree
        ck, tc = nt.nodes.new('ShaderNodeTexChecker'), nt.nodes.new('ShaderNodeTexCoord')
        ck.inputs['Scale'].default_value = 2.
        ck.inputs['Color1'].default_value, ck.inputs['Color2'].default_value = (.30, .30, .29, 1), (.37, .37, .36, 1)
        nt.links.new(tc.outputs['Object'], ck.inputs['Vector'])
        nt.links.new(ck.outputs['Color'], next(n for n in nt.nodes if n.type == 'BSDF_PRINCIPLED').inputs['Base Color'])
        # suns give crisp, nearly noise-free light, so a few samples are enough
        for name, frm, power, soft, col in (('Key', (3.2, -4., 4.6), 2.1, 2.5, (1, .95, .88)),
                                            ('Fill', (-4.2, -2.6, 2.6), .55, 8, (.75, .86, 1)),
                                            ('Rim', (-2.2, 4.4, 3.4), 2.4, 2, (.85, .93, 1))):
            li = bpy.data.lights.new('WSQA_' + name, 'SUN')
            li.energy, li.angle, li.color = power, math.radians(soft), col
            self.obj(name, li).rotation_euler = (-Vector(frm)).to_track_quat('-Z', 'Y').to_euler()
        self.cam = self.obj('Camera', bpy.data.cameras.new('WSQA_Camera'))
        sc.camera = self.cam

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
        yaw, dist, rise, lens = VIEWS[view]
        a = math.radians(yaw)
        at = Vector(focus)
        loc = at + Vector((math.sin(a) * dist, -math.cos(a) * dist, rise))
        self.cam.location = loc
        self.cam.rotation_euler = (at - loc).to_track_quat('-Z', 'Y').to_euler()
        self.cam.data.lens = lens
        x = self.scene.render
        x.resolution_x, x.resolution_y, x.resolution_percentage = PANES[view][2], PANES[view][3], 100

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


# ---------------------------------------------------------------- preview props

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

    def __init__(self, st, meta):
        self.st, self.code = st, meta['code']
        self.e = {e['name']: e['frame'] for e in meta['events']}
        self.meta = meta
        self.water = mat('Water', (.10, .45, .75), .08, .25, .72)
        self.ice = mat('Ice', (.62, .86, .97), .15, .12, .80)
        self.stone = mat('Stone', (.30, .25, .20), .95)
        self.parts = []
        fn = getattr(self, 'make_' + self.code, None)
        if fn and not meta['action'].endswith('Mirror_v01'):
            fn()
        self.on = bool(self.parts) or self.code == 'W05'

    def add(self, name, geo, m, fn, smooth=False):
        o = self.st.mesh(name, *geo, m, smooth)
        self.parts.append((o, fn))
        return o

    def update(self, f, hands):
        for o, fn in self.parts:
            loc, scale, rot = fn(f, hands)
            vis = min(scale) > .003
            o.hide_render = not vis
            if vis:
                o.matrix_world = Matrix.LocRotScale(Vector(loc), rot, Vector(scale))

    def orb(self, a, b, hands='lr', r=.085):
        g = tube([(0, math.sin(t) * -r, 0, max(math.cos(t) * r, .002)) for t in np.linspace(-1.5, 1.5, 9)])
        for s in hands:
            self.add('Orb' + s, g, self.water, lambda f, h, s=s: (
                Vector(h[s]) + Vector((0, -.07, .07)), (ramp(f, a, a + 6) * (1 - ramp(f, b - 1, b + 2)),) * 3, None), True)

    def make_W01(self):
        on, off = self.e['JET_ON'], self.e['JET_OFF']
        self.orb(self.e['WATER_GATHER'] - 3, on, 'l')
        g = np.random.default_rng(1)
        rings = [(.02 * g.normal(), -t * 4.2, .02 * g.normal() - .25 * t * t, .030 + .075 * t + .014 * math.sin(t * 40))
                 for t in np.linspace(0, 1, 40)]

        def jet(f, h):
            grow, cut = ramp(f, on - 1, on + 4), ramp(f, off, off + 6)
            k = max(grow - cut, 0)
            p = Vector(h['l']) + Vector((0, -.12 - 4.2 * cut * grow, .03))
            return p, (1 - .4 * cut if k > .004 else 0, k, 1 - .4 * cut), None
        self.add('Jet', tube(rings), self.water, jet, True)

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
        z = self.meta['threat_z']
        g = tube([(0, math.sin(t) * -.09, 0, max(math.cos(t) * .06, .002)) for t in np.linspace(-1.5, 1.5, 7)], 8)
        self.add('Shot', g, self.stone, lambda f, _: ((0, -.05 + (f - t0) * .42, z), (float(abs(f - t0) < 13),) * 3, None))


# ---------------------------------------------------------------- rendering

def anchors(arm):
    mw = arm.matrix_world
    pb = arm.pose.bones
    root = mw @ pb['root'].matrix @ (mw @ arm.data.bones['root'].matrix_local).inverted()
    return {'l': (mw @ pb['middle_01_l'].matrix).translation, 'r': (mw @ pb['middle_01_r'].matrix).translation,
            'root': (root.translation, root.to_quaternion())}


def focus_track(arm, play, n):
    """Smooth camera target: follows the travel, but stays steady while the character works on the spot."""
    p = []
    for f in range(1, n + 1):
        play.frame(f)
        p.append((arm.matrix_world @ arm.pose.bones['pelvis'].matrix).translation[:])
    p = np.array(p)
    root = p - p[0]
    k = np.exp(-.5 * (np.arange(-14, 15) / 6.) ** 2)
    k /= k.sum()
    sm = np.stack([np.convolve(np.pad(root[:, i], 14, 'edge'), k, 'valid') for i in range(3)], 1)
    big = np.ptp(sm, axis=0)
    gain = np.array([.0 if big[0] < .3 else .8, .0 if big[1] < .3 else .9, .0 if big[2] < .3 else .80])
    return np.array([0, -.10, 1.02]) + sm * gain


def render(arm, actions, a, out, jobs):
    """jobs: {action name: (frames, views)}"""
    st = Stage(arm, a)
    old = bpy.context.window.scene
    bpy.context.window.scene = st.scene
    try:
        with ws_rig.Playback(arm) as play:
            rest = ws_rig.rest_world(arm)
            for act, meta in actions:
                frames, views = jobs[act.name]
                meta = {**meta, 'threat_z': rest['spine_03'][2] - .05}
                play.play(act)
                fx = None if a.no_fx else Effects(st, meta)
                foc = focus_track(arm, play, meta['frames'][1])
                t = time.time()
                for f in frames:
                    play.frame(f)
                    if fx:
                        fx.update(f, anchors(arm))
                    for v in views:
                        path = os.path.join(out, act.name, f'{v}_{f:04d}.png')
                        if os.path.exists(path):
                            continue
                        st.look(v, foc[f - 1])
                        st.scene.render.filepath = path
                        bpy.ops.render.render(write_still=True, scene=st.scene.name)
                for o in ([o for o, _ in fx.parts] if fx else []):
                    st.made.remove(o)
                    bpy.data.objects.remove(o)
                print(f'  rendered {act.name}: {len(frames)} frames x {len(views)} views in {time.time() - t:.0f} s')
    finally:
        bpy.context.window.scene = old
        st.close()


# ---------------------------------------------------------------- composing with Blender's video editor

GOOD, BAD, INK, DIM = (.45, .95, .55, 1), (1, .38, .32, 1), (1, 1, 1, 1), (.66, .73, .80, 1)
BOARD = [('foot_slide_mm', 'Foot slide', '{:.1f} mm'), ('ground_penetration_mm', 'Ground', '{:.1f} mm'),
         ('joint_violations', 'Joint limits', '{:.0f} over'), ('balance_mm', 'Balance', '{:.0f} mm'),
         ('hood_margin_mm', 'Hood gap', '{:.0f} mm'), ('skirt_margin_mm', 'Coat gap', '{:.0f} mm'),
         ('face_visible_pct', 'Face', '{:.0f} %'), ('silhouette_pct', 'Silhouette', '{:.0f} %')]


class Reel:
    def __init__(self, path):
        sc = self.sc = bpy.data.scenes.new('WSQA_Reel')
        sc.sequence_editor_create()
        self.sq = sc.sequence_editor.sequences
        r = sc.render
        r.resolution_x, r.resolution_y, r.resolution_percentage = W, H, 100
        r.fps, r.fps_base = 30, 1
        r.use_sequencer = True
        r.image_settings.file_format = 'FFMPEG'
        r.ffmpeg.format, r.ffmpeg.codec = 'MPEG4', 'H264'
        r.ffmpeg.constant_rate_factor, r.ffmpeg.ffmpeg_preset = 'MEDIUM', 'GOOD'
        r.ffmpeg.gopsize, r.ffmpeg.audio_codec = 15, 'NONE'
        r.filepath = path
        sc.view_settings.view_transform = 'Standard'
        self.t = 1

    def text(self, s, x, y, a, b, size=20, color=INK, ch=10, align='LEFT'):
        t = self.sq.new_effect(name='t', type='TEXT', channel=ch, frame_start=a, frame_end=b)
        t.text, t.font_size, t.color, t.location = s, size, color, (x / W, y / H)
        if hasattr(t, 'anchor_x'):                                # Blender 4.4 renamed these
            t.anchor_x, t.anchor_y, t.alignment_x = align, 'CENTER', align
        else:
            t.align_x, t.align_y = align, 'CENTER'
        t.use_shadow = False
        t.blend_type = 'ALPHA_OVER'
        return t

    def fill(self, color, x, y, w, h, a, b, ch):
        c = self.sq.new_effect(name='c', type='COLOR', channel=ch, frame_start=a, frame_end=b)
        c.color = color[:3]
        c.blend_type, c.blend_alpha = 'ALPHA_OVER', color[3] if len(color) > 3 else 1
        c.transform.scale_x, c.transform.scale_y = w / W, h / H
        c.transform.offset_x, c.transform.offset_y = x + w / 2 - W / 2, y + h / 2 - H / 2
        return c

    def pane(self, view, files, a, ch):
        x, y, w, h = PANES[view]
        s = self.sq.new_image(name=view, filepath=files[0], channel=ch, frame_start=a, fit_method='ORIGINAL')
        for f in files[1:]:
            s.elements.append(os.path.basename(f))
        s.colorspace_settings.name = 'sRGB'
        s.transform.offset_x, s.transform.offset_y = x + w / 2 - W / 2, y + h / 2 - H / 2
        s.blend_type = 'ALPHA_OVER'
        return s

    def chapter(self, meta, res, folder):
        n = meta['frames'][1]
        a, z = self.t, self.t + n + TAIL
        bar = PANES['hero'][3]
        self.fill((.045, .055, .070), 0, 0, W, H, a, z, 1)
        for i, v in enumerate(PANES):
            files = [os.path.join(folder, f'{v}_{f:04d}.png') for f in list(range(1, n + 1)) + [n] * TAIL]
            self.pane(v, files, a, 2 + i)
        ok = res['pass']
        self.text(res['title'], 20, H - 30, a, z, 34, ch=6)
        self.text(meta['purpose'], 20, H - 72, a, z, 12.5, DIM, 7)
        self.text('PASS' if ok else 'FAIL', W - 20, H - 32, a, z, 36, GOOD if ok else BAD, 8, 'RIGHT')
        for i, (v, s) in enumerate((('hero', 'front 3/4'), ('side', 'side'), ('back', 'back 3/4'))):
            x, y, w, h = PANES[v]
            self.text(s, x + 12, y + h - 16, a, z, 14, INK, 9 + i)
        # result board: whole-clip worst values against their limits
        for i, (k, label, fmt) in enumerate(BOARD):
            m = res['metrics'][k]
            x = 505 + (i % 4) * 160
            y = H - 22 - (i // 4) * 42
            self.text(label, x, y, a, z, 13, DIM, 14 + 2 * i)
            self.text(fmt.format(m['value']), x, y - 18, a, z, 17, GOOD if m['pass'] else BAD, 15 + 2 * i)
        # live line: this frame's numbers
        self.fill((.02, .025, .035, .72), 0, 0, PANES['hero'][2], 34, a, z, 32)
        pf = res['per_frame']
        for f in range(1, n + 1):
            b = a + f if f < n else z
            s = (f'frame {f:02d}/{n}    slide {pf["foot_slide_mm"][f-1]:4.1f} mm    ground {pf["ground_penetration_mm"][f-1]:3.1f} mm    '
                 f'balance {pf["balance_mm"][f-1]:3.0f} mm    face {pf["face_visible_pct"][f-1]:3.0f} %')
            self.text(s, 14, 17, a + f - 1, b, 16, INK, 33)
        ev = sorted(meta['events'], key=lambda e: e['frame'])
        for e, nx in zip(ev, ev[1:] + [None]):
            s = a + e['frame'] - 1
            stop = min(s + 16, a + nx['frame'] - 1 if nx else z)
            if stop > s:
                self.fill((.95, .70, .20, 1), PANES['hero'][2] - 262, bar - 40, 250, 28, s, stop, 34)
                self.text(e['name'].replace('_', ' ') + f'  f{e["frame"]}', PANES['hero'][2] - 137, bar - 26, s, stop, 17,
                          (.05, .04, .02, 1), 35, 'CENTER')
        self.t = z

    def title(self, results, standin, n=60):
        a, z = self.t, self.t + n
        ok = sum(r['pass'] for r in results)
        self.fill((.045, .055, .070), 0, 0, W, H, a, z, 1)
        self.text('Water & Stone bending', 80, 470, a, z, 60, ch=6)
        self.text(f'{len(results)} actions, 30 fps, Athlete V68 65-bone rig', 80, 400, a, z, 26, DIM, 7)
        self.text(f'{ok} of {len(results)} pass motion and robe QA', 80, 330, a, z, 30, GOOD if ok == len(results) else BAD, 8)
        if standin:
            self.text('Shown on the stand-in body and preview robe, not the final Athlete V68', 80, 270, a, z, 20, DIM, 9)
        self.t = z

    def write(self):
        self.sc.frame_start, self.sc.frame_end = 1, self.t - 1
        old = bpy.context.window.scene
        bpy.context.window.scene = self.sc
        try:
            bpy.ops.render.render(animation=True, scene=self.sc.name)
        finally:
            bpy.context.window.scene = old
            bpy.data.scenes.remove(self.sc)


def make(arm, actions, results, a, out):
    res = {r['action']: r for r in results}
    if a.stills:
        d = os.path.join(out, 'stills')
        jobs = {}
        for act, meta in actions:
            f = {1, meta['frames'][1], *meta['hero_frames'], *(e['frame'] for e in meta['events'])}
            jobs[act.name] = (sorted(f), list(VIEWS))
        render(arm, actions, a, d, jobs)
        print(f'Stills in {d}')
        if not a.video:
            return
    frames = os.path.abspath(a.frames_dir) if a.frames_dir else tempfile.mkdtemp(prefix='wsqa_')
    try:
        if not a.compose_only:
            render(arm, actions, a, frames, {act.name: (range(1, m['frames'][1] + 1), list(VIEWS)) for act, m in actions})
        if a.render_only:
            return
        missing = [p for act, m in actions for v in VIEWS for f in range(1, m['frames'][1] + 1)
                   if not os.path.exists(p := os.path.join(frames, act.name, f'{v}_{f:04d}.png'))]
        if missing:
            raise ws_rig.RigError(f'{len(missing)} frames are missing, first: {missing[0]}')
        path = os.path.join(out, 'water_stone_showcase.mp4')
        reel = Reel(path)
        reel.title(results, arm.name.startswith('STANDIN_'))
        for act, meta in actions:
            reel.chapter(meta, res[act.name], os.path.join(frames, act.name))
        reel.write()
        if not os.path.exists(path) or os.path.getsize(path) < 10000:
            raise ws_rig.RigError('The MP4 was not written.')
        print(f'Showcase: {path} ({os.path.getsize(path) / 1e6:.1f} MB)')
    finally:
        if not a.frames_dir:
            shutil.rmtree(frames, ignore_errors=True)
