"""Cinematic light rigs and the turnaround / portrait renderer for Athlete V68 (Blender 4.3.2).

One command does everything (applies the look if the file does not have it yet, lights it, renders MP4s):
    blender -b V68.blend -P lookdev/lighting_turntable.py -- --out renders

Useful options (after the `--`):
    --light studio|outdoor     3-point + double rim studio, or low sun on a dusty plain
    --engine cycles|eevee      best quality, or fast
    --quality draft|good|final
    --shots turnaround,portrait,eyes    which clips
    --stills                   one PNG per main view instead of video
    --action NAME --frame N    pose to hold (default: an idle action if there is one); --play lets it move
    --setup-only               just build the lights and camera (what pressing Run in the Text Editor does)

Frames are written as PNG first, then joined into an MP4 by Blender itself. If a render is interrupted, run the same
command again with --resume: finished frames are kept. The .blend that was opened is never saved over.
"""
import argparse
import glob
import json
import math
import os
import re
import sys
import time

import bpy
import numpy as np
from mathutils import Vector

_t = getattr(getattr(bpy.context, 'space_data', None), 'text', None)
for _d in (os.path.dirname(os.path.abspath(__file__)), os.path.dirname(bpy.path.abspath(_t.filepath)) if _t else ''):
    if os.path.isfile(os.path.join(_d, 'common.py')) and _d not in sys.path:
        sys.path.insert(0, _d)
import apply_all  # noqa: E402
import common as C  # noqa: E402

FPS = 30
QUALITY = {'draft': dict(size=720, cycles=24, eevee=16, seconds=(4, 3, 2)),
           'good': dict(size=1080, cycles=96, eevee=48, seconds=(8, 6, 4)),
           'final': dict(size=1440, cycles=256, eevee=96, seconds=(10, 8, 5))}
STILL_ANGLES = {'front': 0, 'three_quarter': 35, 'side': 90, 'back': 180, 'back_three_quarter': 215}


# ---------------------------------------------------------------------------------------------- where the character is

def subject(ch):
    """World-space framing data for the current frame: whole figure and head."""
    dg = bpy.context.evaluated_depsgraph_get()
    pts = []
    for o in [ch.body] + ch.garments:
        e = o.evaluated_get(dg)
        me = e.to_mesh()
        co = np.empty(len(me.vertices) * 3, np.float32)
        me.vertices.foreach_get('co', co)
        m = np.array(e.matrix_world)
        pts.append(co.reshape(-1, 3) @ m[:3, :3].T + m[:3, 3])
        e.to_mesh_clear()
    P = np.concatenate(pts)
    arm = ch.arm.evaluated_get(dg)
    turn = arm.matrix_world @ arm.pose.bones['Head'].matrix @ ch.arm.data.bones['Head'].matrix_local.inverted()
    L = C.landmarks(ch)
    world = lambda p: turn @ Vector(p)
    eye = L['eye']
    face = world((0, eye[1] - .012, eye[2] - .022))
    fwd = (turn.to_3x3() @ Vector((0, -1, 0))).normalized()
    lo, hi = P.min(0), P.max(0)
    mid = np.median(P, 0)
    rad = float(np.quantile(np.hypot(P[:, 0] - mid[0], P[:, 1] - mid[1]), .999))
    return dict(floor=float(lo[2]), height=float(hi[2] - lo[2]), centre=Vector((mid[0], mid[1], (lo[2] + hi[2]) / 2)),
                radius=rad, face=face, fwd=fwd, scale=turn.to_scale()[0],
                eye_l=world((eye[0], eye[1] - .014, eye[2])), eye_r=world((-eye[0], eye[1] - .014, eye[2])))


# ---------------------------------------------------------------------------------------------- lights

def _empty(name, at):
    C.remove(name)
    o = bpy.data.objects.new(name, None)
    o.empty_display_size = .3
    o.location = at
    C.collection().objects.link(o)
    return o


def _light(name, kind, power, colour, parent, at, target, **props):
    C.remove(name)
    li = bpy.data.lights.new(name, kind)
    li.energy, li.color = power, colour
    for k, v in props.items():
        setattr(li, k, v)
    o = bpy.data.objects.new(name, li)
    C.collection().objects.link(o)
    o.parent = parent
    o.location = at
    o.rotation_euler = (Vector(target) - Vector(at)).to_track_quat('-Z', 'Y').to_euler()
    return o


def _polar(az, el, dist):
    """az: degrees, 0 = in front of the character (camera side), + = toward the character's left. el: degrees up."""
    a, e = math.radians(az), math.radians(el)
    return Vector((math.sin(a) * math.cos(e), -math.cos(a) * math.cos(e), math.sin(e))) * dist


def _world(name):
    w = bpy.data.worlds.get(name) or bpy.data.worlds.new(name)
    w.use_nodes = True
    w.node_tree.nodes.clear()
    bpy.context.scene.world = w
    return w, C.Nodes(w.node_tree)


def clear_rig():
    for o in [o for o in bpy.data.objects if o.name.startswith(C.PREFIX + 'Light') or o.name.startswith(C.PREFIX + 'Set')]:
        C.remove(o.name)


def studio(s, face=False):
    """Soft key, weak fill, two hard rims, a hair light and an eye light, on a dark sweep with a pool of light behind.
    The whole set hangs on LDK_LightRig, so it turns with the camera: the character appears to turn on a table."""
    clear_rig()
    h = s['height'] / 1.95                                          # light distances and powers follow the figure's size
    rig = _empty(C.PREFIX + 'LightRig', (s['centre'].x, s['centre'].y, s['floor']))
    chest, head = (0, 0, 1.35 * h), (0, 0, 1.78 * h)
    aim = head if face else chest
    k = h * h
    at = lambda az, el, d, base=aim: Vector(base) + _polar(az, el, d * h)
    _light(C.PREFIX + 'Light_Key', 'AREA', (230 if face else 330) * k, (1, .905, .80), rig, at(-42, 34, 2.6), aim, shape='RECTANGLE',
           size=.85 * h, size_y=1.15 * h)
    _light(C.PREFIX + 'Light_Fill', 'AREA', 42 * k, (.74, .85, 1), rig, at(52, 8, 3.2), aim, shape='DISK', size=1.9 * h)
    _light(C.PREFIX + 'Light_RimL', 'AREA', 300 * k, (.72, .85, 1), rig, at(142, 24, 2.7), chest, shape='RECTANGLE',
           size=.30 * h, size_y=1.7 * h)
    _light(C.PREFIX + 'Light_RimR', 'AREA', 230 * k, (1, .84, .66), rig, at(-138, 30, 2.7), chest, shape='RECTANGLE',
           size=.28 * h, size_y=1.6 * h)
    _light(C.PREFIX + 'Light_Top', 'AREA', 38 * k, (.90, .95, 1), rig, at(180, 74, 1.9, head), head, shape='DISK', size=.5 * h)
    _light(C.PREFIX + 'Light_Eye', 'AREA', 7 * k, (1, .95, .88), rig, at(8, -4, 1.9, head), head, shape='DISK', size=.35 * h)
    glow = _light(C.PREFIX + 'Light_Backdrop', 'SPOT', 520 * k, (.62, .74, .92), rig, (0, 1.9 * h, .35 * h),
                  (0, 4.6 * h, 1.5 * h), spot_size=math.radians(105), spot_blend=1, shadow_soft_size=.4 * h)
    glow.data.use_shadow = False

    # seamless backdrop: floor running into a wall
    n, prof = 48, []
    for y in np.linspace(-9, 3.4, 14):
        prof.append((y, 0))
    for a in np.linspace(0, 90, 14)[1:]:
        prof.append((3.4 + 1.5 * math.sin(math.radians(a)), 1.5 - 1.5 * math.cos(math.radians(a))))
    prof.append((4.9, 9))
    V = [((x * h), y * h, z * h) for y, z in prof for x in np.linspace(-11, 11, n)]
    F = [(j * n + i, j * n + i + 1, (j + 1) * n + i + 1, (j + 1) * n + i) for j in range(len(prof) - 1) for i in range(n - 1)]
    C.remove(C.PREFIX + 'Set_Sweep')
    me = bpy.data.meshes.new(C.PREFIX + 'Set_Sweep')
    me.from_pydata(V, [], F)
    me.shade_smooth()
    mat, N = C.material(C.PREFIX + 'Sweep')
    p = N.new('ShaderNodeTexCoord').outputs['Object']
    m = N.noise(p, 1.3, 5, .6)
    N.output(N.principled(Base_Color=N.mix(m, (.040, .042, .046), (.070, .073, .078)),
                          Roughness=N.mixf(m, .50, .72), Specular_IOR_Level=.3).outputs[0])
    N.layout()
    me.materials.append(mat)
    o = bpy.data.objects.new(me.name, me)
    C.collection().objects.link(o)
    o.parent = rig
    w, N = _world(C.PREFIX + 'StudioWorld')
    bg = N.new('ShaderNodeBackground')
    N.put(bg.inputs['Color'], (.55, .68, 1))
    bg.inputs['Strength'].default_value = .012
    w.node_tree.links.new(bg.outputs[0], N.new('ShaderNodeOutputWorld').inputs[0])
    return dict(rig=rig, exposure=-.75)


def outdoor(s, face=False, sun_az=128, sun_el=9):
    """Last light on a dry plain: a low warm sun raking from behind, cool sky fill, dust haze in the distance.
    The sun stays put while the camera travels round, so every side shows a different light."""
    clear_rig()
    h = s['height'] / 1.95
    rig = _empty(C.PREFIX + 'LightRig', (s['centre'].x, s['centre'].y, s['floor']))
    d = _polar(sun_az, sun_el, 1)
    _light(C.PREFIX + 'Light_Sun', 'SUN', 9.0, (1, .66, .38), None, s['centre'] + d * 8, s['centre'],
           angle=math.radians(1.1))
    chest, head = (0, 0, 1.35 * h), (0, 0, 1.78 * h)
    # camera-side bounce: what a reflector or pale ground would give the face inside the hood
    k = h * h
    _light(C.PREFIX + 'Light_Bounce', 'AREA', (62 if face else 74) * k, (1, .84, .68), rig,
           Vector(head) + _polar(-38, 6, 2.6 * h), head, shape='RECTANGLE', size=1.5 * h, size_y=1.1 * h)
    _light(C.PREFIX + 'Light_Eye', 'AREA', 5 * k, (.92, .95, 1), rig, Vector(head) + _polar(6, 3, 2.0 * h), head,
           shape='DISK', size=.4 * h)
    _light(C.PREFIX + 'Light_SkyFill', 'AREA', 60 * k, (.55, .72, 1), rig, Vector(chest) + _polar(60, 48, 3.6 * h), chest,
           shape='DISK', size=2.6 * h)

    w, N = _world(C.PREFIX + 'DuskWorld')
    # painted dusk, the same in both engines: ember at the horizon, dusty rose, then steel blue; brighter near the sun
    dirs = N.v('NORMALIZE', N.new('ShaderNodeTexCoord').outputs['Generated'])
    up = N.sep(dirs)[2]
    col = N.mix(N.smooth(up, -.02, .16), (.80, .40, .20), (.42, .30, .28))
    col = N.mix(N.smooth(up, .08, .42), col, (.105, .150, .235))
    col = N.mix(N.smooth(up, .40, 1.0), col, (.040, .066, .125))
    near = N.sat(N.v('DOT_PRODUCT', dirs, tuple(d)))
    col = N.v('ADD', col, N.v('SCALE', (1, .50, .20), scale=N.add(N.mul(N.m('POWER', near, 5), .55),
                                                                 N.mul(N.m('POWER', near, 60), 2.2))))
    streak = N.smooth(N.noise(N.v('MULTIPLY', dirs, (1, 1, 6.5)), 2.1, 7, .60, .5), .47, .72)
    lit = N.mix(near, (.30, .25, .28), (1.15, .60, .32))
    col = N.mix(N.mul(streak, N.smooth(up, .03, .16), N.smooth(up, .85, .3), .55), col, lit)
    bg = N.new('ShaderNodeBackground')
    N.put(bg.inputs['Color'], col)
    bg.inputs['Strength'].default_value = .55
    w.node_tree.links.new(bg.outputs[0], N.new('ShaderNodeOutputWorld').inputs[0])

    # ground: fine near the feet, coarse and hilly far away
    n_r, n_a = 90, 180
    rr = np.r_[0, np.geomspace(.12, 420, n_r)] * h
    rng = np.random.default_rng(11)
    ph, V = rng.uniform(0, 6.28, (7, 3)), []
    for r in rr:
        for i in range(n_a):
            a = 2 * math.pi * i / n_a
            x, y = r * math.sin(a), -r * math.cos(a)
            rough = sum(math.sin(x * f + ph[k, 0]) * math.sin(y * f * 1.1 + ph[k, 1]) / f
                        for k, f in enumerate((.35, .8, 1.7, 3.6)))
            near = min(1, max(0, (r - 1.2 * h) / (5 * h)))
            ridge = max(0, (r / h - 120) / 300)
            z = rough * .10 * near + ridge * h * (15 + 11 * math.sin(3 * a + ph[4, 0]) + 7 * math.sin(7 * a + ph[5, 0])
                                                  + 3.5 * math.sin(17 * a + ph[6, 0]) + 1.5 * math.sin(41 * a))
            V.append((x, y, z))
    F = [(j * n_a + i, j * n_a + (i + 1) % n_a, (j + 1) * n_a + (i + 1) % n_a, (j + 1) * n_a + i)
         for j in range(len(rr) - 1) for i in range(n_a)]
    C.remove(C.PREFIX + 'Set_Ground')
    me = bpy.data.meshes.new(C.PREFIX + 'Set_Ground')
    me.from_pydata(V, [], F)
    me.shade_smooth()
    mat, N = C.material(C.PREFIX + 'Ground')
    p = N.new('ShaderNodeTexCoord').outputs['Object']
    big, mid, fine = N.noise(p, .35, 5, .6), N.noise(p, 3.2, 6, .62), N.noise(p, 55, 4, .65)
    stone = N.smooth(N.voronoi(p, 9), .20, .10)
    stone = N.mul(stone, N.smooth(N.noise(p, 1.7, 2), .52, .62))
    c = N.mix(N.smooth(N.add(N.mul(big, .5), N.mul(mid, .5)), .38, .62), (.085, .060, .040), (.190, .138, .092))
    c = N.mix(N.mul(fine, .5), c, N.v('MULTIPLY', c, (.55, .53, .50)))
    c = N.mix(N.mul(stone, .7), c, (.105, .092, .080))
    nrm = N.bump(N.add(N.mul(mid, .6), N.mul(fine, .22), N.mul(stone, .5)), .05 * h, .7)
    b = N.principled(Base_Color=c, Roughness=.92, Specular_IOR_Level=.2, Normal=nrm)
    # dust haze: far ground melts into the light at the horizon
    dist = N.new('ShaderNodeCameraData').outputs['View Distance']
    haze = N.new('ShaderNodeEmission')
    N.put(haze.inputs['Color'], (.66, .36, .20))
    N.put(haze.inputs['Strength'], .40)
    mx = N.new('ShaderNodeMixShader')
    lp = N.new('ShaderNodeLightPath').outputs['Is Camera Ray']
    N.put(mx.inputs[0], N.mul(lp, .88, N.inv(N.m('POWER', 2.718, N.m('DIVIDE', dist, -130 * h)))))
    N.put(mx.inputs[1], b.outputs[0])
    N.put(mx.inputs[2], haze.outputs[0])
    N.output(mx.outputs[0])
    N.layout()
    me.materials.append(mat)
    o = bpy.data.objects.new(me.name, me)
    o.location = (s['centre'].x, s['centre'].y, s['floor'])
    C.collection().objects.link(o)
    return dict(rig=rig, exposure=.15)


LIGHTS = {'studio': studio, 'outdoor': outdoor}


# ---------------------------------------------------------------------------------------------- cameras

def camera():
    C.remove(C.PREFIX + 'Camera')
    cd = bpy.data.cameras.new(C.PREFIX + 'Camera')
    cd.sensor_width = 36
    cd.clip_start, cd.clip_end = .01, 2000
    o = bpy.data.objects.new(cd.name, cd)
    C.collection().objects.link(o)
    bpy.context.scene.camera = o
    return o


def _look(cam, at, target):
    cam.location = at
    cam.rotation_euler = (Vector(target) - Vector(at)).to_track_quat('-Z', 'Y').to_euler()


def _yaw(v):
    return math.atan2(v.x, -v.y)


def pose_camera(cam, rig, s, shot, t, still_angle=None):
    """Place camera (and the light set that travels with it) for one shot at time t (0..1)."""
    sc = bpy.context.scene
    aspect = sc.render.resolution_y / sc.render.resolution_x
    cd = cam.data
    ease = t * t * (3 - 2 * t)
    face_yaw = _yaw(s['fwd'])
    if shot == 'turnaround':
        cd.lens = 75
        cd.dof.use_dof = False
        a = 2 * math.pi * t if still_angle is None else math.radians(still_angle)
        half_h, half_w = s['height'] / 2 * 1.10, s['radius'] * 1.12
        fov = cd.sensor_width / (2 * cd.lens)                       # half width of view at 1 m (landscape or portrait)
        fw, fh = (fov, fov * aspect) if aspect <= 1 else (fov / aspect, fov)
        d = max(half_h / fh, half_w / fw) + s['radius'] * .4
        mid = s['centre']
        at = mid + Vector((math.sin(a) * d, -math.cos(a) * d, .06 * s['height']))
        _look(cam, at, mid)
        rig.rotation_euler = (0, 0, a)
        rig.location = (mid.x, mid.y, s['floor'])
    elif shot == 'portrait':
        cd.lens = 90
        a = face_yaw + math.radians(-30 + 58 * ease if still_angle is None else still_angle)
        d = (1.28 - .22 * ease) * s['scale'] / 1.09 * (1 if aspect >= 1 else 1.25 / max(aspect, .5))
        pitch = -.02 + min(.0, s['fwd'].z) * .55                    # meet a lowered face part of the way
        tgt = s['face'] + Vector((0, 0, .012))
        _look(cam, tgt + Vector((math.sin(a) * d, -math.cos(a) * d, pitch * d)), tgt)
        rig.rotation_euler = (0, 0, face_yaw)
        rig.location = (s['face'].x, s['face'].y, s['floor'])
    else:                                                           # eyes
        cd.lens = 100
        a = face_yaw + math.radians(-16 + 32 * ease if still_angle is None else still_angle)
        d = .52 * s['scale'] / 1.09
        tgt = (s['eye_l'] + s['eye_r']) / 2
        _look(cam, tgt + Vector((math.sin(a) * d, -math.cos(a) * d, min(0, s['fwd'].z) * .8 * d)), tgt)
        rig.rotation_euler = (0, 0, face_yaw)
        rig.location = (s['face'].x, s['face'].y, s['floor'])
    if shot != 'turnaround':
        near = min((s['eye_l'], s['eye_r']), key=lambda e: (e - cam.location).length)
        cd.dof.use_dof = True
        cd.dof.focus_distance = (cam.matrix_basis.inverted() @ near).z * -1
        cd.dof.aperture_fstop = 5.6 if shot == 'portrait' else 11
    C.set_detail_for_camera(cam, max(sc.render.resolution_x, sc.render.resolution_y))


# ---------------------------------------------------------------------------------------------- render settings

def pick_device(want='auto'):
    """Use the graphics card for Cycles when there is one (Apple Metal, NVIDIA, AMD, Intel)."""
    if want != 'cpu':
        pref = getattr(bpy.context.preferences.addons.get('cycles'), 'preferences', None)
        for kind in ('METAL', 'OPTIX', 'CUDA', 'HIP', 'ONEAPI'):
            try:
                pref.compute_device_type = kind
                pref.refresh_devices()
                gpus = [d for d in pref.devices if d.type == kind]
            except Exception:                                       # this kind is not in this Blender build
                continue
            if gpus:
                for d in pref.devices:
                    d.use = d.type == kind
                bpy.context.scene.cycles.device = 'GPU'
                C.log('rendering on', ', '.join(d.name for d in gpus))
                return
        if want == 'gpu':
            raise SystemExit('[lookdev] --device gpu: no supported graphics card found')
    bpy.context.scene.cycles.device = 'CPU'
    C.log('rendering on the processor (CPU)')


def configure(engine, q, size, samples, device, portrait_format=False):
    sc, r = bpy.context.scene, bpy.context.scene.render
    r.engine = 'CYCLES' if engine == 'cycles' else 'BLENDER_EEVEE_NEXT'
    w, h = size
    r.resolution_x, r.resolution_y, r.resolution_percentage = w, h, 100
    r.fps, r.fps_base = FPS, 1
    r.film_transparent = False
    r.use_motion_blur = False
    r.image_settings.file_format = 'PNG'
    r.image_settings.color_mode = 'RGB'
    r.use_compositing = r.use_sequencer = False
    r.hair_type = 'STRIP'
    r.hair_subdiv = 1
    vs = sc.view_settings
    vs.view_transform = 'AgX'
    try:
        vs.look = 'AgX - Medium High Contrast'
    except TypeError:
        pass
    vs.gamma = 1
    if engine == 'cycles':
        c = sc.cycles
        c.samples = samples or q['cycles']
        c.use_adaptive_sampling, c.adaptive_threshold = True, .015
        c.max_bounces, c.diffuse_bounces, c.glossy_bounces = 10, 3, 4
        c.transmission_bounces, c.transparent_max_bounces = 8, 12
        c.caustics_reflective = c.caustics_refractive = False
        c.sample_clamp_indirect = 6
        c.use_denoising = False
        try:
            c.denoiser = 'OPENIMAGEDENOISE'
            c.use_denoising = True
            c.denoising_input_passes = 'RGB_ALBEDO_NORMAL'
        except TypeError:
            C.log('this Blender build has no denoiser; use more --samples')
        r.use_persistent_data = True
        pick_device(device)
    else:
        e = sc.eevee
        e.taa_render_samples = samples or q['eevee']
        e.use_raytracing = True
        e.ray_tracing_method = 'SCREEN'
        e.ray_tracing_options.resolution_scale = '2'
        e.use_shadows = True
        e.use_shadow_jitter_viewport = True
        e.shadow_ray_count, e.shadow_step_count = 2, 8
        e.use_fast_gi = True
        for li in bpy.data.lights:
            if li.name.startswith(C.PREFIX):
                li.use_shadow_jitter = True
                li.shadow_maximum_resolution = .0005


def choose_pose(ch, action=None, frame=None):
    """Hold a natural pose for the shots. Only this session is changed."""
    ad = ch.arm.animation_data or ch.arm.animation_data_create()
    act = None
    if action:
        act = bpy.data.actions.get(action)
        if not act:
            names = ', '.join(a.name for a in list(bpy.data.actions)[:40])
            raise SystemExit(f'[lookdev] No action called {action!r}. Some that exist: {names}')
    elif not ad.action:
        idle = [a for a in bpy.data.actions if re.search(r'idle', a.name, re.I)
                and any(c.data_path.startswith('pose.bones') for c in a.fcurves)]
        act = min(idle, key=lambda a: len(a.name)) if idle else None
    if act:
        ad.use_nla = False
        ad.action = act
        ch.arm.data.pose_position = 'POSE'
    act = ad.action
    f = frame if frame is not None else int(act.frame_range[0]) if act else bpy.context.scene.frame_current
    bpy.context.scene.frame_set(f)
    C.log('pose:', act.name if act else 'as saved in the file', 'frame', f)
    return act, f


# ---------------------------------------------------------------------------------------------- output

def encode(pattern_dir, out):
    """Join PNG frames into an H.264 MP4 with Blender's own encoder (no other program needed)."""
    frames = sorted(glob.glob(os.path.join(pattern_dir, '*.png')))
    img = bpy.data.images.load(frames[0])
    w, h = img.size
    bpy.data.images.remove(img)
    sc = bpy.data.scenes.new(C.PREFIX + 'Encode')
    se = sc.sequence_editor_create()
    st = se.sequences.new_image('frames', frames[0], 1, 1)
    for f in frames[1:]:
        st.elements.append(os.path.basename(f))
    st.frame_final_duration = len(frames)
    sc.frame_start, sc.frame_end = 1, len(frames)
    r = sc.render
    r.resolution_x, r.resolution_y, r.resolution_percentage = w, h, 100
    r.fps, r.fps_base = FPS, 1
    r.use_sequencer, r.use_compositing = True, False
    sc.view_settings.view_transform = 'Standard'                    # frames already carry the film look
    sc.sequencer_colorspace_settings.name = 'sRGB'
    r.image_settings.file_format = 'FFMPEG'
    r.ffmpeg.format, r.ffmpeg.codec = 'MPEG4', 'H264'
    r.ffmpeg.constant_rate_factor, r.ffmpeg.ffmpeg_preset = 'HIGH', 'GOOD'
    r.ffmpeg.gopsize, r.ffmpeg.audio_codec = 15, 'NONE'
    r.use_file_extension = False
    r.filepath = os.path.abspath(out)
    bpy.ops.render.render(animation=True, scene=sc.name)
    bpy.data.scenes.remove(sc)
    if not os.path.isfile(out) or os.path.getsize(out) < 1000:
        raise SystemExit('[lookdev] The video could not be written; the PNG frames are in ' + pattern_dir)
    C.log(f'video: {out} ({len(frames)} frames, {w}x{h}, {os.path.getsize(out) / 1e6:.1f} MB)')


def render_all(ch, a):
    q = QUALITY[a.quality]
    size = a.size or q['size']
    tall = (int(size * .8) // 2 * 2, size // 2 * 2)                 # 4:5, suits a standing figure and a face
    act, f0 = choose_pose(ch, a.action, a.frame)
    s = subject(ch)
    out = os.path.abspath(a.out)
    os.makedirs(out, exist_ok=True)
    cam = camera()
    sc = bpy.context.scene
    made = []
    for light in a.light.split(','):
        for shot in a.shots.split(','):
            L = LIGHTS[light](s, face=shot != 'turnaround')
            configure(a.engine, q, tall, a.samples, a.device)
            sc.view_settings.exposure = L['exposure'] + a.exposure
            tag = f'{shot}_{light}_{a.engine}'
            if a.stills:
                views = STILL_ANGLES if shot == 'turnaround' else {'': 24 if shot == 'portrait' else 6}
                if a.views and shot == 'turnaround':
                    views = {v: STILL_ANGLES[v] for v in a.views.split(',')}
                for name, ang in views.items():
                    pose_camera(cam, L['rig'], s, shot, 0, ang)
                    sc.render.filepath = os.path.join(out, tag + (f'_{name}' if name else '') + '.png')
                    t0 = time.time()
                    bpy.ops.render.render(write_still=True)
                    C.log(f'still: {sc.render.filepath} ({time.time() - t0:.0f} s)')
                    made.append(sc.render.filepath)
                continue
            sec = a.seconds or q['seconds'][('turnaround', 'portrait', 'eyes').index(shot)]
            n = max(2, int(round(sec * FPS)))
            folder = os.path.join(out, 'frames_' + tag)
            os.makedirs(folder, exist_ok=True)
            skip = ('resume', 'out', 'device', 'save', 'light', 'shots')
            key = json.dumps([n, tall, act.name if act else None, f0, bpy.data.filepath,
                              {k: v for k, v in sorted(vars(a).items()) if k not in skip}])
            note = os.path.join(folder, 'settings.json')
            keep = a.resume and os.path.isfile(note) and open(note).read() == key
            if not keep:
                for old in glob.glob(os.path.join(folder, 'f_*.png')):
                    os.remove(old)
                with open(note, 'w') as fh:
                    fh.write(key)
            C.log(f'{tag}: {n} frames at {tall[0]}x{tall[1]}')
            t0, done = time.time(), 0
            for i in range(n):
                path = os.path.join(folder, f'f_{i:04d}.png')
                if keep and os.path.isfile(path) and os.path.getsize(path) > 0:
                    continue
                if a.play and act:
                    lo, hi = act.frame_range
                    sc.frame_set(int(lo + (f0 - lo + i) % max(1, hi - lo)))
                    if shot != 'turnaround':
                        s = subject(ch)
                pose_camera(cam, L['rig'], s, shot, i / n if shot == 'turnaround' else i / (n - 1))
                sc.render.filepath = path + '.part.png'             # a half-written frame is never mistaken for a good one
                bpy.ops.render.render(write_still=True)
                os.replace(sc.render.filepath, path)
                done += 1
                if done in (1, 5) or done % 30 == 0:
                    per = (time.time() - t0) / done
                    C.log(f'  frame {i + 1}/{n}, {per:.1f} s each, about {per * (n - i - 1) / 60:.0f} min left')
            mp4 = os.path.join(out, tag + '.mp4')
            encode(folder, mp4)
            made.append(mp4)
    return made


def main():
    p = argparse.ArgumentParser(prog='lighting_turntable')
    p.add_argument('--out', default='lookdev_renders')
    p.add_argument('--light', default='studio', help='studio, outdoor or studio,outdoor')
    p.add_argument('--engine', choices=('cycles', 'eevee'), default='cycles')
    p.add_argument('--quality', choices=QUALITY, default='good')
    p.add_argument('--shots', default='turnaround,portrait', help='any of turnaround,portrait,eyes')
    p.add_argument('--stills', action='store_true')
    p.add_argument('--views', help='with --stills: ' + ','.join(STILL_ANGLES))
    p.add_argument('--size', type=int, help='picture height in pixels')
    p.add_argument('--samples', type=int)
    p.add_argument('--seconds', type=float)
    p.add_argument('--exposure', type=float, default=0.)
    p.add_argument('--device', choices=('auto', 'gpu', 'cpu'), default='auto')
    p.add_argument('--action')
    p.add_argument('--frame', type=int)
    p.add_argument('--play', action='store_true')
    p.add_argument('--resume', action='store_true')
    p.add_argument('--no-look', action='store_true', help='light the file as it is, without applying the look')
    p.add_argument('--setup-only', action='store_true')
    p.add_argument('--save', help='write the lit scene to a new .blend')
    apply_all.add_arguments(p)
    a = p.parse_args(apply_all.script_args())
    for s, ok in ((a.light, LIGHTS), (a.shots, ('turnaround', 'portrait', 'eyes')), (a.views or 'front', STILL_ANGLES)):
        bad = [x for x in s.split(',') if x not in ok]
        if bad:
            p.error(f'unknown {bad}; choose from {list(ok)}')
    if a.no_look or C.PREFIX + 'Skin' in bpy.data.materials:
        ch = C.find_character(a.armature, a.body)
    else:
        ch = apply_all.apply(a)
    if a.setup_only or not bpy.app.background:
        choose_pose(ch, a.action, a.frame)
        s = subject(ch)
        size = a.size or QUALITY[a.quality]['size']
        L = LIGHTS[a.light.split(',')[0]](s)
        configure(a.engine, QUALITY[a.quality], (int(size * .8) // 2 * 2, size // 2 * 2), a.samples, a.device)
        bpy.context.scene.view_settings.exposure = L['exposure'] + a.exposure
        pose_camera(camera(), L['rig'], s, a.shots.split(',')[0], 0, 24)
        C.log('lights and camera are set up. Press F12 to render this view.')
    else:
        for f in render_all(ch, a):
            C.log('done:', f)
    if a.save:
        apply_all.safe_save(a.save)


if __name__ == '__main__':
    main()
