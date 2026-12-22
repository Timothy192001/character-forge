"""Two light rigs that share one white balance, one exposure and one lens set, plus Cycles and EEVEE presets.

White balance: 5600 K renders as neutral white in both rigs. Exposure: an 18 % grey card facing the key light reads
the same in both rigs, so materials can be compared between them. Lenses (36 mm sensor): 85 mm portrait, 50 mm full body.
"""
import bpy
import numpy as np
from mathutils import Vector

WHITE_K, LENS = 5600, dict(portrait=85, full=50, action=40)
VIEW = dict(view_transform='AgX', look='AgX - Medium High Contrast', exposure=0.7, gamma=1.0)


def kelvin(k):
    """Linear RGB of a black body, relative to the 5600 K white point (approximation by T. Helland)."""
    def rgb(k):
        t = k / 100
        r = 255 if t <= 66 else 329.698727446 * (t - 60) ** -.1332047592
        g = 99.4708025861 * np.log(t) - 161.1195681661 if t <= 66 else 288.1221695283 * (t - 60) ** -.0755148492
        b = 255 if t >= 66 else 138.5177312231 * np.log(t - 10) - 305.0447927307
        c = np.clip(np.array([r, g, b]) / 255, 0, 1)
        return np.where(c < .04045, c / 12.92, ((c + .055) / 1.055) ** 2.4)
    c = rgb(k) / rgb(WHITE_K)
    return tuple(c / (c @ [.2126, .7152, .0722]))


def collection(name):
    c = bpy.data.collections.get(name)
    if c:
        for o in list(c.objects):
            bpy.data.objects.remove(o)
    else:
        c = bpy.data.collections.new(name)
        bpy.context.scene.collection.children.link(c)
    return c


def lamp(col, name, kind, at, to, power, k, size=1., size_y=None):
    d = bpy.data.lights.new(name, kind)
    d.energy, d.color = power, kelvin(k)
    if kind == 'AREA':
        d.shape, d.size, d.size_y = 'RECTANGLE', size, size_y or size
    else:
        d.angle = np.radians(size)
    o = bpy.data.objects.new(name, d)
    o.location = at
    o.rotation_euler = (Vector(to) - Vector(at)).to_track_quat('-Z', 'Y').to_euler()
    o.visible_camera = False
    col.objects.link(o)
    return o


def ground(col, name, color, rough, haze, fade, size=120):
    """Round floor that melts into the backdrop with distance (haze = backdrop colour, fade = from / to in metres)."""
    n = 96
    ring = [(np.cos(a) * size, np.sin(a) * size, 0) for a in np.linspace(0, 2 * np.pi, n, endpoint=False)]
    me = bpy.data.meshes.new(name)
    me.from_pydata([(0, 0, 0), *[tuple(map(float, v)) for v in ring]], [], [(0, i + 1, (i + 1) % n + 1) for i in range(n)])
    o = bpy.data.objects.new(name, me)
    m = bpy.data.materials.get(name) or bpy.data.materials.new(name)
    m.use_nodes = True
    t = m.node_tree
    t.nodes.clear()
    new = lambda kind: t.nodes.new('ShaderNode' + kind)
    b, nz, rp, tc = new('BsdfPrincipled'), new('TexNoise'), new('ValToRGB'), new('TexCoord')
    b.inputs['Roughness'].default_value = rough
    nz.inputs['Scale'].default_value, nz.inputs['Detail'].default_value = 1.4, 9
    rp.color_ramp.elements[0].position, rp.color_ramp.elements[1].position = .35, .68
    rp.color_ramp.elements[0].color = (*[c * .72 for c in color], 1)
    rp.color_ramp.elements[1].color = (*[c * 1.25 for c in color], 1)
    t.links.new(tc.outputs['Object'], nz.inputs['Vector'])
    t.links.new(nz.outputs[0], rp.inputs[0])
    t.links.new(rp.outputs[0], b.inputs['Base Color'])
    far, ln, mr, mix, out = new('Emission'), new('VectorMath'), new('MapRange'), new('MixShader'), new('OutputMaterial')
    far.inputs['Color'].default_value, ln.operation, mr.interpolation_type = (*haze, 1), 'LENGTH', 'SMOOTHERSTEP'
    mr.inputs['From Min'].default_value, mr.inputs['From Max'].default_value = fade
    t.links.new(tc.outputs['Object'], ln.inputs[0])
    t.links.new(ln.outputs['Value'], mr.inputs['Value'])
    t.links.new(mr.outputs[0], mix.inputs[0])
    t.links.new(b.outputs[0], mix.inputs[1])
    t.links.new(far.outputs[0], mix.inputs[2])
    t.links.new(mix.outputs[0], out.inputs[0])
    if hasattr(m, 'cycles') and hasattr(m.cycles, 'emission_sampling'):
        m.cycles.emission_sampling = 'NONE'                               # backdrop colour only, not a lamp
    me.materials.append(m)
    col.objects.link(o)
    return o


HORIZON = dict(studio=(.018, .019, .022), daylight=(.70, .76, .82))
SKY = dict(studio=1., daylight=.525)


def world(kind):
    w = bpy.data.worlds.get('LD_World_' + kind) or bpy.data.worlds.new('LD_World_' + kind)
    w.use_nodes = True
    t = w.node_tree
    t.nodes.clear()
    out, bg = t.nodes.new('ShaderNodeOutputWorld'), t.nodes.new('ShaderNodeBackground')
    t.links.new(bg.outputs[0], out.inputs[0])
    tc, sep, rp = t.nodes.new('ShaderNodeTexCoord'), t.nodes.new('ShaderNodeSeparateXYZ'), t.nodes.new('ShaderNodeValToRGB')
    t.links.new(tc.outputs['Generated'], sep.inputs[0])
    t.links.new(sep.outputs[2], rp.inputs[0])
    t.links.new(rp.outputs[0], bg.inputs[0])
    e = rp.color_ramp.elements
    if kind == 'studio':
        e[0].position, e[0].color = 0., (*HORIZON[kind], 1)
        e[1].position, e[1].color = .8, (.040, .044, .052, 1)
    else:                                                                 # simple clear sky, identical in every engine and version
        e[0].position, e[0].color = 0., (*HORIZON[kind], 1)
        e[1].position, e[1].color = .75, (.13, .27, .62, 1)
        m = e.new(.16)
        m.color = (.46, .60, .80, 1)
    bg.inputs[1].default_value = SKY[kind]
    return w


def rig(kind, center=(0, 0, 0)):
    """kind: 'studio' (key, fill, two rims) or 'daylight' (late-morning sun and sky)."""
    for n in ('LD_Studio', 'LD_Daylight'):
        if n in bpy.data.collections:
            collection(n)
    c = np.array(center, float)
    at = lambda *p: tuple(c + p)
    aim = at(0, 0, 1.35)
    if kind == 'studio':
        col = collection('LD_Studio')
        lamp(col, 'LD_Key', 'AREA', at(2.3, -2.9, 3.1), aim, 164, 5650, 1.1, 1.4)
        lamp(col, 'LD_Fill', 'AREA', at(-3.4, -2.4, 1.7), aim, 31, 6000, 2.4, 2.4)
        lamp(col, 'LD_Rim_L', 'AREA', at(2.1, 2.9, 2.7), at(0, 0, 1.3), 200, 7200, .5, 1.8)
        lamp(col, 'LD_Rim_R', 'AREA', at(-2.5, 2.5, 2.3), at(0, 0, 1.3), 150, 6500, .5, 1.8)
        ground(col, 'LD_StudioFloor', (.050, .049, .048), .62, HORIZON[kind], (5, 22))
    elif kind == 'daylight':
        col = collection('LD_Daylight')
        lamp(col, 'LD_Sun', 'SUN', at(3.2, -3.4, 5.4), at(0, 0, 0), 2.53, 4900, .53)
        ground(col, 'LD_EarthGround', (.20, .155, .110), .95, [c * SKY[kind] for c in HORIZON[kind]], (14, 95))
    else:
        raise ValueError(kind)
    bpy.context.scene.world = world(kind)
    return col


def eevee_id():
    ids = [e.identifier for e in bpy.types.RenderSettings.bl_rna.properties['engine'].enum_items]
    return 'BLENDER_EEVEE_NEXT' if 'BLENDER_EEVEE_NEXT' in ids or bpy.app.version < (5, 0, 0) and bpy.app.version >= (4, 2, 0) else 'BLENDER_EEVEE'


def preset(engine='CYCLES', quality='preview', res=(1280, 720)):
    """quality: preview, final or draft (draft = fast CPU reel frames)."""
    s = bpy.context.scene
    r = s.render
    r.resolution_x, r.resolution_y, r.resolution_percentage, r.fps = res[0], res[1], 100, 30
    r.image_settings.file_format = 'PNG'
    r.film_transparent = False
    v = s.view_settings
    s.display_settings.display_device = 'sRGB'
    v.view_transform = VIEW['view_transform']
    v.look, v.exposure, v.gamma = VIEW['look'], VIEW['exposure'], VIEW['gamma']

    def put(o, **kw):                                                     # settings that exist in this Blender version
        for k, x in kw.items():
            if hasattr(o, k):
                setattr(o, k, x)
    if engine.upper().startswith('CYC'):
        r.engine = 'CYCLES'
        n = dict(draft=6, preview=64, final=512)[quality]
        put(s.cycles, samples=n, use_adaptive_sampling=quality != 'draft', adaptive_threshold=.01 if quality == 'final' else .03,
            use_denoising=True, denoiser='OPENIMAGEDENOISE', denoising_prefilter='FAST' if quality == 'draft' else 'ACCURATE',
            denoising_quality='FAST' if quality == 'draft' else 'HIGH',
            max_bounces=3 if quality == 'draft' else 8, diffuse_bounces=1 if quality == 'draft' else 4, glossy_bounces=1 if quality == 'draft' else 4,
            transmission_bounces=2 if quality == 'draft' else 8, transparent_max_bounces=8 if quality == 'draft' else 24,
            sample_clamp_indirect=4., caustics_reflective=False, caustics_refractive=False, blur_glossy=.5)
        put(r, use_persistent_data=True)
    else:
        r.engine = eevee_id()
        put(s.eevee, taa_render_samples=dict(draft=16, preview=64, final=256)[quality], use_raytracing=True, ray_tracing_method='SCREEN',
            use_shadows=True, shadow_ray_count=1 if quality == 'draft' else 2, shadow_step_count=6, use_fast_gi=True, gi_distance=0.0)
        if hasattr(s.eevee, 'ray_tracing_options'):
            put(s.eevee.ray_tracing_options, resolution_scale='2' if quality != 'final' else '1', use_denoise=True)
        for l in bpy.data.lights:
            put(l, use_shadow=True, use_shadow_jitter=quality == 'final')
    return s


def use_gpu():
    """Turn on a GPU for Cycles if there is one. Returns its type or None (CPU)."""
    try:
        p = bpy.context.preferences.addons['cycles'].preferences
        for t in ('METAL', 'OPTIX', 'CUDA', 'HIP', 'ONEAPI'):
            try:
                p.compute_device_type = t
            except TypeError:
                continue
            p.get_devices()
            d = [x for x in p.devices if x.type == t]
            if d:
                for x in p.devices:
                    x.use = x.type == t
                bpy.context.scene.cycles.device = 'GPU'
                return t
    except (KeyError, AttributeError):
        pass
    return None


def camera(lens='full', name='LD_Camera'):
    o = bpy.data.objects.get(name)
    if o is None:
        o = bpy.data.objects.new(name, bpy.data.cameras.new(name))
        bpy.context.scene.collection.objects.link(o)
    o.data.sensor_width, o.data.lens = 36, LENS.get(lens, lens)
    o.data.clip_start = .05
    bpy.context.scene.camera = o
    return o


def aim(cam, target, azimuth, elevation, distance):
    a, e, t = np.radians(azimuth), np.radians(elevation), Vector(target)
    cam.location = t + Vector((np.sin(a) * np.cos(e), -np.cos(a) * np.cos(e), np.sin(e))) * distance
    cam.rotation_euler = (t - cam.location).to_track_quat('-Z', 'Y').to_euler()
