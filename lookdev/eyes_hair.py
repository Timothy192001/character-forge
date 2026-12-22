"""Eyes, eyelids, lashes, brows, stubble and hair for Athlete V68 (Blender 4.3.2, Cycles and EEVEE Next).

Run in Blender's Text Editor with the V68 file open, or:
    blender -b V68.blend -P lookdev/eyes_hair.py -- --iris brown --hair strands --save V68_eyes.blend

What it adds (all as separate LDK_ objects; the Body mesh is not edited):
* LDK_Eye: the white and the cornea are one continuous shell, clear over the iris and turning into white across a soft
  limbus, so there is no edge to catch the light. Behind it sit a recessed iris bowl with a real pupil opening. In Cycles
  the cornea refracts (IOR 1.376), so the iris has depth. Fine branching veins lie on the white as thin ribbons.
* LDK_Lid: a thin eyelid patch with a rounded, wet, 1 to 2 mm thick rim (see face_geometry.py). LDK_Tear: the curved
  line of tear water along both lids. LDK_Caruncle: the pink flesh in the inner corner.
* LDK_Lashes, LDK_Brows, LDK_Stubble, LDK_Fuzz: individual tapered hairs rooted on the lid rim, the brow line, the beard
  area and (very fine and pale) the cheeks.
* LDK_Hair: short swept-back hair, as real strands or as hair cards (--hair cards) for game use. It is kept inside
  the hood if there is one.
Everything copies the Body's bone weights and mirrors its blink / brow / gaze shape keys through drivers.
"""
import json
import math
import os
import sys

import bpy
import numpy as np
from mathutils import Vector

_t = getattr(getattr(bpy.context, 'space_data', None), 'text', None)
for _d in (os.path.dirname(os.path.abspath(__file__)), os.path.dirname(bpy.path.abspath(_t.filepath)) if _t else ''):
    if os.path.isfile(os.path.join(_d, 'common.py')) and _d not in sys.path:
        sys.path.insert(0, _d)
import common as C  # noqa: E402
import face_geometry as G  # noqa: E402
import skin_shader  # noqa: E402

# inner (around the pupil), main and rim colours, linear RGB
IRIS = {'brown': ((.125, .056, .020), (.056, .026, .0115), (.012, .007, .005)),
        'hazel': ((.185, .092, .026), (.080, .066, .026), (.015, .014, .009)),
        'amber': ((.280, .130, .032), (.165, .073, .017), (.030, .013, .006)),
        'green': ((.165, .108, .032), (.078, .108, .052), (.012, .021, .014)),
        'blue': ((.175, .165, .125), (.088, .148, .220), (.012, .023, .042)),
        'grey': ((.165, .160, .136), (.130, .152, .166), (.021, .027, .033))}
# melanin, redness, plain colour (for EEVEE and cards)
HAIR = {'black': (.98, .25, (.0060, .0048, .0042)), 'dark_brown': (.93, .30, (.014, .0088, .0060)),
        'brown': (.68, .55, (.055, .029, .015)), 'auburn': (.62, .95, (.080, .026, .010)),
        'blond': (.28, .45, (.33, .20, .095)), 'grey': (.18, .05, (.22, .21, .20))}
R_IRIS = .485                                                       # iris radius / eyeball radius (5.8 / 12 mm)
LIMBUS = math.asin(R_IRIS)                                          # the same, as an angle from the gaze axis
BULGE = .052                                                        # height of the cornea, in eyeball radii
unit, ease = G.unit, G.ease


# ---------------------------------------------------------------------------------------------- eye materials

def _polar(N):
    """(x, y, eye number, distance from the pupil centre). The iris edge is at 1."""
    ex, ey, seed = N.sep(N.attr(C.PREFIX + 'eye'))
    return ex, ey, seed, N.m('SQRT', N.add(N.mul(ex, ex), N.mul(ey, ey)))


def _wet_clear(N, ior, rough=0., normal=None):
    """Cornea or tear water. Cycles: true refraction, but light is let through so what lies behind is not left in the dark.
    EEVEE: a clear film with the matching mirror reflection. Returns both shaders."""
    clear = N.new('ShaderNodeBsdfTransparent').outputs[0]
    glass = N.principled(Base_Color=(1, 1, 1), Roughness=rough, IOR=ior, Transmission_Weight=1, Normal=normal,
                         Coat_Weight=.9, Coat_IOR=1.6, Coat_Roughness=.01)             # brighter than water: lashes dim the catchlight
    lp = N.new('ShaderNodeLightPath')
    cyc = N.new('ShaderNodeMixShader')
    N.put(cyc.inputs[0], N.max(lp.outputs['Is Shadow Ray'], lp.outputs['Is Diffuse Ray']))
    N.put(cyc.inputs[1], glass.outputs[0])
    N.put(cyc.inputs[2], clear)
    fr = N.new('ShaderNodeFresnel')
    N.put(fr.inputs['IOR'], 1.73)                                   # mirrors as much as the glass and its coat above
    gl = N.new('ShaderNodeBsdfAnisotropic')
    N.put(gl.inputs['Roughness'], max(rough, .03))
    for n in (fr, gl):
        N.put(n.inputs['Normal'], normal)
    eev = N.new('ShaderNodeMixShader')
    N.put(eev.inputs[0], N.mul(fr.outputs[0], N.inv(N.new('ShaderNodeNewGeometry').outputs['Backfacing'])))
    N.put(eev.inputs[1], clear)
    N.put(eev.inputs[2], gl.outputs[0])
    return cyc.outputs[0], eev.outputs[0]


def _tear_film(N, ex, ey, seed):
    """Roughness and ripple of the tear film: near mirror over the cornea, slightly broken up over the white."""
    p = N.comb(ex, ey, N.mul(seed, 7))
    rad = N.m('SQRT', N.add(N.mul(ex, ex), N.mul(ey, ey)))
    off = N.smooth(rad, .95, 1.35)
    return N.add(.012, N.mul(off, N.add(.02, N.mul(N.noise(p, 6, 2), .07)))), \
        N.bump(N.mul(N.add(N.noise(p, 3.4, 3, .6), N.mul(N.noise(p, 13, 2), .22)), off), .00011, 1)


def eye_material():
    """The outer shell: tear film over white, fading to a clear cornea over the iris."""
    mat, N = C.material(C.PREFIX + 'EyeShell')
    ex, ey, seed, rad = _polar(N)
    p = N.comb(ex, ey, N.mul(seed, 7))
    side = N.smooth(N.m('ABSOLUTE', ex), .95, 2.3)
    # colour of the white: warm near the iris, fleshier toward the corners, faintly yellow beside the iris
    c = N.mix(N.smooth(rad, 1.05, 2.5), (.640, .575, .500), (.560, .400, .340))
    c = N.mix(N.mul(N.smooth(N.noise(p, 1.5, 3), .40, .70), .30), c, (.600, .450, .390))
    c = N.mix(N.mul(N.blob(N.comb(N.m('ABSOLUTE', ex), ey, 0), (1.42, -.05, 0), (.42, .36, 1)), .38), c, (.600, .500, .330))
    # deep vessels: blurred, violet, under the surface (the sharp ones are ribbons on top)
    warp = N.v('ADD', p, N.v('SCALE', N.comb(N.sub(N.noise(p, 2.6, 3), .5), N.sub(N.noise(N.v('ADD', p, (5, 1, 3)), 2.6, 3), .5), 0), scale=.7))
    deep = N.smooth(N.m('ABSOLUTE', N.sub(N.noise(N.v('MULTIPLY', warp, (.9, 2.1, 1)), 1.25, 3, .5), .5)), .050, .004)
    c = N.mix(N.mul(deep, side, .30), c, (.400, .220, .250))
    c = N.mix(N.mul(N.smooth(rad, 1.26, .98), .90), c, (.150, .128, .118))             # limbus: the dark iris shows through
    # flesh lies close by: the white picks up a little of its colour right under the lids
    ao = N.new('ShaderNodeAmbientOcclusion', samples=6)
    N.put(ao.inputs['Distance'], .0055)
    near = N.smooth(ao.outputs['AO'], .92, .22)
    c = N.tint(c, near, (.82, .66, .61))
    rough, ripple = _tear_film(N, ex, ey, seed)
    b = N.principled(Base_Color=c, Roughness=.42, IOR=1.38, Specular_IOR_Level=.3, Subsurface_Weight=.65, Subsurface_Radius=(1, .55, .36),
                     Subsurface_Scale=.0011, Coat_Weight=1, Coat_IOR=1.6, Coat_Roughness=rough,
                     Normal=N.bump(N.noise(warp, 5, 3), .00006, 1))
    N.put(b.inputs['Coat Normal'], ripple)
    ang = N.v('NORMALIZE', N.comb(ex, ey, 0))
    uneven = N.mul(N.sub(N.noise(N.v('ADD', N.v('SCALE', ang, scale=2.3), N.comb(0, 0, N.mul(seed, 5))), 1, 3), .5), .10)
    solid = N.smooth(N.add(rad, uneven), .905, 1.085)
    for shader, engine in zip(_wet_clear(N, 1.376, 0.), ('CYCLES', 'EEVEE')):
        m = N.new('ShaderNodeMixShader')
        N.put(m.inputs[0], solid)
        N.put(m.inputs[1], shader)
        N.put(m.inputs[2], b.outputs[0])
        lp, flat = N.new('ShaderNodeLightPath'), N.new('ShaderNodeMixShader')          # shadow rays: only "how solid"
        N.put(flat.inputs[0], solid)
        N.put(flat.inputs[1], N.new('ShaderNodeBsdfTransparent').outputs[0])
        N.put(flat.inputs[2], N.new('ShaderNodeBsdfDiffuse').outputs[0])
        out = N.new('ShaderNodeMixShader')
        for s, v in zip(out.inputs, (lp.outputs['Is Shadow Ray'], m.outputs[0], flat.outputs[0])):
            N.put(s, v)
        N.output(out.outputs[0], engine)
    G.tidy(N)
    mat.surface_render_method = 'DITHERED'
    mat.use_transparent_shadow = True
    return mat


def vein_material():
    """Thin ribbons on the white. The attribute holds (across -1..1, strength, random) here."""
    mat, N = C.material(C.PREFIX + 'Veins')
    across, strength, rnd = N.sep(N.attr(C.PREFIX + 'eye'))
    body = N.sat(N.inv(N.mul(across, across)))
    c = N.mix(rnd, (.520, .085, .055), (.400, .070, .075))
    N.output(N.principled(Base_Color=c, Roughness=.35, IOR=1.38, Specular_IOR_Level=.3, Coat_Weight=1, Coat_IOR=1.376, Coat_Roughness=.05,
                          Alpha=N.mul(body, body, strength)).outputs[0])
    G.tidy(N)
    mat.surface_render_method = 'DITHERED'
    return mat


def iris_material(colour):
    """Muscle fibres from pupil to rim, darker crypts, the wavy collarette, contraction furrows, a few pigment spots."""
    inner, main, rim = IRIS[colour]
    mat, N = C.material(C.PREFIX + 'Iris')
    ex, ey, seed, rad = _polar(N)
    dx, dy, _ = N.sep(N.v('NORMALIZE', N.comb(ex, ey, 0)))
    fib = lambda k, r, o: N.comb(N.mul(dx, k), N.mul(dy, k), N.add(N.mul(rad, r), N.mul(seed, 9), o))
    sway = N.mul(N.sub(N.noise(fib(3.5, 3.2, 8), 1, 2), .5), .9)
    fib2 = lambda k, r, o: N.v('ADD', fib(k, r, o), N.comb(N.mul(dy, sway), N.mul(dx, sway, -1), 0))         # fibres curl a little
    fine = N.noise(fib2(30, 1.5, 0), 1, 3, .65, .2)
    fibres = N.noise(fib2(13, 1.2, 2), 1, 4, .62, .35)
    strand = N.smooth(N.m('ABSOLUTE', N.sub(N.noise(fib2(9.5, 1.0, 6), 1, 2, .5, .3), .5)), .085, .0)        # pale raised cords
    coarse = N.noise(fib(4.5, 1.2, 3), 1, 3, .55, .5)
    collar = N.add(.575, N.mul(N.sub(coarse, .5), .24))
    zone = N.smooth(rad, N.add(collar, .07), N.sub(collar, .07))
    crypt_n = N.new('ShaderNodeTexVoronoi', feature='SMOOTH_F1')
    N.put(crypt_n.inputs['Vector'], fib(3.1, 2.7, 5))
    N.put(crypt_n.inputs['Scale'], 1.55)
    N.put(crypt_n.inputs['Smoothness'], .35)
    crypt = N.mul(N.smooth(crypt_n.outputs['Distance'], .34, .12), N.smooth(N.m('ABSOLUTE', N.sub(rad, N.add(collar, .07))), .20, .03),
                  N.smooth(coarse, .38, .55))
    furrow = N.mul(N.smooth(N.m('ABSOLUTE', N.sub(N.m('FRACT', N.mul(N.add(rad, N.mul(coarse, .05)), 8.5)), .5)), .16, .02),
                   N.smooth(rad, .68, .80), N.smooth(rad, .99, .92), N.smooth(N.noise(fib(1.6, 0, 11), 1, 2), .42, .60))
    c = N.mix(zone, main, inner)
    c = N.mix(1, c, N.mix(N.smooth(fibres, .26, .76), (.50, .48, .47), (1.55, 1.52, 1.46)), 'MULTIPLY')
    c = N.mix(1, c, N.mix(fine, (.62, .61, .60), (1.38, 1.39, 1.40)), 'MULTIPLY')
    c = N.mix(1, c, N.mix(N.smooth(coarse, .30, .72), (.72, .70, .72), (1.25, 1.24, 1.16)), 'MULTIPLY')
    c = N.tint(c, N.mul(strand, N.inv(N.mul(zone, .4)), .50), (1.70, 1.62, 1.50))
    c = N.tint(c, N.mul(N.smooth(N.m('ABSOLUTE', N.sub(rad, collar)), .055, 0), .55), (1.7, 1.55, 1.35))
    c = N.tint(c, N.mul(crypt, .85), (.22, .20, .19))
    c = N.tint(c, N.mul(furrow, .45), (.50, .48, .46))
    spot = N.new('ShaderNodeTexVoronoi', feature='F1')
    N.put(spot.inputs['Vector'], N.comb(ex, ey, N.mul(seed, 3)))
    N.put(spot.inputs['Scale'], 3.3)
    sa, sb, _ = N.sep(spot.outputs['Color'])
    c = N.mix(N.mul(N.smooth(N.add(spot.outputs['Distance'], N.mul(fine, .06)), N.mixf(sa, .13, .24), .07), N.smooth(sb, .86, .90), .85), c, (.022, .010, .005))
    c = N.mix(N.smooth(N.add(rad, N.mul(N.sub(fibres, .5), .10)), .80, 1.01), c, rim)
    # the pupil's own dark ruff: its edge is beaded, never a clean circle
    ruff = N.add(rad, N.mul(N.sub(N.noise(fib(7, 0, 14), 1, 3, .6), .5), .050))
    c = N.mix(N.smooth(ruff, .425, .385), c, (.016, .007, .004))
    c = N.mix(N.smooth(ruff, .388, .372), c, (.0006, .0005, .0004))
    # Light bent by the cornea gathers on the far side of the iris. Casting that properly needs caustic lights, so the
    # iris is shaded as a deeper bowl than it is: the side facing away from any lamp turns toward it and lights up.
    h = N.add(N.mul(fibres, .040), N.mul(strand, .040), N.mul(fine, .016), N.mul(crypt, -.13), N.mul(zone, .05), N.mul(furrow, -.05), N.mul(rad, rad, 1.9))
    b = N.principled(Base_Color=c, Roughness=.55, Specular_IOR_Level=.22, Normal=N.bump(h, .001, 1))
    N.output(b.outputs[0])
    G.tidy(N)
    return mat


def pupil_material():
    mat, N = C.material(C.PREFIX + 'Pupil')
    N.output(N.principled(Base_Color=(.0004, .0004, .0004), Roughness=1, Specular_IOR_Level=0).outputs[0])
    return mat


def tear_material():
    mat, N = C.material(C.PREFIX + 'Tears')
    p = N.new('ShaderNodeTexCoord').outputs['Object']
    cyc, eev = _wet_clear(N, 1.336, .015, N.bump(N.noise(p, 1500, 2), .00006, 1))
    N.output(cyc, 'CYCLES')
    N.output(eev, 'EEVEE')
    G.tidy(N)
    mat.surface_render_method = 'DITHERED'
    mat.use_transparent_shadow = True
    return mat


def flesh_material():
    """The caruncle: lumpy wet pink tissue."""
    mat, N = C.material(C.PREFIX + 'Flesh')
    solid, _, _ = N.sep(N.attr(C.PREFIX + 'lid'))
    p = N.new('ShaderNodeTexCoord').outputs['Object']
    lump = N.noise(p, 900, 3, .6)
    vein = N.smooth(N.m('ABSOLUTE', N.sub(N.noise(p, 700, 2, .5, .8), .5)), .05, 0)
    c = N.mix(N.smooth(lump, .30, .70), (.440, .165, .130), (.600, .320, .255))
    c = N.mix(N.mul(vein, .45), c, (.330, .040, .035))
    b = N.principled(Base_Color=c, Roughness=.40, Subsurface_Weight=.8, Subsurface_Radius=(1, .35, .25), Subsurface_Scale=.0011, Coat_Weight=1,
                     Coat_IOR=1.36, Coat_Roughness=.07, Normal=N.bump(N.add(N.mul(lump, .20), N.mul(N.noise(p, 3200, 2), .04)), .001, 1))
    N.output(G.quick_shadows(N, b.outputs[0], solid))
    G.tidy(N)
    mat.surface_render_method = 'DITHERED'
    return mat


def hidden_material():
    mat, N = C.material(C.PREFIX + 'Hidden')
    N.output(N.new('ShaderNodeBsdfTransparent').outputs[0])
    mat.surface_render_method = 'DITHERED'
    mat.use_transparent_shadow = True
    return mat


# ---------------------------------------------------------------------------------------------- eye geometry

def shell_radius(R, angle):
    """Distance from the eyeball centre to the wet surface, by angle from the gaze axis. The cornea swells out of the
    white without a step: that is why no edge shows."""
    t = np.clip(1 - np.asarray(angle, float) / (LIMBUS * 1.35), 0, 1)
    return R * (1 + BULGE * t ** 3 * (t * (6 * t - 15) + 10))


def _dome(prof, seg):
    """Turn a profile [(radius, height along the gaze axis)] into rings. A radius of 0 closes the end."""
    V, F, prev = [], [], None
    for r, h in prof:
        if r < 1e-9:
            ring = [len(V)] * seg
            V.append((0, 0, h))
        else:
            ring = list(range(len(V), len(V) + seg))
            V += [(r * math.cos(2 * math.pi * i / seg), r * math.sin(2 * math.pi * i / seg), h) for i in range(seg)]
        if prev:
            for i in range(seg):
                f = [prev[i], prev[(i + 1) % seg], ring[(i + 1) % seg], ring[i]]
                f = [x for n, x in enumerate(f) if x not in f[:n]]
                F.append(f)
        prev = ring
    return np.array(V, float), F


def _veins(R, rng, outer):
    """Branching vessels drawn on the shell as ribbons with soft edges. Returns verts, faces, (across, strength, random).
    outer: +1 if the outer corner is on the +x side of the eye. Drawn flat, as (angle from the gaze axis) x (direction)."""
    V, F, A = [], [], []

    def grow(p, head, width, strength, depth):
        pts, w = [p], [width]
        stop = rng.uniform(1.06, 1.75) if depth == 0 else rng.uniform(1.04, 1.5)
        for k in range(rng.integers(26, 46) if depth == 0 else rng.integers(7, 22)):
            to_iris = math.atan2(-p[1], -p[0])
            turn = (to_iris - head + math.pi) % (2 * math.pi) - math.pi
            head += .10 * turn + rng.normal(0, .30)
            p = p + .030 * np.array((math.cos(head), math.sin(head)))
            if np.hypot(*p) < stop * LIMBUS:
                break
            width *= .975
            pts.append(p)
            w.append(width * rng.uniform(.75, 1.2))
            if depth < 2 and rng.random() < (.17 if depth == 0 else .09) and k > 1:
                grow(p, head + rng.choice((-1, 1)) * rng.uniform(.4, .9), width * rng.uniform(.5, .75), strength * rng.uniform(.6, .95), depth + 1)
        if len(pts) < 4:
            return
        q = G.blur(np.array(pts), 1)
        a = np.hypot(q[:, 0], q[:, 1])
        d = np.c_[q / a[:, None] * np.sin(a)[:, None], np.cos(a)]
        c = d * (shell_radius(R, a) + .000012)[:, None]
        s = unit(np.cross(np.gradient(c, axis=0), d)) * (np.array(w) * np.linspace(1, .55, len(w)))[:, None]
        b, r = len(V), rng.random()
        fade = strength * np.minimum(1, np.minimum(np.arange(len(q)) / 3 + .1, (len(q) - 1 - np.arange(len(q))) / 6))
        for i in range(len(q)):
            for x in (-1, 0, 1):
                V.append(c[i] + s[i] * x)
                A.append((x, fade[i], r))
        for i in range(len(q) - 1):
            for x in (0, 1):
                F.append((b + i * 3 + x, b + i * 3 + x + 1, b + i * 3 + x + 4, b + i * 3 + x + 3))
    for k in range(24):
        inner = k % 5 < 2
        th = (math.pi if (outer > 0) == inner else 0) + rng.normal(0, .42)
        a0 = rng.uniform(1.15, 1.5)
        p = a0 * np.array((math.cos(th), math.sin(th)))
        grow(p, th + math.pi + rng.normal(0, .5), rng.uniform(.000030, .000074), rng.uniform(.14, .52) * (1.15 if inner else 1), 0)
    for k in range(26):                                             # the fine red bed that is densest near the corners
        th = (0 if k % 2 else math.pi) + rng.normal(0, .8)
        p = rng.uniform(.85, 1.35) * np.array((math.cos(th), math.sin(th)))
        grow(p, rng.uniform(0, 6.28), rng.uniform(.000018, .000036), rng.uniform(.08, .28), 1)
    return np.array(V), F, np.array(A)


def eye_parts(R, pupil=.37, seg=128, outer=1, seed=0):
    """Pieces for one eye, gaze along +Z: list of (slot, verts, faces, attribute). Slots: shell, iris, pupil, veins."""
    ri = R_IRIS * R
    zl = R * math.cos(LIMBUS)
    ang = np.r_[np.linspace(math.pi, 2.0, 9)[:-1], np.linspace(2.0, .95, 22)[:-1], np.linspace(.95, 0, 64)]
    r = shell_radius(R, ang)
    v, f = _dome([(0 if a < 1e-6 or a > 3.1415 else x * math.sin(a), x * math.cos(a)) for a, x in zip(ang, r)], seg)
    a = np.arctan2(np.hypot(v[:, 0], v[:, 1]), v[:, 2]) / LIMBUS    # keeps growing round the back, unlike x and y
    out = [(0, v, f, np.c_[unit(v[:, :2] + 1e-12) * a[:, None], np.zeros(len(v))])]
    s = np.linspace(-.05, 1, 40)
    bowl = [(ri * (1 - x * (1 - pupil)), zl - R * (.022 + .078 * math.sin(max(x, 0) * 1.9) / math.sin(1.9) - .012 * max(x, 0) ** 6 + .30 * max(-x, 0)))
            for x in s]
    v, f = _dome(bowl, seg)
    out.append((1, v, f, np.c_[v[:, :2] / ri, np.zeros(len(v))]))
    rp, hp = bowl[-1]
    v, f = _dome([(rp * 1.01, hp - .002 * R), (rp * 1.05, hp - .10 * R), (0, hp - .12 * R)], seg)
    out.append((2, v, f, np.c_[v[:, :2] / ri, np.zeros(len(v))]))
    out.append((3, *_veins(R, np.random.default_rng(40 + seed), outer)))
    return out


def _frame(axis):
    z = unit(np.asarray(axis, float))
    x = unit(np.cross((0, 0, 1), z))                                # keeps +Y of the eye pointing up the face
    return np.stack((x, np.cross(z, x), z), 1)


def build_eyes(ch, colour='brown'):
    L = C.landmarks(ch)
    for tag in 'LR':
        for n in ('Tear', 'Lid', 'Caruncle'):
            C.remove(f'{C.PREFIX}{n}_{tag}')
    mats = [eye_material(), iris_material(colour), pupil_material(), vein_material()]
    objs = []
    M = _frame((0, -1, 0))
    for i, (c, R) in enumerate(G.eyes(ch)):
        tag = 'L' if c[0] > 0 else 'R'
        V, F, fm, at, base = [], [], [], [], 0
        outer = 1 if M[0, 0] * c[0] > 0 else -1
        for slot, v, f, a in eye_parts(R, outer=outer, seed=i):
            if slot < 3:
                a[:, 2] = i
            V.append(v @ M.T + c)
            F += [[x + base for x in q] for q in f]
            fm += [slot] * len(f)
            at.append(a)
            base += len(v)
        o = C.new_mesh(ch, f'{C.PREFIX}Eye_{tag}', np.concatenate(V), F, mats, fm, {C.PREFIX + 'eye': np.concatenate(at)})
        if L['eye_src']:
            src, idx = L['eye_src'][i]
            C.follow(ch, o, np.concatenate(V), src, subset=idx, rigid=idx)
        else:
            o.vertex_groups.new(name='Head').add(list(range(base)), 1, 'REPLACE')
            o.modifiers.new('Armature', 'ARMATURE').object = ch.arm
        G.under_lids(ch, o, i, lambda d, axis, R=R: shell_radius(R, np.arccos(np.clip(d @ axis, -1, 1))))
        lid = G.eyelids(ch).get(tag)
        if lid and not any('eye' in g.name.lower() for g in o.vertex_groups):          # unless the rig has eye bones
            own = {o.vertex_groups[g.group].name: g.weight for g in o.data.vertices[0].groups}
            skin = G.lid_ride(ch, lid)
            G.ride(o, {b: .9 * skin.get(b, 0) + .1 * own.get(b, 0) for b in {*own, *skin}})
        objs.append(o)
    # hide the grey placeholder eyes without deleting them
    hide = hidden_material()
    for o in {s[0] for s in L['eye_src']}:
        faces = sorted(L['eye_faces'][o.name])
        if len(faces) == len(o.data.polygons):
            for s in range(max(1, len(o.material_slots))):
                C.override(o, s, hide)
        else:
            C.assign_faces(o, faces, hide)
    objs += build_lids(ch)
    C.log('eyes built:', colour, [o.name for o in objs])
    return objs


# ---------------------------------------------------------------------------------------------- lids, tear line, caruncle

def build_lids(ch):
    out, tear, flesh = [], tear_material(), flesh_material()
    skin = bpy.data.materials.get(C.PREFIX + 'Skin')
    lid_skin = skin_shader.lid_material(skin) if skin else None
    to_local = np.array(ch.to_rig(ch.body).inverted())
    for tag, d in G.eyelids(ch).items():
        c, R, s = d.c, d.R, d.s
        M, K = len(d.q), len(d.rows)
        with_eye = G.lid_ride(ch, d)
        if lid_skin:                                                # without the skin material the patch would not match the face
            V = d.rows.reshape(-1, 3)
            F = [(j * M + i, (j + 1) * M + i, (j + 1) * M + (i + 1) % M, j * M + (i + 1) % M)[::s] for j in range(K - 1) for i in range(M)]
            info = np.c_[np.repeat(d.wet, M), d.fade.ravel(), np.tile(d.upper, K)]
            o = C.new_mesh(ch, f'{C.PREFIX}Lid_{tag}', V, F, [lid_skin], None,
                           {C.PREFIX + 'rest': V @ to_local[:3, :3].T + to_local[:3, 3], C.PREFIX + 'lid': info})
            own = np.empty(len(V) * 3, np.float32)
            o.data.vertices.foreach_get('normal', own)
            w = d.blend.reshape(-1, 1)
            n = unit(own.reshape(-1, 3) * (1 - w) + G.body_normals(ch, V) * w)          # shaded like the skin it blends into
            _copy_uv(ch, o, V)
            o.data.normals_split_custom_set_from_vertices(n.tolist())
            root = d.rows.copy()                                    # the rim turns as one piece with the lid's edge
            root[:len(G.RIM)] = d.rows[G.LASH_ROW]
            out.append(G.ride(G.stick(ch, o, root.reshape(-1, 3), (c, 1)), with_eye, np.repeat([*G.WITH_EYE, *[0] * len(G.PATCH)], M)))

        # Tear line. Water climbs both the eye and the lid, so its surface is hollow: a curve pulled into the corner.
        ang = np.arccos(np.clip(-d.dirs(0)[:, 1], -1, 1))
        rng = np.random.default_rng(3)
        lump = G.blur(rng.normal(0, 1, M), 5, True)
        lump = 1 + .30 * lump / np.abs(lump).max()
        size = np.where(d.upper > 0, .60, 1.) * (1 + .7 * ease(d.u, .22, .02)) * G.blur(lump, 2, True) * ease(d.u, 1.0, .90) + .12
        reach, rise = .00050 * size, .00040 * size
        eye_r = shell_radius(R, ang)
        A = d.at(-reach, eye_r + .000004)
        Kn = d.at(-.00002, eye_r + .00003)
        up = np.minimum(eye_r + rise, R + d.thick * .72)
        share = np.clip((up - R) / d.thick, .1, 1)
        tau = np.interp(share, [h for _, h in G.RIM[1:]], [t * 1e-3 for t, _ in G.RIM[1:]])
        B = d.at(tau - .00001, up)
        t = np.linspace(0, 1, 9)[:, None, None]
        V = ((1 - t) ** 2 * A + 2 * t * (1 - t) * Kn + t * t * B).reshape(-1, 3)
        F = [(j * M + i, (j + 1) * M + i, (j + 1) * M + (i + 1) % M, j * M + (i + 1) % M)[::s] for j in range(8) for i in range(M)]
        o = C.new_mesh(ch, f'{C.PREFIX}Tear_{tag}', V, F, [tear])
        out.append(G.ride(G.stick(ch, o, np.tile(d.rows[G.LASH_ROW], (9, 1)), (c, 1)), with_eye, np.repeat(np.linspace(1, .55, 9), M)))

        # Caruncle and the fold beside it, filling the inner corner between the lids.
        na, nv = 40, 26
        span = d.a[-1] - d.a[0]
        az = d.a[0] + span * np.linspace(-.035, .20, na)
        v = np.linspace(-.12, 1.12, nv)
        lo, hi = np.interp(az, d.a, d.lo), np.interp(az, d.a, d.up)
        gx, gv = np.meshgrid((az - d.a[0]) / span, v, indexing='ij')
        half = np.maximum((hi - lo) / 2, math.radians(13) * ease((az - d.a[0]) / span, .11, 0))    # reaches under the lids
        el = ((lo + hi) / 2)[:, None] + half[:, None] * (2 * gv - 1)
        lens = np.clip(1 - ((2 * gv - 1) * (half / np.maximum((hi - lo) / 2, 1e-6))[:, None]) ** 2, 0, 1)
        gx = gx + .040 * (2 * gv - 1) ** 2 + .008 * np.sin(gv * 9 + 1)                 # both have a crescent-shaped front
        bump = .00105 * np.exp(-((gx - .046) / .034) ** 2) * lens ** .6
        fold = .00034 * np.exp(-((gx - .125) / .018) ** 2) * lens ** .4
        sink = .00004 * ease(gx, .15, .20) - .00014 * ease(gx, .13, .06)              # clear of the eye, which rides a hair looser
        dirs = G.gaze_dir(np.broadcast_to(az[:, None], el.shape), el, s)
        base = shell_radius(R, np.arccos(np.clip(-dirs[..., 1], -1, 1)))
        V = (c + dirs * (base + bump + fold - sink + .00004)[..., None]).reshape(-1, 3)
        F = [(i * nv + j, (i + 1) * nv + j, (i + 1) * nv + j + 1, i * nv + j + 1)[::s] for i in range(na - 1) for j in range(nv - 1)]
        info = np.stack((ease(gx, .185, .115), gv, gx), -1).reshape(-1, 3)              # solid in the corner, melting into the white
        o = C.new_mesh(ch, f'{C.PREFIX}Caruncle_{tag}', V, F, [flesh], None, {C.PREFIX + 'lid': info})
        out.append(G.ride(G.stick(ch, o, np.repeat(d.rows[G.LASH_ROW][:1], len(V), 0), turn=False), with_eye))
    for o in out:
        me = o.data
        c = next(d.c for t, d in G.eyelids(ch).items() if o.name.endswith(t))
        if 'Lid' in o.name:
            continue
        if sum((p.center - Vector(c)).normalized().dot(p.normal) for p in me.polygons) < 0:
            C.log('note: flipped', o.name)
            me.flip_normals()
    return out


def _copy_uv(ch, o, points):
    """Give a patch the Body's texture coordinates, so a painted skin texture carries on across it."""
    src = ch.body.data.uv_layers.active
    if not src:
        return
    from mathutils.interpolate import poly_3d_calc
    tree, poly, P = C.landmarks(ch)['tree'], C.landmarks(ch)['tree_faces'], ch.rest(ch.body)
    uv = np.empty((len(points), 2))
    for i, a in enumerate(points):
        p, _, f, _ = tree.find_nearest(Vector(a))
        q = ch.body.data.polygons[poly[f]]
        w = poly_3d_calc([Vector(P[j]) for j in q.vertices], p)
        uv[i] = sum(np.array(src.data[l].uv) * x for l, x in zip(q.loop_indices, w))
    vi = np.empty(len(o.data.loops), np.int32)
    o.data.loops.foreach_get('vertex_index', vi)
    o.data.uv_layers.new(name=src.name).data.foreach_set('uv', uv[vi].astype(np.float32).ravel())


# ---------------------------------------------------------------------------------------------- hair shaders

def hair_material(name, colour, cards=False, rough=.30, pale=0.):
    """Melanin-based hair. A hair sends light back three ways: a colourless mirror line off its surface (R), light that
    passes through and glows (TT), and light that bounces inside and comes back coloured (TRT). Dark hair has weak TT.
    The surface line is held at about half strength, or strong back lights would turn dark hair silver.
    pale: 0 to 1, takes pigment out (lashes and stubble tips, down on the cheek)."""
    mel, red, flat = HAIR[colour]
    mel *= 1 - pale
    flat = tuple(x + (y - x) * pale for x, y in zip(flat, (.50, .38, .27)))
    mat, N = C.material(C.PREFIX + name)
    if cards:
        u, t, seed = N.sep(N.attr(C.PREFIX + 'strand'))             # across the card, root to tip, random (+ 1 at the hairline)
        fringe, seed = N.m('FLOOR', seed), N.m('FRACT', seed)
        bend = lambda k: N.mul(N.sub(N.noise(N.comb(N.mul(seed, 53), N.mul(t, 2), k), 1, 1), .5), .14)
        lock = N.noise(N.comb(N.add(N.mul(N.add(u, bend(3)), 7), N.mul(seed, 310)), N.mul(t, .5), N.mul(seed, 11)), 1, 1, .5, .2)
        s = N.comb(N.add(N.mul(N.add(u, bend(0)), 30), N.mul(seed, 910)), N.mul(t, .7), N.mul(seed, 37))
        strands = N.noise(s, 1, 2, .6, .15)
        edge = N.mul(N.smooth(u, 0, .30), N.smooth(u, 1, .70))
        # solid near the root, breaking up into locks and then separate hairs before the tip and along both sides
        cut = N.add(.33, N.mul(N.m('POWER', t, 1.5), .36), N.mul(N.inv(edge), .27), N.mul(N.smooth(t, .16, 0), .24),
                    N.mul(N.sub(.5, lock), N.smooth(t, .2, .9), .30), N.mul(fringe, N.smooth(t, .42, 0), N.mixf(lock, .02, .34)))
        alpha = N.m('GREATER_THAN', strands, cut)
        c = N.mix(N.smooth(strands, .35, .75), tuple(x * .45 for x in flat), tuple(x * 1.8 for x in flat))
        c = N.mix(1, c, N.mix(seed, (.70, .70, .70), (1.38, 1.33, 1.27)), 'MULTIPLY')
        c = N.tint(c, N.smooth(t, .40, 0), (.40, .40, .40))         # the roots sit in shadow
        c = N.tint(c, N.smooth(t, .55, 1), (1.35, 1.24, 1.12))      # and the ends are bleached a little by the sun
        # Flat cards mirror the lamps like foil unless the shine is weak, rough and different on every hair.
        shine = N.mul(N.smooth(strands, .45, .80), N.smooth(t, .05, .45), N.mixf(lock, .10, .34))
        b = N.principled(Base_Color=c, Roughness=N.add(rough + .16, N.mul(seed, .10)), IOR=1.45,
                         Specular_IOR_Level=shine, Specular_Tint=(.95, .80, .66), Alpha=alpha, Normal=N.bump(strands, .00025, .5))
        N.output(b.outputs[0])
        mat.surface_render_method = 'DITHERED'
        G.tidy(N)
        return mat
    if name == 'HairStrands':
        info = N.new('ShaderNodeHairInfo')
        t, rnd = info.outputs['Intercept'], info.outputs['Random']
    else:
        _, t, rnd = N.sep(N.attr(C.PREFIX + 'strand'))
    other = N.m('FRACT', N.mul(rnd, 37.7))                          # a second random number for each hair
    h = N.new('ShaderNodeBsdfHairPrincipled', model='HUANG', parametrization='MELANIN')
    faded = N.mul(N.smooth(other, .90, .99), .14)                   # one hair in ten is noticeably lighter
    N.put(h.inputs['Melanin'], N.sat(N.add(mel, N.mul(N.sub(rnd, .5), .12), N.mul(t, t, -.10), N.mul(faded, -1))))
    for k, v in (('Melanin Redness', N.sat(N.add(red, N.mul(N.sub(other, .5), .35)))), ('Roughness', N.add(rough, N.mul(other, .10))),
                 ('Aspect Ratio', .80), ('IOR', 1.55), ('Random Color', 0), ('Random Roughness', .2), ('Random', rnd),
                 ('Reflection', N.mixf(other, .30, .62)), ('Transmission', .80), ('Secondary Reflection', 1.)):
        N.put(h.inputs[k], v)
    N.output(h.outputs[0], 'CYCLES')
    c = N.mix(1, tuple(flat), N.mix(rnd, (.62, .62, .62), (1.45, 1.40, 1.33)), 'MULTIPLY')
    c = N.tint(c, t, (1.35, 1.27, 1.18))
    b = N.principled(Base_Color=c, Roughness=rough + .14, Specular_IOR_Level=.30, Specular_Tint=(1, .88, .76), Sheen_Weight=.06, Sheen_Roughness=.3,
                     Sheen_Tint=tuple(min(1, x * 12) for x in flat))
    N.output(b.outputs[0], 'EEVEE')
    G.tidy(N)
    return mat


# ---------------------------------------------------------------------------------------------- lashes, brows, beard, down

def _clumped(own, lead, pull):
    """Bend each hair toward the leader of its tuft, more toward the tip. own, lead: H x K x 3."""
    t = np.linspace(0, 1, own.shape[1])[None, :, None]
    return own + (lead - own) * np.asarray(pull)[:, None, None] * t ** 1.25


def build_lashes(ch, mat, upper=42, lower=32):
    """upper, lower: number of tufts (2 to 4 lashes each). They leave the outer edge of the lid rim, dip, then curl."""
    out = []
    for tag, d in G.eyelids(ch).items():
        rng = np.random.default_rng(5 + (tag == 'R'))
        paths, rad = [], []
        for top, tufts, length, thick in ((1, upper, .0080, .000040), (0, lower, .0048, .000027)):
            ids = np.where(d.upper == top)[0]
            ids = ids[np.argsort(d.u[ids])]
            u, rows = d.u[ids], d.rows[:, ids]

            def edge(q, row):
                a = [np.interp(q, u, rows[int(row), :, k]) * (1 - row % 1) + np.interp(q, u, rows[int(row) + 1, :, k]) * (row % 1) for k in range(3)]
                return np.array(a)

            def lash(q, row, ln, wob):
                root = edge(q, row)
                fwd = unit(root - d.c)
                away = edge(q, 8) - edge(q, 3)
                away = unit(away - fwd * away.dot(fwd))
                along = unit(edge(min(q + .02, 1), 5) - edge(max(q - .02, 0), 5)) * (q - .40) * (1.15 if top else 1.45)
                d0 = unit(fwd + along * .6 - away * (.38 if top else .10) + wob)
                d1 = unit(fwd * (.50 if top else .80) + along * 1.1 + away * (1.05 if top else .62) + wob * 1.4)
                t = np.linspace(0, 1, 8)[:, None]
                return root - fwd * .00012 + ln * (d0 * t + (d1 - d0) * t ** 2.1 * .62)
            for q in np.linspace(.135 if top else .20, .975, tufts) + rng.normal(0, .006, tufts):
                size = length * (.40 + .62 * math.sin(math.pi * min(1, .06 + .74 * q))) * rng.uniform(.82, 1.08)
                if not top and rng.random() < .12:
                    continue
                lead = lash(np.clip(q, .12, .985), 5., size, rng.normal(0, .09, 3))
                n = rng.choice((2, 3, 4), p=(.3, .45, .25)) if top else rng.choice((1, 2, 3), p=(.35, .45, .2))
                own = np.array([lash(np.clip(q + rng.normal(0, .009), .12, .985), rng.uniform(4.2, 5.8), size * rng.uniform(.62, 1.04),
                                     rng.normal(0, .11, 3)) for _ in range(n)])
                paths.append(_clumped(own, lead[None], rng.uniform(.25, .85, n)))
                rad.append(thick * rng.uniform(.72, 1.15, n))
        out.append(G.hairs(ch, f'Lashes_{tag}', np.concatenate(paths), np.concatenate(rad), mat, (d.c, 1.35), power=1.7))
        G.ride(out[-1], G.lid_ride(ch, d), np.full(len(out[-1].data.vertices), G.WITH_EYE[G.LASH_ROW]))
    if out:
        C.log('lashes built:', [o.name for o in out])
    return out


def build_brows(ch, mat, count=820, fine=250, strays=54):
    """Hairs stand up at the inner end, sweep up and out along the lower edge, and down and out along the upper edge, so
    the two sides meet in a soft ridge. Toward every edge they get finer, shorter and fewer."""
    L, tree = C.landmarks(ch), C.landmarks(ch)['tree']
    for o in ch.extras:                                             # follow an existing brow mesh, then hide it
        if C.RE_BROW.search(o.name):
            for s in range(max(1, len(o.material_slots))):
                C.override(o, s, hidden_material())
    xs, zc, half = G.brow_line(ch)
    k9, out = np.linspace(0, 1, 9), []
    slope = np.gradient(zc, xs)
    for tag, s in (('L', 1), ('R', -1)):
        rng = np.random.default_rng(8 + (s < 0))
        paths, rad = [], []
        while len(paths) < count + fine + strays:
            i = len(paths)
            kind = 0 if i < count else 1 if i < count + fine else 2  # main, fine edge hairs, strays
            if kind == 2:
                q, v = rng.uniform(-.09, .96), rng.choice((-1, -1, 1)) * rng.uniform(1.15, 2.0)
            else:
                q, v = rng.beta(1.12, 1.22), np.clip(rng.normal(0, .54 if kind == 0 else .84), -1.35, 1.35)
                full = float(ease(q - .05 * abs(v), .0, .17) * (1 - .62 * ease(q, .66, 1)))     # sparse at both ends
                if rng.random() > .10 + .90 * full:
                    continue
            x = np.interp(q, k9, xs) + min(q, 0) * .05
            z = np.interp(q, k9, zc) + v * np.interp(q, k9, half) + rng.normal(0, .0003)
            p, n, _, _ = tree.ray_cast(Vector((s * x, L['nose'][1] - .2, z)), Vector((0, 1, 0)))
            if p is None:
                continue
            p, n = np.array(p), np.array(n)
            flow = unit(np.array((s * 1., 0, np.interp(q, k9, slope))))
            lean = math.radians(np.interp(q, (0, .10, .28, .60, 1), (86, 62, 34, 14, -4)) - v * np.interp(q, (0, .15, 1), (4, 26, 22)) + rng.normal(0, 8))
            d = flow * math.cos(lean) + np.array((0, 0, 1)) * math.sin(lean)
            d = unit(d - n * d.dot(n))
            bend = unit(flow - n * flow.dot(n))
            thin = 1 - .32 * min(1, abs(v)) - (.22 if kind else 0)
            ln = np.interp(q, (0, .2, .7, 1), (.0056, .0084, .0086, .0056)) * rng.uniform(.62, 1.1) * thin
            t = np.linspace(0, 1, 6)[:, None]
            lift = rng.uniform(.00025, .0012)
            pts = p + n * (.0001 + lift * np.sin(t * 2.5)) + ln * (d * t + (bend - d) * t * t * rng.uniform(.15, .45))
            fixed = [pts[0] - n * .0003]
            for a in pts[1:]:                                       # hug the brow ridge, never sink into it
                hp, hn, _, _ = tree.find_nearest(Vector(a))
                g = (Vector(a) - hp).dot(hn)
                fixed.append(np.array(Vector(a) + hn * max(0, .00022 - g)))
            paths.append(np.array(fixed))
            rad.append(rng.uniform(.000036, .000055) * thin)
        out.append(G.hairs(ch, f'Brows_{tag}', np.array(paths), np.array(rad), mat))
    C.log('brows built:', count + fine + strays, 'hairs a side')
    return out


def _short_hairs(p, n, comb, length, angle, rng, spread=.28, points=4, curl=.3):
    """Hairs lying along `comb`, raised by `angle` from the skin and curling back toward it."""
    d = comb + rng.normal(0, spread, p.shape)
    d = unit(d - n * (d * n).sum(1, keepdims=True))
    a = np.asarray(angle)[:, None]
    d0 = d * np.cos(a) + n * np.sin(a)
    t = np.linspace(0, 1, points)[None, :, None]
    return p[:, None] - n[:, None] * .00008 + length[:, None, None] * (d0[:, None] * t + (d - d0)[:, None] * t * t * curl)


def build_beard(ch, colour, amount=.85, fuzz=1., most=(11000, 11000)):
    """Stubble (0.4 to 1.2 mm, cut blunt) on the beard area, and down (pale, a few hundredths of a millimetre thick) on
    the rest of the face. The down only shows where light comes from behind."""
    L, out = C.landmarks(ch), []
    zones, mouth, chin, eye, ear = G.beard_zones(L), L['mouth'], L['chin'], L['eye'], L['ear']
    lip = lambda q: (np.abs(q[:, 2] - mouth[2] + .0007) < .0125 * np.sqrt(np.clip(1 - (q[:, 0] / .0290) ** 2, 0, 1))) & (q[:, 1] < eye[1] + .012)
    mirror = lambda p: p * (0, 1, 1) + np.abs(p) * (1, 0, 0)

    def beard(p):
        q = mirror(p)
        d = np.clip(sum(w * G.blob(q, c, r) for c, r, w in zones), 0, 1)
        return np.where(lip(q), 0, d)

    def cap(rng, *arrays, most):
        i = np.sort(rng.permutation(len(arrays[0]))[:most])
        return [a[i] for a in arrays]
    low, high = np.array((-.13, -.2, chin[2] - .06)), np.array((.13, ear[1] + .035, L['hairline'] + .01))
    if amount > 0:
        rng = np.random.default_rng(21)
        p, n = cap(rng, *G.scatter(ch, lambda q: beard(q) ** 1.35 * 1.35e6 * min(1, .35 + amount), (low, high), rng), most=most[0])
        q, sx = mirror(p), np.sign(p[:, :1])
        comb = np.tile((0., -.12, -1.), (len(p), 1)) + np.c_[sx[:, 0] * .45 * ease(q[:, 2], mouth[2] - .004, mouth[2] + .008) * (q[:, 0] < .035), np.zeros((len(p), 2))]
        under = ease(q[:, 2], chin[2] - .006, chin[2] - .022)[:, None]
        comb = comb * (1 - under) + np.array((0, -.75, .15)) * under                   # below the jaw it grows forward
        ln = (.00035 + .00125 * amount) * rng.uniform(.45, 1.1, len(p)) * (.6 + .4 * beard(p))
        path = _short_hairs(p, n, comb, ln, np.radians(rng.uniform(24, 58, len(p))), rng, points=3)
        out.append(G.hairs(ch, 'Stubble', path, rng.uniform(.000036, .000060, len(p)), hair_material('HairStubble', colour, rough=.36, pale=.10),
                           tip=.62, power=4, root=1))
        C.log('stubble:', len(p), 'hairs')
    if fuzz > 0:
        rng = np.random.default_rng(22)
        cheek, nose = L['cheek'], L['nose']
        soft = [(cheek + (.010, .012, -.006), (.050, .062, .050), 1.), ((.050, chin[1] + .055, mouth[2] - .010), (.040, .075, .040), .9),
                ((0, nose[1] + .03, L['hairline'] - .024), (.072, .060, .034), .45), (ear, (.026, .040, .046), .9),
                ((0, mouth[1] + .006, (mouth[2] + nose[2]) / 2), (.034, .024, .014), .7), ((0, chin[1] + .012, chin[2]), (.036, .040, .026), .7)]

        def down(p):
            q = mirror(p)
            d = np.clip(sum(w * G.blob(q, c, r) for c, r, w in soft), 0, 1)
            near_eye = np.linalg.norm((q - eye) / (.021, .05, .017), axis=1) < 1
            return np.where(lip(q) | near_eye, 0, d) * 4.6e5 * fuzz
        p, n = cap(rng, *G.scatter(ch, down, (low, high), rng), most=int(most[1] * min(1, fuzz)))
        sx = np.sign(p[:, :1])
        back = ease(mirror(p)[:, 0], .012, .050)[:, None]
        comb = np.c_[sx[:, 0] * .35, np.zeros(len(p)), np.full(len(p), -1.)] + back * (0, .8, .15)
        path = _short_hairs(p, n, comb, rng.uniform(.0006, .0015, len(p)), np.radians(rng.uniform(26, 62, len(p))), rng, points=3)
        out.append(G.hairs(ch, 'Fuzz', path, rng.uniform(.000005, .000009, len(p)), hair_material('HairDown', colour, rough=.42, pale=.64), sides=2, tip=.2))
        C.log('down on the cheeks:', len(p), 'hairs')
    return out


# ---------------------------------------------------------------------------------------------- scalp hair

def _above_line(L, p):
    """Height of points above the hairline, and their angle round the head (0 = front, 180 = nape)."""
    hl, skull = np.array(skin_shader.hairline(L)), L['skull']
    a = np.degrees(np.abs(np.arctan2(p[..., 0], skull[1] - p[..., 1])))
    return p[..., 2] - np.interp(a, hl[:, 0], hl[:, 1]), a


def _in_hood(hood, mid, q, gap=.006, floor=None):
    """Pull a point back inside the hood, but not into the skull (floor: distance of the skin from `mid`)."""
    r = Vector(q) - Vector(mid)
    ln = r.length
    h = hood.ray_cast(Vector(mid), r / ln, .4)
    if h[0] is None or h[3] - gap >= ln:
        return q
    return np.asarray(mid) + np.array(r / ln) * max(h[3] - gap, floor or 0)


def _scalp_guides(ch, count, length, rng, shortest=0., edge=0):
    """Hair paths swept back from the hairline and laid over the skull, kept inside the hood.
    edge: this many extra paths in the first 7 mm above the hairline."""
    L, P = C.landmarks(ch), ch.rest(ch.body)
    ez, crown, skull, ear = L['eye'][2], L['crown'], L['skull'], L['ear']
    tree, me = L['tree'], ch.body.data
    skip = L['eye_faces'].get(ch.body.name, set())
    tri = []
    for p in me.polygons:
        if p.index in skip:
            continue
        q = P[list(p.vertices)].mean(0)
        if q[2] < ez - .07 or np.hypot(q[0], q[1] - skull[1]) > .14:
            continue
        if _above_line(L, q)[0] < 0 or np.linalg.norm((q - ear * (np.sign(q[0]) or 1, 1, 1)) / (.030, .034, .040)) < 1:
            continue
        tri += [P[[p.vertices[0], p.vertices[k], p.vertices[k + 1]]] for k in range(1, len(p.vertices) - 1)]
    tri = np.array(tri)
    area = np.linalg.norm(np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]), axis=1)
    roots = _spread(_on_triangles(tri, area, count * 4, rng), count)
    if edge:
        low = _on_triangles(tri, area, edge * 150, rng)
        low = low[_above_line(L, low)[0] < .007]
        roots = np.concatenate((roots, _spread(low, min(edge, len(low)))))
        count = len(roots)
    # rays from the head centre outward; anything inside the skull is ignored by asking the hood only
    hood = ch.bvh(ch.garments) if ch.garments else None
    mid = np.array((0, skull[1], ez + .02))
    K = 11
    paths = np.empty((count, K, 3))
    wave = rng.uniform(0, 2 * math.pi, count)
    for g in range(count):
        p = roots[g]
        a = math.degrees(abs(math.atan2(p[0], -(p[1] - skull[1]))))
        up = np.clip((p[2] - ez) / (crown - ez), 0, 1)
        ln = max(length * np.interp(a, (0, 60, 100, 180), (1.1, .8, .45, .5)) * (.55 + .45 * up), shortest) * rng.uniform(.8, 1.15)
        comb = np.array((np.sign(p[0]) * .22 * (1 - up) + rng.normal(0, .10), 1. - .3 * (a > 100), -.15 - .85 * (1 - up) - .8 * (a > 125)))
        lift0 = .0030 + .0065 * up * max(0, 1 - a / 110) + rng.uniform(0, .002)
        q = p.copy()
        paths[g, 0] = p
        for k in range(1, K):
            _, hn, _, _ = tree.find_nearest(Vector(q))
            n, t = np.array(hn), k / (K - 1)
            sway = np.cross(n, unit(comb)) * .20 * math.sin(wave[g] + t * 3.2)         # hair never lies dead straight
            d = unit(comb - n * comb.dot(n)) + n * max(0, .95 - 2.6 * t) + np.array((0, 0, -.22 * t)) + sway
            q = q + unit(d) * ln / (K - 1)
            hp, hn, _, _ = tree.find_nearest(Vector(q))
            hp, n = np.array(hp), np.array(hn)
            lift = (q - hp).dot(n)
            want = lift0 * math.sin(math.pi * min(.62, .08 + .55 * t)) + .0008
            q = q + n * ((want - lift) * (.5 if lift > want else 1))
            if hood:
                q = _in_hood(hood, mid, q, floor=np.linalg.norm(hp - mid) + .0005)
            paths[g, k] = q
    return paths, tri, area, hood, mid


def _on_triangles(tri, area, count, rng):
    T = tri[rng.choice(len(tri), count, p=area / area.sum())]
    u, v = rng.random((2, count, 1))
    u, v = np.where(u + v > 1, 1 - u, u), np.where(u + v > 1, 1 - v, v)
    return T[:, 0] + u * (T[:, 1] - T[:, 0]) + v * (T[:, 2] - T[:, 0])


def _spread(P, count):
    """Pick `count` points of P that lie evenly apart: each new one is the farthest from those already taken."""
    take, d = [0], np.full(len(P), np.inf)
    for _ in range(count - 1):
        d = np.minimum(d, ((P - P[take[-1]]) ** 2).sum(1))
        take.append(int(d.argmax()))
    return P[take]


def _closest(roots, of, k):
    """Index of the k roots in `of` nearest to each root, and the squared distances (nearest first)."""
    ids, dist = [], []
    for block in np.array_split(roots, max(1, len(roots) * len(of) // 3000000)):
        d2 = ((block ** 2).sum(1)[:, None] + (of ** 2).sum(1)[None] - 2 * block @ of.T).clip(0)
        i = np.argpartition(d2, k, 1)[:, :k]
        d = np.take_along_axis(d2, i, 1)
        o = np.argsort(d, 1)
        ids.append(np.take_along_axis(i, o, 1))
        dist.append(np.take_along_axis(d, o, 1))
    return np.concatenate(ids), np.concatenate(dist)


def build_hair(ch, colour='dark_brown', style='strands', count=42000, length=.055):
    L, rng = C.landmarks(ch), np.random.default_rng(3)
    C.remove(C.PREFIX + 'Hair')
    guide, tri, area, hood, mid = _scalp_guides(ch, *((1100, length, rng) if style == 'strands' else (1500, length, rng, .026, 330)))
    K = guide.shape[1]
    if style == 'cards':
        mat = hair_material('HairCards', colour, cards=True)
        # Keep 900 cards over the scalp plus every one that starts at the hairline, where gaps and blunt ends would show.
        fringe = _above_line(L, guide[:, 0])[0] < .013
        guide = np.concatenate((guide[~fringe][:900], guide[fringe]))[:, ::2]
        K = guide.shape[1]
        fringe = np.arange(len(guide)) >= len(guide) - fringe.sum()
        V, F, A = [], [], []
        across = np.linspace(-1, 1, 4)
        for g, path in enumerate(guide):
            w = rng.uniform(.0060, .0100) * (.50 if fringe[g] else 1)
            seed = rng.random() + fringe[g]                         # above 1: a hairline card, its roots are staggered
            tang = unit(np.gradient(path, axis=0))
            for k in range(K):
                hn = np.array(L['tree'].find_nearest(Vector(path[k]))[1])
                s = unit(np.cross(tang[k], hn))
                for x in across:
                    V.append(path[k] + s * x * w * (1 - .35 * (k / (K - 1)) ** 3) - hn * (x * x * w * .22))
                    A.append(((x + 1) / 2, k / (K - 1), seed))
            b = g * K * 4
            F += [(b + k * 4 + i, b + k * 4 + i + 1, b + k * 4 + i + 5, b + k * 4 + i + 4) for k in range(K - 1) for i in range(3)]
        o = C.new_mesh(ch, C.PREFIX + 'Hair', V, F, [mat], None, {C.PREFIX + 'strand': np.array(A)})
        uv = o.data.uv_layers.new(name='UVMap')                     # so the cards can be baked / exported
        vi = np.empty(len(o.data.loops), np.int32)
        o.data.loops.foreach_get('vertex_index', vi)
        uv.data.foreach_set('uv', np.array(A)[vi][:, :2].astype(np.float32).ravel())
        o.vertex_groups.new(name='Head').add(list(range(len(V))), 1, 'REPLACE')
        o.modifiers.new('Armature', 'ARMATURE').object = ch.arm
        C.log('hair cards:', len(guide), 'cards,', len(F) * 2, 'triangles')
        return o

    # Strands. Each one takes the shape of nearby guides, then gathers twice: a dozen hairs into a wisp, wisps into a lock.
    baby = min(1500, count // 20)                                   # short fine hairs that soften the hairline
    root = _on_triangles(tri, area, count, rng)
    near, d2 = _closest(root, guide[:, 0], 3)
    w = 1 / (d2 + 1e-6)
    w /= w.sum(1, keepdims=True)
    shape = ((guide[near] - guide[near][:, :, :1]) * w[..., None, None]).sum(1)
    t = np.linspace(0, 1, K)[None, :, None]
    S = root[:, None] + shape * (1 + rng.normal(0, .08, (count, 1, 1)))
    wisp = rng.permutation(count)[:count // 13]                     # leaders of the small tufts
    mine = _closest(root, root[wisp], 1)[0][:, 0]
    S += (guide[near[:, 0]] - S) * (rng.uniform(.10, .60, (len(wisp), 1, 1))[mine] * t ** 1.4)
    S += rng.normal(0, 1, (len(wisp), 1, 3))[mine] * .0014 * t ** 1.4   # whole wisps part from one another
    S += (S[wisp[mine]] - S) * rng.uniform(.30, .92, (count, 1, 1)) * t ** .9
    S += rng.normal(0, 1, (count, 1, 3)) * .0006 * t ** 1.5 + np.cumsum(rng.normal(0, .00013, (count, K, 3)), 1) * t
    S[:, 0] = root
    up, _ = _above_line(L, root)
    r = rng.uniform(.000036, .000052, (count, 1)) * (.55 + .45 * ease(up, 0, .012))[:, None] * (1 - .75 * t[..., 0] ** 3)
    # flyaways: about one hair in seventy stands off the rest
    fly = np.where(rng.random(count) < .014)[0]
    outward = unit(root[fly] - mid)
    S[fly] += ((outward * rng.uniform(.15, 1, (len(fly), 1)) + rng.normal(0, .45, (len(fly), 3)))[:, None] * rng.uniform(.002, .008, (len(fly), 1, 1))) * t ** 1.6
    # baby hairs: moved to, and just below, the hairline
    edge = rng.permutation(np.where(up < .007)[0])[:baby]
    tree = L['tree']
    for i in edge:
        ln = np.linalg.norm(np.diff(S[i], axis=0), axis=1).sum()
        S[i] = root[i] + (S[i] - root[i]) * rng.uniform(.007, .020) / max(ln, .007)
        hp, hn, _, _ = tree.find_nearest(Vector(root[i] + np.array((0, 0, -1)) * rng.uniform(0, .0065)))
        shift = np.array(hp) - root[i]
        twist = np.cross(np.array(hn), S[i, -1] - S[i, 0]) * rng.normal(0, .55)
        S[i] += shift + twist * t[0] ** 1.5 + np.array(hn) * .0009 * np.sin(t[0] * 2.8)
        r[i] *= .62
    if hood:
        for i in np.r_[fly, edge]:
            for k in range(1, K):
                S[i, k] = _in_hood(hood, mid, S[i, k])
    cu = bpy.data.hair_curves.new(C.PREFIX + 'Hair')
    cu.add_curves([K] * count)
    cu.points.foreach_set('position', S.astype(np.float32).ravel())
    cu.points.foreach_set('radius', r.astype(np.float32).ravel())
    cu.materials.append(hair_material('HairStrands', colour))
    o = bpy.data.objects.new(C.PREFIX + 'Hair', cu)
    C.collection().objects.link(o)
    C.parent_to_bone(ch, o, 'Head')
    C.log('hair strands:', count, 'of them', len(edge), 'fine ones at the hairline and', len(fly), 'flyaways')
    return o


def apply(ch=None, iris='brown', colour='dark_brown', hair='strands', length=.055, fuzz=1.):
    ch = ch or C.find_character()
    out = build_eyes(ch, iris)
    out += build_lashes(ch, hair_material('HairFine', colour, rough=.34, pale=.04)) + build_brows(ch, bpy.data.materials[C.PREFIX + 'HairFine'])
    for n in ('Stubble', 'Fuzz'):
        C.remove(C.PREFIX + n)
    skin = bpy.data.materials.get(C.PREFIX + 'Skin')                # the shadow of the beard is in the skin, so they go together
    if skin:
        out += build_beard(ch, colour, json.loads(skin.get('ldk_options', '{}')).get('stubble', .85), fuzz)
    if hair != 'none':
        out.append(build_hair(ch, colour, hair, length=length))
    for o in ch.extras:                                             # V68's own lash / hair meshes give way to these
        if (C.RE_LASH.search(o.name) and G.eyelids(ch)) or (C.RE_HAIR.search(o.name) and hair != 'none'):
            for s in range(max(1, len(o.material_slots))):
                C.override(o, s, hidden_material())
    return out


def add_arguments(p):
    p.add_argument('--iris', choices=IRIS, default='brown')
    p.add_argument('--hair-colour', choices=HAIR, default='dark_brown')
    p.add_argument('--hair', choices=('strands', 'cards', 'none'), default='strands')
    p.add_argument('--hair-length', type=float, default=.055, help='metres')
    p.add_argument('--fuzz', type=float, default=1., help='fine pale down on the cheeks, 0 to 1')


def options_from(a):
    return dict(iris=a.iris, colour=a.hair_colour, hair=a.hair, length=a.hair_length, fuzz=a.fuzz)


if __name__ == '__main__':
    import apply_all
    apply_all.main(only='eyes')
