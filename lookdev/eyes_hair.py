"""Eyes, lashes, brows and hair for Athlete V68 (Blender 4.3.2, Cycles and EEVEE Next).

Run in Blender's Text Editor with the V68 file open, or:
    blender -b V68.blend -P lookdev/eyes_hair.py -- --iris brown --hair strands --save V68_eyes.blend

What it adds (all as separate LDK_ objects; the Body mesh is not edited):
* LDK_Eyes: white of the eye with fine veins, a real recessed iris bowl with a pupil opening, and a clear bulging
  cornea in front. In Cycles the cornea truly refracts, so the iris has depth and lights up on the side away from
  the key light. A thin tear line sits on the lower lid.
* LDK_Lashes and LDK_Brows: individual tapered hairs grown from the measured eyelid edge and brow line.
* LDK_Hair: short swept-back hair, as real strands or as hair cards (--hair cards) for game use. It is kept inside
  the hood if there is one.
Everything copies the Body's bone weights and mirrors its blink / brow / gaze shape keys through drivers.
"""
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
import skin_shader  # noqa: E402

# inner (around the pupil), main and rim colours, linear RGB
IRIS = {'brown': ((.150, .062, .018), (.060, .024, .009), (.012, .006, .004)),
        'hazel': ((.190, .090, .022), (.075, .062, .022), (.014, .014, .009)),
        'amber': ((.300, .135, .030), (.170, .070, .014), (.030, .012, .005)),
        'green': ((.170, .110, .030), (.075, .110, .050), (.012, .022, .014)),
        'blue': ((.180, .170, .130), (.085, .150, .230), (.012, .024, .045)),
        'grey': ((.170, .165, .140), (.130, .155, .170), (.022, .028, .034))}
# melanin, redness, plain colour (for EEVEE and cards)
HAIR = {'black': (.98, .25, (.0060, .0048, .0042)), 'dark_brown': (.93, .30, (.014, .0088, .0060)),
        'brown': (.68, .55, (.055, .029, .015)), 'auburn': (.62, .95, (.080, .026, .010)),
        'blond': (.28, .45, (.33, .20, .095)), 'grey': (.18, .05, (.22, .21, .20))}
R_IRIS = .485                                                       # iris radius / eyeball radius (5.8 / 12 mm)
unit = lambda v: v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-12)


# ---------------------------------------------------------------------------------------------- eye materials

def sclera_material():
    mat, N = C.material(C.PREFIX + 'Sclera')
    ex, ey, seed = N.sep(N.attr(C.PREFIX + 'eye'))                  # position across the eye; the iris edge is at 1
    rad = N.m('SQRT', N.add(N.mul(ex, ex), N.mul(ey, ey)))
    p = N.comb(ex, ey, N.mul(seed, 7))
    wob = N.v('ADD', p, N.comb(N.mul(N.sub(N.noise(p, 3.2), .5), .8), N.mul(N.sub(N.noise(p, 3.7, 3), .5), .8)))
    # Veins run from the corners toward the iris, thin out and vanish before reaching it.
    q = N.sep(wob)
    along = N.comb(N.mul(q[0], .75), N.mul(q[1], 2.0), N.mul(seed, 7))
    big = N.smooth(N.voronoi(along, 1.5, 'DISTANCE_TO_EDGE'), .030, .002)
    tiny = N.smooth(N.voronoi(along, 4.2, 'DISTANCE_TO_EDGE'), .055, .004)
    patch = N.smooth(N.noise(p, 1.6, 2), .42, .68)
    side = N.smooth(N.m('ABSOLUTE', ex), .95, 2.0)
    vein = N.mul(N.add(N.mul(big, .55), N.mul(tiny, patch, .40)), side)
    col = N.mix(N.smooth(rad, 1.1, 2.2), (.44, .395, .350), (.38, .255, .205))
    col = N.mix(N.mul(vein, .8), col, (.40, .075, .050))
    col = N.mix(N.mul(N.smooth(rad, 1.14, .99), .85), col, (.115, .095, .085))      # soft grey-blue limbus
    b = N.principled(Base_Color=col, Roughness=.32, IOR=1.38, Subsurface_Weight=.7, Subsurface_Radius=(1, .5, .3),
                     Subsurface_Scale=.0012, Coat_Weight=1, Coat_IOR=1.336,
                     Coat_Roughness=N.add(.035, N.mul(N.noise(p, 5), .05)),
                     Normal=N.bump(N.noise(wob, 4.5, 3), .00008, .6))
    N.output(b.outputs[0])
    N.layout()
    return mat


def iris_material(colour):
    inner, main, rim = IRIS[colour]
    mat, N = C.material(C.PREFIX + 'Iris')
    ex, ey, seed = N.sep(N.attr(C.PREFIX + 'eye'))
    rad = N.m('SQRT', N.add(N.mul(ex, ex), N.mul(ey, ey)))
    d = N.v('NORMALIZE', N.comb(ex, ey, 0))
    dx, dy, _ = N.sep(d)
    fib = lambda k, r, o: N.comb(N.mul(dx, k), N.mul(dy, k), N.add(N.mul(rad, r), N.mul(seed, 9), o))
    fibres = N.noise(fib(17, 1.1, 0), 1, 4, .62, .35)               # threads running from pupil to rim
    coarse = N.noise(fib(5, 1.4, 3), 1, 3, .55, .5)
    crypt = N.smooth(N.voronoi(N.v('MULTIPLY', fib(3.2, 3.0, 5), 1), 1.3), .10, .45)
    collar = N.add(.60, N.mul(N.sub(coarse, .5), .16))              # wavy ring where the two muscle layers meet
    zone = N.smooth(rad, N.add(collar, .10), N.sub(collar, .10))
    c = N.mix(zone, main, inner)
    c = N.mix(1, c, N.mix(N.smooth(fibres, .32, .72), (.38, .36, .34), (1.95, 1.9, 1.8)), 'MULTIPLY')
    c = N.tint(c, N.mul(N.inv(crypt), .55), (.42, .40, .38))
    c = N.tint(c, N.mul(N.smooth(N.m('ABSOLUTE', N.sub(rad, collar)), .06, 0), .5), (1.7, 1.5, 1.3))
    c = N.mix(N.smooth(rad, .80, 1.0), c, rim)
    c = N.mix(N.smooth(rad, .405, .365), c, (.0008, .0007, .0006))  # soft pupil edge
    h = N.add(N.mul(fibres, .7), N.mul(crypt, .5), N.mul(zone, .3))
    b = N.principled(Base_Color=c, Roughness=.55, Specular_IOR_Level=.25, Normal=N.bump(h, .00022, .8))
    N.output(b.outputs[0])
    N.layout()
    return mat


def pupil_material():
    mat, N = C.material(C.PREFIX + 'Pupil')
    N.output(N.principled(Base_Color=(.0004, .0004, .0004), Roughness=1, Specular_IOR_Level=0).outputs[0])
    return mat


def clear_material(name, ior, tint=(1, 1, 1), rough=0.):
    """Cornea / tear fluid. Cycles: true refraction, but light is let through so the iris is not left in the dark.
    EEVEE: a clear film with the matching mirror reflection."""
    mat, N = C.material(C.PREFIX + name)
    clear = N.new('ShaderNodeBsdfTransparent').outputs[0]
    glass = N.principled(Base_Color=tint, Roughness=rough, IOR=ior, Transmission_Weight=1)
    lp = N.new('ShaderNodeLightPath')
    mx = N.new('ShaderNodeMixShader')
    N.put(mx.inputs[0], N.max(lp.outputs['Is Shadow Ray'], lp.outputs['Is Diffuse Ray']))
    N.put(mx.inputs[1], glass.outputs[0])
    N.put(mx.inputs[2], clear)
    N.output(mx.outputs[0], 'CYCLES')
    fr = N.new('ShaderNodeFresnel')
    N.put(fr.inputs['IOR'], ior)
    gl = N.new('ShaderNodeBsdfAnisotropic')
    N.put(gl.inputs['Roughness'], max(rough, .02))
    mx = N.new('ShaderNodeMixShader')
    geo = N.new('ShaderNodeNewGeometry').outputs['Backfacing']
    N.put(mx.inputs[0], N.mul(fr.outputs[0], N.inv(geo)))
    N.put(mx.inputs[1], clear)
    N.put(mx.inputs[2], gl.outputs[0])
    N.output(mx.outputs[0], 'EEVEE')
    N.layout()
    mat.surface_render_method = 'BLENDED'
    mat.use_transparent_shadow = True
    return mat


def hidden_material():
    mat, N = C.material(C.PREFIX + 'Hidden')
    N.output(N.new('ShaderNodeBsdfTransparent').outputs[0])
    mat.surface_render_method = 'DITHERED'
    mat.use_transparent_shadow = True
    return mat


# ---------------------------------------------------------------------------------------------- eye geometry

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


def eye_parts(R, bulge=.042, pupil=.37, seg=96):
    """Unit pieces for one eye, gaze along +Z. Returns {slot: (verts, faces)}; slots sclera, iris, pupil, cornea."""
    ri = R_IRIS * R
    edge = math.asin(R_IRIS)
    zl = R * math.cos(edge)
    out = {}
    pr = [(R * math.sin(a), R * math.cos(a)) for a in np.linspace(math.pi, edge, 40)]
    out['sclera'] = _dome([(0 if r < 1e-6 else r, h) for r, h in pr] + [(ri * .985, zl - .010 * R)], seg)
    bowl = [(ri * (1 - s * (1 - pupil)), zl - R * (.010 + .085 * math.sin(s * 1.9) / math.sin(1.9) - .012 * s ** 6))
            for s in np.linspace(.015, 1, 26)]
    out['iris'] = _dome(bowl, seg)
    rp, hp = bowl[-1]
    out['pupil'] = _dome([(rp * 1.01, hp - .002 * R), (rp * 1.05, hp - .10 * R), (0, hp - .12 * R)], seg)
    prof = []
    out_ = edge + math.radians(11)
    for a in np.linspace(out_, 0, 44):                              # starts just under the white, swells with no visible step
        s = (out_ - a) / out_
        lift = bulge * R * s ** 3 * (s * (6 * s - 15) + 10) + R * .0014 * min(1, s * 9) - R * .0008
        prof.append((0 if a < 1e-6 else (R + lift) * math.sin(a), (R + lift) * math.cos(a)))
    out['cornea'] = _dome(prof, seg)
    return out


def _frame(axis):
    z = unit(np.asarray(axis, float))
    x = unit(np.cross((0, 0, 1), z))                                # keeps +Y of the eye pointing up the face
    return np.stack((x, np.cross(z, x), z), 1)


def lid_opening(tree, c, R, n=61):
    """The eyelid edge seen from the eyeball centre: rows of (side angle, lower, upper) plus the skin points there."""
    rows = []
    for az in np.radians(np.linspace(-75, 75, n)):
        ends = []
        for up in (-1, 1):
            hit = None
            for el in np.radians(np.arange(0, 60, .75)) * up:
                d = Vector((math.sin(az) * math.cos(el), -math.cos(az) * math.cos(el), math.sin(el)))
                p, _, _, dist = tree.ray_cast(Vector(c) + d * R * .9, d, R * .9)
                if p is not None and dist < R * .75:
                    hit = (el, np.array(p))
                    break
            ends.append(hit)
        if all(ends) and ends[1][0] - ends[0][0] > math.radians(3):
            rows.append((az, ends[0][0], ends[1][0], ends[0][1], ends[1][1]))
    if len(rows) < 8:
        return None
    # keep the longest unbroken run
    az = np.array([r[0] for r in rows])
    cut = np.split(np.arange(len(az)), np.where(np.diff(az) > math.radians(150 / (n - 1)) * 1.6)[0] + 1)
    best = max(cut, key=len)
    return [rows[i] for i in best] if len(best) >= 8 else None


def _smooth_line(P, k=2):
    P = np.asarray(P, float)
    for _ in range(k):
        P = np.r_[P[:1], (P[:-2] + 2 * P[1:-1] + P[2:]) / 4, P[-1:]]
    return P


def build_eyes(ch, colour='brown'):
    L = C.landmarks(ch)
    mats = [sclera_material(), iris_material(colour), pupil_material(), clear_material('Cornea', 1.376),
            clear_material('Tears', 1.336, rough=.02)]
    order = ['sclera', 'iris', 'pupil', 'cornea']
    objs = []
    for i, (c, R) in enumerate(L['eyes']):
        tag = 'L' if c[0] > 0 else 'R'
        M = _frame((0, -1, 0))
        V, F, fm, at = [], [], [], []
        base = 0
        for k, (v, f) in eye_parts(R * 1.002).items():
            V.append(v @ M.T + c)
            F += [[a + base for a in q] for q in f]
            fm += [order.index(k)] * len(f)
            at.append(np.c_[v[:, 0] / (R_IRIS * R), v[:, 1] / (R_IRIS * R), np.full(len(v), float(i))])
            base += len(v)
        o = C.new_mesh(ch, f'{C.PREFIX}Eye_{tag}', np.concatenate(V), F, mats[:4], fm, {C.PREFIX + 'eye': np.concatenate(at)})
        if L['eye_src']:
            src, idx = L['eye_src'][i]
            C.follow(ch, o, np.concatenate(V), src, subset=idx, rigid=idx)
        else:
            o.vertex_groups.new(name='Head').add(list(range(base)), 1, 'REPLACE')
            o.modifiers.new('Armature', 'ARMATURE').object = ch.arm
        objs.append(o)

        # tear line: a thin wet bead where the lower lid touches the eye
        op = lid_opening(L['tree'], c, R)
        if not op:
            C.log(f'eye {tag}: eyelid edge not found, tear line and lashes skipped')
            continue
        L.setdefault('lids', {})[tag] = op
        line = []
        for az, lo, _, _, _ in op:
            el = lo + math.radians(.8)
            line.append((math.sin(az) * math.cos(el), -math.cos(az) * math.cos(el), math.sin(el)))
        line = unit(_smooth_line(line, 4))
        n, m = len(line), 7
        V, F = [], []
        up = unit(np.cross(np.gradient(line, axis=0), line))
        if up[n // 2, 2] < 0:
            up = -up
        for j in range(n):
            w = R * .034 * math.sin(math.pi * min(1, max(0, (j + .4) / n))) ** .4
            for q in range(m):
                a = math.pi * q / (m - 1)
                V.append(c + line[j] * R * 1.001 + up[j] * (math.cos(a) * w) + line[j] * (math.sin(a) * w * .55 - w * .05))
        for j in range(n - 1):
            for q in range(m - 1):
                F.append((j * m + q, (j + 1) * m + q, (j + 1) * m + q + 1, j * m + q + 1))
        t = C.new_mesh(ch, f'{C.PREFIX}Tear_{tag}', V, F, mats[4:])
        _outward(t, c)
        C.follow(ch, t, np.repeat([r[3] for r in op], m, 0))
        objs.append(t)

    # hide the grey placeholder eyes without deleting them
    hide = hidden_material()
    for o in {s[0] for s in L['eye_src']}:
        faces = sorted(L['eye_faces'][o.name])
        if len(faces) == len(o.data.polygons):
            for s in range(max(1, len(o.material_slots))):
                C.override(o, s, hide)
        else:
            C.assign_faces(o, faces, hide)
    C.log('eyes built:', colour, [o.name for o in objs])
    return objs


def _outward(o, c):
    me = o.data
    s = sum((p.center - Vector(c)).normalized().dot(p.normal) for p in me.polygons)
    if s < 0:
        me.flip_normals()


# ---------------------------------------------------------------------------------------------- hair materials

def hair_material(name, colour, cards=False, rough=.32):
    """Strands: Principled Hair in Cycles, a tinted two-lobe version in EEVEE. Cards: painted strands with alpha."""
    mel, red, flat = HAIR[colour]
    mat, N = C.material(C.PREFIX + name)
    if cards:
        u, t, seed = N.sep(N.attr(C.PREFIX + 'strand'))             # across the card, root to tip, random
        wave = N.mul(N.sub(N.noise(N.comb(N.mul(seed, 53), N.mul(t, 2), 0), 1, 1), .5), .12)
        s = N.comb(N.add(N.mul(N.add(u, wave), 30), N.mul(seed, 910)), N.mul(t, .7), N.mul(seed, 37))
        strands = N.noise(s, 1, 2, .6, .15)
        edge = N.mul(N.smooth(u, 0, .30), N.smooth(u, 1, .70))
        # solid near the root, breaking up into separate hairs well before the tip and along both sides
        cut = N.add(.33, N.mul(N.m('POWER', t, 1.5), .36), N.mul(N.inv(edge), .27),
                    N.mul(N.smooth(t, .16, 0), .24))
        alpha = N.m('GREATER_THAN', strands, cut)
        c = N.mix(N.smooth(strands, .35, .75), tuple(x * .45 for x in flat), tuple(x * 1.8 for x in flat))
        c = N.mix(1, c, N.mix(seed, (.75, .75, .75), (1.3, 1.28, 1.25)), 'MULTIPLY')
        c = N.tint(c, N.smooth(t, .35, 0), (.45, .45, .45))         # the roots sit in shadow
        # Flat cards mirror the lamps like foil unless the shine is weak, rough and different on every hair.
        shine = N.mul(N.smooth(strands, .45, .80), N.smooth(t, .05, .45), .22)
        b = N.principled(Base_Color=c, Roughness=N.add(rough + .16, N.mul(seed, .10)), IOR=1.45,
                         Specular_IOR_Level=shine, Specular_Tint=(.95, .80, .66), Alpha=alpha,
                         Normal=N.bump(strands, .00025, .5))
        N.output(b.outputs[0])
        mat.surface_render_method = 'DITHERED'
        N.layout()
        return mat
    if name == 'HairStrands':
        info = N.new('ShaderNodeHairInfo')
        t, rnd = info.outputs['Intercept'], info.outputs['Random']
    else:
        _, t, rnd = N.sep(N.attr(C.PREFIX + 'strand'))
    h = N.new('ShaderNodeBsdfHairPrincipled', model='CHIANG', parametrization='MELANIN')
    N.put(h.inputs['Melanin'], N.sat(N.sub(mel, N.mul(t, .05))))
    for k, v in (('Melanin Redness', red), ('Roughness', rough), ('Radial Roughness', .38), ('Coat', 0),
                 ('IOR', 1.55), ('Random Color', .18), ('Random Roughness', .25), ('Random', rnd)):
        N.put(h.inputs[k], v)
    surface = h.outputs[0]
    if name == 'HairStrands':                                       # strong back lights turn clean hair silver: damp the shine
        matte = N.new('ShaderNodeBsdfDiffuse')
        N.put(matte.inputs['Color'], tuple(flat))
        mix = N.new('ShaderNodeMixShader')
        for socket, v in zip(mix.inputs, (N.mixf(rnd, .50, .88), surface, matte.outputs[0])):
            N.put(socket, v)
        surface = mix.outputs[0]
    N.output(surface, 'CYCLES')
    c = N.mix(1, tuple(flat), N.mix(rnd, (.65, .65, .65), (1.4, 1.38, 1.35)), 'MULTIPLY')
    c = N.tint(c, t, (1.25, 1.2, 1.15))
    b = N.principled(Base_Color=c, Roughness=rough + .12, Specular_IOR_Level=.35, Sheen_Weight=.08, Sheen_Roughness=.3,
                     Sheen_Tint=tuple(min(1, x * 12) for x in flat))
    N.output(b.outputs[0], 'EEVEE')
    N.layout()
    return mat


# ---------------------------------------------------------------------------------------------- hairs as geometry

def hair_tubes(paths, radii):
    """Many tapered three-sided hairs. paths: H x K x 3, radii: H. Returns verts, faces, (u, root-tip, random)."""
    H, K, _ = paths.shape
    d = unit(np.gradient(paths, axis=1))
    side = unit(np.cross(d, unit(np.random.default_rng(1).normal(size=(H, 1, 3)) + 1e-3)))
    up = np.cross(d, side)
    t = np.linspace(0, 1, K)
    taper = (np.minimum(1, .75 + t * 2) * np.clip(1 - t ** 2.2, .06, 1))[None, :, None]
    V = np.stack([paths + (side * math.cos(a) + up * math.sin(a)) * radii[:, None, None] * taper
                  for a in (0, 2.0944, 4.18879)], 2)
    h, k, s = np.meshgrid(np.arange(H), np.arange(K - 1), np.arange(3), indexing='ij')
    at = lambda k_, s_: h * K * 3 + k_ * 3 + s_ % 3
    F = np.stack((at(k, s), at(k, s + 1), at(k + 1, s + 1), at(k + 1, s)), -1).reshape(-1, 4)
    rnd = np.random.default_rng(2).random(H)
    A = np.stack(np.broadcast_arrays(np.arange(3) / 3., t[None, :, None], rnd[:, None, None]), -1)
    return V.reshape(-1, 3), F, A.reshape(-1, 3)


def _hairs(ch, name, paths, radii, mat, src=None):
    V, F, A = hair_tubes(paths, radii)
    o = C.new_mesh(ch, name, V, F, [mat], None, {C.PREFIX + 'strand': A})
    C.follow(ch, o, np.repeat(paths[:, 0], paths.shape[1] * 3, 0))
    return o


def build_lashes(ch, mat, upper=105, lower=58):
    L, rng = C.landmarks(ch), np.random.default_rng(5)
    out = []
    for tag, op in L.get('lids', {}).items():
        c, R = next((c, R) for c, R in L['eyes'] if (c[0] > 0) == (tag == 'L'))
        paths, rad = [], []
        for which, n, length in ((4, upper, .0088), (3, lower, .0050)):
            line = _smooth_line([r[which] for r in op], 3)
            s = np.linspace(0, 1, len(line))
            sgn = 1 if which == 4 else -1
            outer = 1 if tag == 'L' else -1                         # +X end is the outer corner for the left eye
            for q in np.sort(rng.uniform(.05, .97, n)):
                root = np.array([np.interp(q, s, line[:, k]) for k in range(3)])
                e = q if outer > 0 else 1 - q                       # 0 inner corner, 1 outer corner
                out_d = unit(root - c)
                fan = np.array((outer * (e - .42) * 1.25, 0, 0))
                d0 = unit(out_d * 1. + fan + (0, 0, -.28 * sgn) + rng.normal(0, .07, 3))
                d1 = unit(out_d * .55 + fan * 1.1 + (0, 0, .95 * sgn) + rng.normal(0, .07, 3))
                ln = length * (.55 + .55 * math.sin(math.pi * min(1, .15 + e * .75))) * rng.uniform(.75, 1.08)
                t = np.linspace(0, 1, 7)[:, None]
                paths.append(root + out_d * .0002 + ln * (d0 * t + (d1 - d0) * t * t * .55))
                rad.append(rng.uniform(.000042, .000058))
        out.append(_hairs(ch, f'{C.PREFIX}Lashes_{tag}', np.array(paths), np.array(rad), mat))
    if out:
        C.log('lashes built:', [o.name for o in out])
    return out


def build_brows(ch, mat, count=900):
    """Brow hairs along the brow line: up at the inner end, sweeping outward along the arch."""
    L, rng = C.landmarks(ch), np.random.default_rng(8)
    eye, R = L['eye'], L['eyes'][0][1]
    old = [o for o in ch.extras if C.RE_BROW.search(o.name)]
    if old:                                                         # follow an existing brow mesh, then hide it
        Q = np.concatenate([ch.rest(o) for o in old])
        Q = Q[Q[:, 0] > 0]
        xs = np.linspace(np.quantile(Q[:, 0], .02), np.quantile(Q[:, 0], .98), 9)
        near = [Q[np.abs(Q[:, 0] - x) < (xs[1] - xs[0])] for x in xs]
        zc = np.array([q[:, 2].mean() for q in near])
        for o in old:
            for s in range(max(1, len(o.material_slots))):
                C.override(o, s, hidden_material())
    else:
        # Default line, from the eye: starts above the inner corner, peaks two thirds out, drops at the tail.
        xs = eye[0] + np.linspace(-.0205, .0285, 9)
        arch = np.interp(np.linspace(0, 1, 9), (0, .3, .62, .85, 1), (.0195, .0235, .0262, .0235, .0190)) * (R / .0149)
        zc = eye[2] + arch
    width = np.interp(np.linspace(0, 1, 9), (0, .15, .5, .85, 1), (.0026, .0058, .0056, .0034, .0012))
    tree = L['tree']
    out = []
    for tag, s in (('L', 1), ('R', -1)):
        paths, rad = [], []
        while len(paths) < count:
            q = rng.beta(1.05, 1.35)
            w = np.interp(q, np.linspace(0, 1, 9), width)
            v = np.clip(rng.normal(0, .52), -1, 1)
            if q < .06 and rng.random() < .45:
                continue
            x, z = np.interp(q, np.linspace(0, 1, 9), xs), np.interp(q, np.linspace(0, 1, 9), zc) + v * w
            p, n, _, _ = tree.ray_cast(Vector((s * x, -.6, z)), Vector((0, 1, 0)))
            if p is None:
                continue
            p, n = np.array(p), np.array(n)
            slope = np.gradient(zc, xs)[int(q * 8)]
            flow = unit(np.array((s * 1., 0, slope)))
            upk = float(np.interp(q, (0, .14, .45, 1), (1.7, .85, .30, 0))) - v * .55
            d = flow + np.array((0, 0, upk)) + rng.normal(0, .13, 3)
            d = unit(d - n * d.dot(n))
            ln = float(np.interp(q, (0, .2, .7, 1), (.0062, .0088, .0085, .0055))) * rng.uniform(.7, 1.1)
            t = np.linspace(0, 1, 6)[:, None]
            bend = unit(flow - n * flow.dot(n))
            pts = p + n * (.0002 + .0011 * np.sin(t * 2.4)) + ln * (d * t + (bend - d) * t * t * .35)
            fixed = []
            for a in pts:                                           # hug the brow ridge, never sink into it
                hp, hn, _, dist = tree.find_nearest(Vector(a))
                g = (Vector(a) - hp).dot(hn)
                fixed.append(np.array(Vector(a) + hn * max(0, .00025 - g)) if len(fixed) else a)
            paths.append(np.array(fixed))
            rad.append(rng.uniform(.000038, .000058))
        out.append(_hairs(ch, f'{C.PREFIX}Brows_{tag}', np.array(paths), np.array(rad), mat))
    C.log('brows built:', count, 'hairs a side')
    return out


# ---------------------------------------------------------------------------------------------- scalp hair

def _scalp_guides(ch, count, length, rng):
    """Hair paths swept back from the hairline and laid over the skull, kept inside the hood."""
    L, P = C.landmarks(ch), ch.rest(ch.body)
    ez, crown, skull, ear = L['eye'][2], L['crown'], L['skull'], L['ear']
    tree = L['tree']
    me = ch.body.data
    skip = L['eye_faces'].get(ch.body.name, set())
    # The hairline, as the lowest allowed height for each direction round the head (0 = front, 180 = nape).
    hl = np.array(skin_shader.hairline(L))
    line = lambda a: np.interp(a, hl[:, 0], hl[:, 1])
    tri, area = [], []
    for p in me.polygons:
        if p.index in skip:
            continue
        q = P[list(p.vertices)].mean(0)
        if q[2] < ez - .07 or np.hypot(q[0], q[1] - skull[1]) > .14:
            continue
        a = math.degrees(abs(math.atan2(q[0], -(q[1] - skull[1]))))
        if q[2] < line(a) or np.linalg.norm((q - ear * (np.sign(q[0]) or 1, 1, 1)) / (.030, .034, .040)) < 1:
            continue
        for k in range(1, len(p.vertices) - 1):
            t = P[[p.vertices[0], p.vertices[k], p.vertices[k + 1]]]
            tri.append(t)
            area.append(np.linalg.norm(np.cross(t[1] - t[0], t[2] - t[0])))
    tri, area = np.array(tri), np.array(area)
    pick = rng.choice(len(tri), count, p=area / area.sum())
    u, v = rng.random((2, count))
    u, v = np.where(u + v > 1, 1 - u, u), np.where(u + v > 1, 1 - v, v)
    T = tri[pick]
    roots = T[:, 0] + u[:, None] * (T[:, 1] - T[:, 0]) + v[:, None] * (T[:, 2] - T[:, 0])
    # rays from the head centre outward; anything inside the skull is ignored by asking the hood only
    hood = ch.bvh(ch.garments) if ch.garments else None
    mid = np.array((0, skull[1], ez + .02))
    K = 11
    G = np.empty((count, K, 3))
    for g in range(count):
        p = roots[g]
        a = math.degrees(abs(math.atan2(p[0], -(p[1] - skull[1]))))
        up = np.clip((p[2] - ez) / (crown - ez), 0, 1)
        ln = length * np.interp(a, (0, 60, 100, 180), (1.1, .8, .45, .5)) * (.55 + .45 * up) * rng.uniform(.8, 1.15)
        comb = np.array((np.sign(p[0]) * .22 * (1 - up) + rng.normal(0, .10), 1. - .3 * (a > 100), -.15 - .85 * (1 - up) - .8 * (a > 125)))
        lift0 = .0030 + .0065 * up * max(0, 1 - a / 110) + rng.uniform(0, .002)
        path = [p]
        q = p.copy()
        for k in range(1, K):
            hp, hn, _, _ = tree.find_nearest(Vector(q))
            n = np.array(hn)
            t = k / (K - 1)
            d = unit(comb - n * comb.dot(n)) + n * max(0, .95 - 2.6 * t) + np.array((0, 0, -.22 * t))
            q = q + unit(d) * ln / (K - 1)
            hp, hn, _, _ = tree.find_nearest(Vector(q))
            hp, n = np.array(hp), np.array(hn)
            lift = (q - hp).dot(n)
            want = lift0 * math.sin(math.pi * min(.62, .08 + .55 * t)) + .0008
            q = q + n * ((want - lift) * (.5 if lift > want else 1))
            if hood:
                r = q - mid
                h = hood.ray_cast(Vector(mid), Vector(unit(r)), .4)
                if h[0] is not None and h[3] - .006 < np.linalg.norm(r):
                    q = mid + unit(r) * max(h[3] - .006, np.linalg.norm(hp - mid) + .0005)
            path.append(q.copy())
        G[g] = path
    return G, tri, area


def build_hair(ch, colour='dark_brown', style='strands', count=42000, length=.055):
    rng = np.random.default_rng(3)
    C.remove(C.PREFIX + 'Hair')
    guides = 1100 if style == 'strands' else 1500
    G, tri, area = _scalp_guides(ch, guides, length, rng)
    K = G.shape[1]
    if style == 'cards':
        mat = hair_material('HairCards', colour, cards=True)
        tree = C.landmarks(ch)['tree']
        # Keep 560 cards over the scalp plus every one that starts at the hairline, where gaps and blunt ends would show.
        skull = C.landmarks(ch)['skull']
        hl = np.array(skin_shader.hairline(C.landmarks(ch)))
        root = G[:, 0]
        above = root[:, 2] - np.interp(np.degrees(np.abs(np.arctan2(root[:, 0], skull[1] - root[:, 1]))), hl[:, 0], hl[:, 1])
        fringe = above < .013
        G = np.concatenate((G[~fringe][:560], G[fringe]))
        fringe = np.arange(len(G)) >= len(G) - fringe.sum()
        guides = len(G)
        V, F, A = [], [], []
        across = np.linspace(-1, 1, 4)
        for g, path in enumerate(G):
            w = rng.uniform(.0050, .0085) * (.6 if fringe[g] else 1)
            seed = rng.random()
            tang = unit(np.gradient(path, axis=0))
            for k in range(K):
                hn = np.array(tree.find_nearest(Vector(path[k]))[1])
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
        C.log('hair cards:', guides, 'cards,', len(F) * 2, 'triangles')
        return o

    # strands: each one takes the shape of nearby guides, gathers toward a clump, and strays a little
    pick = rng.choice(len(tri), count, p=area / area.sum())
    u, v = rng.random((2, count))
    u, v = np.where(u + v > 1, 1 - u, u), np.where(u + v > 1, 1 - v, v)
    T = tri[pick]
    root = T[:, 0] + u[:, None] * (T[:, 1] - T[:, 0]) + v[:, None] * (T[:, 2] - T[:, 0])
    near, w = [], []
    for block in np.array_split(root, 16):
        d2 = ((block[:, None] - G[None, :, 0]) ** 2).sum(-1)
        i = np.argpartition(d2, 3, 1)[:, :3]
        near.append(i)
        w.append(1 / (np.take_along_axis(d2, i, 1) + 1e-6))
    near, w = np.concatenate(near), np.concatenate(w)
    w /= w.sum(1, keepdims=True)
    shape = ((G[near] - G[near][:, :, :1]) * w[..., None, None]).sum(1)
    t = np.linspace(0, 1, K)[None, :, None]
    lead = np.take_along_axis(near, np.argmax(w, 1)[:, None], 1)[:, 0]
    clump = G[lead] - (root[:, None] + shape)
    pull = rng.uniform(.25, .75, (count, 1, 1)) * t ** 1.3
    S = root[:, None] + shape * (1 + rng.normal(0, .07, (count, 1, 1))) + clump * pull
    S += rng.normal(0, 1, (count, 1, 3)) * .0011 * t ** 1.5 + np.cumsum(rng.normal(0, .00016, (count, K, 3)), 1) * t
    stray = rng.random(count) < .035
    S[stray] += (rng.normal(0, 1, (stray.sum(), 1, 3)) * .0035) * t ** 2
    S[:, 0] = root
    cu = bpy.data.hair_curves.new(C.PREFIX + 'Hair')
    cu.add_curves([K] * count)
    cu.points.foreach_set('position', S.astype(np.float32).ravel())
    r = rng.uniform(.000050, .000075, (count, 1)) * (1 - .8 * t[..., 0] ** 3)
    cu.points.foreach_set('radius', r.astype(np.float32).ravel())
    cu.materials.append(hair_material('HairStrands', colour))
    o = bpy.data.objects.new(C.PREFIX + 'Hair', cu)
    C.collection().objects.link(o)
    C.parent_to_bone(ch, o, 'Head')
    C.log('hair strands:', count)
    return o


def apply(ch=None, iris='brown', colour='dark_brown', hair='strands', length=.055):
    ch = ch or C.find_character()
    out = build_eyes(ch, iris)
    fine = hair_material('HairFine', colour, rough=.38)
    out += build_lashes(ch, fine) + build_brows(ch, fine)
    if hair != 'none':
        out.append(build_hair(ch, colour, hair, length=length))
    for o in ch.extras:                                             # V68's own lash / hair meshes give way to these
        if (C.RE_LASH.search(o.name) and C.landmarks(ch).get('lids')) or (C.RE_HAIR.search(o.name) and hair != 'none'):
            for s in range(max(1, len(o.material_slots))):
                C.override(o, s, hidden_material())
    return out


def add_arguments(p):
    p.add_argument('--iris', choices=IRIS, default='brown')
    p.add_argument('--hair-colour', choices=HAIR, default='dark_brown')
    p.add_argument('--hair', choices=('strands', 'cards', 'none'), default='strands')
    p.add_argument('--hair-length', type=float, default=.055, help='metres')


def options_from(a):
    return dict(iris=a.iris, colour=a.hair_colour, hair=a.hair, length=a.hair_length)


if __name__ == '__main__':
    import apply_all
    apply_all.main(only='eyes')
