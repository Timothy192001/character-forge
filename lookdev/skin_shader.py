"""Lifelike skin for Athlete V68 (Blender 4.3.2, Cycles and EEVEE Next).

Run in Blender's Text Editor with the V68 file open, or:
    blender -b V68.blend -P lookdev/skin_shader.py -- --tone tan --save V68_skin.blend

How the look is built:
* Random Walk (skin) subsurface with measured scattering distances: red light travels about 3.7 mm, green 1.4, blue 0.7.
* Colour zones multiply the base tone: warm cheeks / nose / ears / knuckles / fingertips, golden forehead,
  cool eye sockets, cool stubble shadow on the jaw. A painted or existing colour texture can be used as the base.
* Relief in real units: pores (deeper on nose and cheeks), fine crossed skin lines, lip creases.
* Two soft reflections (skin at IOR 1.4, plus a thin oil coat only where skin is oily) with uneven roughness.
  Nothing on the skin is smoother than 0.27, which is what removes the plastic shine.
"""
import os
import sys

import bpy
import numpy as np

_t = getattr(getattr(bpy.context, 'space_data', None), 'text', None)
for _d in (os.path.dirname(os.path.abspath(__file__)), os.path.dirname(bpy.path.abspath(_t.filepath)) if _t else ''):
    if os.path.isfile(os.path.join(_d, 'common.py')) and _d not in sys.path:
        sys.path.insert(0, _d)
import common as C  # noqa: E402

# Base albedo, linear RGB, before zones.
TONES = {'fair': (.56, .35, .26), 'light': (.45, .26, .18), 'tan': (.335, .178, .110),
         'olive': (.300, .175, .102), 'brown': (.22, .110, .062), 'deep': (.100, .048, .028)}


def _existing_albedo(obj):
    """A colour texture already plugged into the Body's own material, with its UV map name."""
    for m in obj.data.materials:
        if m and m.use_nodes and not C.RE_EYE.search(m.name):
            for n in m.node_tree.nodes:
                if n.type == 'BSDF_PRINCIPLED' and n.inputs['Base Color'].is_linked:
                    s = n.inputs['Base Color'].links[0].from_node
                    if s.type == 'TEX_IMAGE' and s.image and s.image.has_data:
                        return s.image
    return None


def hairline(L):
    """Lowest height of scalp hair for each direction round the head: (degrees from the front, rig-space z)."""
    ez, h = L['eye'][2], L['hairline']
    return list(zip((0, 25, 42, 58, 74, 88, 100, 125, 180),
                    (h, h + .002, h + .004, ez + .040, ez + .012, ez - .016, ez + .030, ez - .006, ez - .062)))


def build_material(ch, tone='tan', albedo='auto', normal=None, stubble=.85, pores=1., oil=1., sss=1.,
                   root_shadow=.9):
    """albedo: 'auto' (use the Body's own colour texture if it has one), 'none', or a path. Uses the active UV map."""
    L, body = C.landmarks(ch), ch.body
    mat, N = C.material(C.PREFIX + 'Skin')
    to_local = np.array(ch.to_rig(body).inverted())
    loc = lambda p: to_local[:3, :3] @ np.asarray(p, float) + to_local[:3, 3]
    P = C.rest_position(N, body)
    px, py, pz = N.sep(P)
    S = N.comb(N.m('ABSOLUTE', px), py, pz)                         # mirrored: one mask serves both sides
    eye, nose, mouth, chin, ear, cheek = (loc(L[k]) for k in ('eye', 'nose', 'mouth', 'chin', 'ear', 'cheek'))
    hand, mid = loc(ch.joint('hand_l')), loc(ch.joint('middle_01_l')) if 'middle_01_l' in ch.arm.data.bones else None
    mid = mid if mid is not None else hand + (.1, 0, 0)
    tip = loc(ch.rest(body)[ch.rest(body)[:, 0].argmax()])

    # -- where things are
    is_head = N.smooth(pz, chin[2] - .05, chin[2] - .01)
    cheeks = N.blob(S, cheek + (.004, 0, 0), (.038, .044, .034))
    nose_m = N.blob(S, nose + (0, .008, .003), (.021, .026, .020))
    ears = N.blob(S, ear, (.024, .036, .042))
    socket = N.blob(S, eye + (-.002, -.010, -.010), (.026, .022, .017))
    lid = N.blob(S, eye + (0, -.010, .007), (.022, .020, .011))
    forehead = N.blob(S, (0, nose[1] + .02, L['hairline'] - .018), (.060, .050, .034))
    tzone = N.max(N.blob(S, (0, nose[1] + .02, eye[2] + .035), (.030, .05, .050)), nose_m,
                  N.mul(N.blob(S, chin, (.020, .03, .018)), .7))
    front = N.smooth(py, eye[1] + .005, eye[1] - .012)              # keeps lip colour off the inside and the neck
    wob = N.mul(N.sub(N.noise(P, 260, 2), .5), .0022)
    lz = N.add(N.sub(pz, mouth[2]), wob)
    lip_w = N.m('MULTIPLY', px, 1 / .0265)
    arch = N.m('SQRT', N.sat(N.inv(N.mul(lip_w, lip_w))))
    lips = N.mul(N.smooth(lz, N.mul(arch, .0100), N.mul(arch, .0074)),
                 N.smooth(lz, N.mul(arch, -.0118), N.mul(arch, -.0088)), front, N.smooth(arch, 0, .35))
    jaw = N.mul(N.max(N.blob(S, chin + (0, .02, -.002), (.050, .055, .036)),
                      N.blob(S, (.048, (chin[1] + ear[1]) / 2, mouth[2] - .010), (.034, .058, .036)),
                      N.blob(S, (.029, mouth[1] + .014, mouth[2] - .002), (.012, .022, .022)),
                      N.blob(S, (0, mouth[1] + .004, (mouth[2] + nose[2]) / 2 - .003), (.031, .022, .011))),
                N.inv(lips))
    side = N.m('ABSOLUTE', px)
    hand_m = N.smooth(side, hand[0] - .02, hand[0] + .03)
    fingers = N.mul(N.smooth(side, mid[0] + .015, tip[0]), hand_m)
    knuckle = N.blob(S, mid + (.004, 0, .012), (.020, .055, .016))
    palm = N.mul(hand_m, N.smooth(pz, hand[2] - .004, hand[2] - .018))
    joints = N.max(*[N.blob(S, loc(ch.joint(j)) + np.array(o), r) for j, o, r in
                     (('lowerarm_l', (0, .03, 0), .055), ('calf_l', (0, -.05, .01), .06), ('foot_l', (0, 0, 0), .06))])

    # -- colour
    img = _existing_albedo(body) if albedo == 'auto' else \
        bpy.data.images.load(albedo, check_existing=True) if albedo not in ('none', None) else None
    if img and body.data.uv_layers:
        t = N.new('ShaderNodeTexImage', image=img)
        # Bring any painted texture to the chosen tone, keep its variation.
        want = np.array(TONES[tone])
        gain = want / np.maximum(_mean_colour(img), .02)
        base = N.v('MULTIPLY', t.outputs['Color'], gain.clip(.25, 4))
        lip_amount, blush = .35, .7
        C.log('skin colour base: texture', img.name)
    else:
        base = tuple(TONES[tone])
        lip_amount, blush = .85, 1.
    blotch = N.noise(P, 38, 3, .55)                                  # 2-3 cm patches: blood under the skin
    fine = N.noise(P, 420, 2, .6)                                    # 2 mm melanin mottling
    c = N.mix(1, base, N.mix(fine, (.80, .77, .74), (1.20, 1.23, 1.26)), 'MULTIPLY')
    c = N.mix(1, c, N.mix(N.smooth(blotch, .3, .7), (.93, 1.06, 1.07), (1.08, .90, .87)), 'MULTIPLY')
    c = N.tint(c, N.mul(cheeks, .42 * blush, N.mixf(N.smooth(blotch, .25, .7), .5, 1)), (1.03, .78, .75))
    c = N.tint(c, N.mul(nose_m, .55 * blush), (1.06, .76, .71))
    c = N.tint(c, N.mul(ears, .75 * blush), (1.10, .70, .64))
    c = N.tint(c, N.mul(forehead, .6), (1.04, 1.02, .90))
    c = N.tint(c, N.mul(socket, .55), (.80, .72, .80))
    c = N.tint(c, N.mul(lid, .35), (.95, .78, .78))
    c = N.tint(c, N.mul(N.max(knuckle, N.mul(fingers, .8), N.mul(joints, .6)), .55), (1.06, .76, .70))
    c = N.tint(c, N.mul(palm, .7), (1.22, 1.12, 1.08))
    hairs = N.smooth(N.voronoi(P, 1150), .40, .20)                   # each dot is one shaved hair, 0.9 mm apart
    fade_h = C.detail_fade(N, .0009)
    grow = N.smooth(N.noise(P, 60, 2), .25, .6)
    c = N.tint(c, N.mul(jaw, stubble, grow), (.30, .345, .42))
    c = N.tint(c, N.mul(jaw, stubble, grow, hairs, fade_h, 1.5), (.12, .13, .15))
    moles = N.mul(N.smooth(N.voronoi(P, 42), .055, .03), N.smooth(N.voronoi(P, 42, out='Color'), .62, .66))
    c = N.tint(c, N.mul(moles, .55), (.50, .42, .38))
    c = N.tint(c, N.mul(lips, lip_amount), (.86, .50, .50))

    # the scalp under the hair: many hairs cast a dark root shadow, so partings never look bald
    around = N.m('ABSOLUTE', N.m('ARCTAN2', px, N.mul(N.sub(py, loc(L['skull'])[1]), -1)))
    rise = N.new('ShaderNodeValToRGB')
    line = [(a, z) for a, z in hairline(L)]
    lo, hi = min(z for _, z in line), max(z for _, z in line)
    while len(rise.color_ramp.elements) < len(line):
        rise.color_ramp.elements.new(.5)
    for e, (a, z) in zip(rise.color_ramp.elements, line):
        e.position, e.color = a / 180, ((z - lo) / (hi - lo),) * 3 + (1,)
    N.put(rise.inputs[0], N.m('DIVIDE', around, np.pi))
    line_z = N.add(N.mul(rise.outputs[0], hi - lo), lo, N.mul(N.sub(N.noise(P, 130, 3), .5), .016))
    scalp = N.mul(N.smooth(N.sub(pz, line_z), -.001, .016), N.inv(N.blob(S, ear, (.036, .040, .046))), root_shadow)
    c = N.tint(c, scalp, (.16, .13, .11))

    # -- relief, in metres
    pore_size = N.mixf(N.max(nose_m, cheeks, forehead), 1100, 850)
    warp = N.v('ADD', P, N.v('SCALE', N.v('SUBTRACT', N.voronoi(P, 300, out='Color'), .5), scale=.0006))
    pit = N.smooth(N.voronoi(warp, pore_size), .40, .05)
    lines = N.smooth(N.voronoi(N.v('MULTIPLY', warp, (1, 1, 1.5)), 760, 'DISTANCE_TO_EDGE'), .10, 0)
    crease = N.noise(N.v('MULTIPLY', P, (1, .35, .12)), 1300, 2)
    skin_mask = N.inv(lips)
    pit_amt = N.mul(N.add(.35, N.mul(N.max(nose_m, N.mul(cheeks, .8), N.mul(forehead, .55)), .75)), skin_mask, is_head)
    height = N.add(.8, N.mul(pit, pit_amt, -.8), N.mul(lines, N.mixf(is_head, .55, .22), skin_mask, -1),
                   N.mul(crease, lips, .9))
    fade = C.detail_fade(N, .0011)
    soft = N.noise(P, 170, 3, .55)                                   # 6 mm unevenness that survives at any distance
    nrm = None
    if normal:
        t = N.new('ShaderNodeTexImage', image=bpy.data.images.load(normal, check_existing=True))
        t.image.colorspace_settings.name = 'Non-Color'
        nm = N.new('ShaderNodeNormalMap')
        N.put(nm.inputs['Color'], t.outputs['Color'])
        nrm = nm.outputs[0]
    grit = N.noise(warp, 480, 3, .6)                                 # 2 mm texture between pores and form
    nrm = N.bump(soft, .0013, .6, nrm)
    nrm = N.bump(grit, .00042, N.mul(C.detail_fade(N, .0021), N.mixf(is_head, .8, .65)), nrm)
    nrm = N.bump(height, .00034 * pores, fade, nrm)

    # -- reflection
    rough = N.add(.50, N.mul(tzone, -.085), N.mul(lips, -.09), N.mul(jaw, .03), N.mul(palm, .05),
                  N.mul(N.sub(blotch, .5), .10), N.mul(N.sub(fine, .5), .08), N.mul(pit, pit_amt, .14),
                  N.mul(N.inv(fade), .035))
    coat = N.mul(N.add(.035, N.mul(tzone, .15), N.mul(lips, .16), N.mul(lid, .06)), oil,
                 N.smooth(N.noise(P, 90, 3), .2, .75), N.inv(N.mul(pit, .8)))
    scale = N.mixf(ears, .0016 * sss, .0028 * sss)
    b = N.new('ShaderNodeBsdfPrincipled', subsurface_method='RANDOM_WALK_SKIN')
    for k, v in {'Base Color': c, 'Roughness': rough, 'IOR': 1.4, 'Specular IOR Level': .5, 'Normal': nrm,
                 'Subsurface Weight': 1, 'Subsurface Radius': (1, .37, .18), 'Subsurface Scale': scale,
                 'Subsurface IOR': 1.4, 'Subsurface Anisotropy': .8,
                 'Coat Weight': coat, 'Coat Roughness': .30, 'Coat IOR': 1.45,
                 'Sheen Weight': N.mul(is_head, .045), 'Sheen Roughness': .45,
                 'Sheen Tint': (1, .87, .78)}.items():              # sheen = the fine pale down on a face
        N.put(b.inputs[k], v)
    N.output(b.outputs[0])
    N.layout()
    mat.use_screen_refraction = False
    return mat


def _mean_colour(img):
    """Average linear colour of an image's opaque pixels (sampled)."""
    w, h = img.size
    a = np.empty(w * h * img.channels, np.float32)
    img.pixels.foreach_get(a)
    a = a.reshape(-1, img.channels)[::max(1, w * h // 40000)]
    if img.channels == 4:
        a = a[a[:, 3] > .5]
    a = a[a[:, :3].sum(1) > .15][:, :3]
    if img.colorspace_settings.name == 'sRGB':
        a = np.where(a <= .04045, a / 12.92, ((a + .055) / 1.055) ** 2.4)
    return np.median(a, 0)


def apply(ch=None, **options):
    ch = ch or C.find_character()
    mat = build_material(ch, **options)
    slots = [i for i, s in enumerate(ch.body.material_slots) if not (
        s.material and any(r.search(s.material.name) for r in
                           (C.RE_EYE, C.RE_BROW, C.RE_LASH, C.RE_HAIR, C.RE_MOUTH, C.RE_GARMENT)))
        and not (s.material and s.material.name.startswith(C.PREFIX) and s.material.name != mat.name)]
    for i in slots or [0]:
        C.override(ch.body, i, mat)
    C.log('skin on', ch.body.name, 'slots', slots or [0])
    return mat


def add_arguments(p):
    p.add_argument('--tone', choices=TONES, default='tan')
    p.add_argument('--albedo', default='auto', help="'auto', 'none' or a colour texture for the Body's UVs")
    p.add_argument('--skin-normal', default=None, help="optional normal map for the Body's UVs")
    p.add_argument('--stubble', type=float, default=.85, help='0 clean shaven .. 1 heavy')


def options_from(a):
    return dict(tone=a.tone, albedo=a.albedo, normal=a.skin_normal, stubble=a.stubble)


if __name__ == '__main__':
    import apply_all
    apply_all.main(only='skin')
