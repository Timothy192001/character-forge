"""Lifelike skin for Athlete V68 (Blender 4.3.2, Cycles and EEVEE Next).

Run in Blender's Text Editor with the V68 file open, or:
    blender -b V68.blend -P lookdev/skin_shader.py -- --tone tan --save V68_skin.blend

How the look is built:
* Random Walk (skin) subsurface. Distances are measured ones for human skin (Jensen et al. 2001: red light spreads about
  3.7 mm, green 1.4 mm, blue 0.7 mm). Shorter where the skin is thin and lies on cartilage or a lens (nose, lids, lips) so
  pores survive there, and redder in the ears, which light passes straight through. Round the eyes light hardly spreads:
  the lids are half a millimetre thick, and the eyelid patches of eyes_hair.py are thin sheets that would lose it.
* Colour is absorption, not paint: a base tone is dimmed by a melanin layer (tan, mottling, freckles) and a blood layer
  (cheeks, nose wings, lids, knuckles, tiny vessels). Blood never makes red light brighter, so nothing turns orange.
* Relief is one height field in real millimetres, summed from separate sizes: 5-10 mm unevenness, 1-2 mm lumps, pores,
  the criss-cross furrows between them, grain, plus creases at the eyes, forehead, lips and knuckles. Every size fades out
  by itself once it is finer than a pixel.
* Two reflections: skin (IOR 1.4, roughness about .38 to .60 by zone, dimmed inside pores) and a thin oil film on the
  forehead, nose and lips only.
"""
import json
import math
import os
import sys

import bpy
import numpy as np

_t = getattr(getattr(bpy.context, 'space_data', None), 'text', None)
for _d in (os.path.dirname(os.path.abspath(__file__)), os.path.dirname(bpy.path.abspath(_t.filepath)) if _t else ''):
    if os.path.isfile(os.path.join(_d, 'common.py')) and _d not in sys.path:
        sys.path.insert(0, _d)
import common as C  # noqa: E402
import face_geometry as G  # noqa: E402

# Base albedo, linear RGB, before zones.
TONES = {'fair': (.585, .392, .300), 'light': (.480, .300, .215), 'tan': (.345, .196, .126),
         'olive': (.330, .204, .126), 'brown': (.235, .124, .073), 'deep': (.108, .055, .034)}
# How strongly each layer dims red, green and blue light.
MELANIN, BLOOD, SHADOW = (.46, .80, 1.18), (.09, .92, .80), (1., .90, .78)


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


def _sum(N, *terms, waves=(), plus=0.):
    """x1 * w1 + x2 * w2 + ... for fixed weights, three at a time: a third of the nodes a chain of multiplies needs.
    waves: noises (0..1) that should swing around zero."""
    terms, plus, out = [*terms, *waves], plus - .5 * sum(w for _, w in waves), None
    for i in range(0, len(terms), 3):
        part = [*terms[i:i + 3], (0, 0), (0, 0)][:3]
        s = N.v('DOT_PRODUCT', N.comb(*[x for x, _ in part]), tuple(w for _, w in part))
        out = s if out is None else N.m('ADD', out, s)
    return N.m('ADD', out, plus) if abs(plus) > 1e-9 else out


def _blob(N, p, centre, radius):
    """Nodes.blob with one node less: soft ellipsoid mask, 1 at the centre, 0 at `radius`."""
    r = np.broadcast_to(np.asarray(radius, float), 3)
    n = N.new('ShaderNodeVectorMath', operation='MULTIPLY_ADD')
    for s, v in zip(n.inputs, (p, 1 / r, -np.asarray(centre, float) / r)):
        N.put(s, v)
    return N.smooth(N.v('LENGTH', n.outputs[0]), 1, .15)


def _noise(N, vec, scale, detail=2, rough=.5, dims='3D', out='Fac'):
    n = N.new('ShaderNodeTexNoise', noise_dimensions=dims)
    for k, v in (('Vector', vec), ('Scale', scale), ('Detail', detail), ('Roughness', rough)):
        N.put(n.inputs[k], v)
    return n.outputs[out]


def _nudge(N, p, by, metres):
    """p + (by - 0.5) * metres, for a colour noise `by`."""
    return N.v('ADD', p, N.v('SCALE', N.v('SUBTRACT', by, .5), scale=metres))


def build_material(ch, tone='tan', albedo='auto', normal=None, stubble=.85, pores=1., oil=1., sss=1.,
                   root_shadow=.9):
    """albedo: 'auto' (use the Body's own colour texture if it has one), 'none', or a path. Uses the active UV map."""
    L, body = C.landmarks(ch), ch.body
    mat, N = C.material(C.PREFIX + 'Skin')
    to_local = np.array(ch.to_rig(body).inverted())
    loc = lambda p: to_local[:3, :3] @ np.asarray(p, float) + to_local[:3, 3]
    blob = lambda *a: _blob(N, *a)
    # Two hooks that lid_material() plugs the eyelid patches into: where we are, and (how wet, how solid, upper lid)
    P = N.v('ADD', C.rest_position(N, body), (0, 0, 0))
    P.node.name = P.node.label = 'Position'
    lid = N.comb(0, 1, 0)
    lid.node.name = lid.node.label = 'Lid rim'
    wet, _, upper = N.sep(lid)
    px, py, pz = N.sep(P)
    side = N.m('ABSOLUTE', px)
    S = N.comb(side, py, pz)                                        # mirrored: one mask serves both sides
    eye, nose, mouth, chin, ear, cheek = (loc(L[k]) for k in ('eye', 'nose', 'mouth', 'chin', 'ear', 'cheek'))
    skull, hair_z = loc(L['skull']), loc((0, 0, L['hairline']))[2]
    hand = loc(ch.joint('hand_l'))
    mid = loc(ch.joint('middle_01_l')) if 'middle_01_l' in ch.arm.data.bones else hand + (.1, 0, 0)
    tip = loc(ch.rest(body)[ch.rest(body)[:, 0].argmax()])
    line = lambda n, w: N.smooth(N.m('ABSOLUTE', N.sub(n, .5)), w, 0)                    # thin wandering lines in a noise
    # what each size of detail needs to be seen; below that it fades out
    fade = {k: C.detail_fade(N, v) for k, v in (('lump', .0022), ('pore', .00055), ('grain', .00022))}

    # -- where things are. Zone outlines are pushed about by a noise, so no blush or shine has a drawn edge.
    drift = _noise(N, P, 62, 2, out='Color')
    soft, lump = _noise(N, P, 135, 2), None                         # soft: 6-8 mm unevenness that shows at any distance
    W = _nudge(N, S, drift, .020)
    is_head = N.smooth(pz, chin[2] - .05, chin[2] - .01)
    back = N.sub(skull[1], py)                                      # forward of the ears, in metres
    front = N.smooth(py, eye[1] + .005, eye[1] - .012)              # keeps lip colour off the inside and the neck
    cheeks = blob(W, cheek + (.004, .006, 0), (.044, .054, .038))
    apple = blob(W, cheek + (-.010, .002, .002), (.026, .040, .026))
    nose_m = blob(W, nose + (0, .010, .004), (.022, .030, .022))
    wings = blob(S, nose + (.0150, .0215, -.002), (.0095, .0130, .0105))
    ears = blob(S, ear, (.024, .036, .042))
    socket = blob(W, eye + (-.002, -.010, -.011), (.030, .026, .017))
    forehead = blob(W, (0, nose[1] + .02, hair_z - .020), (.066, .055, .038))
    chin_m = blob(W, chin, (.024, .030, .022))
    tzone = N.max(blob(W, (0, nose[1] + .02, eye[2] + .035), (.034, .05, .050)), nose_m, N.mul(chin_m, .6))
    beard = N.sat(_sum(N, *[(blob(W, loc(c), r), w) for c, r, w in G.beard_zones(L)]))
    hand_m = N.smooth(side, hand[0] - .02, hand[0] + .03)
    palm = N.mul(hand_m, N.smooth(pz, hand[2] - .004, hand[2] - .018))
    knuckle = blob(S, mid + (.004, 0, .012), (.020, .055, .016))
    fingers = N.mul(N.smooth(side, mid[0] + .015, tip[0]), hand_m)
    joints = N.max(*[blob(S, loc(ch.joint(j)) + np.array(o), r) for j, o, r in
                     (('lowerarm_l', (0, .03, 0), .055), ('calf_l', (0, -.05, .01), .06), ('foot_l', (0, 0, 0), .06))])
    # lips: an arch above and below the mouth line; the colour fades over 3 to 5 mm, as it does in life
    lz = N.add(N.sub(pz, mouth[2]), _sum(N, waves=((soft, .0030),)))
    lip_w = N.m('MULTIPLY', px, 1 / .0265)
    arch = N.m('SQRT', N.sat(N.inv(N.mul(lip_w, lip_w))))
    lip_y = N.m('DIVIDE', lz, N.add(arch, .02))
    lips = N.mul(N.smooth(lip_y, .0104, .0068), N.smooth(lip_y, -.0122, -.0082), front, N.smooth(arch, 0, .45))
    lip_edge = N.mul(lips, N.inv(lips), 4)
    no_lip = N.inv(lips)
    # `ring`: 1 on the edge of the eye opening, growing outward; follows the lids measured on this face
    lids = G.eyelids(ch)
    if lids:
        rim = np.concatenate([[loc(p) for p in d.rows[0]] * np.array((d.s, 1, 1)) for d in lids.values()])
        (x0, _, z0), (x1, _, z1) = rim.min(0), rim.max(0)
    else:
        x0, x1, z0, z1 = eye[0] - .013, eye[0] + .013, eye[2] - .007, eye[2] + .004
    ex, _, eu = N.sep(N.v('DIVIDE', N.v('SUBTRACT', S, ((x0 + x1) / 2, 0, (z0 + z1) / 2)), ((x1 - x0) / 2, 1, (z1 - z0) / 2)))
    near_eye = blob(S, eye + (.002, -.006, 0), (.034, .034, .030))
    ring = N.v('LENGTH', N.comb(ex, eu, 0))
    turn = N.m('ARCTAN2', eu, ex)
    lid_m = N.mul(N.smooth(ring, 2.5, 1.1), near_eye)
    round_eye = N.smooth(N.v('LENGTH', N.comb(N.mul(ex, 1.5), eu, 0)), 3.8, 2.3)       # the lid patches lie inside this

    # -- skin coordinates in metres: across, up, depth. Round the head on the face, along the fingers on the hands.
    around = N.m('ARCTAN2', px, back)
    T = N.mix(is_head, N.comb(py, px, pz), N.comb(N.mul(around, .085), pz, N.v('LENGTH', N.comb(px, back, 0))))
    lump = _noise(N, T, 620, 2, .6)
    jog = _noise(N, T, 720, 1, out='Color')
    Tw = _nudge(N, _nudge(N, T, drift, .0045), jog, .00026)

    # -- pores: two sizes of pit. Cells are a little smaller than the spacing wanted, because the skin only cuts through
    #    some of them; that is also what makes every pore a different size.
    Tp = N.v('MULTIPLY', Tw, (1, .74, 1))

    def pits(size, radius, keep):
        n = N.new('ShaderNodeTexVoronoi', feature='F1')
        N.put(n.inputs['Vector'], Tp)
        N.put(n.inputs['Scale'], 1 / size)
        a, b, _ = N.sep(n.outputs['Color'])
        r = N.mul(radius, N.mixf(a, .55, 1.25))
        return N.mul(N.smooth(n.outputs['Distance'], r, N.mul(r, .12)), N.smooth(b, N.sub(1, keep), N.sub(1.12, keep)))
    porous = N.sat(_sum(N, (nose_m, .75), (wings, .55), (apple, .70), (cheeks, .22), (forehead, .38), (chin_m, .42), plus=.14))
    porous = N.mul(porous, no_lip, is_head, N.inv(N.mul(lid_m, .8)))
    pit = N.mul(pits(.00064, N.mixf(porous, .16, .26), N.mixf(porous, .72, .98)), N.add(.30, porous), fade['pore'])
    small = pits(.00041, .22, .70)

    # -- relief, in millimetres
    # furrows: two families of fine lines that cross; on the lips one of them turns into the fine upright wrinkles
    fan = N.add(px, N.mul(px, lz, 9))
    slant = lambda a, across, along, o: N.comb(N.v('DOT_PRODUCT', Tw, (math.cos(a) * across, math.sin(a) * across, .6 * across)),
                                               N.v('DOT_PRODUCT', Tw, (-math.sin(a) * along, math.cos(a) * along, .3 * along)), o)
    on_lip = N.m('GREATER_THAN', lips, .02)
    f1 = line(_noise(N, N.mix(on_lip, slant(.62, 1750, 420, 0), N.comb(N.mul(fan, 1250), N.mul(lz, 160), 0)), 1, 1, .4, '2D'), .09)
    f2 = line(_noise(N, slant(-.55, 1600, 380, 0), 1, 1, .4, '2D'), .09)
    grain = _noise(N, T, 7200, 1, .6)

    # Creases at the eyes, forehead, lips and knuckles never overlap, so they share one noise that is read in different
    # directions: round the eye, fanning out from its corner, across the forehead, up the lips, across each finger.
    under = N.mul(N.smooth(ring, 1.35, 1.9), N.smooth(ring, 4.6, 2.6), near_eye, N.smooth(ex, 1.25, .8))
    kx, _, kz = N.sep(N.v('SUBTRACT', S, (x1 + .001, 0, (z0 + z1) / 2 + .001)))
    ray = N.m('ARCTAN2', kz, N.add(kx, .004))
    feet = N.mul(N.smooth(kx, .0015, .0060), N.smooth(kx, .022, .008), N.smooth(N.m('ABSOLUTE', ray), .95, .45), N.smooth(py, eye[1] + .050, eye[1] + .025))
    bones = [b for f in ('index', 'middle', 'ring', 'pinky', 'thumb') for b in (f'{f}_01_l', f'{f}_02_l', f'{f}_03_l') if b in ch.arm.data.bones]
    folds = 0
    if bones:
        size, near = np.array((.0095, .011, .012)), None
        at = N.v('DIVIDE', S, size)
        for b in bones:
            d = N.v('DISTANCE', at, (loc(ch.joint(b)) + (0, 0, .004)) / size)
            near = d if near is None else N.m('MINIMUM', near, d)
        folds = N.mul(N.smooth(near, 1, .15), N.inv(palm))
    xy = N.comb(N.mul(px, 11), N.mul(N.add(pz, N.mul(px, px, -1.6)), 62), 0)
    for mask, a, b in ((folds, N.mul(side, 460), N.mul(py, 90)), (feet, N.mul(ray, 3.6), N.mul(kx, 26)), (under, N.mul(ring, 5.2), N.mul(turn, 1.5)),
                       (lips, N.mul(fan, 560), N.mul(lz, 73))):
        if isinstance(mask, bpy.types.NodeSocket):
            xy = N.mix(N.m('GREATER_THAN', mask, .004), xy, N.comb(a, b, 0))
    creased = line(_noise(N, _nudge(N, xy, jog, .45), 1, 2, .6, '2D'), .15)
    lines = N.mul(creased, _sum(N, (under, .020), (feet, .042), (folds, .110), (lips, .072), (forehead, .022)))
    # one soft crease above the upper lid and one fold under the eye
    bend = _sum(N, (ring, 1), waves=((N.sep(drift)[0], .75),))
    crease = N.mul(N.smooth(N.m('ABSOLUTE', N.sub(bend, 2.45)), .30, 0), N.smooth(eu, .5, 1.5), near_eye)
    bag = N.mul(N.smooth(N.m('ABSOLUTE', N.sub(bend, 2.55)), .55, 0), N.smooth(eu, -.6, -1.7), N.smooth(ex, 1.3, -.2), near_eye)
    # veins on the back of the hand
    vein = N.mul(line(_noise(N, N.v('MULTIPLY', _nudge(N, S, drift, .012), (.45, 1, 1)), 46, 1), .115), hand_m, N.inv(palm), N.inv(fingers))
    big = _sum(N, (N.mul(soft, N.mixf(is_head, .45, 1)), .85), (crease, -.22), (bag, -.10), (lip_edge, .08), (vein, .20))
    flex = N.mul(N.mixf(is_head, 1.7, 1), no_lip)                   # hands and neck are more finely lined than a face
    furrow = N.add(N.mul(N.mul(f1, N.mixf(soft, .3, 1.5)), flex), N.mul(N.mul(f2, N.mixf(soft, 1.5, .3)), flex), N.mul(f1, lips, 1.8))
    fine = N.mul(_sum(N, (N.mul(small, no_lip), -.046 * pores), (furrow, -.0240)), fade['pore'])
    h = N.add(_sum(N, (big, 1), (N.mul(lump, fade['lump']), .15), (pit, -.100 * pores), (N.mul(lines, N.mixf(fade['lump'], .25, 1)), -1),
                   (N.mul(grain, fade['grain']), .0210)), fine)
    wrinkle = N.mul(creased, lips)
    cavity = N.sat(_sum(N, (pit, .75), (wrinkle, .10), (crease, .25), (lines, 1.6)))

    # -- colour
    img = _existing_albedo(body) if albedo == 'auto' else \
        bpy.data.images.load(albedo, check_existing=True) if albedo not in ('none', None) else None
    if img and body.data.uv_layers:
        t = N.new('ShaderNodeTexImage', image=img)
        # Bring any painted texture to the chosen tone, keep its variation.
        want = np.array(TONES[tone])
        gain = want / np.maximum(_mean_colour(img), .02)
        base = N.v('MULTIPLY', t.outputs['Color'], gain.clip(.25, 4))
        paint = .45                                                 # the picture already holds part of the zones
        C.log('skin colour base: texture', img.name)
    else:
        base, paint = tuple(TONES[tone]), 1.
    wide, patch, mottle, speck = _noise(N, P, 17, 2), _noise(N, P, 48, 3, .6), _noise(N, T, 330, 3, .65), _noise(N, T, 1500, 1, .6)
    dot = N.new('ShaderNodeTexVoronoi', feature='F1')               # freckles: about 1 mm, uneven, few
    N.put(dot.inputs['Vector'], N.v('ADD', T, N.v('SCALE', N.comb(mottle, speck, lump), scale=.0012)))
    N.put(dot.inputs['Scale'], 310)
    da, db, _ = N.sep(dot.outputs['Color'])
    freckle = N.mul(N.smooth(dot.outputs['Distance'], N.mixf(da, .10, .26), .04), N.smooth(db, .70, .86),
                    N.smooth(wide, .46, .62), N.inv(N.mul(beard, .5)))
    spot = N.new('ShaderNodeTexVoronoi', feature='F1')              # a mole here and there, 2 mm
    N.put(spot.inputs['Vector'], P)
    N.put(spot.inputs['Scale'], 42)
    mole = N.mul(N.smooth(spot.outputs['Distance'], .050, .028), N.smooth(N.sep(spot.outputs['Color'])[0], .66, .70),
                 N.smooth(ring, 2.6, 3.4), no_lip)
    vessel = N.mul(line(N.noise(T, 620, 3, .55, 1.0), .020), N.sat(_sum(N, (wings, 1), (apple, .45), (nose_m, .4))), fade['pore'])
    roots = N.mul(N.smooth(wet, .0, .10), N.smooth(wet, .40, .10))  # lid rim: pink and wet inside, shaded where the lashes grow
    inner_lip = N.mul(lips, N.smooth(N.m('ABSOLUTE', lz), .0045, .0005))
    mel = _sum(N, (freckle, .20 * paint), (mole, .95), (forehead, .07), (palm, -.55), (socket, .12), (lid_m, .10), (knuckle, .14), (pit, .03),
               (crease, .10), (lips, -.25), (wet, -.12), (N.mul(roots, N.mixf(upper, .15, .60)), 1), (vein, -.05),
               waves=((wide, .52 * paint), (mottle, .78 * paint), (speck, .50)))
    blood = _sum(N, (cheeks, .10 * paint), (apple, .10 * paint), (nose_m, .27 * paint), (wings, .26), (chin_m, .10 * paint), (ears, .40 * paint),
                 (lid_m, .07 * paint), (socket, .07), (forehead, -.11), (N.max(knuckle, N.mul(fingers, .7), N.mul(joints, .6)), .26), (vessel, .36),
                 (pit, .06), (lips, .30 + .11 * paint), (inner_lip, .20), (wet, .34), (roots, .05), (vein, -.10),
                 waves=((patch, .72 * paint), (lump, .34)))
    hidden_hair = N.mul(beard, no_lip, N.mul(N.mixf(N.smooth(patch, .20, .66), .55, 1), stubble))
    shade = _sum(N, (hidden_hair, .80), (socket, .06), (cavity, .10), (_brow_mask(ch, N, loc, side, pz, front), .24), (vein, .07), (lips, .06))
    layers = N.comb(mel, blood, shade)
    parts = [N.m('EXPONENT', N.v('DOT_PRODUCT', layers, (-MELANIN[i], -BLOOD[i], -SHADOW[i]))) for i in range(3)]
    c = N.v('MULTIPLY', base, N.comb(*parts))

    # the scalp under the hair: many hairs cast a dark root shadow, so partings never look bald
    edge = [(a / 180, loc((0, 0, z))[2]) for a, z in hairline(L)]
    line_z = N.add(_ramp(N, N.m('DIVIDE', N.m('ABSOLUTE', around), np.pi), edge), _sum(N, waves=((soft, .016),)))
    scalp = N.mul(N.smooth(N.sub(pz, line_z), -.001, .016), N.inv(blob(S, ear, (.036, .040, .046))), root_shadow)
    c = N.tint(c, scalp, (.12, .095, .08))
    c = N.v('MAXIMUM', c, (.008, .005, .004))

    given = None
    if normal:
        t = N.new('ShaderNodeTexImage', image=bpy.data.images.load(normal, check_existing=True))
        t.image.colorspace_settings.name = 'Non-Color'
        nm = N.new('ShaderNodeNormalMap')
        N.put(nm.inputs['Color'], t.outputs['Color'])
        given = nm.outputs[0]

    # -- reflection
    rough = _sum(N, (tzone, -.065), (lips, -.075), (lid_m, -.035), (beard, .025), (palm, .06), (ears, .02), (cavity, .10), (fade['pore'], -.045),
                 waves=((patch, .12), (mottle, .16), (speck, .13)), plus=.515)
    bare = N.inv(N.mul(scalp, .95))                                 # under the hair the scalp must not flash in back light
    coat = N.mul(_sum(N, (tzone, .14), (lips, .13), (lid_m, .04), (apple, .03), plus=.025), oil, N.smooth(patch, .26, .70), N.inv(N.mul(cavity, .85)), bare)
    coat_rough = _sum(N, waves=((speck, .10),), plus=.27)
    shine = N.mul(_sum(N, (cavity, -.42), plus=.60), bare)
    film = N.smooth(wet, .12, .50)                                  # tears on the lid rim
    rough, coat, coat_rough = N.mixf(film, rough, .38), N.mixf(film, coat, .60), N.mixf(film, coat_rough, .16)
    thin = N.max(N.mul(nose_m, .75), wings, lips, N.mul(lid_m, .9))
    inputs = {'Base Color': c, 'Roughness': N.m('MINIMUM', N.max(rough, .30), .68), 'IOR': 1.4, 'Specular IOR Level': shine,
              'Subsurface Weight': N.sat(_sum(N, (ears, .28), (lips, .12), (lid_m, .12), plus=.70)),
              'Subsurface Radius': N.mix(N.max(ears, N.mul(lips, .7)), (1, .37, .185), (1, .25, .13)),
              'Subsurface Scale': N.mul(N.mixf(thin, .0033, .0016), N.mixf(ears, 1, 1.15), N.mixf(round_eye, 1, .30), sss),
              'Subsurface IOR': 1.4, 'Subsurface Anisotropy': .8,
              'Coat Weight': coat, 'Coat Roughness': coat_rough, 'Coat IOR': 1.45,
              'Sheen Weight': N.mul(is_head, .03), 'Sheen Roughness': .45, 'Sheen Tint': (1, .87, .78)}

    def layer(height, depth=1.):
        b = N.new('ShaderNodeBsdfPrincipled', subsurface_method='RANDOM_WALK_SKIN')
        for k, v in inputs.items():
            N.put(b.inputs[k], v)
        N.put(b.inputs['Normal'], N.bump(height, .001 * depth, 1, given))
        return b.outputs[0]
    # Fine relief is by far the slowest part. Cycles skips it wherever nothing smaller than 2 mm can be seen.
    near = layer(h)
    pick = N.new('ShaderNodeMixShader')
    for s, v in zip(pick.inputs, (N.m('GREATER_THAN', fade['lump'], .001), layer(big), near)):
        N.put(s, v)
    N.output(pick.outputs[0], 'CYCLES')
    N.output(layer(h, .55), 'EEVEE')                                # no light wanders under the skin there to soften the relief
    G.tidy(N)
    return mat


def lid_material(skin):
    """The same skin for the eyelid patches, which carry their own position and lid data and fade out at the edge."""
    name = C.PREFIX + 'SkinLid'
    old, mat = bpy.data.materials.get(name), skin.copy()
    if old:
        old.user_remap(mat)
        bpy.data.materials.remove(old)
    mat.name = name
    N = C.Nodes(mat.node_tree)
    at = lambda n: N.t.nodes[n]
    for s in at('Position').inputs:
        for l in list(s.links):
            N.t.links.remove(l)
    N.put(at('Position').inputs[0], N.attr(C.PREFIX + 'rest'))
    _, solid, _ = parts = N.sep(N.attr(C.PREFIX + 'lid'))
    for s, v in zip(at('Lid rim').inputs, parts):
        N.put(s, v)
    for out in [n for n in N.t.nodes if n.type == 'OUTPUT_MATERIAL']:
        N.put(out.inputs[0], G.quick_shadows(N, out.inputs[0].links[0].from_socket, solid))
    while idle := [n for n in N.t.nodes if n.type != 'OUTPUT_MATERIAL' and not any(o.is_linked for o in n.outputs)]:
        for n in idle:                                              # what only the Body's own position needed
            N.t.nodes.remove(n)
    mat.surface_render_method = 'DITHERED'
    mat.use_transparent_shadow = True
    return mat


def _ramp(N, x, points):
    """A curve through (x 0..1, value) points as a colour ramp."""
    lo, hi = min(v for _, v in points), max(v for _, v in points)
    n = N.new('ShaderNodeValToRGB')
    while len(n.color_ramp.elements) < len(points):
        n.color_ramp.elements.new(.5)
    for e, (a, v) in zip(n.color_ramp.elements, points):
        e.position, e.color = a, ((v - lo) / max(hi - lo, 1e-9),) * 3 + (1,)
    N.put(n.inputs[0], x)
    return N.add(N.mul(n.outputs[0], hi - lo), lo)


def _brow_mask(ch, N, loc, side, pz, front):
    """Soft darkening of the skin between the brow hairs."""
    xs, zc, half = G.brow_line(ch)
    t = N.m('DIVIDE', N.sub(side, xs[0]), xs[-1] - xs[0])
    z = _ramp(N, t, [(i / 8, loc((0, 0, v))[2]) for i, v in enumerate(zc)])
    w = _ramp(N, t, [(i / 8, v) for i, v in enumerate(half)])
    off = N.m('DIVIDE', N.m('ABSOLUTE', N.sub(pz, z)), w)
    return N.mul(N.smooth(off, 1.35, .2), N.smooth(t, -.03, .14), N.smooth(t, .97, .60), front)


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
    mat['ldk_options'] = json.dumps(options)                        # eyes_hair.py reads the stubble amount here
    if bpy.data.materials.get(C.PREFIX + 'SkinLid'):                # eyes already built: give their lids the new skin too
        lid_material(mat)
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
