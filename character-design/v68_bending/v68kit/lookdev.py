"""Materials, hair, brows, lashes and hems for the V68 athlete.

Nothing here edits the V68 body: no vertex, UV, weight, shape key or bone changes. Materials are swapped only on
request (assign=True) and the old ones are remembered; hair, brows, lashes and hems are separate LD_ objects.
"""
import json
import os
import bpy
import numpy as np
from mathutils import Vector
from mathutils.bvhtree import BVHTree
from . import contract as C, textures as T
from .refrig import make_object, weight_matrix, ring_uv
from .solver import unit


# -- small node helpers -------------------------------------------------------------------------------
class Nodes:
    def __init__(self, name):
        self.mat = bpy.data.materials.get(name) or bpy.data.materials.new(name)
        self.mat.use_nodes = True
        self.t = self.mat.node_tree
        self.t.nodes.clear()
        self.col = {}

    def add(self, kind, x=0, **kw):
        n = self.t.nodes.new(kind)
        y = self.col.get(x, 0)
        n.location = (x, y)
        self.col[x] = y - 300
        for k, v in kw.items():
            setattr(n, k, v)
        return n

    def link(self, a, b):
        self.t.links.new(a, b)

    def principled(self, **kw):
        b = self.add('ShaderNodeBsdfPrincipled', 300)
        o = self.add('ShaderNodeOutputMaterial', 650)
        self.link(b.outputs[0], o.inputs[0])
        for k, v in kw.items():
            b.inputs[k].default_value = v
        return b

    def image(self, path, x=-700, data=True, uv=None, scale=None):
        im = bpy.data.images.load(path, check_existing=True)
        im.colorspace_settings.name = 'Non-Color' if data else 'sRGB'
        n = self.add('ShaderNodeTexImage', x, image=im)
        if scale is not None:
            m = self.add('ShaderNodeMapping', x - 250)
            m.inputs['Scale'].default_value = (*scale, 1)
            c = self.add('ShaderNodeUVMap', x - 500)
            if uv:
                c.uv_map = uv
            self.link(c.outputs[0], m.inputs[0])
            self.link(m.outputs[0], n.inputs[0])
        return n

    def mix(self, a, b, fac=1., mode='MULTIPLY', x=-250):
        n = self.add('ShaderNodeMix', x, data_type='RGBA', blend_type=mode)
        s = {i.identifier: i for i in n.inputs}
        for k, v in (('Factor_Float', fac), ('A_Color', a), ('B_Color', b)):
            if isinstance(v, bpy.types.NodeSocket):
                self.link(v, s[k])
            else:
                s[k].default_value = v
        return next(o for o in n.outputs if o.identifier == 'Result_Color')

    def math(self, op, a, b, x=-250, clamp=False):
        n = self.add('ShaderNodeMath', x, operation=op, use_clamp=clamp)
        for i, v in enumerate((a, b)):
            if isinstance(v, bpy.types.NodeSocket):
                self.link(v, n.inputs[i])
            else:
                n.inputs[i].default_value = v
        return n.outputs[0]

    def normal(self, tex, strength=1., x=-250):
        n = self.add('ShaderNodeNormalMap', x)
        n.inputs['Strength'].default_value = strength
        self.link(tex.outputs['Color'], n.inputs['Color'])
        return n.outputs[0]

    def add_detail(self, base, detail_tex, strength):
        """Lay a detail normal over a base normal in the same tangent space (whiteout blend on the maps)."""
        # base.xy + detail.xy * strength; z from the base. Done on 0..1 encoded colours.
        sep = self.add('ShaderNodeSeparateColor', -450)
        self.link(detail_tex.outputs['Color'], sep.inputs[0])
        bs = self.add('ShaderNodeSeparateColor', -450)
        self.link(base.outputs['Color'], bs.inputs[0])
        out = self.add('ShaderNodeCombineColor', -50)
        for i in (0, 1):
            d = self.math('MULTIPLY', self.math('SUBTRACT', sep.outputs[i], .5, -350), strength, -300)     # number or socket
            self.link(self.math('ADD', bs.outputs[i], d, -150, True), out.inputs[i])
        self.link(bs.outputs[2], out.inputs[2])
        n = self.add('ShaderNodeNormalMap', 100)
        self.link(out.outputs[0], n.inputs['Color'])
        return n.outputs[0]


def metres_per_uv(o):
    """How many world metres one UV unit covers on this mesh (median over faces)."""
    me = o.data
    if not me.uv_layers:
        return 1.
    me.calc_loop_triangles()
    n = len(me.loop_triangles)
    tri, lp = np.empty(n * 3, np.int32), np.empty(n * 3, np.int32)
    me.loop_triangles.foreach_get('vertices', tri)
    me.loop_triangles.foreach_get('loops', lp)
    co = np.empty(len(me.vertices) * 3, np.float32)
    me.vertices.foreach_get('co', co)
    uv = np.empty(len(me.loops) * 2, np.float32)
    me.uv_layers.active.data.foreach_get('uv', uv)
    s = np.array(o.matrix_world.to_scale()).mean()
    p, q = co.reshape(-1, 3)[tri.reshape(-1, 3)] * s, uv.reshape(-1, 2)[lp.reshape(-1, 3)]
    A = np.linalg.norm(np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0]), axis=1)
    e, f = q[:, 1] - q[:, 0], q[:, 2] - q[:, 0]
    B = np.abs(e[:, 0] * f[:, 1] - e[:, 1] * f[:, 0])
    ok = (B > 1e-10) & (A > 1e-10)
    return float(np.median(np.sqrt(A[ok] / B[ok]))) if ok.any() else 1.


# -- skin ---------------------------------------------------------------------------------------------
def base_image(mat, socket='Base Color'):
    """The image that feeds a socket of a material's Principled node, if any."""
    if not (mat and mat.node_tree):
        return None
    for n in mat.node_tree.nodes:
        if n.type == 'BSDF_PRINCIPLED':
            todo = [l.from_node for l in n.inputs[socket].links]
            while todo:
                k = todo.pop()
                if k.type == 'TEX_IMAGE' and k.image:
                    return k.image
                todo += [l.from_node for i in k.inputs for l in i.links]
    return None


def pixels(img, size):
    """Image as (size, size, 3) sRGB values, V up."""
    w, h = img.size
    a = np.empty(w * h * 4, np.float32)
    img.pixels.foreach_get(a)
    a = a.reshape(h, w, 4)[..., :3]
    return a[(np.arange(size) * h // size)][:, (np.arange(size) * w // size)].astype(float)


def raster_positions(o, size):
    """Rest-pose position (armature space) of every texel of the UV map. Returns (map, covered mask)."""
    me = o.data
    me.calc_loop_triangles()
    co = np.array([v.co for v in me.vertices])
    uv = np.empty(len(me.loops) * 2, np.float32)
    me.uv_layers.active.data.foreach_get('uv', uv)
    uv = uv.reshape(-1, 2) % 1.0001 * size - .5
    P, M = np.zeros((size, size, 3)), np.zeros((size, size), bool)
    for t in me.loop_triangles:
        a, b, c = uv[list(t.loops)]
        x0, x1 = max(int(np.floor(min(a[0], b[0], c[0]))) - 1, 0), min(int(np.ceil(max(a[0], b[0], c[0]))) + 2, size)
        y0, y1 = max(int(np.floor(min(a[1], b[1], c[1]))) - 1, 0), min(int(np.ceil(max(a[1], b[1], c[1]))) + 2, size)
        den = (b[1] - c[1]) * (a[0] - c[0]) + (c[0] - b[0]) * (a[1] - c[1])
        if abs(den) < 1e-9 or x1 <= x0 or y1 <= y0 or (x1 - x0) > size // 2:
            continue
        x, y = np.meshgrid(np.arange(x0, x1), np.arange(y0, y1))
        u = ((b[1] - c[1]) * (x - c[0]) + (c[0] - b[0]) * (y - c[1])) / den
        v = ((c[1] - a[1]) * (x - c[0]) + (a[0] - c[0]) * (y - c[1])) / den
        w = 1 - u - v
        pad = 1.5 / max(np.sqrt(abs(den)), 1.)                            # slight bleed over the seams
        m = (u >= -pad) & (v >= -pad) & (w >= -pad)
        p = co[list(t.vertices)]
        q = u[..., None] * p[0] + v[..., None] * p[1] + w[..., None] * p[2]
        Q, K = P[y0:y1, x0:x1], M[y0:y1, x0:x1]
        inner = m & (~K | ((u >= 0) & (v >= 0) & (w >= 0)))
        Q[inner] = q[inner]
        K |= m
    return P, M


def skin_maps(body, arm, out_dir, size=2048):
    """Skin colour with regional blood and tan tones, and a matching roughness map, in the body's own UVs."""
    src = base_image(body.data.materials[0]) if body.data.materials else None
    if src and src.name.startswith('LD_skin'):
        raise SystemExit('Look-dev skin is already assigned; run from the original file.')
    lin = T.srgb_lin(pixels(src, size)) if src else np.ones((size, size, 3)) * [.42, .23, .14]
    P, M = raster_positions(body, size)
    J = {b.name: np.array(b.head_local) for b in arm.data.bones}
    co = np.array([v.co for v in body.data.vertices])
    H = co[(co[:, 2] > J['Head'][2] + .01) & (np.abs(co[:, 0]) < .025)]
    nose = H[H[:, 1].argmin()]                                            # the tip of the nose is the landmark
    top = co[:, 2].max()
    s = (top - nose[2]) / .153                                            # head size relative to the V68 head
    g = lambda c, r: np.exp(-np.sum(((P - np.asarray(c)) / (np.asarray(r) * s)) ** 2, -1))
    side = lambda c, r: g(c, r) + g(np.asarray(c) * [-1, 1, 1], r)
    N = nose
    blood = (.50 * g(N + [0, .012, .004], [.019, .022, .017]) + .34 * side(N + [.040, .035, .008], [.030, .032, .028]) +
             .7 * side([.088, .02, N[2] + .012], [.014, .03, .035]) + .22 * g(N + [0, .015, -.058], [.022, .02, .012]))
    for sd in 'lr':
        blood += .55 * g(J[f'lowerarm_{sd}'] + [0, .045, 0], [.05, .03, .05]) + .5 * g(J[f'calf_{sd}'] + [0, -.05, 0], [.05, .05, .05])
        for f in C.FINGERS:
            for k in ('01', '02', '03'):
                blood += .45 * g(J[f'{f}_{k}_{sd}'] + [0, 0, .008], [.009, .009, .012])
        blood += .3 * g(J[f'ball_leaf_{sd}'], [.05, .04, .03])
    beard = g(N + [0, .035, -.055], [.052, .05, .034]) * (P[..., 2] < N[2] - .012) * (1 - .8 * g(N + [0, .012, -.040], [.020, .02, .008]))
    fore = g(N + [0, .03, .085], [.055, .05, .03])
    lips = g(N + [0, .012, -.0375], [.021, .016, .0085])
    sun = T.smooth(1.15, 1.75, P[..., 2]) * .10
    bump = np.zeros((size, size))
    for f, a in ((9, .5), (23, .3), (61, .2)):                            # seam-free mottling from 3D position
        q = P * f * 2.1
        bump += a * (np.sin(q[..., 0] + 1.7 * np.sin(q[..., 1] * 1.3)) * np.sin(q[..., 1] + 1.1 * np.sin(q[..., 2] * 1.1 + 2)) *
                     np.sin(q[..., 2] + 1.4 * np.sin(q[..., 0] * .9 + 4)))
    lum = lin @ [.2126, .7152, .0722]
    sat = (lin.max(-1) - lin.min(-1)) / np.maximum(lin.max(-1), 1e-4)
    skin = T.smooth(.18, .38, sat) * M                                    # leaves painted clothing alone
    # pull the painted source towards measured skin reflectance, keeping its shading at reduced strength
    ref = np.array([.335, .182, .114])
    L0 = np.median(lum[skin > .5]) if (skin > .5).any() else .25
    shade = np.clip(lum / L0, .25, 1.8) ** .55
    c = ref * shade[..., None]
    c = .72 * c + .28 * lin * (.19 / max(L0, .05))
    e = lambda k, v: (1 + np.clip(k, 0, 1.2)[..., None] * (np.array(v) - 1))
    c = c * e(blood, [1.03, .74, .72]) * e(lips, [.86, .52, .52]) * e(beard, [.72, .78, .86]) * e(fore, [1.05, 1.03, .95])
    c = c * (1 - sun)[..., None] * (1 + .055 * bump[..., None] * np.array([.6, 1.2, 1.2]))
    out = lin * (1 - skin[..., None]) + np.clip(c, 0, .75) * skin[..., None]
    rough = .52 - .10 * g(N + [0, .01, .03], [.022, .03, .055]) - .07 * fore - .14 * lips + .05 * beard + .04 * bump
    rough = np.where(skin > .5, rough, .75)
    both, known = np.dstack([out, rough]), M > 0
    for _ in range(12):                                                   # bleed past the UV edges, so seams do not show the old paint
        acc, cnt = np.zeros_like(both), np.zeros((size, size))
        for ax, st in ((0, 1), (0, -1), (1, 1), (1, -1)):
            k = np.roll(known, st, ax)
            acc += np.roll(both, st, ax) * k[..., None]
            cnt += k
        new = ~known & (cnt > 0)
        both[new] = acc[new] / cnt[new][:, None]
        known = known | new
    out, rough = both[..., :3], both[..., 3]
    os.makedirs(out_dir, exist_ok=True)
    a = T.png(os.path.join(out_dir, 'LD_skin_color.png'), T.lin_srgb(out)[::-1])
    b = T.png(os.path.join(out_dir, 'LD_skin_orm.png'), np.stack([np.ones_like(rough), rough, np.zeros_like(rough)], -1)[::-1])
    return a, b


def skin_material(body, arm, tex, out):
    old = body.data.materials[0] if body.data.materials else None
    ref_normal = None
    if old and old.node_tree:
        ns = [n for n in old.node_tree.nodes if n.type == 'NORMAL_MAP' and n.inputs['Color'].links]
        k = ns[0].inputs['Color'].links[0].from_node if ns else None
        if k is not None and k.type == 'TEX_IMAGE':
            ref_normal = k.image
    ubc = os.path.join(os.path.dirname(bpy.path.abspath(base_image(old).filepath)), 'T_Superhero_Male_Normal.png') if base_image(old) else ''
    npath = bpy.path.abspath(ref_normal.filepath) if ref_normal and ref_normal.filepath else (ubc if os.path.exists(ubc) else None)
    col, orm = skin_maps(body, arm, out)
    k = metres_per_uv(body) / T.SIZES['skin_micro']
    n = Nodes('LD_Skin')
    b = n.principled(**{'IOR': 1.40, 'Subsurface Weight': 1.0, 'Subsurface Radius': (1.0, .37, .185), 'Subsurface Scale': .0036,
                        'Sheen Weight': .06, 'Sheen Roughness': .45})
    if 'RANDOM_WALK_SKIN' in [i.identifier for i in b.bl_rna.properties['subsurface_method'].enum_items]:
        b.subsurface_method = 'RANDOM_WALK_SKIN'
        b.inputs['Subsurface Anisotropy'].default_value = .8
    c = n.image(col, data=False)
    n.link(c.outputs['Color'], b.inputs['Base Color'])
    r = n.add('ShaderNodeSeparateColor', -450)
    n.link(n.image(orm).outputs['Color'], r.inputs[0])
    micro = n.image(os.path.join(tex, 'skin_micro_rough.png'), scale=(k, k))
    n.link(n.math('ADD', r.outputs[1], n.math('MULTIPLY', n.math('SUBTRACT', micro.outputs['Color'], .5), .34), 0, True), b.inputs['Roughness'])
    pores = n.image(os.path.join(tex, 'skin_micro_normal.png'), scale=(k, k))
    if npath:
        n.link(n.add_detail(n.image(npath), pores, 2.2), b.inputs['Normal'])
    else:
        n.link(n.normal(pores, 2.2), b.inputs['Normal'])
    export_material('LD_Skin', col, orm, npath)
    return n.mat


# -- everything else ----------------------------------------------------------------------------------
def tile_material(name, tex, prefix, scale, normal=1., wear=False, fade=None, **kw):
    """fade = (from, to) metres from the camera over which threads finer than a pixel blend into their average,
    the way mip-maps do in a game engine (otherwise they turn into false wood-grain patterns)."""
    n = Nodes(name)
    b = n.principled(**kw)
    p = lambda s: os.path.join(tex, f'{prefix}_{s}.png')
    c = n.image(p('color'), data=False, scale=scale)
    near = None
    if fade:
        mean = np.asarray(c.image.pixels[:], np.float32).reshape(-1, 4)[:, :3].mean(0)
        mr = n.add('ShaderNodeMapRange', -700, interpolation_type='SMOOTHSTEP', label='Thread detail by camera distance')
        n.link(n.add('ShaderNodeCameraData', -950).outputs['View Distance'], mr.inputs['Value'])
        for k, v in (('From Min', fade[0]), ('From Max', fade[1]), ('To Min', 1.), ('To Max', 0.)):
            mr.inputs[k].default_value = v
        near = mr.outputs[0]
        c = n.mix((*[float(T.srgb_lin(v)) for v in mean], 1), c.outputs['Color'], near, 'MIX')
        big = tuple(v * T.SIZES[prefix] / T.SIZES['folds'] for v in scale)  # creases, faded crowns, dusty valleys
        wear_map = n.image(os.path.join(tex, 'folds_wear.png'), scale=big).outputs['Color']
        c = n.mix(c, n.mix(wear_map, (2., 1.97, 1.92, 1)), 1.)
    else:
        c = c.outputs['Color']
    if wear:                                                              # optional dust / fade painted on hems
        a = n.add('ShaderNodeAttribute', -500, attribute_name='LD_Wear')
        # where the attribute is missing Blender returns 0 = no wear
        c = n.mix(c, (.105, .082, .060, 1), n.math('MULTIPLY', a.outputs['Fac'], .45), 'MIX')
    n.link(c, b.inputs['Base Color'])
    s = n.add('ShaderNodeSeparateColor', -450)
    n.link(n.image(p('orm'), scale=scale).outputs['Color'], s.inputs[0])
    n.link(s.outputs[1], b.inputs['Roughness'])
    nm = n.image(p('normal'), scale=scale)
    if near:
        nm = n.add_detail(n.image(os.path.join(tex, 'folds_normal.png'), scale=big), nm, n.math('MULTIPLY', near, normal))
    n.link(nm if near else n.normal(nm, normal), b.inputs['Normal'])
    export_material(name, p('color'), p('orm'), p('normal'), scale, kw)
    return n.mat


def export_material(name, color, orm, normal, scale=(1, 1), kw=None):
    """glTF-safe twin: one colour, one occlusion/roughness/metal and one normal image, plus sheen / coat."""
    n = Nodes(name + '_Export')
    keep = {k: v for k, v in (kw or {}).items() if k.startswith(('Sheen', 'Coat', 'IOR'))}
    b = n.principled(**keep)
    n.link(n.image(color, data=False, scale=scale).outputs['Color'], b.inputs['Base Color'])
    if orm:
        s = n.add('ShaderNodeSeparateColor', -450)
        n.link(n.image(orm, scale=scale).outputs['Color'], s.inputs[0])
        n.link(s.outputs[1], b.inputs['Roughness'])
        n.link(s.outputs[2], b.inputs['Metallic'])
    if normal:
        n.link(n.normal(n.image(normal, scale=scale)), b.inputs['Normal'])
    n.mat.use_fake_user = True
    return n.mat


def eye_material(tex):
    """Sclera and iris under a clear, wet cornea coat."""
    n = Nodes('LD_Eye')
    b = n.principled(**{'IOR': 1.376, 'Coat Weight': 1.0, 'Coat Roughness': .015, 'Coat IOR': 1.376, 'Subsurface Weight': .25,
                        'Subsurface Radius': (1., .45, .3), 'Subsurface Scale': .0015, 'Roughness': .3})
    p = lambda s: os.path.join(tex, f'eye_{s}.png')
    n.link(n.image(p('color'), data=False).outputs['Color'], b.inputs['Base Color'])
    n.link(n.math('ADD', n.image(p('rough')).outputs['Color'], .12), b.inputs['Roughness'])
    n.link(n.normal(n.image(p('normal')), .7), b.inputs['Normal'])
    export_material('LD_Eye', p('color'), None, p('normal'), kw={'Coat Weight': 1.0, 'Coat Roughness': .015, 'IOR': 1.376})
    return n.mat


def hair_materials(tex):
    n = Nodes('LD_HairCard')
    b = n.principled(**{'Roughness': .52, 'IOR': 1.55, 'Specular IOR Level': .32})
    c = n.image(os.path.join(tex, 'hair_card_color.png'), data=False)
    n.link(c.outputs['Color'], b.inputs['Base Color'])
    n.link(c.outputs['Alpha'], b.inputs['Alpha'])
    n.link(n.normal(n.image(os.path.join(tex, 'hair_card_normal.png'))), b.inputs['Normal'])
    n2 = Nodes('LD_HairStrand')
    n2.principled(**{'Base Color': (.020, .013, .009, 1), 'Roughness': .42, 'IOR': 1.55})
    n3 = Nodes('LD_HairCap')
    n3.principled(**{'Base Color': (.024, .017, .012, 1), 'Roughness': .7})
    return n.mat, n2.mat, n3.mat


def build_materials(body, arm, tex, out):
    m = dict(skin=skin_material(body, arm, tex, out), eye=eye_material(tex))
    m['hair'], m['strand'], m['cap'] = hair_materials(tex)
    cloth = {'Sheen Weight': .06, 'Sheen Roughness': .5, 'Sheen Tint': (.62, .56, .50, 1), 'Specular IOR Level': .30}
    s = lambda k: (1 / T.SIZES[k],) * 2                                    # for UVs in metres; see fit_scale()
    fade = (.35, 1.3)
    m['robe'] = tile_material('LD_RobeFabric', tex, 'weave', s('weave'), 1., True, fade, **cloth)
    m['under'] = tile_material('LD_Underlayer', tex, 'matte', s('matte'), 1., False, fade, **{'Sheen Weight': .03, 'Sheen Roughness': .6, 'Specular IOR Level': .18})
    for key, name in (('belt', 'LD_BeltLeather'), ('wrap', 'LD_WrapLeather'), ('boot', 'LD_BootLeather')):
        m[key] = tile_material(name, tex, 'leather', s('leather'), .9, False, **{'Coat Weight': .10, 'Coat Roughness': .45})
    m['strap'] = tile_material('LD_StitchedStrap', tex, 'strap', (1 / T.SIZES['strap'], 1), 1., False, **{'Coat Weight': .10, 'Coat Roughness': .45})
    m['hem'] = tile_material('LD_HemStitch', tex, 'weave', s('weave'), 1.2, False, fade, **cloth)
    return m


def fit_scale(mat, o):
    """Set a tile material's scale from the mesh's real UV density, so 16 threads per cm stays 16 threads per cm."""
    k = metres_per_uv(o)
    for m in (mat, bpy.data.materials.get(mat.name + '_Export')):
        for n in (m.node_tree.nodes if m else []):
            if n.type == 'MAPPING':
                base = n.get('ld_base') or list(n.inputs['Scale'].default_value)
                n['ld_base'] = base
                n.inputs['Scale'].default_value = (base[0] * k, base[1] * k, 1)


# -- strands and cards --------------------------------------------------------------------------------
class Surface:
    """Body skin in rest pose: closest point, normal and copied weights."""

    def __init__(self, body):
        self.co = np.array([v.co for v in body.data.vertices])
        self.faces = [tuple(p.vertices) for p in body.data.polygons]
        self.tree = BVHTree.FromPolygons([Vector(c) for c in self.co], self.faces)

    def near(self, p):
        q, n, i, d = self.tree.find_nearest(Vector(p))
        return np.array(q), np.array(n)

    def lift(self, p, h):
        """Move p so it sits at least h above the skin."""
        q, n = self.near(p)
        d = np.dot(p - q, n)
        return p + n * (h - d) if d < h else p


def strand_mesh(name, strands, width, mat, arm, bone='Head', card=False):
    """strands: list of (points K x 3, side vectors K x 3). Tapered ribbons, or full-width UV-mapped cards."""
    co, fs, uv = [], [], []
    for pts, side in strands:
        K = len(pts)
        b = len(co)
        for i in range(K):
            t = i / (K - 1)
            w = width * (1 if card else (1 - t ** 2.2) * .92 + .08) * .5
            co += [pts[i] - side[i] * w, pts[i] + side[i] * w]
            uv += [(0, t), (1, t)]
            if i:
                fs.append((b + 2*i - 2, b + 2*i - 1, b + 2*i + 1, b + 2*i))
    W = np.ones((len(co), 1))
    old = bpy.data.objects.get(name)
    if old:
        bpy.data.objects.remove(old)
    return make_object(name, co, fs, uv, mat, arm, W, [bone])


def islands(o):
    """Vertex index sets of the connected pieces of a mesh."""
    n = len(o.data.vertices)
    up = list(range(n))

    def find(i):
        while up[i] != i:
            up[i] = up[up[i]]
            i = up[i]
        return i
    for e in o.data.edges:
        a, b = find(e.vertices[0]), find(e.vertices[1])
        up[a] = b
    out = {}
    for i in range(n):
        out.setdefault(find(i), []).append(i)
    return list(out.values())


def brows_and_lashes(body, arm, eyes, brow_obj, seed=4):
    """Strand eyebrows and lashes. Brows follow the existing brow piece; lashes follow the eye outline."""
    surf = Surface(body)
    rng = np.random.default_rng(seed)
    brows, lashes = [], []
    ec = np.array([v.co for v in eyes.data.vertices])
    for sg in (1, -1):
        E = ec[ec[:, 0] * sg > 0]
        c, r = E.mean(0), (E.max(0) - E.min(0)) / 2
        x0, x1, z0, z1 = c[0] - sg * r[0] * 1.05, c[0] + sg * r[0] * 1.35, None, None
        if brow_obj is not None:
            bc = np.array([v.co for v in brow_obj.data.vertices])
            parts = [bc[i] for i in map(np.array, islands(brow_obj)) if bc[i][:, 0].mean() * sg > 0]
            bp = max(parts, key=lambda p: p[:, 2].mean())
            x0, x1 = (bp[:, 0].min(), bp[:, 0].max()) if sg > 0 else (bp[:, 0].max(), bp[:, 0].min())
            mid = lambda t: np.array([x0 + (x1 - x0) * t, *bp[np.argsort(np.abs(bp[:, 0] - (x0 + (x1 - x0) * t)))[:14]][:, 1:].mean(0)])
        else:
            mid = lambda t: np.array([x0 + (x1 - x0) * t, c[1] - r[1], c[2] + r[2] * (1.35 + .5 * np.sin(np.pi * min(t * 1.2, 1)))])
        for i in range(230):
            t = np.clip(rng.beta(1.25, 1.35) * 1.02 - .01, 0, 1)
            half = .0040 * (1 - .72 * t ** 2.0) * (.75 + .25 * min(t * 6, 1))
            p = mid(t) + np.array([0, 0, rng.uniform(-1, 1) * half])
            q, nrm = surf.near(p)
            out = np.array([sg, 0, 0.])
            rise = 1.1 * (1 - t) ** 2 + .12 - .55 * t + rng.normal(0, .13)
            d = out + np.array([0, 0, rise])
            d = d - nrm * np.dot(d, nrm)
            d /= np.linalg.norm(d)
            L = rng.uniform(.0060, .0095) * (1 - .25 * t)
            pts = [q + d * L * u + nrm * (.0003 + .0016 * np.sin(u * 2.2)) + np.array([0, 0, -.0014 * u * u]) for u in np.linspace(0, 1, 4)]
            side = np.cross(d, nrm)
            brows.append((np.array(pts), np.array([side] * 4)))
        # lids: the skin edge around the eye opening, found by looking for the lid in front of the eyeball
        for upper, count, length in ((1, 85, .0088), (0, 45, .0045)):
            for i in range(count):
                a = rng.uniform(-.92, .92)
                x = c[0] + r[0] * a * .98
                z = lid_height(surf, c, r, x, upper)
                if z is None:
                    continue
                q = np.array([x, z[0], z[1]])
                fan = a * sg
                d = np.array([fan * .55 * sg, -1., .15 if upper else -.25])
                d /= np.linalg.norm(d)
                L = length * (.62 + .38 * (.5 + .5 * fan)) * rng.uniform(.85, 1.1)
                up = np.array([0, 0, 1. if upper else -1.])
                pts = [q + d * L * u + up * L * (.75 if upper else .45) * u * u - up * L * .12 * np.sin(u * np.pi) for u in np.linspace(0, 1, 5)]
                side = np.cross(d, [0, 0, 1.])
                lashes.append((np.array(pts), np.array([side / np.linalg.norm(side)] * 5)))
    a = strand_mesh('LD_Brows', brows, .00030, 'LD_HairStrand', arm)
    b = strand_mesh('LD_Lashes', lashes, .00026, 'LD_HairStrand', arm)
    return a, b


def lid_height(surf, c, r, x, upper):
    """Edge of the eyelid at x: (y, z), found by shooting rays from the front and noting where skin covers the eye."""
    zs = c[2] + np.linspace(-.1, 1.15, 26) * r[2] * (1 if upper else -1)
    for z in zs:
        hit, n, i, d = surf.tree.ray_cast(Vector((x, c[1] - .08, z)), Vector((0, 1, 0)))
        if hit is not None and hit.y < c[1] + r[1] * .6:
            return hit.y - .0002, z
    return None


def scalp_hair(body, arm, seed=5):
    """Short swept-back hair as cards, three levels of detail. LOD2 is a plain cap."""
    surf = Surface(body)
    J = np.array(arm.data.bones['Head'].head_local)
    rng = np.random.default_rng(seed)
    co = surf.co
    top = co[:, 2].max()
    tri = np.array([f[:3] for f in surf.faces if len(f) >= 3])
    cen = co[tri].mean(1)
    # hairline: forehead at the front, above the ears at the sides, nape at the back
    def inside(p, up=0.):
        front = np.clip((J[1] + .02 - p[..., 1]) / .10, 0, 1)
        back = np.clip((p[..., 1] - J[1] - .02) / .07, 0, 1)
        line = top - .088 + .034 * front ** 1.5 - .058 * back
        return (p[..., 2] > line + up) & (np.abs(p[..., 0]) < .12)
    ok = inside(cen)
    tri, cen = tri[ok], cen[ok]
    nrm = np.cross(co[tri[:, 1]] - co[tri[:, 0]], co[tri[:, 2]] - co[tri[:, 0]])
    area = np.linalg.norm(nrm, axis=1)
    cdf = np.cumsum(area) / area.sum()
    out = []
    for lod, (count, width, segs) in enumerate(((2600, .0062, 6), (480, .0150, 4))):
        st = []
        for i in range(count):
            k = np.searchsorted(cdf, rng.random())
            a, b = rng.random(2)
            a, b = (1 - a, 1 - b) if a + b > 1 else (a, b)
            v = co[tri[k]]
            p = v[0] + a * (v[1] - v[0]) + b * (v[2] - v[0])
            if not inside(p, rng.normal(.001, .003)):              # uneven, natural hairline
                continue
            h = (p[2] - (top - .10)) / .10
            comb = np.array([p[0] * 2.2, .75, -.18 - .55 * np.clip((p[1] - J[1]) / .08, 0, 1.6) + 1.1 * np.clip((J[1] - .02 - p[1]) / .06, 0, 1)]) + rng.normal(0, .16, 3)
            L = rng.uniform(.026, .040) + .016 * np.clip(h, 0, 1)
            pts, sides = [], []
            q = p.copy()
            for s_ in range(segs):
                t = s_ / (segs - 1)
                sp, n = surf.near(q)
                d = comb - n * np.dot(comb, n)
                d /= max(np.linalg.norm(d), 1e-6)
                lay = .0012 + .0085 * np.sin(np.clip(t * 1.5, 0, 1.5)) * (.5 + .5 * np.clip(h, 0, 1)) + rng.uniform(0, .0008)
                pts.append(sp + n * lay)
                sides.append(np.cross(d, n) / max(np.linalg.norm(np.cross(d, n)), 1e-6))
                q = sp + d * L / (segs - 1)
            st.append((np.array(pts), np.array(sides)))
        out.append(strand_mesh(f'LD_Hair_LOD{lod}', st, width, 'LD_HairCard', arm, card=True))
    # fine short hairs along the hairline, so it does not end like a cut edge
    st = []
    for i in range(9000):
        k = np.searchsorted(cdf, rng.random())
        p = co[tri[k]].mean(0) + rng.normal(0, .004, 3)
        if inside(p, .009) or not inside(p, rng.uniform(-.007, .001)) or len(st) > 1500:
            continue
        L, pts, sides = rng.uniform(.008, .022), [], []
        d0 = np.array([p[0] * 2.2, .75, .9 * np.clip((J[1] - .02 - p[1]) / .06, 0, 1) - .3]) + rng.normal(0, .38, 3)
        for s_ in range(4):
            sp, n = surf.near(p)
            d = unit(d0 - n * np.dot(d0, n))
            pts.append(sp + n * (.0006 + .0035 * np.sin(s_ / 3 * 1.5)))
            sides.append(unit(np.cross(d, n)))
            p = sp + d * L / 3
        st.append((np.array(pts), np.array(sides)))
    if st:
        out.append(strand_mesh('LD_Hair_Line', st, .00055, 'LD_HairStrand', arm))
    # the cap stops short of the hairline so that only strands form the edge
    keep = inside(co[tri], .007).all(1)
    tri, nrm = tri[keep], nrm[keep]
    used = np.unique(tri)
    back = {int(v): i for i, v in enumerate(used)}
    vn = np.zeros_like(co)
    for t, n in zip(tri, nrm):
        vn[t] += n
    vn /= np.maximum(np.linalg.norm(vn, axis=1, keepdims=True), 1e-9)
    old = bpy.data.objects.get('LD_Hair_LOD2')
    if old:
        bpy.data.objects.remove(old)
    cap = make_object('LD_Hair_LOD2', co[used] + vn[used] * .0022, [[back[int(v)] for v in t] for t in tri], None, 'LD_HairCap', arm,
                      np.ones((len(used), 1)), ['Head'])
    out.append(cap)
    # the cap sits under LOD0 / LOD1 as the scalp shadow; LOD2 alone at distance
    out[1].hide_render = out[1].hide_viewport = True
    return out


def hem(garment, arm, width=.018, lift=.0016):
    """Stitched hem band along every open edge of a garment, as a new LD_Hem_ object that follows its weights."""
    me = garment.data
    W, names = weight_matrix(garment)
    if not names:
        return None
    co = np.array([v.co for v in me.vertices])
    no = np.array([v.normal for v in me.vertices])
    count, inner = {}, {}
    for p in me.polygons:
        vs = list(p.vertices)
        cen = co[vs].mean(0)
        for a, b in zip(vs, vs[1:] + vs[:1]):
            k = (min(a, b), max(a, b))
            count[k] = count.get(k, 0) + 1
            inner.setdefault(k, cen)
    nb, inn = {}, {}
    for (a, b), c in count.items():
        if c == 1:
            for u, v in ((a, b), (b, a)):
                nb.setdefault(u, []).append(v)
                inn.setdefault(u, []).append(inner[(a, b)])
    seen, P, F, UV, WW = set(), [], [], [], []
    for s in nb:
        if s in seen or len(nb[s]) != 2:
            continue
        loop, prev, cur = [s], None, s
        while True:
            seen.add(cur)
            nx = [v for v in nb[cur] if v != prev and len(nb[v]) == 2]
            if not nx or nx[0] == s:
                break
            prev, cur = cur, nx[0]
            if cur in seen:
                break
            loop.append(cur)
        if len(loop) < 6:
            continue
        loop.append(s)
        b0, u = len(P), 0.
        for i, v in enumerate(loop):
            tan = co[loop[min(i + 1, len(loop) - 1)]] - co[loop[max(i - 1, 0)]]
            tan /= max(np.linalg.norm(tan), 1e-9)
            d = np.mean(inn[v], 0) - co[v]
            d = d - tan * np.dot(d, tan) - no[v] * np.dot(d, no[v])
            d /= max(np.linalg.norm(d), 1e-9)
            if i:
                u += np.linalg.norm(co[v] - co[loop[i-1]])
            for k, (w, l) in enumerate(((-.001, .0002), (.0006, lift), (width, lift), (width + .001, .0002))):
                P.append(co[v] + d * w + no[v] * (l + .0052))             # above the garment's own thickness
                UV.append((u, np.clip(w / width, 0, 1)))
                WW.append(W[v])
            if i:
                for k in range(3):
                    q = b0 + (i - 1) * 4 + k
                    F.append((q, q + 1, q + 5, q + 4))
    if not P:
        return None
    name = 'LD_Hem_' + garment.name.replace('PROXY_', '')
    old = bpy.data.objects.get(name)
    if old:
        bpy.data.objects.remove(old)
    return make_object(name, P, F, UV, 'LD_HemStitch', arm, np.array(WW), names)


def assign(o, mat, remember=True):
    if remember and 'ld_previous_material' not in o:
        o['ld_previous_material'] = o.data.materials[0].name if o.data.materials and o.data.materials[0] else ''
        if o['ld_previous_material']:
            bpy.data.materials[o['ld_previous_material']].use_fake_user = True
    if o.data.materials:
        o.data.materials[0] = mat
    else:
        o.data.materials.append(mat)


def restore():
    """Put back every material that assign() replaced."""
    for o in bpy.data.objects:
        if o.type == 'MESH' and o.get('ld_previous_material'):
            o.data.materials[0] = bpy.data.materials[o['ld_previous_material']]
            del o['ld_previous_material']


def use_export_materials():
    """Swap every LD_ material for its glTF-safe twin. Returns the ones that have none."""
    missing = set()
    for o in bpy.data.objects:
        for sl in (o.material_slots if o.type == 'MESH' else []):
            m = sl.material
            if m and m.name.startswith('LD_') and not m.name.endswith('_Export'):
                t = bpy.data.materials.get(m.name + '_Export')
                if t:
                    sl.material = t
                else:
                    missing.add(m.name)
    return sorted(missing)


def apply(arm, out_dir, mapping=None, assign_body=True, hair=True, stand_in=False):
    """Build everything. mapping: {object name: material key} for the real robe, belt, wraps, boots."""
    tex = T.generate(os.path.join(out_dir, 'textures'))
    bodies = [o for o in C.body_meshes(arm) if not o.name.startswith(('PROXY_', 'LD_'))]
    body = next((o for o in bodies if 'body' in o.name.lower()), bodies[0])
    find = lambda *k: next((o for o in bodies if any(w in o.name.lower() for w in k) and o is not body), None)
    eyes, brow = next((o for o in bodies if o.name.lower() in ('eyes', 'eye', 'eyeballs')), None), find('brow')
    m = build_materials(body, arm, tex, os.path.join(out_dir, 'textures'))
    made = []
    if assign_body:
        assign(body, m['skin'])
        if eyes:
            assign(eyes, m['eye'])
    if hair:
        if eyes:
            made += brows_and_lashes(body, arm, eyes, brow)
            if stand_in and brow:
                brow.hide_render = brow.hide_viewport = True
        made += scalp_hair(body, arm)
    if stand_in:
        assign(bpy.data.objects['PROXY_Belt'], m['strap'], False)
        belt_uv(bpy.data.objects['PROXY_Belt'])
        made += [h for h in (hem(bpy.data.objects[n], arm) for n in ('PROXY_Skirt', 'PROXY_Hood')) if h]
    for name, key in (mapping or {}).items():
        o = bpy.data.objects.get(name)
        if o is None or key not in m:
            raise SystemExit(f'--map {name}={key}: no such object or material key (keys: {", ".join(m)})')
        mat = m[key].copy()
        mat.name = f'{m[key].name}_{name}'
        twin = bpy.data.materials.get(m[key].name + '_Export')
        if twin:
            twin = twin.copy()
            twin.name, twin.use_fake_user = mat.name + '_Export', True
        fit_scale(mat, o)
        assign(o, mat)
    info = dict(tile_size_m=T.SIZES, skin=dict(method='random walk (skin)', ior=1.40, scale_m=.0036, radius=[1, .37, .185]),
                materials={k: v.name for k, v in m.items()}, export='use the *_Export twins for glTF: subsurface scattering, the tiled pore '
                'detail and hem dust have no glTF equivalent; sheen, clear coat, colour, roughness and normals do',
                hair_lods={o.name: len(o.data.polygons) for o in made if o.name.startswith('LD_Hair_LOD')})
    with open(os.path.join(out_dir, 'lookdev.json'), 'w') as f:
        json.dump(info, f, indent=1)
    return m, made


def belt_uv(o):
    """Stand-in belt: U in metres along the strap, V across its width."""
    uv = o.data.uv_layers.active.data
    zs = [v.co.z for v in o.data.vertices]
    a, b = min(zs), max(zs)
    for l in o.data.loops:
        uv[l.index].uv[1] = (o.data.vertices[l.vertex_index].co.z - a) / (b - a)
