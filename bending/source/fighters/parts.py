"""What a fighter is made of, and how it becomes one game-ready .glb (numpy + Pillow).

A fighter is a list of `Part`s (skin, eyes, tunic, coat, hood, ...) that all hang on the same 65 bones, and a table of
materials. Any part can be swapped for another one: they only share the skeleton. Everything is given in the rest pose
(T-pose) of the skeleton, file axes (x left, y up, z forward), size 1, see ../rig.py.

The file is plain core glTF 2.0: no compression that needs a decoder. Small optional extensions that every glTF reader may
ignore (sheen, clear coat, specular) are fine.
"""
import io
import os
import sys
from dataclasses import dataclass, field, replace

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import rig                                                        # noqa: E402
from glb_pack import INDICES, VERTICES, Writer, whole             # noqa: E402


@dataclass
class Part:
    name: str                                                     # 'Coat', 'Hood', 'Skin' ...
    points: np.ndarray                                            # (v, 3) rest pose
    tris: np.ndarray                                              # (t, 3), counter-clockwise seen from outside
    joints: np.ndarray                                            # (v, 4) bone numbers in rig.BONES order
    weights: np.ndarray                                           # (v, 4), adding up to 1
    material: str                                                 # key into the material table
    uv: np.ndarray = None                                         # (v, 2); may run past 0..1 for tiling cloth
    normals: np.ndarray = None                                    # (v, 3); worked out from the triangles if missing
    color: np.ndarray = None                                      # (v, 3 or 4) linear 0..1, multiplies the base colour (folds, wear)
    uv1: np.ndarray = None                                        # (v, 2) second, unique layout, for an occlusion picture
    kind: str = 'cloth'                                           # skin | eyes | hair | cloth | leather | metal: for checks
    more: dict = None                                             # what else the file says about this mesh
    shapes: dict = None                                           # {name: (points moved by (v, 3), normals turned by (v, 3))}: see faces.py


@dataclass
class Material:
    """Pictures are numpy arrays (h, w, 3 or 4) uint8, Pillow images, or paths. orm = occlusion, roughness, metalness."""
    base: tuple = (1., 1., 1., 1.)                                # linear factor, multiplies the picture
    color: object = None
    normal: object = None
    orm: object = None
    coat: bool = False                                            # ... and as the share of the clear coat
    occlusion: bool = False                                       # the red channel of orm is used as occlusion
    occlusion_uv: int = 0
    normal_scale: float = 1.
    roughness: float = 1.
    metallic: float = 0.
    alpha: str = 'OPAQUE'                                         # OPAQUE | MASK | BLEND
    cutoff: float = .5
    double: bool = False
    extensions: dict = field(default_factory=dict)                # KHR_materials_sheen / clearcoat / specular
    quality: int = 88                                             # of JPEG pictures; pictures with alpha become PNG
    relief: int = 92                                              # of the JPEG of the normal map, at least `quality`


def vertex_normals(points, tris):
    p = points[tris]
    n = np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0])
    out = np.zeros_like(points, float)
    for k in range(3):
        np.add.at(out, tris[:, k], n)
    return out / np.maximum(np.linalg.norm(out, axis=1, keepdims=True), 1e-12)


def top_four(weights):
    """(v, 65) weights -> the four strongest bones of each point and their shares."""
    j = np.argsort(-weights, axis=1)[:, :4]
    w = np.take_along_axis(weights, j, 1)
    w[w < .004] = 0
    return j.astype(np.uint8), w / np.maximum(w.sum(1, keepdims=True), 1e-9)


def picture(img, quality):
    """Bytes and type of a picture: JPEG, or PNG when it has see-through places."""
    from PIL import Image
    if isinstance(img, (str, os.PathLike)):
        with open(img, 'rb') as f:
            b = f.read()
        return b, 'image/png' if b[:4] == b'\x89PNG' else 'image/jpeg'
    if isinstance(img, np.ndarray):
        img = Image.fromarray(img)
    out = io.BytesIO()
    if img.mode in ('RGBA', 'LA', 'P'):
        img.convert('RGBA').save(out, 'PNG', optimize=True)
        return out.getvalue(), 'image/png'
    img.convert('RGB').save(out, 'JPEG', quality=quality, subsampling=0 if quality > 90 else 1, optimize=True)
    return out.getvalue(), 'image/jpeg'


def skeleton(scale):
    """The nodes of the file: Armature (size and lift) with the 65 bones, in rig.BONES order from node 1 on."""
    nodes = [{'name': 'Armature', 'scale': [scale] * 3, 'translation': [0, rig.SOLE * scale, 0], 'children': [1]}]
    for i, b in enumerate(rig.BONES):
        n = {'name': b, 'translation': [float(v) for v in rig.REST_T[i]], 'rotation': [float(v) for v in rig.REST_Q[i]]}
        kids = [rig.INDEX[c] + 1 for c in rig.BONES if rig.PARENT[c] == b]
        if kids:
            n['children'] = kids
        nodes.append(n)
    return nodes


def tidy(p):
    """The part without the points that no triangle uses."""
    keep = np.unique(p.tris)
    if len(keep) == len(p.points):
        return p
    new = np.zeros(len(p.points), int)
    new[keep] = np.arange(len(keep))
    row = {k: getattr(p, k) for k in ('points', 'joints', 'weights', 'uv', 'normals', 'color', 'uv1')}
    shapes = p.shapes and {k: tuple(a[keep] for a in v) for k, v in p.shapes.items()}
    return replace(p, tris=new[np.asarray(p.tris)], shapes=shapes, **{k: v if v is None else np.asarray(v)[keep] for k, v in row.items()})


def write_fighter(path, parts, materials, scale=rig.SCALE, extras=None, name='fighter'):
    """Write the .glb. Parts with the same material share it; every part is one mesh, so a game can show, hide or swap it."""
    w = Writer()
    j = {'asset': {'version': '2.0', 'generator': 'Character Forge', 'extras': extras or {}},
         'scene': 0, 'scenes': [{'name': name, 'nodes': [0]}], 'nodes': skeleton(scale), 'meshes': [], 'materials': [],
         'textures': [], 'images': [], 'samplers': [{'magFilter': 9729, 'minFilter': 9987, 'wrapS': 10497, 'wrapT': 10497}]}
    seen, used = {}, set()

    def texture(img, quality):
        data, mime = picture(img, quality)
        if data not in seen:
            j['images'].append({'bufferView': w.view(data), 'mimeType': mime})
            j['textures'].append({'sampler': 0, 'source': len(j['images']) - 1})
            seen[data] = len(j['textures']) - 1
        return seen[data]

    order = [k for k in materials if any(p.material == k for p in parts)]
    for k in order:
        m = materials[k]
        pbr = {'baseColorFactor': [float(v) for v in m.base], 'metallicFactor': float(m.metallic), 'roughnessFactor': float(m.roughness)}
        out = {'name': k, 'pbrMetallicRoughness': pbr, 'alphaMode': m.alpha, 'doubleSided': m.double}
        if m.alpha == 'MASK':
            out['alphaCutoff'] = m.cutoff
        if m.color is not None:
            pbr['baseColorTexture'] = {'index': texture(m.color, m.quality)}
        if m.orm is not None:
            t = texture(m.orm, m.quality)
            pbr['metallicRoughnessTexture'] = {'index': t}
            if m.occlusion:
                out['occlusionTexture'] = {'index': t, 'texCoord': m.occlusion_uv}
        if m.normal is not None:
            out['normalTexture'] = {'index': texture(m.normal, max(m.quality, m.relief)), 'scale': m.normal_scale}
        if m.extensions:
            out['extensions'] = m.extensions
            if m.coat:
                coat = m.extensions['KHR_materials_clearcoat'] | {'clearcoatTexture': {'index': texture(m.orm, m.quality)}}
                out['extensions'] = m.extensions | {'KHR_materials_clearcoat': coat}
            used |= set(m.extensions)
        j['materials'].append(out)
    ibm = w.accessor(np.swapaxes(rig.IBM, 1, 2).reshape(-1, 16).astype(np.float32), 'MAT4')
    j['skins'] = [{'name': 'rig65', 'inverseBindMatrices': ibm, 'joints': [i + 1 for i in range(len(rig.BONES))], 'skeleton': 1}]
    for p in map(tidy, parts):
        n = p.normals if p.normals is not None else vertex_normals(p.points, p.tris)
        long = np.linalg.norm(n, axis=1, keepdims=True)
        n = np.where(long > 1e-6, n / np.maximum(long, 1e-6), [0., 1., 0.])
        for k in ('joints', 'weights', 'uv', 'normals', 'color', 'uv1'):
            if getattr(p, k) is not None and len(getattr(p, k)) != len(p.points):
                raise ValueError(f'{name}, {p.name}: {len(getattr(p, k))} {k} for {len(p.points)} points')
        share = whole(np.asarray(p.weights, float))
        att = {'POSITION': w.accessor(np.asarray(p.points, np.float32), 'VEC3', VERTICES, bounds=True),
               'NORMAL': w.accessor(np.asarray(n, np.float32), 'VEC3', VERTICES),
               'JOINTS_0': w.accessor(np.where(share > 0, p.joints, 0).astype(np.uint8), 'VEC4', VERTICES),
               'WEIGHTS_0': w.accessor(share, 'VEC4', VERTICES, normalized=True)}
        for key, uv in (('TEXCOORD_0', p.uv), ('TEXCOORD_1', p.uv1)):
            if uv is not None:
                att[key] = w.accessor(np.asarray(uv, np.float32), 'VEC2', VERTICES)
        if p.color is not None:
            c = np.clip(np.asarray(p.color, float), 0, 1)
            c = c if c.shape[1] == 4 else np.c_[c, np.ones(len(c))]
            att['COLOR_0'] = w.accessor(np.round(c * 65535).astype(np.uint16), 'VEC4', VERTICES, normalized=True)
        targets = []
        for move, turn in (p.shapes or {}).values():              # every shape has both, or three.js would add the normals twice
            rows = np.flatnonzero((np.abs(move).max(1) > 3e-5) | (np.abs(turn).max(1) > .02))
            k = np.isin(np.arange(len(move)), rows)[:, None]
            targets.append({'POSITION': w.sparse(move * k, rows), 'NORMAL': w.sparse(turn * k, rows)})
        t = np.asarray(p.tris)
        idx = w.accessor(t.reshape(-1, 1).astype(np.uint16 if t.max() < 65535 else np.uint32), 'SCALAR', INDICES)
        mesh = {'name': p.name, 'primitives': [{'attributes': att, 'indices': idx, 'material': order.index(p.material)}],
                'extras': {'kind': p.kind, **(p.more or {})}}
        if targets:                                               # `targetNames` is where three.js, Blender, Unity and Godot look for the names
            mesh['primitives'][0]['targets'], mesh['weights'] = targets, [0.] * len(targets)
            mesh['extras']['targetNames'] = list(p.shapes)
        j['meshes'].append(mesh)
        j['nodes'].append({'name': p.name, 'mesh': len(j['meshes']) - 1, 'skin': 0})
        j['scenes'][0]['nodes'].append(len(j['nodes']) - 1)       # beside the bones, not under them: only the bones move a skinned mesh
    if used:
        j['extensionsUsed'] = sorted(used)
    for k in ('textures', 'images'):
        if not j[k]:
            del j[k]
    w.save(path, j)
    return dict(triangles=int(sum(len(p.tris) for p in parts)), points=int(sum(len(p.points) for p in parts)),
                materials=len(order), megabytes=round(os.path.getsize(path) / 1e6, 2))
