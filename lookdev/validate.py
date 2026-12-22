"""Automatic checks for the look-dev kit. Run them after changing anything, or on your own character file.

    blender -b -P lookdev/validate.py                                everything, on the built-in CC0 test body
    blender -b -P lookdev/validate.py -- api nodes framing           only these groups (--list shows them all)
    blender -b -P lookdev/validate.py -- --file V68.blend            on a real character; the file is only read
    blender -b -P lookdev/validate.py -- --jobs 3 --report out.json  three groups at a time, and a written report

Every line says ok, FAIL, SKIPPED (this computer cannot run that check) or note. Blender's exit code is 0 only when
nothing failed. Skipped checks are counted on their own and never reported as passed. The checks measure: they look at
finished pictures, at the numbers that reach each shader and at the frames inside the MP4, not at what the scripts meant
to do. `selftest` plants one fault of every kind and proves that the checks notice it.

Nothing is written outside a temporary folder, which is removed at the end. Only Blender itself is needed.
"""
import argparse
import ast
import contextlib
import glob
import hashlib
import io
import json
import math
import os
import re
import shutil
import struct
import subprocess
import sys
import tempfile
import threading
import time
import traceback
from types import SimpleNamespace

import bpy
import bmesh
import numpy as np
from mathutils import Matrix, Quaternion, Vector
from mathutils.bvhtree import BVHTree

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
try:
    import apply_all  # noqa: E402
    import common as C  # noqa: E402
    import lighting_turntable as T  # noqa: E402
    import standin  # noqa: E402
    import test_lookdev  # noqa: E402
    BROKEN = ''
except (Exception, SystemExit) as e:                                # the api group says where; nothing else can run
    BROKEN = f'{type(e).__name__}: {e}'

LINE = {'ok': '  ok      ', 'fail': '  FAIL    ', 'skip': '  SKIPPED ', 'note': '  note    '}
GROUPS = {}


class Results(list):
    def add(self, status, what, detail=''):
        self.append(dict(status=status, what=what, detail=str(detail)))
        print(LINE[status] + what + (f' ({detail})' if detail != '' else ''), flush=True)

    def check(self, good, what, detail=''):
        self.add('ok' if good else 'fail', what, detail)
        return bool(good)

    def faults(self, what, problems, detail=''):
        """One line when there is no problem, otherwise one line per problem."""
        problems = list(dict.fromkeys(problems))
        for p in problems[:12]:
            self.add('fail', f'{what}: {p}')
        if len(problems) > 12:
            self.add('fail', f'{what}: and {len(problems) - 12} more')
        if not problems:
            self.add('ok', what, detail)

    def skip(self, what, why):
        self.add('skip', what, why)

    def note(self, what):
        self.add('note', what)


R = Results()


def group(name):
    def keep(f):
        GROUPS[name] = f
        return f
    return keep


# ---------------------------------------------------------------------------------------------- 1. api

# What Blender removed or renamed up to 4.3, and what to use instead.
BAD_SOCKETS = {'Subsurface': 'Subsurface Weight', 'Subsurface Color': 'Base Color', 'Specular': 'Specular IOR Level',
               'Clearcoat': 'Coat Weight', 'Clearcoat Roughness': 'Coat Roughness', 'Clearcoat Normal': 'Coat Normal',
               'Sheen': 'Sheen Weight', 'Transmission': 'Transmission Weight', 'Transmission Roughness': 'Roughness',
               'Emission': 'Emission Color'}
BAD_NODES = {'ShaderNodeMixRGB': 'ShaderNodeMix', 'ShaderNodeTexMusgrave': 'ShaderNodeTexNoise',
             'ShaderNodeBsdfGlossy': 'ShaderNodeBsdfAnisotropic', 'ShaderNodeBsdfVelvet': 'ShaderNodeBsdfSheen',
             'ShaderNodeSeparateRGB': 'ShaderNodeSeparateColor', 'ShaderNodeCombineRGB': 'ShaderNodeCombineColor',
             'ShaderNodeSeparateHSV': 'ShaderNodeSeparateColor', 'ShaderNodeCombineHSV': 'ShaderNodeCombineColor'}
BAD_STRINGS = {'BLENDER_EEVEE': 'BLENDER_EEVEE_NEXT', 'PRINCIPLED_BSDF': 'BSDF_PRINCIPLED', 'LAMP': 'LIGHT', **BAD_NODES}
BAD_NAMES = {'use_ssr': 'eevee.use_raytracing', 'use_ssr_refraction': 'material.use_raytrace_refraction',
             'use_ssr_halfres': 'ray_tracing_options.resolution_scale', 'use_gtao': 'eevee.use_fast_gi',
             'gtao_distance': 'eevee.fast_gi_distance', 'gtao_factor': 'eevee.fast_gi_quality',
             'gtao_quality': 'eevee.fast_gi_quality', 'use_bloom': 'a finish on the picture', 'bloom_threshold': 'none',
             'bloom_intensity': 'none', 'bloom_radius': 'none', 'use_soft_shadows': 'light.use_shadow_jitter',
             'shadow_cube_size': 'eevee.shadow_pool_size', 'shadow_cascade_size': 'eevee.shadow_pool_size',
             'use_contact_shadow': 'none', 'contact_shadow_distance': 'none', 'sss_samples': 'none',
             'blend_method': 'surface_render_method', 'shadow_method': 'object.visible_shadow',
             'show_transparent_back': 'use_transparency_overlap', 'use_backface_culling_shadows': 'use_backface_culling_shadow',
             'use_screen_refraction': 'use_raytrace_refraction', 'use_sss_translucency': 'none',
             'use_auto_smooth': 'smooth and sharp faces or edges', 'auto_smooth_angle': 'shade_smooth_by_angle',
             'calc_normals': 'none, normals are always up to date', 'calc_normals_split': 'corner_normals',
             'create_normals_split': 'none', 'free_normals_split': 'none', 'lamps': 'lights', 'lamp_add': 'light_add',
             'bone_groups': 'bone collections', 'face_maps': 'attributes', 'uv_textures': 'uv_layers', 'tessfaces': 'loop_triangles',
             'draw_type': 'display_type'}
BAD_MODULES = {'bgl': 'gpu', 'bpy_restrict_state': 'none', 'blend_render_info': 'none'}
WAS_NUMBER = ('Specular Tint', 'Sheen Tint', 'Base Color', 'Emission Color', 'Coat Tint')      # colours since 4.0
CALLERS = {'EXEC_DEFAULT', 'INVOKE_DEFAULT', 'EXEC_REGION_WIN', 'INVOKE_REGION_WIN', 'EXEC_SCREEN', 'INVOKE_SCREEN', 'EXEC_AREA'}
PRIVATE = re.compile(r'[\w.+-]+@[\w-]+\.[a-z]{2,}|/(?:Users|home)/\w+|[A-Z]:\\+Users', re.I)


class NodeFacts:
    """The real sockets of a node type in the Blender that is running, with the given settings."""

    def __init__(self):
        mat, world, light = (d.new('validate') for d in (bpy.data.materials, bpy.data.worlds, _Lights))
        for d in (mat, world, light):
            d.use_nodes = True
        self.trees, self.known, self.own = [d.node_tree for d in (mat, world, light)], {}, (mat, world, light)
        kinds = [getattr(bpy.types, k) for k in dir(bpy.types)]
        self.names = {p.identifier for k in kinds if hasattr(k, 'bl_rna') for p in k.bl_rna.properties}
        self.every = {'inputs': set(), 'outputs': set()}
        for k in dir(bpy.types):
            if k.startswith('ShaderNode') and k not in ('ShaderNodeTree', 'ShaderNode', 'ShaderNodeCustomGroup'):
                f = self.get(k)
                for side in ('inputs', 'outputs'):
                    self.every[side] |= {n for n, _, _ in f.get(side, ())}

    def get(self, kind, props=()):
        key = (kind, tuple(props))
        if key not in self.known:
            node = None
            for t in self.trees:
                try:
                    node = t.nodes.new(kind)
                    break
                except RuntimeError:                                # not a node for this kind of graph
                    pass
            out = {}
            if node is None:
                out['error'] = f'{kind} does not exist in Blender {bpy.app.version_string}'
            else:
                for k, v in props:
                    try:
                        setattr(node, k, v)
                    except (AttributeError, TypeError, ValueError) as e:
                        out['error'] = f'{kind}.{k} = {v!r} is not accepted: {str(e)[:110]}'
                for side in ('inputs', 'outputs'):
                    out[side] = [(s.name, s.type, s.enabled) for s in getattr(node, side)]
                node.id_data.nodes.remove(node)
            self.known[key] = out
        return self.known[key]

    def close(self):
        bpy.data.batch_remove([d for d in self.own])


class _Lights:
    new = staticmethod(lambda name: bpy.data.lights.new(name, 'AREA'))


def _const(n):
    if isinstance(n, ast.Constant):
        return n.value
    if isinstance(n, ast.UnaryOp) and isinstance(n.op, ast.USub) and isinstance(n.operand, ast.Constant):
        return -n.operand.value
    return None


# First argument (or keyword) of the kit's own shorthand: C.Nodes method -> (node type, setting, position, keyword)
SHORTHAND = {'m': ('ShaderNodeMath', 'operation', 0, 'op'), 'v': ('ShaderNodeVectorMath', 'operation', 0, 'op'),
             'mix': ('ShaderNodeMix', 'blend_type', 3, 'blend'), 'voronoi': ('ShaderNodeTexVoronoi', 'feature', 2, 'feature')}


def source_faults(path, facts):
    """Every use of Blender's Python API in one file that this Blender does not have (any more)."""
    text = open(path, encoding='utf-8').read()
    name = os.path.basename(path)
    try:
        tree = ast.parse(text, name)
    except SyntaxError as e:
        return [f'{name}:{e.lineno} is not valid Python: {e.msg}']
    out = []
    say = lambda n, t: out.append(f'{name}:{n.lineno} {t}')
    for i, line in enumerate(text.splitlines(), 1):
        if PRIVATE.search(line) and 'PRIVATE' not in line:
            out.append(f'{name}:{i} holds an e-mail address or a personal folder name')
    up, skip = {}, set()
    own = {_const(n.args[0]) for n in ast.walk(tree) if isinstance(n, ast.Call) and getattr(n.func, 'attr', '') == 'new_socket' and n.args}
    for n in ast.walk(tree):
        for c in ast.iter_child_nodes(n):
            up[c] = n
        if isinstance(n, ast.Assign) and any(getattr(t, 'id', '').startswith(('BAD_', 'PLANT')) for t in n.targets):
            skip.update(ast.walk(n))                                # these lists name old API on purpose

    def scope(n):
        while n in up:
            n = up[n]
            if isinstance(n, (ast.FunctionDef, ast.Lambda)):
                return n
        return tree

    def kind(call):
        """(node type, its settings that are plain constants, are those all its settings) for a call that makes a node."""
        if isinstance(call, ast.Call) and isinstance(call.func, ast.Attribute):
            first = _const(call.args[0]) if call.args else None
            if call.func.attr == 'new' and isinstance(first, str) and re.match(r'(Shader|Compositor|Geometry|Texture|Function)?Node', first):
                known = tuple((k.arg, _const(k.value)) for k in call.keywords if k.arg and _const(k.value) is not None)
                return first, known, len(known) == len(call.keywords)
            if call.func.attr == 'principled':
                return 'ShaderNodeBsdfPrincipled', (), True
        return None
    made = {}
    for n in ast.walk(tree):
        if isinstance(n, ast.Assign):
            for t in n.targets:
                pairs = zip(t.elts, n.value.elts) if isinstance(t, ast.Tuple) and isinstance(n.value, ast.Tuple) else [(t, n.value)]
                for a, b in pairs:
                    if isinstance(a, ast.Name):
                        made.setdefault((scope(n), a.id), []).append((n.lineno, kind(b)))

    def kind_of(expr, line):
        if isinstance(expr, ast.Call):
            return kind(expr)
        if isinstance(expr, ast.Name):
            s = scope(expr)
            while True:
                seen = [k for at, k in made.get((s, expr.id), ()) if at <= line]
                if seen:
                    return seen[-1]
                if s is tree:
                    return None
                s = scope(s)
        return None

    def socket(n, holder, key):
        """n: the expression node.inputs / node.outputs, key: name or number."""
        side, k = holder.attr, kind_of(holder.value, n.lineno)
        if k and k[0] in ('ShaderNodeGroup', 'NodeGroupInput', 'NodeGroupOutput'):
            return
        real = facts.get(*k[:2]).get(side) if k else None
        if isinstance(key, int) and real is not None:
            if key >= len(real) or k[2] and not real[key][2]:
                say(n, f'{k[0]} has no usable {side[:-1]} number {key} with these settings')
        elif isinstance(key, str):
            if side == 'inputs' and key in BAD_SOCKETS and (not k or k[0] == 'ShaderNodeBsdfPrincipled'):
                say(n, f'the Principled socket "{key}" was removed; use "{BAD_SOCKETS[key]}"')
            elif key in own:
                return
            elif real is not None and key not in [r[0] for r in real if r[2] or not k[2]]:
                say(n, f'{k[0]} has no {side[:-1]} called "{key}"')
            elif real is None and key not in facts.every[side]:
                say(n, f'no shader node in this Blender has an {side[:-1]} called "{key}"')
    for n in ast.walk(tree):
        if n in skip:
            continue
        if isinstance(n, (ast.Import, ast.ImportFrom)):
            for m in [a.name for a in n.names] + [getattr(n, 'module', None) or '']:
                if m.split('.')[0] in BAD_MODULES:
                    say(n, f'the module {m} was removed; use {BAD_MODULES[m.split(".")[0]]}')
        elif isinstance(n, ast.Attribute):
            if n.attr in BAD_NAMES:
                say(n, f'.{n.attr} is {"outdated" if n.attr in facts.names else "gone"} in Blender 4.3; use {BAD_NAMES[n.attr]}')
            v = n.value
            if isinstance(v, ast.Attribute) and isinstance(v.value, ast.Name) and v.value.id == 'bpy' and v.attr in ('data', 'types', 'app'):
                if not hasattr(getattr(bpy, v.attr), n.attr):
                    say(n, f'bpy.{v.attr}.{n.attr} does not exist')
        elif isinstance(n, ast.Constant) and isinstance(n.value, str) and n.value in BAD_STRINGS:
            say(n, f'"{n.value}" is {"outdated" if hasattr(bpy.types, n.value) else "gone"} in Blender 4.3; use "{BAD_STRINGS[n.value]}"')
        elif isinstance(n, ast.Subscript) and isinstance(n.value, ast.Attribute) and n.value.attr in ('inputs', 'outputs'):
            socket(n, n.value, _const(n.slice))
        elif isinstance(n, ast.Assign) and isinstance(n.targets[0], ast.Attribute) and n.targets[0].attr == 'default_value':
            s = n.targets[0].value
            if isinstance(s, ast.Subscript) and _const(s.slice) in WAS_NUMBER and isinstance(_const(n.value), (int, float)):
                say(n, f'"{_const(s.slice)}" is a colour in Blender 4.3, not one number')
        elif isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute):
            f = n.func
            k = kind(n)
            if k and k[0] not in BAD_NODES:
                e = facts.get(*k[:2]).get('error')
                if e and not k[0].startswith(('Compositor', 'Geometry', 'Texture', 'Function')):
                    say(n, e)
            if f.attr == 'principled':
                for w in n.keywords:
                    key = (w.arg or '').replace('_', ' ')
                    if key in BAD_SOCKETS:
                        say(n, f'the Principled socket "{key}" was removed; use "{BAD_SOCKETS[key]}"')
                    elif w.arg and key not in [r[0] for r in facts.get('ShaderNodeBsdfPrincipled')['inputs']]:
                        say(n, f'the Principled shader has no input called "{key}"')
                    elif key in WAS_NUMBER and isinstance(_const(w.value), (int, float)):
                        say(n, f'"{key}" is a colour in Blender 4.3, not one number')
            if f.attr in SHORTHAND and isinstance(f.value, ast.Name) and re.fullmatch(r'N|G|self', f.value.id):
                node, setting, at, word = SHORTHAND[f.attr]
                v = next((_const(w.value) for w in n.keywords if w.arg == word), _const(n.args[at]) if len(n.args) > at else None)
                e = isinstance(v, str) and facts.get(node, ((setting, v),)).get('error')
                if e:
                    say(n, e)
            if f.attr == 'get' and isinstance(f.value, ast.Attribute) and f.value.attr in ('inputs', 'outputs') and n.args:
                socket(n, f.value, _const(n.args[0]))
            if f.attr in ('new', 'remove', 'clear') and isinstance(f.value, ast.Attribute) and f.value.attr in ('inputs', 'outputs') \
                    and re.search(r'tree|group', ast.unparse(f.value.value)):
                say(n, 'node group sockets are made with tree.interface.new_socket since 4.0')
            chain = ast.unparse(f)
            if re.fullmatch(r'bpy\.ops\.\w+\.\w+', chain):
                _, _, mod, op = chain.split('.')
                try:
                    known = getattr(getattr(bpy.ops, mod), op).get_rna_type().properties
                except KeyError:
                    say(n, f'the operator {chain} does not exist')
                else:
                    for w in n.keywords:
                        if w.arg and w.arg not in known:
                            say(n, f'{chain} has no option called {w.arg}')
                for x in n.args:
                    if not (_const(x) in CALLERS or isinstance(_const(x), bool)):
                        say(n, f'{chain} is called with a context override; use context.temp_override instead')
    return out


@group('api')
def check_api(a):
    """no removed or renamed Blender API anywhere in the kit; every node, socket and setting exists in this Blender"""
    v = bpy.app.version
    if v[:2] == (4, 3):
        R.check(True, f'Blender {bpy.app.version_string}')
    else:
        R.note(f'this is Blender {bpy.app.version_string}; the kit is made for 4.3.2, so expect differences')
    facts = NodeFacts()
    files = sorted(glob.glob(os.path.join(HERE, '*.py')))
    for f in files:
        R.faults(os.path.basename(f), source_faults(f, facts), f'{sum(1 for _ in open(f, encoding="utf-8"))} lines')
    facts.close()
    R.check(not BROKEN, 'every kit file can be loaded together', BROKEN or f'{len(files)} files')
    for k in ('ShaderNodeBsdfPrincipled', 'ShaderNodeBsdfHairPrincipled', 'ShaderNodeBsdfMetallic'):
        R.check(hasattr(bpy.types, k), f'this Blender has {k}')


# ---------------------------------------------------------------------------------------------- the character to test

def parsed(a, extra=()):
    p = argparse.ArgumentParser()
    apply_all.add_arguments(p)
    own = [x for k in ('armature', 'body') if getattr(a, k) for x in ('--' + k, getattr(a, k))]
    return p.parse_args(own + list(extra))


def plain(a):
    """The character without the look."""
    if a.file:
        bpy.ops.wm.open_mainfile(filepath=a.file, load_ui=False)
        if any(m.name.startswith('LDK_') for m in bpy.data.materials):
            C.revert()                                              # only in memory
    else:
        path = os.path.join(a.work, 'plain.blend')
        if not os.path.isfile(path):
            standin.build()
            _keep(path)
        bpy.ops.wm.open_mainfile(filepath=path, load_ui=False)
    bpy.context.preferences.system.use_gpu_subdivision = False      # not available without a screen
    return C.find_character(a.armature, a.body)


def dressed(a):
    """The character with the look on, in a natural pose. It has been saved and loaded once, like in real use."""
    path = os.path.join(a.work, 'dressed.blend')
    if not os.path.isfile(path):
        plain(a)
        apply_all.apply(parsed(a))
        _keep(path)
    bpy.ops.wm.open_mainfile(filepath=path, load_ui=False)
    bpy.context.preferences.system.use_gpu_subdivision = False
    ch = C.find_character(a.armature, a.body)
    T.choose_pose(ch)
    return ch


def _keep(path):
    part = f'{path}.{os.getpid()}.blend'
    bpy.ops.wm.save_as_mainfile(filepath=part, copy=True)
    os.replace(part, path)


def kit(kind):
    return [d for d in getattr(bpy.data, kind) if d.name.startswith('LDK_')]


def on_set(o):
    return o.name.startswith(('LDK_Set', 'LDK_Light'))


def wearers(mat):
    """[(object, evaluated data)] that really show a material."""
    dg, out = bpy.context.evaluated_depsgraph_get(), []
    for o in bpy.context.view_layer.objects:
        slots = [i for i, s in enumerate(o.material_slots) if s.material == mat]
        if not slots or o.hide_render or o.type not in ('MESH', 'CURVES'):
            continue
        data = o.evaluated_get(dg).data
        if o.type == 'MESH':
            idx = np.empty(len(data.polygons), np.int32)
            data.polygons.foreach_get('material_index', idx)
            if not np.isin(np.clip(idx, 0, len(o.material_slots) - 1), slots).any():
                continue
        out.append((o, data))
    return out


# ---------------------------------------------------------------------------------------------- 2. nodes

def outputs_of(tree):
    """The node that ends each graph, per engine: {engine: node}."""
    if any(n.type == 'GROUP_OUTPUT' for n in tree.nodes):
        n = next((n for n in tree.nodes if n.type == 'GROUP_OUTPUT' and n.is_active_output), None)
        return {'EEVEE': n, 'CYCLES': n}
    return {e: tree.get_output_node(e) for e in ('EEVEE', 'CYCLES')}


def upstream(tree, roots):
    seen, todo, feeds = set(), [r for r in roots if r], {}
    for l in tree.links:
        feeds.setdefault(l.to_node.name, []).append(l.from_node)
    while todo:
        n = todo.pop()
        if n.name not in seen:
            seen.add(n.name)
            todo += feeds.get(n.name, [])
    return seen


def finite(v):
    try:
        return bool(np.isfinite(np.array(v[:] if hasattr(v, '__len__') and not isinstance(v, str) else v, float)).all())
    except (TypeError, ValueError):
        return True                                                 # not a number (shader, text, picture)


def tree_faults(tree, users=(), label=None, seen=None):
    """Everything wrong with one node graph. users: [(object, evaluated data)] that show it."""
    out, seen = [], set() if seen is None else seen
    label = label or tree.name
    say = lambda n, t: out.append(f'{label}: node "{n.label or n.name}" ({n.bl_idname}) {t}')
    for n in tree.nodes:
        if n.bl_idname == 'NodeUndefined':
            say(n, 'is a type that this Blender does not know')
            continue
        if n.mute:
            say(n, 'is switched off (muted)')
        if n.type == 'GROUP':
            if not n.node_tree:
                say(n, 'points to a node group that is missing')
            elif n.node_tree.name not in seen:
                seen.add(n.node_tree.name)
                out += tree_faults(n.node_tree, users, f'{label} > {n.node_tree.name}', seen)
        if hasattr(n, 'image'):
            im = n.image
            if im is None or not (im.size[0] and im.size[1]):
                say(n, 'has no picture, or the picture file is missing')
        for s in n.inputs:
            if not finite(getattr(s, 'default_value', 0)):
                say(n, f'input "{s.name}" is not a number')
        want = None
        if n.type == 'ATTRIBUTE' and n.attribute_type == 'GEOMETRY':
            want = n.attribute_name
        elif n.type == 'UVMAP' and not n.from_instancer:
            want = n.uv_map
        elif n.type == 'VERTEX_COLOR':
            want = n.layer_name
        if want is not None:
            for o, data in users:
                if want and want not in data.attributes:
                    say(n, f'reads "{want}", which {o.name} does not have')
                elif not want and n.type == 'ATTRIBUTE':
                    say(n, 'has no attribute name')
    for l in tree.links:
        a, b = l.from_socket, l.to_socket
        wire = f'{label}: wire {l.from_node.name}.{a.name} -> {l.to_node.name}.{b.name}'
        if l.is_muted:
            out.append(wire + ' is switched off (muted)')
        if not l.is_valid:
            out.append(wire + ' is not a valid connection')
        elif (a.type == 'SHADER') != (b.type == 'SHADER'):
            out.append(wire + ' joins a shader to a value')
        if (not a.enabled or not b.enabled) and l.to_node.type != 'REROUTE':
            out.append(wire + ' ends at a socket that is not in use with these node settings')
        if b.type == 'VECTOR' and re.search(r'\b(Normal|Tangent)$', b.name) and a.type != 'VECTOR' and l.from_node.type != 'REROUTE':
            out.append(wire + ' feeds a direction from something that is not a vector')
    ends = outputs_of(tree)
    for engine, n in ends.items():
        if not n:
            out.append(f'{label}: has no active output for {engine}')
        elif not any(s.is_linked for s in n.inputs):
            out.append(f'{label}: the output for {engine} is not connected to anything')
        elif n.type == 'OUTPUT_MATERIAL' and not (n.inputs['Surface'].is_linked or n.inputs['Volume'].is_linked):
            out.append(f'{label}: the output for {engine} has no surface')
    reach = upstream(tree, ends.values())
    idle = [n for n in tree.nodes if n.name not in reach and n.type not in ('FRAME', 'GROUP_INPUT')]
    if idle:
        out.append(f'{label}: {len(idle)} node{"s are" if len(idle) > 1 else " is"} wired to nothing: '
                   + ', '.join(f'"{n.label or n.name}" ({n.bl_idname})' for n in idle[:4]) + (' ...' if len(idle) > 4 else ''))
    return out


def mesh_faults(o):
    """Broken geometry or numbers in a part that the kit built."""
    out, d = [], o.data
    for at in d.attributes:
        field = {'FLOAT': 'value', 'INT': 'value', 'FLOAT_VECTOR': 'vector', 'FLOAT2': 'vector', 'FLOAT_COLOR': 'color'}.get(at.data_type)
        if field and len(at.data):
            n = len(at.data[0].vector if field == 'vector' else at.data[0].color) if field != 'value' else 1
            v = np.empty(len(at.data) * n, np.float32)
            at.data.foreach_get(field, v)
            if not np.isfinite(v).all():
                out.append(f'attribute "{at.name}" holds values that are not numbers')
    if o.type == 'MESH':
        c = d.copy()
        c.shape_key_clear() if hasattr(c, 'shape_key_clear') else None
        if c.validate(verbose=False):
            out.append('the mesh has broken faces or edges')
        bpy.data.meshes.remove(c)
        for f in (d.shape_keys.animation_data.drivers if d.shape_keys and d.shape_keys.animation_data else ()):
            if not f.driver.is_valid:
                out.append(f'the driver of {f.data_path} is broken')
    return out


@group('nodes-wiring')
def check_wiring(a):
    """every link, node, output, attribute and picture in every LDK_ material, world, light and node group"""
    dressed(a)
    s = T.subject(C.find_character(a.armature, a.body))
    done = set()
    for light in T.LIGHTS:
        T.LIGHTS[light](s)
        bpy.context.view_layer.update()
        for m in sorted(kit('materials'), key=lambda m: m.name):
            use = wearers(m)
            if m.name in done or not use:
                continue
            done.add(m.name)
            if not (m.use_nodes and m.node_tree):
                R.check(False, f'material {m.name}', 'has no nodes')
                continue
            R.faults(f'material {m.name}', tree_faults(m.node_tree, use, 'graph'),
                     f'{len(m.node_tree.nodes)} nodes, {len(m.node_tree.links)} links, on {", ".join(o.name for o, _ in use[:3])}')
        w = bpy.context.scene.world
        R.faults(f'world {w.name}', tree_faults(w.node_tree, label='graph'), f'{len(w.node_tree.nodes)} nodes')
        lamps = [o for o in kit('objects') if o.type == 'LIGHT']
        R.faults(f'{light}: {len(lamps)} lights', [p for o in lamps if o.data.use_nodes for p in tree_faults(o.data.node_tree, label=o.name)]
                 + [f'{o.name} has no power' for o in lamps if not o.data.energy > 0 or not finite(o.data.energy)]
                 + [f'{o.name} is visible to the camera' for o in lamps if o.data.type == 'AREA' and o.visible_camera])
    unused = [m.name for m in kit('materials') if m.name not in done]
    if unused:
        R.note('materials that nothing shows: ' + ', '.join(unused))
    groups = [g for g in kit('node_groups')]
    R.faults(f'{len(groups)} shared node groups', [p for g in groups for p in tree_faults(g)])
    parts = [o for o in kit('objects') if o.type in ('MESH', 'CURVES')]
    R.faults(f'geometry of {len(parts)} added parts', [f'{o.name}: {p}' for o in parts for p in mesh_faults(o)])
    R.check(all(C.COLLECTION in [c.name for c in o.users_collection] for o in kit('objects')), f'every added object is in {C.COLLECTION}')


# --- the numbers that reach each shader

# First match wins: name pattern, class, roughness range, range of the median albedo.
CLASSES = ((r'Pupil', 'opening', (0, 1), (0, .05)),
           (r'Hair|Lash|Brow|Beard|Fuzz|Stubble', 'hair', (.05, .95), (.0005, .85)),
           (r'Eye|Cornea|Tear|Sclera|Iris|Vein|Wet', 'eye', (0, .75), (0, .95)),
           (r'Skin|Flesh|Lid|Lip|Caruncle', 'skin', (.12, .95), (.02, .80)),
           (r'Metal|Buckle|Brass|Steel|Iron', 'metal', (.08, .90), (.02, .98)),
           (r'Leather|Strap|Belt|Boot', 'leather', (.22, 1), (.002, .35)),
           (r'Robe|Cloth|Wrap|Thread|Fray|Hem|Lint|Fibre|Trouser|Under', 'cloth', (.45, 1), (.002, .30)),
           (r'', 'other', (0, 1), (0, .90)))
PACKS = (('Base Color',), ('Roughness', 'Metallic', 'IOR'), ('Coat Weight', 'Coat Roughness', 'Specular IOR Level'),
         ('Subsurface Weight', 'Subsurface Scale', 'Sheen Weight'), ('Transmission Weight', 'Alpha', 'Anisotropic'), ('Normal',))
UNIT = ('Metallic', 'Coat Weight', 'Coat Roughness', 'Specular IOR Level', 'Subsurface Weight', 'Sheen Weight', 'Transmission Weight',
        'Alpha')
ALIAS = {'Base Color': ('Base Color', 'Color')}


def value_faults(name, v, shader='BSDF_PRINCIPLED'):
    """v: {input name: N x channels array measured on the character}. Is it a believable surface?"""
    out = []
    v = dict(v)
    if shader in ('BSDF_DIFFUSE', 'BSDF_TRANSLUCENT', 'SUBSURFACE_SCATTERING'):
        v.pop('Roughness', None)                                    # not a measure of gloss in these
    kind, rough, albedo = next(c[1:] for c in CLASSES if re.search(c[0], name, re.I))
    q = lambda k, f: float(np.quantile(v[k], f))
    for k, x in v.items():
        if not np.isfinite(x).all():
            out.append(f'{k} is not a number somewhere')
            return out
    if 'Base Color' in v:
        c = v['Base Color']
        lum = c @ np.array((.2126, .7152, .0722))
        metal = 'Metallic' in v and q('Metallic', .5) > .5 or shader == 'BSDF_GLOSSY'
        clear = 'Transmission Weight' in v and q('Transmission Weight', .5) > .5 or shader in ('BSDF_GLASS', 'BSDF_REFRACTION')
        if c.min() < -1e-3:
            out.append(f'colour goes below zero ({c.min():.3f})')
        if np.quantile(c, .995) > 1.0:
            out.append(f'colour reflects more light than it receives ({np.quantile(c, .995):.2f})')
        if not (metal or clear) and np.quantile(lum, .99) > .92:
            out.append(f'colour is brighter than fresh snow ({np.quantile(lum, .99):.2f})')
        if not clear and not albedo[0] <= np.median(lum) <= albedo[1] + .005:
            out.append(f'typical colour {np.median(lum):.3f} is outside {albedo[0]} to {albedo[1]}, the range of real {kind}')
    if 'Roughness' in v:
        if v['Roughness'].min() < -1e-3 or v['Roughness'].max() > 1.001:
            out.append(f'roughness leaves 0..1 ({v["Roughness"].min():.2f} to {v["Roughness"].max():.2f})')
        if q('Roughness', .05) < rough[0] - .01 or q('Roughness', .95) > rough[1] + .01:
            out.append(f'roughness {q("Roughness", .05):.2f} to {q("Roughness", .95):.2f} is outside '
                       f'{rough[0]} to {rough[1]}, the range of real {kind}')
        elif kind not in ('other', 'opening') and q('Roughness', .5) > .98:
            out.append(f'roughness is {q("Roughness", .5):.2f} almost everywhere: no sheen left at all, like chalk')
    if 'IOR' in v and not 1 <= v['IOR'].min() <= v['IOR'].max() <= 2.5:
        out.append(f'IOR {v["IOR"].min():.2f} to {v["IOR"].max():.2f} is outside 1 to 2.5')
    for k in UNIT:
        if k in v and (v[k].min() < -1e-3 or v[k].max() > 1.001):
            out.append(f'{k} leaves 0..1 ({v[k].min():.2f} to {v[k].max():.2f})')
    if 'Subsurface Weight' in v and q('Subsurface Weight', .5) > .05 and not 2e-4 < q('Subsurface Scale', .5) < .06:
        out.append(f'light spreads {q("Subsurface Scale", .5) * 1000:.1f} mm under the surface; skin is about 1 to 40')
    if kind == 'cloth' and 'Metallic' in v and q('Metallic', .95) > .1:
        out.append('cloth is metallic')
    if 'Normal' in v:
        dot, length = v['Normal'][:, 0], v['Normal'][:, 1]
        if np.quantile(dot, .02) < .05:
            out.append('the bump turns the surface inside out')
        if abs(np.median(length) - 1) > .05:
            out.append(f'normals have length {np.median(length):.2f} instead of 1')
    return out


def shaders(tree, path=()):
    """[(group nodes that lead there, shader node)] for every surface shader that reaches an output."""
    keep, out = upstream(tree, outputs_of(tree).values()), []
    for n in tree.nodes:
        if n.name in keep:
            if n.type == 'GROUP' and n.node_tree:
                out += shaders(n.node_tree, path + (n,))
            elif n.bl_idname.startswith('ShaderNodeBsdf') and n.type != 'BSDF_TRANSPARENT' or n.type == 'SUBSURFACE_SCATTERING':
                out.append((path, n))
    return out


def tap(mat, number, found=None, only=None):
    """Add data outputs (AOVs) that write the numbers reaching each shader of a material into extra layers of the picture.
    The shading itself is not touched. Returns [(shader type, {layer name: input names in its R, G, B})].
    only: (number of the shader, number of the pack) for a single output."""
    top = C.Nodes(mat.node_tree)
    top.new('ShaderNodeOutputAOV', aov_name='which').inputs['Color'].default_value = (number, 1, 0, 1)
    out = []
    for k, (path, node) in enumerate(shaders(mat.node_tree) if found is None else found):
        N, layers = C.Nodes(node.id_data), {}
        find = lambda key: next((node.inputs[x] for x in ALIAS.get(key, (key,)) if x in node.inputs and node.inputs[x].enabled), None)
        val = lambda i: i.links[0].from_socket if i.is_linked else i.default_value
        for j, names in enumerate(PACKS):
            if only and only != (k, j):
                continue
            got = [x if find(x) is not None else None for x in names]
            if names == ('Normal',):                                # how far the bump tilts the surface, and its length
                if not got[0] or not find('Normal').is_linked:
                    continue
                n = val(find('Normal'))
                x = N.comb(N.v('DOT_PRODUCT', n, N.new('ShaderNodeNewGeometry').outputs['Normal']), N.v('LENGTH', n))
            elif not any(got):
                continue
            elif len(names) == 1:
                x = val(find(names[0]))
            else:
                x = N.comb(*[val(find(g)) if g else 0 for g in got])
            aov = N.new('ShaderNodeOutputAOV', aov_name=f's{k}_{j}')
            N.put(aov.inputs['Color'], x)
            layers[aov.aov_name] = got
        out.append((node.type, layers))
    return out


def data_settings(size):
    T.configure('cycles', T.QUALITY['draft'], size, 1, 'cpu')
    sc = bpy.context.scene
    c, s = sc.cycles, sc.render.image_settings
    c.use_adaptive_sampling = c.use_denoising = False
    c.pixel_filter_type, c.filter_width = 'BOX', .01                # one ray through the middle of each pixel
    c.max_bounces = 0
    sc.render.film_transparent = True
    s.file_format, s.color_mode, s.color_depth, s.exr_codec = 'OPEN_EXR_MULTILAYER', 'RGBA', '32', 'NONE'


def picture(path):
    """H x W x channels, bottom row first, the numbers in the file."""
    im = bpy.data.images.load(path)
    if not path.endswith('.exr'):
        im.colorspace_settings.name = 'Non-Color'
    w, h = im.size
    x = np.empty(w * h * im.channels, np.float32)
    im.pixels.foreach_get(x)
    x = x.reshape(h, w, im.channels)
    bpy.data.images.remove(im)
    return x


def layers(path):
    """{layer: H x W x channels}, bottom row first, from an uncompressed multilayer EXR as Blender writes it."""
    d = open(path, 'rb').read()
    at, head = 8, {}
    word = lambda i: (d[i:d.index(b'\0', i)].decode(), d.index(b'\0', i) + 1)
    while d[at]:
        name, at = word(at)
        kind, at = word(at)
        n = struct.unpack_from('<i', d, at)[0]
        head[name] = d[at + 4:at + 4 + n]
        at += 4 + n
    if head['compression'] != b'\0':
        raise ValueError('compressed EXR')
    x0, y0, x1, y1 = struct.unpack('<4i', head['dataWindow'])
    w, h, c, chans = x1 - x0 + 1, y1 - y0 + 1, head['channels'], []
    i = 0
    while c[i]:
        e = c.index(b'\0', i)
        chans.append((c[i:e].decode(), struct.unpack_from('<i', c, e + 1)[0]))
        i = e + 17
    kinds = [np.dtype(('<u4', '<f2', '<f4')[t]) for _, t in chans]
    row = np.dtype([('y', '<i4'), ('n', '<i4')] + [(f'c{i}', k, (w,)) for i, k in enumerate(kinds)])
    x = np.frombuffer(d, row, h, at + 1 + 8 * h)
    x = x[np.argsort(-x['y'])]
    out = {}
    for i, (name, _) in enumerate(chans):
        out.setdefault(name.rpartition('.')[0], {})[name.rpartition('.')[2]] = x[f'c{i}'].astype(np.float32)
    order = lambda k: 'RGBAXYZVW'.index(k) if k in 'RGBAXYZVW' else 99
    return {k.partition('.')[2] or k: np.stack([v[c] for c in sorted(v, key=order)], 2) for k, v in out.items()}


def snap(a):
    r = bpy.context.scene.render
    r.filepath = os.path.join(a.work, f'{os.getpid()}_data.exr')
    bpy.ops.render.render(write_still=True)
    x = layers(r.filepath)
    os.remove(r.filepath)
    return x


def alone(o, mat, shots):
    """Look at one material on one object with everything else out of the way, then put it all back."""
    others = [x for x in bpy.context.scene.objects if x != o and not x.hide_render]
    for x in others:
        x.hide_render = True
    clear, N = C.material('validate_clear')
    N.output(N.new('ShaderNodeBsdfTransparent').outputs[0])
    was = [(x, x.link, x.material) for x in o.material_slots if x.material != mat]
    for x, _, _ in was:
        x.link = 'OBJECT'
        own = x.material
        x.material = clear
        was[[y[0] for y in was].index(x)] += (own,)
    seen, o.visible_camera = o.visible_camera, True
    try:
        return shots()
    finally:
        o.visible_camera = seen
        for x, link, _, own in was:
            x.material = own
            x.link = link
        for x in others:
            x.hide_render = False


def aim_at(cam, o, turn=0.):
    """Fill the picture with one object."""
    P = np.array([(o.matrix_world @ Vector(c))[:] for c in o.bound_box])
    mid, size = P.mean(0), max(float(np.linalg.norm(np.ptp(P, axis=0))), 1e-3)
    cam.data.dof.use_dof = False
    cam.data.lens = 85
    cam.data.clip_start, cam.data.clip_end = size * .01, size * 100
    T._look(cam, Vector(mid) + T._polar(turn, 12, size * 1.7), mid)


def measure(a, taps, views):
    """What the camera sees: {material number: [{input: values} per shader]}, {material number: pixels}."""
    out, seen = {}, {}
    for v in views:
        v()
        x = snap(a)
        which = np.where(np.rint(x['which'][..., 1]) == 1, np.rint(x['which'][..., 0]), 0).astype(int)    # one surface only
        for i, per in taps.items():
            here = which == i
            if not here.any():
                continue
            seen[i] = seen.get(i, 0) + int(here.sum())
            for k, (_, packs) in enumerate(per):
                for layer, names in packs.items():
                    p = x[layer][here]
                    for j, n in enumerate(names):
                        if n:
                            out.setdefault(i, [{} for _ in per])[k].setdefault(n, []).append(p[:, :3] if len(names) == 1 else p[:, j])
    return {i: [{n: np.concatenate(x) for n, x in d.items()} for d in per] for i, per in out.items()}, seen


def measure_apart(a, cam, o, mat, i):
    """Cycles gives a shader 255 numbers of working memory. A large material fits, but not together with all data outputs
    at once: then nothing of it is drawn. Measure it output by output, with the surface unplugged for the moment."""
    tree = mat.node_tree
    found, ends = shaders(tree), set(outputs_of(tree).values())
    trees = [tree] + [x for x in {n.id_data for _, n in found} if x != tree]

    def untap():
        for x in trees:
            for n in [n for n in x.nodes if n.type == 'OUTPUT_AOV']:
                x.nodes.remove(n)
    untap()
    was = [(l.from_socket, l.to_socket) for n in ends for s in n.inputs for l in s.links]
    N = C.Nodes(tree)
    blank = N.new('ShaderNodeBsdfDiffuse')
    for n in ends:
        tree.links.new(blank.outputs[0], n.inputs['Surface'])
    per, vals, seen = [(n.type, {}) for _, n in found], [{} for _ in found], 0
    for k in range(len(found)):
        for j in range(len(PACKS)):
            one = tap(mat, i, found, (k, j))
            if one[k][1]:
                g, n = alone(o, mat, lambda: measure(a, {i: one}, [lambda t=t: aim_at(cam, o, t) for t in (20, 200)]))
                seen = max(seen, n.get(i, 0))
                per[k][1].update(one[k][1])
                vals[k].update(g[i][k] if i in g else {})
            untap()
    tree.nodes.remove(blank)
    for x, y in was:
        tree.links.new(x, y)
    return per, vals, seen


def lit_faults(mat):
    """A character surface must not shine by itself."""
    out = []
    for path, tree in [((), mat.node_tree)] + [((g,), g.node_tree) for g in mat.node_tree.nodes if g.type == 'GROUP' and g.node_tree]:
        keep = upstream(tree, outputs_of(tree).values())
        for n in tree.nodes:
            if n.name in keep and n.type == 'EMISSION':
                out.append(f'contains the light source "{n.name}"')
            if n.name in keep and n.type == 'BSDF_PRINCIPLED':
                e, c = n.inputs['Emission Strength'], n.inputs['Emission Color']
                if (e.is_linked or e.default_value > 0) and (c.is_linked or max(c.default_value[:3]) > 0):
                    out.append('glows by itself (Emission Strength above 0)')
    return out


def report_values(name, tapped, per_shader, seen):
    bad, text = [], []
    for (kind, _), v in zip(tapped, per_shader):
        bad += value_faults(name, v, kind)
        med = {n: np.median(x, 0) for n, x in v.items()}
        if 'Base Color' in med:
            text.append(f'albedo {float(med["Base Color"] @ np.array((.2126, .7152, .0722))):.3f}')
        if 'Roughness' in med:
            text.append(f'roughness {np.quantile(v["Roughness"], .05):.2f}-{np.quantile(v["Roughness"], .95):.2f}')
        if 'IOR' in med:
            text.append(f'IOR {med["IOR"]:.2f}')
    R.faults(f'values of {name}', bad, ', '.join(text[:6] + [f'{seen} pixels']))


def survey(a, cam, views, skip=()):
    """Measure every LDK_ material that something shows. Yields (name, tapped, values per shader, pixels seen)."""
    aovs = bpy.context.view_layer.aovs
    mats = [m for m in kit('materials') if m.name not in skip and wearers(m) and shaders(m.node_tree)]
    taps = {i + 1: tap(m, i + 1) for i, m in enumerate(mats)}
    for name in {'which'} | {x for per in taps.values() for _, p in per for x in p}:
        if name not in aovs:
            aovs.add().name = name
    got, seen = measure(a, taps, views)
    for i, m in enumerate(mats, 1):
        if seen.get(i, 0) < 60:                                     # small or hidden: look at one wearer by itself
            o = min(wearers(m), key=lambda w: w[0].dimensions.length)[0]
            g, n = alone(o, m, lambda: measure(a, {i: taps[i]}, [lambda t=t: aim_at(cam, o, t) for t in (20, 200)]))
            if n.get(i, 0) > seen.get(i, 0):
                got[i], seen[i] = g[i], n[i]
            if not seen.get(i):
                taps[i], got[i], seen[i] = measure_apart(a, cam, o, m, i)
        yield m.name, taps[i], got.get(i, []), seen.get(i, 0)


def lights_out():
    for o in kit('objects'):
        if o.type == 'LIGHT':
            o.hide_render = True
    bpy.context.scene.world.node_tree.nodes.clear()


@group('nodes-values')
def check_values(a):
    """colour, roughness, IOR and the other numbers that reach every shader, measured on the character, are believable"""
    ch = dressed(a)
    s = T.subject(ch)
    cam = T.camera()
    done = []
    for light in ('outdoor', 'studio'):
        L = T.LIGHTS[light](s)
        data_settings((240, 300))
        lights_out()
        pose = lambda shot, ang, L=L: lambda: (T.pose_camera(cam, L['rig'], s, shot, 0, ang), setattr(cam.data.dof, 'use_dof', False))
        views = [pose('turnaround', x) for x in ((0, 120, 240) if light == 'outdoor' else (0,))]
        views += [pose('portrait', 10), pose('eyes', 0)] if light == 'outdoor' else []
        for name, tapped, per, seen in list(survey(a, cam, views, done)):
            done.append(name)
            if seen:
                report_values(name, tapped, per, seen)
            else:
                R.check(False, f'values of {name}', 'no camera can see this material')
    glowing = [m for m in kit('materials') if any(not on_set(o) for o, _ in wearers(m))]
    R.faults(f'none of the {len(glowing)} character materials shines by itself', [f'{m.name} {p}' for m in glowing for p in lit_faults(m)])


# ---------------------------------------------------------------------------------------------- 3. look

def _case(name):
    def run(a):
        test_lookdev.check = lambda good, what: R.check(good, what)
        test_lookdev.run(name)
    run.__doc__ = f'apply twice, expressions, gaze, head turn, revert: {test_lookdev.CASES[name]}' if not BROKEN else name
    return run


for _n in ('merged', 'separate', 'noeyes', 'nohood'):
    GROUPS['look-' + _n] = _case(_n)


def everything():
    """All datablocks in the file, by type and name."""
    return {(p.identifier, d.name) for p in bpy.data.bl_rna.properties if p.type == 'COLLECTION'
            and p.identifier not in ('screens', 'window_managers', 'workspaces', 'libraries') for d in getattr(bpy.data, p.identifier)}


def scene_state():
    """The user's own scene settings that lighting must hand back."""
    sc = bpy.context.scene
    r, v = sc.render, sc.view_settings
    nodes = [(n.name, n.bl_idname, tuple(n.location), n.mute) for n in sc.node_tree.nodes] if sc.node_tree else []
    return dict(camera=sc.camera and sc.camera.name, world=sc.world and sc.world.name, engine=r.engine, size=(r.resolution_x, r.resolution_y),
                fps=r.fps, clear=r.film_transparent, compositing=r.use_compositing, view=(v.view_transform, v.look, round(v.exposure, 4)),
                compositor=nodes, use_nodes=sc.use_nodes, output=r.filepath)


@group('look-repeat')
def check_repeat(a):
    """apply, light, revert and apply again: the character and the user's own scene come back exactly as they were"""
    ch = plain(a)
    sc = bpy.context.scene
    if sc.camera is None:                                           # give the test body a scene of its own to protect
        cam = bpy.data.objects.new('My camera', bpy.data.cameras.new('My camera'))
        sc.collection.objects.link(cam)
        sc.camera = cam
    if sc.world is None:
        sc.world = bpy.data.worlds.new('My world')
    if not sc.use_nodes:
        sc.use_nodes = True
        glare = sc.node_tree.nodes.new('CompositorNodeGlare')
        glare.location = (120, 40)
    sc.view_settings.exposure, sc.render.resolution_x, sc.render.fps = .37, 1234, 24
    worn = [ch.body] + ch.garments + ch.extras
    looks = lambda: [(o.name, [(x.link, x.material and x.material.name) for x in o.material_slots], sorted(t.name for t in o.data.attributes))
                     for o in worn]
    before, state, slots, print_ = everything(), scene_state(), looks(), C.fingerprint(ch)

    def dress():
        apply_all.apply(parsed(a))
        s = T.subject(ch)
        for light in T.LIGHTS:
            L = T.LIGHTS[light](s)
            T.configure('cycles', T.QUALITY['draft'], (80, 100), 1, 'cpu')
            T.pose_camera(T.camera(), L['rig'], s, 'portrait', .5)
        return sorted(x for x in everything() if x[1].startswith('LDK_'))
    first = dress()
    now = scene_state()
    R.check(now['compositor'] == state['compositor'] and now['use_nodes'] == state['use_nodes'], 'your own compositor nodes are not touched')
    second = dress()
    R.check(first == second, 'applying twice gives the same parts, no copies', f'{len(first)} datablocks')
    R.check(all(re.fullmatch(r'LDK_.*', n) for _, n in everything() - before - {x for x in everything() if x[0] == 'shape_keys'}),
            'everything the kit adds is called LDK_...', ', '.join(f'{k}: {n}' for k, n in sorted(everything() - before)
                                                                   if not n.startswith('LDK_') and k != 'shape_keys')[:200])
    R.faults('the character itself is untouched while the look is on', C.compare(print_, C.fingerprint(ch)))
    C.revert()
    left = sorted(everything() - before)
    R.check(not left, 'revert leaves nothing behind', ', '.join(f'{k}: {n}' for k, n in left[:6]))
    gone = sorted(before - everything())
    R.check(not gone, 'revert removes nothing of yours', ', '.join(f'{k}: {n}' for k, n in gone[:6]))
    R.check(looks() == slots, 'every material slot and attribute is back')
    now = scene_state()
    R.faults('camera, world and render settings are back', [f'{k}: {state[k]} became {now[k]}' for k in state if now[k] != state[k]])
    R.faults('the character is identical after revert', C.compare(print_, C.fingerprint(ch)))
    R.check(dress() == first, 'applying again after revert gives the same parts')


RANGE = {'dust': (0, 2), 'wear': (0, 2), 'stubble': (0, 1), 'fuzz': (0, 1), 'hair_length': (.02, .09)}


def combinations():
    """Command lines that together use every choice of every option at least once, and both ends of every number."""
    p = argparse.ArgumentParser()
    apply_all.add_arguments(p)
    acts = [x for x in p._actions if x.dest not in ('help', 'armature', 'body', 'albedo', 'skin_normal')]
    n = max(len(x.choices) for x in acts if x.choices)
    out = []
    for i in range(n):
        words = []
        for x in acts:
            name = x.option_strings[-1]
            if x.choices:
                words += [name, str(list(x.choices)[i % len(x.choices)])]
            elif isinstance(x, argparse._StoreTrueAction):
                words += [name] if i % 3 == 1 else []
            elif x.type is float and i < 2:
                words += [name, str(RANGE.get(x.dest, ((x.default or 1) * .5, (x.default or 1) * 1.5))[i])]
        out.append(words)
    return out


def _options(part, parts):
    def run(a):
        combos = combinations()
        R.note(f'{len(combos)} combinations cover every choice; this group runs numbers {part + 1}, {part + 1 + parts}, ...')
        found = {}
        for words in combos[part::parts]:
            ch = plain(a)
            line = ' '.join(words)
            try:
                a_ = parsed(a, words)
                apply_all.apply(a_)
            except (Exception, SystemExit) as e:
                traceback.print_exc()
                found.setdefault(f'the look cannot be applied: {type(e).__name__}: {e}', []).append(line)
                continue
            bad = []
            for m in kit('materials'):
                bad += tree_faults(m.node_tree, wearers(m), m.name)
            have = lambda word: any(o.name.startswith('LDK_' + word) for o in bpy.data.objects)
            for word, want in (('Hair', a_.hair != 'none'), ('Strap', not a_.no_strap), ('Wraps', not a_.no_wraps),
                               ('Belt', {'yes': True, 'no': False}.get(a_.belt))):
                if want is not None and have(word) != want:
                    bad.append(f'{word} should {"" if want else "not "}be there')
            T.choose_pose(ch)
            s = T.subject(ch)
            cam = T.camera()
            rig = T._empty('LDK_LightRig', (0, 0, 0))
            T._world('LDK_StudioWorld')
            data_settings((160, 200))
            lights_out()
            pose = lambda shot, ang: lambda: (T.pose_camera(cam, rig, s, shot, 0, ang), setattr(cam.data.dof, 'use_dof', False))
            tone = []
            for name, tapped, per, seen in survey(a, cam, [pose('turnaround', 15), pose('turnaround', 195), pose('portrait', 5)]):
                for (kind, _), v in zip(tapped, per):
                    bad += [f'{name}: {p}' for p in value_faults(name, v, kind)]
                    if name in ('LDK_Skin', 'LDK_Robe_Outer') and 'Base Color' in v:
                        tone.append(f'{name[4:]} albedo {float(np.median(v["Base Color"], 0) @ np.array((.2126, .7152, .0722))):.3f}')
            for b in dict.fromkeys(bad):
                found.setdefault(b, []).append(line)
            if not bad:
                R.check(True, line, ', '.join(tone))
        for fault, lines in found.items():                          # a fault that every combination has is told once
            R.check(False, fault, 'in every combination' if len(lines) == len(combos[part::parts]) else 'with ' + ' and with '.join(lines))
    run.__doc__ = f'every choice of every look option, wired and valued correctly (part {part + 1} of {parts})'
    return run


_parts = 1 if BROKEN else math.ceil(len(combinations()) / 2)         # two combinations per group keeps each group short
for _i in range(_parts):
    GROUPS[f'look-options{_i + 1}'] = _options(_i, _parts)


# ---------------------------------------------------------------------------------------------- 4. presets

@group('presets')
def check_presets(a):
    """every engine and quality preset, picture format, graphics card fallback, and the film finish"""
    ch = dressed(a)
    s = T.subject(ch)
    sc = bpy.context.scene
    r = sc.render
    kinds = {'cycles': 'CYCLES', 'eevee': 'BLENDER_EEVEE_NEXT'}
    T.studio(s)
    before = {}
    for engine, real in kinds.items():
        last = 0
        for name, q in T.QUALITY.items():
            # spoil what an opened file could have left behind
            r.film_transparent, r.use_border, r.resolution_percentage, sc.view_settings.gamma = True, True, 37, 1.4
            sc.cycles.use_animated_seed, sc.eevee.use_shadows, r.use_simplify = True, False, True
            T.configure(engine, q, T.picture_size('4x5', q['size']), None, 'cpu')
            c, e = sc.cycles, sc.eevee
            bad = [f'{what} is {got}, not {want}' for what, got, want in (
                ('engine', r.engine, real), ('height', r.resolution_y, q['size']), ('width', r.resolution_x, q['size'] * 4 // 5),
                ('percentage', r.resolution_percentage, 100), ('frames per second', r.fps, T.FPS), ('transparent film', r.film_transparent, False),
                ('border', r.use_border, False), ('simplify', r.use_simplify, False), ('view', sc.view_settings.view_transform, 'AgX'),
                ('look', sc.view_settings.look, 'AgX - Medium High Contrast'), ('gamma', sc.view_settings.gamma, 1.),
                ('compositing', r.use_compositing, False)) if got != want]
            samples = c.samples if engine == 'cycles' else e.taa_render_samples
            if samples != q[engine]:
                bad.append(f'samples are {samples}, not {q[engine]}')
            if samples <= last:
                bad.append(f'{samples} samples is not more than the preset below')
            last = samples
            if engine == 'cycles':
                bad += [f'{what} is {got}' for what, got, good in (
                    ('light tree', c.use_light_tree, c.use_light_tree), ('adaptive sampling', c.use_adaptive_sampling, c.use_adaptive_sampling),
                    ('indirect clamp', c.sample_clamp_indirect, 1 <= c.sample_clamp_indirect <= 10),
                    ('direct clamp', c.sample_clamp_direct, c.sample_clamp_direct == 0),
                    ('transparent bounces', c.transparent_max_bounces, c.transparent_max_bounces >= 16),
                    ('transmission bounces', c.transmission_bounces, c.transmission_bounces >= 8),
                    ('animated seed', c.use_animated_seed, not c.use_animated_seed), ('device', c.device, c.device == 'CPU'),
                    ('hair shape', sc.cycles_curves.shape, sc.cycles_curves.shape == 'RIBBONS')) if not good]
                try:
                    c.denoiser = 'OPENIMAGEDENOISE'
                    if not (c.use_denoising and c.denoising_prefilter == 'ACCURATE'):
                        bad.append('denoising is off although this Blender has it')
                except TypeError:
                    if c.use_denoising:
                        bad.append('denoising is on although this Blender has no denoiser')
            else:
                bad += [f'{what} is {got}' for what, got, good in (
                    ('ray tracing', e.use_raytracing, e.use_raytracing), ('shadows', e.use_shadows, e.use_shadows),
                    ('fast GI', e.use_fast_gi, e.use_fast_gi), ('overscan', e.use_overscan, e.use_overscan)) if not good]
                hard = [li.name for li in kit('lights') if not li.use_shadow_jitter]
                if hard:
                    bad.append('no soft shadows on ' + ', '.join(hard))
            power = {li.name: li.energy for li in kit('lights')}
            if before.get(engine, power) != power:
                bad.append('light power changes from one preset to the next')
            before[engine] = power
            R.faults(f'{engine} {name}: {r.resolution_x}x{r.resolution_y}, {samples} samples', bad)
    k = {n: before['eevee'][n] / before['cycles'][n] for n in before['cycles']}
    grid = {li.name: li.type == 'AREA' and li.spread < math.radians(178) for li in kit('lights')}
    R.check(all(1.5 < x < 8 if grid[n] else abs(x - 1) < 1e-4 for n, x in k.items()), 'EEVEE makes up for the grids it does not have',
            ', '.join(f'{n[10:]} x{x:.1f}' for n, x in k.items() if grid[n]))

    bad = []
    for fmt, (w, h) in T.FORMATS.items():
        for size in (64, 333, 720, 1080, 1440, 2160):
            x, y = T.picture_size(fmt, size)
            if x % 2 or y % 2:
                bad.append(f'{fmt} at {size} gives odd sizes {x}x{y}, which MP4 cannot store')
            if abs(x / y - w / h) > .02 * w / h * max(1, 300 / size):
                bad.append(f'{fmt} at {size} gives {x}x{y}')
    R.faults(f'picture sizes for {", ".join(T.FORMATS)}', bad)

    # graphics card: use one when it is there, say so clearly when it is not
    got = T.pick_device('auto')
    R.check(got == sc.cycles.device and got in ('GPU', 'CPU'), f'--device auto picks the {got}')
    try:
        forced = T.pick_device('gpu')
    except SystemExit as e:
        forced = str(e)
    R.check(forced == 'GPU' if got == 'GPU' else 'no supported graphics card' in forced, '--device gpu works, or stops with a clear message')
    R.check(T.pick_device('cpu') == 'CPU' == sc.cycles.device, '--device cpu uses the processor')

    # a graphics card that gives up half way (usually: not enough memory) must not end a long render
    tries, real = [], T.bpy

    def flaky(**kw):
        tries.append(sc.cycles.device)
        if len(tries) == 1:
            raise RuntimeError('Error: System is out of GPU memory')
        return bpy.ops.render.render(**kw)
    T.configure('cycles', T.QUALITY['draft'], (32, 40), 1, 'cpu')
    T.pose_camera(T.camera(), bpy.data.objects['LDK_LightRig'], s, 'portrait', .5)
    path = os.path.join(a.work, f'{os.getpid()}_fallback.png')
    T.bpy = SimpleNamespace(context=bpy.context, data=bpy.data, ops=SimpleNamespace(render=SimpleNamespace(render=flaky)))
    sc.cycles.device = 'GPU'
    try:
        T.shoot(path)
    finally:
        T.bpy = real
    R.check(tries == ['GPU', 'CPU'] and os.path.isfile(path), 'when the graphics card fails, the frame is drawn by the processor', tries)
    if os.path.isfile(path):
        os.remove(path)

    # film finish: same strength in every frame, nothing invented
    rng = np.random.default_rng(1)
    x = np.full((180, 144, 3), .05, np.float32)
    x[60:110, 40:90] = (.42, .30, .22)
    x[80:84, 60:64] = 40
    y = [T.film_finish(x, i) for i in range(6)]
    means = np.array([f.mean((0, 1)) for f in y])
    swing = np.ptp(means, axis=0).max() / means.mean()
    R.check(swing < .004, 'film finish does not flicker', f'brightness moves {100 * swing:.2f}% from frame to frame')
    R.check(np.array_equal(T.film_finish(x, 3), y[3]), 'the same frame number always gives the same grain')
    R.check(np.abs(y[0] - y[1]).mean() > 1e-4, 'grain changes from frame to frame')
    flat = T.film_finish(x, 0, grain=0, vignette=0)
    R.check(abs(flat.sum() / x.sum() - 1) < .02, 'bloom spreads light but does not add any', f'{100 * (flat.sum() / x.sum() - 1):+.2f}%')
    R.check(flat[80, 75].mean() > x[80, 75].mean() and flat[82, 62].max() < 40.1, 'bloom glows around a highlight')
    dark = T.film_finish(np.zeros((90, 72, 3), np.float32), 0)
    R.check(dark.max() < .002 and dark.min() >= 0, 'black stays black', f'at most {dark.max():.4f}')
    bad = x + rng.normal(0, .01, x.shape).astype(np.float32)
    bad[5, 5], bad[6, 6] = np.nan, np.inf
    R.check(np.isfinite(T.film_finish(bad, 0)).all(), 'a broken pixel cannot spread')

    # what pressing Run in the Text Editor does: build everything, render nothing
    for engine, real in kinds.items():
        T.clear_rig()
        argv, sys.argv = sys.argv, ['blender', '--', '--setup-only', '--no-look', '--engine', engine, '--light', 'outdoor', '--shots', 'portrait',
                                    '--device', 'cpu'] + [x for k in ('armature', 'body') if getattr(a, k) for x in ('--' + k, getattr(a, k))]
        try:
            T.main()
        finally:
            sys.argv = argv
        bad = [f'no soft shadows on {li.name}' for li in kit('lights') if not li.use_shadow_jitter]
        bad += [f'{li.name} is {li.energy:.1f} W, not {li["ldk_power"]:.1f}' for li in kit('lights') if engine == 'cycles' and
                abs(li.energy - li['ldk_power']) > 1e-3]
        if not (kit('lights') and sc.world and sc.world.name.startswith('LDK_') and sc.camera and sc.camera.name.startswith('LDK_')):
            bad.append('lights, world or camera are missing')
        if (r.engine, r.resolution_x, r.resolution_y) != (real, *T.picture_size('4x5', T.QUALITY['good']['size'])):
            bad.append(f'{r.engine} at {r.resolution_x}x{r.resolution_y}')
        eyes = [Lens(sc.camera)(T.subject(ch)[e])[0] for e in ('eye_l', 'eye_r')]
        if not all(.2 < x < .8 and .4 < y < .8 for x, y, _ in eyes):
            bad.append('the camera does not look at the face')
        R.faults(f'--setup-only (pressing Run) in {engine}: lights, camera and settings are ready for F12', bad)


# ---------------------------------------------------------------------------------------------- 5. framing

class Lens:
    """Turns world points into picture positions (0..1 from the lower left), from the camera's own frame."""

    def __init__(self, cam):
        sc = bpy.context.scene
        bpy.context.view_layer.update()
        self.at = np.array(cam.matrix_world.translation)
        self.inv = np.array(cam.matrix_world.inverted())
        f = np.array([v[:] for v in cam.data.view_frame(scene=sc)])
        self.lo, self.hi, self.f = f.min(0)[:2], f.max(0)[:2], -f[0, 2]
        self.cam = cam

    def __call__(self, P):
        p = np.atleast_2d(np.asarray(P, float)) @ self.inv[:3, :3].T + self.inv[:3, 3]
        d = -p[:, 2]
        xy = p[:, :2] / np.maximum(d, 1e-6)[:, None] * self.f
        return np.c_[(xy - self.lo) / (self.hi - self.lo), d]

    def rays(self, w, h):
        """World directions through the middle of every pixel, bottom row first."""
        x = self.lo[0] + (np.arange(w) + .5) / w * (self.hi[0] - self.lo[0])
        y = self.lo[1] + (np.arange(h) + .5) / h * (self.hi[1] - self.lo[1])
        d = np.stack(np.broadcast_arrays(x[None], y[:, None], -self.f), 2)
        d /= np.linalg.norm(d, axis=2, keepdims=True)
        return d @ np.array(self.cam.matrix_world.to_3x3()).T


def world_tree(objs):
    """Ray-casting tree of evaluated meshes in world space, and which object each face belongs to."""
    dg = bpy.context.evaluated_depsgraph_get()
    V, F, own, base = [], [], [], 0
    for i, o in enumerate(objs):
        e = o.evaluated_get(dg)
        me = e.to_mesh()
        co = np.empty(len(me.vertices) * 3, np.float32)
        me.vertices.foreach_get('co', co)
        m = np.array(e.matrix_world)
        V.append(co.reshape(-1, 3) @ m[:3, :3].T + m[:3, 3])
        F += [[j + base for j in p.vertices] for p in me.polygons]
        own += [i] * len(me.polygons)
        base += len(V[-1])
        e.to_mesh_clear()
    return BVHTree.FromPolygons(np.concatenate(V).tolist(), F), np.array(own), np.concatenate(V)


def turntable_faults(cam, P, most=.97):
    """P: every point of the figure. Is all of it inside the picture, with air around it, and large enough?"""
    q = Lens(cam)(P)
    lo, hi = q[:, :2].min(0), q[:, :2].max(0)
    out = []
    if q[:, 2].min() < cam.data.clip_start or q[:, 2].max() > cam.data.clip_end:
        out.append('part of the figure is behind the camera or outside its range')
    for name, edge in (('left', lo[0]), ('bottom', lo[1]), ('right', 1 - hi[0]), ('top', 1 - hi[1])):
        if edge < .012:
            out.append(f'the figure touches or leaves the {name} edge ({100 * edge:.1f}% of air)')
    if max(hi - lo) > most:
        out.append(f'the figure is too large ({100 * max(hi - lo):.0f}% of the picture)')
    return out, max(hi - lo)


def head_marks(ch):
    """World positions of the face marks that a portrait must hold."""
    dg = bpy.context.evaluated_depsgraph_get()
    arm = ch.arm.evaluated_get(dg)
    turn = arm.matrix_world @ arm.pose.bones['Head'].matrix @ ch.arm.data.bones['Head'].matrix_local.inverted()
    L = C.landmarks(ch)
    e = L['eye']
    pts = {'left eye': (e[0], e[1] - .012, e[2]), 'right eye': (-e[0], e[1] - .012, e[2]), 'nose': L['nose'], 'mouth': L['mouth'],
           'chin': L['chin'], 'hairline': (0, L['nose'][1] + .03, L['hairline']), 'crown': (0, L['skull'][1], L['crown']),
           'left cheek': (e[0] * 1.5, e[1] + .012, L['nose'][2]), 'right cheek': (-e[0] * 1.5, e[1] + .012, L['nose'][2])}
    return {k: np.array(turn @ Vector(v)) for k, v in pts.items()}, turn.to_scale()[0]


def face_faults(cam, marks, scale, tree=None, shot='portrait', wide=.8):
    """Is the face where a portrait photographer would put it: whole, large, eyes high, in focus, nothing in front?"""
    lens, out = Lens(cam), []
    q = {k: lens(v)[0] for k, v in marks.items()}
    keep = marks if shot == 'portrait' else ('left eye', 'right eye')
    for k in keep:
        air = min(q[k][0], 1 - q[k][0], q[k][1], 1 - q[k][1])
        if q[k][2] <= 0 or air < .04:
            out.append(f'the {k} is not safely inside the picture ({100 * air:.0f}% from the edge)')
    size = q['crown'][1] - q['chin'][1]
    eyes = (q['left eye'][1] + q['right eye'][1]) / 2
    if shot == 'portrait':
        want = (.24, .56)
        if not want[0] <= size <= want[1]:
            out.append(f'chin to crown is {100 * size:.0f}% of the picture height, not {100 * want[0]:.0f} to {100 * want[1]:.0f}%')
        if not .50 <= eyes <= .74:
            out.append(f'the eyes are at {100 * eyes:.0f}% of the height; they belong in the upper part')
    else:
        gap = abs(q['left eye'][0] - q['right eye'][0])
        if not .22 <= gap <= .75:
            out.append(f'the eyes are {100 * gap:.0f}% of the width apart')
        if not .42 <= eyes <= .72:
            out.append(f'the eyes are at {100 * eyes:.0f}% of the height')
    d = cam.data
    near = min(q['left eye'][2], q['right eye'][2])
    if not d.dof.use_dof:
        out.append('depth of field is off')
    else:
        f, c = d.lens / 1000, d.sensor_width / 1000 / 1500          # sharp: a blur circle under 1/1500 of the sensor width
        F, S = f * f / (d.dof.aperture_fstop * c), d.dof.focus_distance
        lo, hi = S * F / (F + S - f), S * F / (F - S + f) if F > S else 1e9
        if not lo <= near <= hi:
            out.append(f'the near eye is out of focus: {near:.3f} m away, sharp from {lo:.3f} to {hi:.3f} m')
        if not .004 * scale <= hi - lo <= .20 * scale:
            out.append(f'the sharp zone is {1000 * (hi - lo):.0f} mm deep')
    if tree:
        hit = tree.find_nearest(Vector(lens.at))
        if hit[3] is not None and hit[3] < .20 * scale:
            out.append(f'the camera is only {100 * hit[3]:.0f} cm from the figure')
        for k in ('left eye', 'right eye'):
            to = Vector(marks[k]) - Vector(lens.at)
            hit = tree.ray_cast(Vector(lens.at), to.normalized(), to.length - .010 * scale)
            if hit[0] is not None:
                out.append(f'something covers the {k} ({100 * (to.length - hit[3]):.1f} cm in front of it)')
    return out, size


def point_bone(arm, name, way):
    pb = arm.pose.bones[name]
    bpy.context.view_layer.update()
    m = arm.matrix_world @ pb.matrix
    turn = (m.to_3x3() @ Vector((0, 1, 0))).rotation_difference(Vector(way)).to_matrix().to_4x4()
    at = Matrix.Translation(m.translation)
    pb.matrix = arm.matrix_world.inverted() @ at @ turn @ at.inverted() @ m
    bpy.context.view_layer.update()


@group('framing')
def check_framing(a):
    """the whole figure stays in frame through 360 degrees, and the face is placed, sharp and unobstructed, in every format"""
    ch = dressed(a)
    sc = bpy.context.scene
    arm = ch.arm
    cam = T.camera()
    act = arm.animation_data and arm.animation_data.action

    def raised():
        if arm.animation_data:
            arm.animation_data.action = None
        for x, way in (('l', 1), ('r', -1)):
            point_bone(arm, 'upperarm_' + x, (.55 * way, 0, .83))
            point_bone(arm, 'lowerarm_' + x, (.35 * way, 0, .94))

    def moved():
        if act:
            arm.animation_data.action = act
        sc.frame_set(sc.frame_current)
        arm.matrix_world = Matrix.LocRotScale(Vector((2.3, -1.7, .4)), Quaternion((0, 0, 1), math.radians(62)), arm.matrix_world.to_scale() * 1.35)
        bpy.context.view_layer.update()
    for title, change in (('standing', None), ('arms raised', raised), ('moved, turned and 35% larger', moved)):
        if change == raised and not all(b + x in arm.pose.bones for b in ('upperarm_', 'lowerarm_') for x in 'lr'):
            R.skip('the figure with its arms raised', 'this armature has no bones called upperarm_l, lowerarm_l, upperarm_r, lowerarm_r')
            continue
        if change:
            change()
        s = T.subject(ch)
        rig = T._empty('LDK_LightRig', (0, 0, 0))
        worn = [ch.body] + ch.garments + [o for o in kit('objects') if o.type == 'MESH' and not on_set(o)]
        _, _, P = world_tree(worn)
        tree, _, _ = world_tree([ch.body] + ch.garments)
        marks, scale = head_marks(ch)
        for fmt in T.FORMATS:
            T.configure('cycles', T.QUALITY['draft'], T.picture_size(fmt, 500), 1, 'cpu')
            wide = T.FORMATS[fmt][0] / T.FORMATS[fmt][1]
            bad, sizes, far = [], [], []
            for i in range(12):
                T.pose_camera(cam, rig, s, 'turnaround', i / 12)
                p, size = turntable_faults(cam, P)
                bad += [f'{30 * i} degrees: {x}' for x in p]
                sizes.append(size)
                far.append(math.hypot(*(cam.location - s['centre'])[:2]))
            if max(sizes) < .80:
                bad.append(f'the figure fills only {100 * max(sizes):.0f}% of the picture')
            if np.ptp(far) > 1e-3 * far[0]:
                bad.append('the camera distance changes during the turn')
            R.faults(f'{title}, {fmt}: turntable from 12 sides', bad,
                     f'fills {100 * min(sizes):.0f} to {100 * max(sizes):.0f}%, camera {far[0]:.1f} m away')
            for shot in ('portrait', 'eyes'):
                bad, sizes = [], []
                for t in (0, .25, .5, .75, 1):
                    T.pose_camera(cam, rig, s, shot, t)
                    p, size = face_faults(cam, marks, scale, tree, shot, wide)
                    bad += [f't={t}: {x}' for x in p]
                    sizes.append(size)
                R.faults(f'{title}, {fmt}: {shot} through the whole move', bad,
                         f'head {100 * min(sizes):.0f} to {100 * max(sizes):.0f}% of the height'
                         if shot == 'portrait' else f'{cam.data.lens:.0f} mm at {(cam.location - s["face"]).length:.2f} m')
        # the path of the camera: no jumps, and it starts and stops gently
        T.configure('cycles', T.QUALITY['draft'], T.picture_size('4x5', 500), 1, 'cpu')
        at = []
        for t in np.linspace(0, 1, 41):
            T.pose_camera(cam, rig, s, 'portrait', t)
            at.append(cam.location[:])
        step = np.linalg.norm(np.diff(at, axis=0), axis=1)
        R.check(step[0] < .08 * step.max() and step[-1] < .08 * step.max() and np.abs(np.diff(step)).max() < .2 * step.max(),
                f'{title}: the portrait move starts and stops gently', f'{100 * step.sum():.0f} cm of travel')
        for light in T.LIGHTS:                                      # nothing of the set may stand in the way
            L = T.LIGHTS[light](s)
            bpy.context.view_layer.update()
            solid = [o for o in kit('objects') if o.name.startswith('LDK_Set') and o.type == 'MESH' and o.visible_camera and o.visible_shadow]
            bad = []
            set_, own, _ = world_tree(solid)
            feet = [Vector(p) for p in P[P[:, 2] < s['floor'] + .02 * scale][::400]]
            for fmt in T.FORMATS:
                T.configure('cycles', T.QUALITY['draft'], T.picture_size(fmt, 500), 1, 'cpu')
                for shot, ts in (('turnaround', np.arange(8) / 8), ('portrait', (0, .5, 1)), ('eyes', (0, 1))):
                    for t in ts:
                        T.pose_camera(cam, L['rig'], s, shot, t)
                        if any(o.parent for o in solid):            # this set travels with the camera
                            set_, own, _ = world_tree(solid)
                        eye = Vector(Lens(cam).at)
                        for p in [s['face'], s['centre']] + (feet if shot == 'turnaround' else []):
                            hit = set_.ray_cast(eye, (p - eye).normalized(), (p - eye).length - .03 * scale)
                            if hit[0] is not None:
                                bad.append(f'{fmt} {shot} at {t:.2f}: {solid[own[hit[2]]].name} is between the camera and the figure')
                        down = set_.ray_cast(eye, Vector((0, 0, -1)))
                        if down[0] is None or down[3] < .15 * scale:
                            bad.append(f'{fmt} {shot} at {t:.2f}: the camera is in the ground')
            R.faults(f'{title}: the {light} set never blocks the view', bad)


@group('framing-moving')
def check_moving(a):
    """--play: a walking character stays in frame all the time, and the close-up follows the head softly and stays sharp"""
    ch = dressed(a)
    sc, arm = bpy.context.scene, ch.arm
    act = arm.animation_data and arm.animation_data.action
    if not a.file:
        act = standin._clip(arm, 'Walk_Loop')
    if not act or act.frame_range[1] - act.frame_range[0] < 8:
        R.skip('a moving character', 'the character in this file has no animation switched on')
        return
    T.choose_pose(ch, act.name)
    lo, hi = act.frame_range
    s = T.subject(ch, np.linspace(lo, hi, 9))
    cam, rig = T.camera(), T._empty('LDK_LightRig', (0, 0, 0))
    n = 48
    play = [int(lo + i % max(1, hi - lo)) for i in range(n)]
    T.configure('cycles', T.QUALITY['draft'], T.picture_size('4x5', 500), 1, 'cpu')
    track = T.follow(ch, s, play)
    for shot in ('portrait', 'eyes'):
        bad, sizes = [], []
        for i in list(range(0, n, 6)) + [n - 1]:
            sc.frame_set(play[i])
            T.pose_camera(cam, rig, track[i], shot, i / (n - 1))
            marks, scale = head_marks(ch)
            p, size = face_faults(cam, marks, scale, world_tree([ch.body] + ch.garments)[0] if i % 12 == 0 else None, shot, .8)
            bad += [f'frame {i}: {x}' for x in p]
            sizes.append(size)
        R.faults(f'{act.name}: {shot} follows the head', bad, f'head {100 * min(sizes):.0f} to {100 * max(sizes):.0f}% of the height')
    heads, still = [t['sharp'][0][:] for t in track], []
    for t in track:                                                 # the same without the camera's own move
        T.pose_camera(cam, rig, t, 'portrait', .5)
        still.append(cam.location[:])
    shake = lambda q: 1000 * float(np.linalg.norm(np.diff(q, 2, axis=0), axis=1).max())
    R.check(shake(still) < .35 * shake(heads) + .5, f'{act.name}: the camera moves more softly than the head',
            f'sudden changes of {shake(still):.1f} mm, the head {shake(heads):.1f} mm')
    bad, sizes = [], []
    for i in range(0, n, 4):
        sc.frame_set(play[i])
        T.pose_camera(cam, rig, s, 'turnaround', i / n)
        p, size = turntable_faults(cam, world_tree([ch.body] + ch.garments)[2])
        bad += [f'frame {i}: {x}' for x in p]
        sizes.append(size)
    if max(sizes) < .70:
        bad.append(f'the figure fills only {100 * max(sizes):.0f}% of the picture')
    R.faults(f'{act.name}: turntable while moving', bad, f'fills {100 * min(sizes):.0f} to {100 * max(sizes):.0f}%')


# ---------------------------------------------------------------------------------------------- 6. render

def picture_faults(lin, shown, areas=None):
    """lin: H x W x 3 scene-linear light. shown: the finished picture, 0..1. areas: {name: mask} of face, hood lining and robe."""
    out = []
    if not np.isfinite(lin).all():
        out.append(f'{int((~np.isfinite(lin)).any(2).sum())} pixels are not numbers')
        lin = np.nan_to_num(lin, posinf=0, neginf=0)
    if lin.min() < -1e-3:
        out.append('negative light')
    if np.quantile(shown, .98) < .06 or shown.mean() < .008:
        out.append(f'the picture is black (average {shown.mean():.3f})')
    elif shown.std() < .01:
        out.append('the picture is one flat colour')
    blown = float((shown.min(2) > .985).mean())
    if blown > .03:
        out.append(f'{100 * blown:.0f}% of the picture is burnt out')
    r, g, b = np.moveaxis(lin, 2, 0)
    pink = float(((np.minimum(r, b) > .25) & (g < .3 * np.minimum(r, b))).mean())
    if pink > .002:
        out.append(f'{100 * pink:.1f}% is the magenta of a shader that failed')
    grey = shown.mean(2)
    level = {k: float(np.median(grey[m])) for k, m in (areas or {}).items() if m.sum() >= 6}
    if 'face' in level and not .22 <= level['face'] <= .86:
        out.append(f'the face is at {level["face"]:.2f} of 1; well exposed skin is .22 to .86')
    if 'face' in level and 'lining' in level and level['lining'] > .72 * level['face']:
        out.append(f'the inside of the hood ({level["lining"]:.2f}) competes with the face ({level["face"]:.2f})')
    if 'robe' in level and not .012 <= level['robe'] <= .40:
        out.append(f'the robe is at {level["robe"]:.2f}; a black robe with readable folds is .01 to .40')
    return out, level


def areas_of(ch, s, cam, size):
    """Which pixels show the face, the lining of the hood and the robe, found by casting a ray through every pixel."""
    w, h = size
    tree, own, _ = world_tree([ch.body] + ch.garments)
    lens = Lens(cam)
    D, eye = lens.rays(w, h), Vector(lens.at)
    out = {k: np.zeros((h, w), bool) for k in ('face', 'lining', 'robe')}
    fwd, k = np.array(s['fwd']), s['scale']
    eyes = np.array((s['eye_l'] + s['eye_r']) / 2)
    for y in range(h):
        for x in range(w):
            p, n, i, d = tree.ray_cast(eye, Vector(D[y, x]))
            if p is None:
                continue
            q, to = np.array(p) - eyes, s['face'] - p
            beside = np.linalg.norm(q) < .22 * k and q @ fwd < 0
            if own[i] == 0:
                out['face'][y, x] = np.linalg.norm(q) < .13 * k and q @ fwd > -.05 * k
            elif beside and tree.ray_cast(p + to.normalized() * .004 * k, to, to.length - .06 * k)[0] is None:
                out['lining'][y, x] = True                          # cloth beside the face that the face can see
            else:
                out['robe'][y, x] = True
    return out


def shot(a, seed=0):
    """Render the scene as the kit does, and return the light (linear) and the finished picture."""
    sc = bpy.context.scene
    f, r = sc.render.image_settings, sc.render
    f.file_format, f.color_mode, f.color_depth, f.exr_codec = 'OPEN_EXR', 'RGB', '32', 'ZIP'
    base = os.path.join(a.work, f'{os.getpid()}_shot')
    r.filepath = base + '.exr'
    bpy.ops.render.render(write_still=True)
    lin = picture(base + '.exr')[..., :3]
    T._finish_file(base + '.exr', base + '.png', seed)
    shown = picture(base + '.png')[..., :3]
    os.remove(base + '.exr')
    os.remove(base + '.png')
    return lin, shown


def _one_piece(me, use, P):
    """Dust, stones, veins and hairs are hundreds of tiny pieces: take the largest one alone, or nothing would be seen."""
    label = C._components(me)[use]
    names, where = np.unique(label, return_inverse=True)
    if len(names) < 40:
        return me, P
    lo, hi = np.full((len(names), 3), np.inf), np.full((len(names), 3), -np.inf)
    np.minimum.at(lo, where, P)
    np.maximum.at(hi, where, P)
    size = np.linalg.norm(hi - lo, axis=1)
    keep = use[where == size.argmax()]
    bm = bmesh.new()
    bm.from_mesh(me)
    bm.verts.ensure_lookup_table()
    mine = {bm.verts[i] for i in keep}
    bmesh.ops.delete(bm, geom=[v for v in bm.verts if v not in mine], context='VERTS')
    part = bpy.data.meshes.new('validate_piece')
    for m in me.materials:
        part.materials.append(m)
    bm.to_mesh(part)
    bm.free()
    return part, P[where == size.argmax()]


def line_up(pairs, cell):
    """pairs: (material, part that wears it). Copies of the parts, side by side in one picture. Returns the grid."""
    sc = bpy.context.scene
    clear, N = C.material('validate_clear')
    N.output(N.new('ShaderNodeBsdfTransparent').outputs[0])
    cols = math.ceil(math.sqrt(len(pairs)))
    rows = math.ceil(len(pairs) / cols)
    home = bpy.data.collections.new('validate_line_up')
    sc.collection.children.link(home)
    for o in list(sc.objects):
        o.hide_render = True
    for i, (m, o) in enumerate(pairs):
        data = o.data
        if o.type == 'MESH':
            idx, co = np.empty(len(data.polygons), np.int32), np.empty(len(data.vertices) * 3, np.float32)
            data.polygons.foreach_get('material_index', idx)
            data.vertices.foreach_get('co', co)
            slots = [j for j, x in enumerate(o.material_slots) if x.material == m]
            use = np.unique([v for p, k in zip(data.polygons, idx) if min(k, len(o.material_slots) - 1) in slots for v in p.vertices])
            P = co.reshape(-1, 3)[use]
            data, P = _one_piece(data, use, P)
        else:
            P = np.array([v[:] for v in o.bound_box])
        c = o.copy()
        c.data = data
        c.animation_data_clear()
        c.modifiers.clear()
        c.constraints.clear()
        c.parent = None
        home.objects.link(c)
        for x in c.material_slots:
            if x.material != m:
                x.link = 'OBJECT'
                x.material = clear
        lo, hi = P.min(0), P.max(0)
        k = .84 / max(hi[0] - lo[0], hi[2] - lo[2], (hi[1] - lo[1]) * .5, 1e-6)
        mid = (lo + hi) / 2
        c.rotation_mode, c.rotation_euler, c.scale = 'XYZ', (0, 0, 0), (k, k, k)
        flat = hi[2] - lo[2] < .02 * (hi[0] - lo[0])
        turn = Matrix.Rotation(math.radians(60 if flat else 0), 3, 'X')
        c.rotation_euler = turn.to_euler()
        c.location = Vector((i % cols + .5, 0, rows - .5 - i // cols)) - turn @ Vector(mid * k)
        c.hide_render, c.visible_camera = False, True
    cam = bpy.data.objects.new('validate_cam', bpy.data.cameras.new('validate_cam'))
    home.objects.link(cam)
    cam.data.type, cam.data.ortho_scale = 'ORTHO', max(cols, rows)
    cam.data.clip_end = 60
    T._look(cam, (cols / 2, -20, rows / 2), (cols / 2, 0, rows / 2))
    lamp = bpy.data.objects.new('validate_sun', bpy.data.lights.new('validate_sun', 'SUN'))
    home.objects.link(lamp)
    lamp.data.energy, lamp.rotation_euler = 3, (math.radians(55), 0, math.radians(-35))
    w = bpy.data.worlds.new('validate_world')
    w.use_nodes = True
    w.node_tree.nodes['Background'].inputs[0].default_value = (.5, .5, .5, 1)
    sc.world, sc.camera = w, cam
    size = (cols * cell, rows * cell)
    return cols, rows, size


def contact_sheet(a, engine, pairs, cell, samples):
    """Draw materials side by side. Returns the faults, and the pairs of which nothing was seen."""
    cols, rows, size = line_up(pairs, cell)
    T.configure(engine, T.QUALITY['draft'], size, samples, 'cpu')
    sc = bpy.context.scene
    sc.render.film_transparent = True
    sc.render.filter_size = 1
    f = sc.render.image_settings
    f.file_format, f.color_mode, f.color_depth, f.exr_codec = 'OPEN_EXR', 'RGBA', '32', 'ZIP'
    sc.render.filepath = os.path.join(a.work, f'{os.getpid()}_all.exr')
    bpy.ops.render.render(write_still=True)
    x = picture(sc.render.filepath)
    os.remove(sc.render.filepath)
    bad, unseen = [], []
    for i, (m, o) in enumerate(pairs):
        c, r = i % cols, rows - 1 - i // cols
        z = x[r * cell:(r + 1) * cell, c * cell:(c + 1) * cell]
        glass = any(n.type in ('BSDF_TRANSPARENT', 'BSDF_REFRACTION', 'BSDF_GLASS') for n in m.node_tree.nodes)
        on = z[..., 3] > (.004 if glass else .02)                   # tears and corneas are nearly invisible, but never gone
        if on.sum() < 5:
            unseen.append((m, o))
            continue
        v = z[on][:, :3] / z[on][:, 3:]
        if not np.isfinite(v).all():
            bad.append(f'{m.name} gives values that are not numbers')
        v = np.nan_to_num(v)
        if (np.minimum(v[:, 0], v[:, 2]) > .25).mean() > .5 and (v[:, 1] < .3 * np.minimum(v[:, 0], v[:, 2])).mean() > .5:
            bad.append(f'{m.name} is magenta: its shader failed')
        if not glass and np.quantile(v.max(1), .9) < 1e-5 and not re.search('Pupil', m.name):
            bad.append(f'{m.name} is pure black')
    return bad, unseen


def check_every_material(a, engine, light):
    """Each LDK_ material that something wears is drawn at least once, on its own part."""
    mats = [m for m in kit('materials') if wearers(m) and (shaders(m.node_tree) or lit_faults(m))]
    pairs = [(m, min(wearers(m), key=lambda w: w[0].dimensions.length)[0]) for m in mats]
    bad, unseen = contact_sheet(a, engine, pairs, 40, 1 if engine == 'eevee' else 4)
    if unseen:                                                      # films, veins and fine hair need a closer, longer look
        more, unseen = contact_sheet(a, engine, unseen, 64, 24)
        bad += more + [f'{m.name} (on {o.name}) does not show up' for m, o in unseen]
    R.faults(f'{engine}, {light}: all {len(mats)} materials draw', bad, ', '.join(m.name[4:] for m in mats))


def complaints(text):
    """What the render engines say about a shader they cannot use. It only ends up in the text, never as an error."""
    hit = re.findall(r'^.*(?:out of SVM stack|shader.*too big|ERROR \(gpu\.shader\)|[Ss]hader compil\w* (?:error|fail)).*$', text, re.M)
    return [x.strip()[:160] for x in dict.fromkeys(hit)]


def eevee_runs(a):
    """EEVEE needs OpenGL, which some computers without a screen do not have; Blender can even crash there. Try it apart."""
    if not bpy.app.binary_path:
        return 'needs the Blender program, not the Python module'
    out = os.path.join(a.work, f'{os.getpid()}_gl.png')
    code = ("import bpy;bpy.ops.wm.read_factory_settings();s=bpy.context.scene;s.render.engine='BLENDER_EEVEE_NEXT';"
            "s.eevee.taa_render_samples=1;s.render.resolution_x=s.render.resolution_y=16;s.render.resolution_percentage=100;"
            f"s.render.filepath={out!r};bpy.ops.render.render(write_still=True)")
    try:
        p = subprocess.run([bpy.app.binary_path, '-b', '--factory-startup', '--python-expr', code], capture_output=True, text=True, timeout=600)
    except subprocess.TimeoutExpired:
        return 'EEVEE did not finish a 16 pixel picture in ten minutes'
    if os.path.isfile(out):
        os.remove(out)
        return ''
    return 'this computer has no OpenGL for EEVEE: ' + (p.stdout + p.stderr).strip().splitlines()[-1][:120]


def catch_faults(shown, spots, radius):
    """shown: finished picture. spots: {name: (x, y)} middle of each iris in pixels. Living eyes carry a small bright
    reflection of the light. Without it they look like dull glass, and it is easily lost: a cornea that is a perfect
    mirror reflects lamps so seldom that the noise filter wipes the reflection out."""
    out, level, grey = [], {}, shown.mean(2)
    soft = (grey + np.roll(grey, -1, 0) + np.roll(grey, -1, 1) + np.roll(grey, (-1, -1), (0, 1))) / 4
    y, x = np.ogrid[:grey.shape[0], :grey.shape[1]]
    for k, (cx, cy) in spots.items():
        m = (x + .5 - cx) ** 2 + (y + .5 - cy) ** 2 < radius ** 2
        if m.sum() < 40:
            out.append(f'the {k} is not in the picture')
            continue
        level[k], iris = float(soft[m].max()), float(np.median(grey[m]))
        level[k + "'s iris"] = iris
        if level[k] < iris + .33:
            out.append(f'the {k} has no clear catchlight: its brightest spot is {level[k]:.2f}, the iris {iris:.2f}')
        if (grey[m] > .80).mean() > .30:
            out.append(f'reflections cover {100 * (grey[m] > .80).mean():.0f}% of the iris of the {k}')
    return out, level


def check_catchlights(a, engine, light, s, cam, L):
    """A strip of the eyes shot, just large enough to see the irises."""
    w, h = T.picture_size('4x5', 320)
    T.configure(engine, T.QUALITY['draft'], (w, h), 32 if engine == 'cycles' else 1, 'cpu')
    r = bpy.context.scene.render
    bpy.context.scene.view_settings.exposure = L['exposure']
    T.pose_camera(cam, L['rig'], s, 'eyes', 0, 6)
    lens = Lens(cam)
    at = {k: lens(s[e])[0] for k, e in (('left eye', 'eye_l'), ('right eye', 'eye_r'))}
    radius = .0055 * s['scale'] / at['left eye'][2] * lens.f / (lens.hi[1] - lens.lo[1]) * h
    x = sorted(v[0] * w for v in at.values())
    y = sorted(v[1] * h for v in at.values())
    x0, x1 = max(0, int(x[0] - 1.6 * radius)), min(w, int(x[1] + 1.6 * radius))
    y0, y1 = max(0, int(y[0] - 1.6 * radius)), min(h, int(y[1] + 1.6 * radius))
    r.use_border = r.use_crop_to_border = True
    r.border_min_x, r.border_max_x, r.border_min_y, r.border_max_y = x0 / w, x1 / w, y0 / h, y1 / h
    _, shown = shot(a)
    r.use_border = r.use_crop_to_border = False
    bad, level = catch_faults(shown, {k: (v[0] * w - x0, v[1] * h - y0) for k, v in at.items()}, radius)
    R.faults(f'{engine}, {light}: a catchlight in both eyes', bad, ', '.join(f'{k} {v:.2f}' for k, v in level.items()))


def _render(engine, light):
    def run(a):
        if engine == 'eevee':
            why = eevee_runs(a)
            if why:
                R.skip(f'EEVEE pictures, {light}', why)
                return
        ch = dressed(a)
        s = T.subject(ch)
        size = (64, 80) if engine == 'eevee' else (96, 120)
        cam = T.camera()
        for view, ang in (('turnaround', 0), ('portrait', 12)):
            L = T.LIGHTS[light](s, face=view == 'portrait')
            levels = {}
            for e in dict.fromkeys(('cycles', engine)):
                T.configure(e, T.QUALITY['draft'], size, 16 if e == 'cycles' else 1, 'cpu')
                bpy.context.scene.view_settings.exposure = L['exposure']
                T.pose_camera(cam, L['rig'], s, view, 0, ang)
                bpy.context.view_layer.update()
                if not levels:
                    areas = areas_of(ch, s, cam, size)
                lin, shown = shot(a)
                bad, levels[e] = picture_faults(lin, shown, areas)
                if e == engine:
                    R.faults(f'{engine}, {light}, {view}', bad,
                             ', '.join(f'{k} {v:.2f}' for k, v in levels[e].items()) + f', average {shown.mean():.2f}')
            if engine == 'eevee':
                off = {k: levels['eevee'][k] - levels['cycles'][k] for k in levels['cycles'] if k in levels['eevee']}
                R.check(all(abs(x) < .16 for x in off.values()), f'eevee matches cycles, {light}, {view}',
                        ', '.join(f'{k} {levels["eevee"][k]:.2f} against {levels["cycles"][k]:.2f}' for k in off))
        check_catchlights(a, engine, light, s, cam, L)
        check_every_material(a, engine, light)
    run.__doc__ = f'small {"EEVEE Next" if engine == "eevee" else "Cycles"} pictures in the {light} light: exposure, failed shaders, every material'
    return run


for _e, _l in ((e, l) for e in ('cycles', 'eevee') for l in ('studio', 'outdoor')):
    GROUPS[f'render-{_e}-{_l}'] = _render(_e, _l)


# ---------------------------------------------------------------------------------------------- 7. mp4

def boxes(d, at=0, end=None):
    """The parts of an MP4 file: yields (name, first byte, last byte + 1)."""
    end = len(d) if end is None else end
    while at + 8 <= end:
        n, name = struct.unpack_from('>I4s', d, at)
        skip = 8
        if n == 1:
            n, skip = struct.unpack_from('>Q', d, at + 8)[0], 16
        n = n or end - at
        if n < skip:
            return
        yield name.decode('latin-1'), at + skip, at + n
        at += n


def movie_facts(path):
    """Codec, size, frames, frame rate, pixel format and colour tags, read from the file itself."""
    d = open(path, 'rb').read()
    top = list(boxes(d))
    out = dict(bytes=len(d), whole=bool(top) and top[-1][2] == len(d), parts=[n for n, _, _ in top])

    def inside(way, lo, hi):
        for n, x, y in boxes(d, lo, hi):
            if n == way[0]:
                return (x, y) if len(way) == 1 else inside(way[1:], x + (8 if n == 'stsd' else 0), y)
        return None
    moov = next(((x, y) for n, x, y in top if n == 'moov' and y <= len(d)), None)
    if not moov:
        return out
    stbl = inside(('trak', 'mdia', 'minf', 'stbl'), *moov)
    mdhd = inside(('trak', 'mdia', 'mdhd'), *moov)
    if not stbl or not mdhd:
        return out
    stsd, stsz, stts = (inside((k,), *stbl) for k in ('stsd', 'stsz', 'stts'))
    out['codec'] = d[stsd[0] + 12:stsd[0] + 16].decode('latin-1')
    entry = stsd[0] + 16
    out['size'] = struct.unpack_from('>2H', d, entry + 24)
    same, n = struct.unpack_from('>2I', d, stsz[0] + 4)
    out['frames'] = n
    out['stored'] = same * n if same else sum(struct.unpack_from(f'>{n}I', d, stsz[0] + 12))
    scale = struct.unpack_from('>I', d, mdhd[0] + (20 if d[mdhd[0]] else 12))[0]
    runs = [struct.unpack_from('>2I', d, stts[0] + 8 + 8 * i) for i in range(struct.unpack_from('>I', d, stts[0] + 4)[0])]
    out['fps'] = round(scale * sum(c for c, _ in runs) / max(1, sum(c * t for c, t in runs)), 3)
    for name, x, y in boxes(d, entry + 78, stsd[1]):
        if name == 'colr' and d[x:x + 4] in (b'nclx', b'nclc'):
            out['colour'] = struct.unpack_from('>3H', d, x + 4)
        if name == 'avcC':
            n = struct.unpack_from('>H', d, x + 6)[0]
            out.update(_sps(d[x + 8:x + 8 + n]))
    return out


def _sps(d):
    """Pixel format and colour tags inside the H.264 stream header."""
    d = d.replace(b'\0\0\3', b'\0\0')
    bits = ''.join(f'{x:08b}' for x in d[4:])
    at = [0]

    def u(n):
        at[0] += n
        return int(bits[at[0] - n:at[0]] or '0', 2)

    def ue():
        n = 0
        while u(1) == 0 and at[0] < len(bits):
            n += 1
        return (1 << n) - 1 + (u(n) if n else 0)
    se = ue
    try:
        ue()
        chroma = 1
        if d[1] in (100, 110, 122, 244, 44, 83, 86, 118, 128):
            chroma = ue()
            if ue() or ue():
                return dict(pixels='more than 8 bit')
            u(1)
            if u(1):
                return dict(pixels=('grey', 'yuv420p', 'yuv422p', 'yuv444p')[chroma])
        out = dict(pixels=('grey', 'yuv420p', 'yuv422p', 'yuv444p')[chroma])
        ue()
        order = ue()
        if order == 0:
            ue()
        elif order == 1:
            u(1), se(), se()
            [se() for _ in range(ue())]
        ue(), u(1), ue(), ue()
        if not u(1):
            u(1)
        u(1)
        if u(1):
            [ue() for _ in range(4)]
        if u(1):                                                    # the colour tags live in here
            if u(1) and u(8) == 255:
                u(32)
            if u(1):
                u(1)
            if u(1):
                u(3)
                out['full_range'] = bool(u(1))
                if u(1):
                    out['colour'] = (u(8), u(8), u(8))
        return out
    except (IndexError, ValueError):
        return {}


def movie_frames(a, path, n):
    """Play a video in Blender and return its frames as pictures, 0..1."""
    sc = bpy.data.scenes.new('validate_play')
    se = sc.sequence_editor_create()
    st = se.sequences.new_movie('clip', path, 1, 1)
    r = sc.render
    r.resolution_x, r.resolution_y, r.resolution_percentage = st.elements[0].orig_width, st.elements[0].orig_height, 100
    r.use_sequencer, r.dither_intensity = True, 0
    sc.view_settings.view_transform = 'Standard'
    sc.sequencer_colorspace_settings.name = 'sRGB'
    r.image_settings.file_format, r.image_settings.color_mode = 'PNG', 'RGB'
    count = st.frame_duration
    sc.frame_start, sc.frame_end = 1, min(n, count)
    folder = tempfile.mkdtemp(dir=a.work)
    r.filepath = os.path.join(folder, 'p_')
    bpy.ops.render.render(animation=True, scene=sc.name)
    out = [picture(p)[..., :3] for p in sorted(glob.glob(os.path.join(folder, 'p_*.png')))]
    shutil.rmtree(folder)
    bpy.data.scenes.remove(sc)
    return out, count


def movie_faults(a, path, size, frames, fps, drawn=()):
    """drawn: the PNG frames that went in. Is the video complete, playable everywhere, and does it look like them?"""
    if not os.path.isfile(path):
        return ['the file was not written'], {}
    f, out = movie_facts(path), []
    if not f['whole'] or 'moov' not in f['parts'] or 'mdat' not in f['parts'] or 'frames' not in f:
        return [f'the file is cut off or damaged ({f["bytes"]} bytes, parts {", ".join(f["parts"])})'], f
    for what, got, want in (('codec', f['codec'], 'avc1'), ('size', tuple(f['size']), tuple(size)), ('number of frames', f['frames'], frames),
                            ('frame rate', f['fps'], float(fps)), ('pixel format', f.get('pixels'), 'yuv420p')):
        if got != want:
            out.append(f'{what} is {got}, not {want}')
    clip = bpy.data.movieclips.load(path)
    if tuple(clip.size) != tuple(size) or clip.frame_duration != frames:
        out.append(f'Blender reads {clip.frame_duration} frames of {tuple(clip.size)}')
    bpy.data.movieclips.remove(clip)
    pics, count = movie_frames(a, path, frames)
    if len(pics) < frames:
        out.append(f'only {count} frames can be played')
    if min(p.mean() for p in pics) < .01:
        out.append('a frame is black')
    if len(pics) > 1 and min(np.abs(x - y).mean() for x, y in zip(pics, pics[1:])) < 4e-4:
        out.append('two frames in a row are the same picture')
    for i, (p, q) in enumerate(zip(pics, drawn)):
        d = np.abs(p.mean((0, 1)) - q.mean((0, 1))).max()
        if p.shape != q.shape or d > .02:
            out.append(f'frame {i} has other colours than the picture that went in (off by {d:.3f})')
    return out, f


def _mp4(engine):
    def run(a):
        if not bpy.app.binary_path:
            R.skip(f'{engine} videos from the command line', 'needs the Blender program, not the Python module')
            return
        if engine == 'eevee':
            why = eevee_runs(a)
            if why:
                R.skip('EEVEE videos from the command line', why)
                return
        # Cycles starts from the bare character, like a first run. EEVEE uses the dressed file to save time.
        src = os.path.join(a.work, f'{engine}_source.blend')
        (plain if engine == 'cycles' else dressed)(a)
        _keep(src)
        out = os.path.join(a.work, engine + '_out')
        digest = lambda p: hashlib.sha256(open(p, 'rb').read()).hexdigest()
        mark = digest(src)
        n = 4 if engine == 'cycles' else 2
        tiny = 72 if engine == 'cycles' else 50
        base = ['--engine', engine, '--quality', 'draft', '--size', str(tiny), '--samples', '2' if engine == 'cycles' else '1',
                '--seconds', str((n + .1) / T.FPS), '--shots', 'turnaround,portrait', '--device', 'cpu', '--out', out]
        base += [] if engine == 'cycles' else ['--no-look']
        base += [x for k in ('armature', 'body') if getattr(a, k) for x in ('--' + k, getattr(a, k))]

        def film(*extra):                                           # later options win over earlier ones
            cmd = [bpy.app.binary_path, '-b', '--factory-startup', src, '--python-exit-code', '3', '-P', os.path.join(HERE, 'lighting_turntable.py')]
            p = subprocess.run(cmd + ['--'] + base + list(extra), capture_output=True, text=True, errors='replace')
            return p.returncode, p.stdout + p.stderr
        code, text = film()
        if not R.check(code == 0, f'{engine}: the command runs without a screen and ends well', f'exit code {code}'):
            print('\n'.join('    | ' + x for x in text.splitlines()[-15:]), flush=True)
        R.faults(f'{engine}: no shader is refused', complaints(text))
        size = T.picture_size('4x5', tiny)
        for clip in ('turnaround', 'portrait'):
            tag = f'{clip}_studio_{engine}'
            pngs = sorted(glob.glob(os.path.join(out, 'frames_' + tag, 'f_*.png')))
            R.check(len(pngs) == n, f'{tag}: {n} frames were drawn', len(pngs))
            bad, f = movie_faults(a, os.path.join(out, tag + '.mp4'), size, n, T.FPS, [picture(p)[..., :3] for p in pngs])
            R.faults(f'{tag}.mp4', bad, f'{f.get("codec")}, {f.get("pixels")}, {f.get("size")}, {f.get("frames")} frames, {f.get("fps")} per second')
            R.check(f.get('colour') == (1, 13, 6) and f.get('full_range') is False,
                    f'{tag}.mp4 tells players which colours it holds (Rec.709 primaries, sRGB curve, BT.601 matrix)', f.get('colour'))
        # an interrupted render: one frame missing and, in the longer clip, one cut off
        folder = os.path.join(out, f'frames_turnaround_studio_{engine}')
        name = lambda i: os.path.join(folder, f'f_{i:04d}.png')
        if all(os.path.isfile(name(i)) for i in range(n)):
            was, stamp = [picture(name(i)) for i in range(n)], [os.stat(name(i)).st_mtime_ns for i in range(n)]
            lost = [i for i in (1, 2) if i < n]
            os.remove(name(1))
            if n > 2:
                open(name(2), 'w').close()
            os.remove(os.path.join(out, f'turnaround_studio_{engine}.mp4'))
            code, text = film('--resume')
            R.check(code == 0 and os.path.isfile(os.path.join(out, f'turnaround_studio_{engine}.mp4')),
                    f'{engine}: --resume finishes the job', f'exit code {code}')
            kept = [i for i in range(n) if os.path.isfile(name(i)) and os.stat(name(i)).st_mtime_ns == stamp[i]]
            R.check(kept == [i for i in range(n) if i not in lost],
                    f'{engine}: --resume keeps finished frames and draws only the missing ones', f'kept {kept}')
            drawn = all(os.path.isfile(name(i)) and os.path.getsize(name(i)) for i in lost)
            same = max(np.abs(picture(name(i)) - was[i]).mean() for i in lost) if drawn else 1
            R.check(same < (1e-6 if engine == 'cycles' else .01), f'{engine}: a frame drawn again is the same picture', f'differs by {same:.5f}')
        R.check(digest(src) == mark, f'{engine}: the .blend that was opened is unchanged')
        if engine == 'cycles':
            code, text = film('--play', '--shots', 'eyes', '--light', 'outdoor', '--format', '16x9')
            tag = 'eyes_outdoor_cycles_16x9'
            bad, f = movie_faults(a, os.path.join(out, tag + '.mp4'), T.picture_size('16x9', tiny), n, T.FPS)
            if code:
                bad.append(f'exit code {code}: {text.strip().splitlines()[-1]}')
            R.faults(f'{tag}.mp4, with the character moving (--play)', bad, f.get('size', ''))
            code, text = film('--setup-only', '--save', src)
            R.check(code != 0 and 'must be a new file name' in text and digest(src) == mark,
                    '--save refuses to write over the opened file', f'exit code {code}')
            code, text = film('--light', 'moonlight')
            R.check(code != 0 and 'choose from' in text, 'a wrong option stops with a helpful message', f'exit code {code}')
    run.__doc__ = ('turntable and portrait MP4s through the real command line in '
                   + ('EEVEE Next' if engine == 'eevee' else 'Cycles') + ', reopened and compared')
    return run


for _e in ('cycles', 'eevee'):
    GROUPS['mp4-' + _e] = _mp4(_e)


# ---------------------------------------------------------------------------------------------- 8. selftest

PLANTED_CODE = (
    ("b.inputs['Subsurface'].default_value = .3", 'Subsurface Weight'),
    ("n = t.nodes.new('ShaderNodeBsdfPrincipled')\nn.inputs['Clearcoat'].default_value = 1", 'Coat Weight'),
    ("n = t.nodes.new('ShaderNodeBsdfPrincipled')\nn.inputs['Specular Tint'].default_value = .5", 'is a colour'),
    ("n = t.nodes.new('ShaderNodeBsdfPrincipled')\nn.inputs['Roughnes'].default_value = .5", 'no input called "Roughnes"'),
    ("N.principled(Transmission=1)", 'Transmission Weight'),
    ("t.nodes.new('ShaderNodeMixRGB')", 'ShaderNodeMix'),
    ("t.nodes.new('ShaderNodeTexMusgrave')", 'ShaderNodeTexNoise'),
    ("t.nodes.new('ShaderNodeMath', operation='MULTIPLYY')", 'is not accepted'),
    ("N.m('MULTIPLYY', 1, 2)", 'is not accepted'),
    ("scene.render.engine = 'BLENDER_EEVEE'", 'BLENDER_EEVEE_NEXT'),
    ("scene.eevee.use_bloom = True", '.use_bloom is gone'),
    ("scene.eevee.use_gtao = True", '.use_gtao is outdated'),
    ("mat.blend_method = 'HASHED'", 'surface_render_method'),
    ("mesh.use_auto_smooth = True", 'use_auto_smooth is gone'),
    ("mesh.calc_normals()", 'calc_normals is gone'),
    ("import bgl", 'was removed'),
    ("import bpy\nbpy.ops.object.shade_smooth({'object': o})", 'context override'),
    ("import bpy\nbpy.ops.object.no_such_thing()", 'does not exist'),
    ("import bpy\nbpy.ops.render.render(write_stil=True)", 'has no option called'),
    ("tree.inputs.new('NodeSocketFloat', 'x')", 'interface.new_socket'),
    ("AUTHOR = 'someone@example.com'", 'e-mail'),                   # PRIVATE pattern, planted on purpose
    ("def f(:\n  pass", 'not valid Python'))


@group('selftest')
def check_selftest(a):
    """plants one fault of every kind and proves that the checks above report it"""
    def caught(what, problems, word):
        hit = next((p for p in problems if word in p), None)
        R.check(hit is not None, 'catches ' + what, hit or f'nothing about "{word}" in {problems[:3]}')

    def clean(what, problems):
        R.check(not problems, f'no false alarm on {what}', '; '.join(problems[:3]))

    # source code
    facts = NodeFacts()
    path = os.path.join(a.work, 'planted.py')
    for code, word in PLANTED_CODE:
        with open(path, 'w') as fh:
            fh.write(code + '\n')
        caught(repr(code.splitlines()[-1]), source_faults(path, facts), word)
    with open(path, 'w') as fh:
        fh.write("n = t.nodes.new('ShaderNodeBsdfPrincipled')\nn.inputs['Coat Weight'].default_value = 1\nscene.render.engine = 'CYCLES'\n")
    clean('correct code', source_faults(path, facts))
    facts.close()
    os.remove(path)

    # node graphs
    bpy.ops.wm.read_factory_settings(use_empty=True)
    sc = bpy.context.scene
    me = bpy.data.meshes.new('ball')
    n, V = 24, []
    for i in range(n + 1):
        for j in range(2 * n):
            u, v = math.pi * i / n, math.pi * j / n
            V.append((math.sin(u) * math.cos(v), math.sin(u) * math.sin(v), math.cos(u)))
    me.from_pydata(V, [], [(i * 2 * n + j, (i + 1) * 2 * n + j, (i + 1) * 2 * n + (j + 1) % (2 * n), i * 2 * n + (j + 1) % (2 * n))
                           for i in range(n) for j in range(2 * n)])
    me.polygons.foreach_set('use_smooth', [True] * len(me.polygons))
    me.attributes.new('LDK_there', 'FLOAT', 'POINT')
    ball = bpy.data.objects.new('ball', me)
    sc.collection.objects.link(ball)

    def graph(name='LDK_Test', plant=None, **kw):
        """A small correct material, optionally with one thing broken."""
        mat, N = C.material(name)
        p = N.new('ShaderNodeTexCoord').outputs['Object']
        noise = N.noise(p, 4)
        inp = dict(Base_Color=N.mix(noise, (.02, .02, .02), (.05, .05, .05)), Roughness=N.mixf(noise, .6, .8), Normal=N.bump(noise, .01, .3))
        inp.update({k: v(N) if callable(v) else v for k, v in kw.items()})
        b = N.principled(**inp)
        end = N.output(b.outputs[0])
        if plant:
            plant(N, b, end, noise, mat.node_tree)
        me.materials.clear()
        me.materials.append(mat)
        bpy.context.view_layer.update()
        return tree_faults(mat.node_tree, wearers(mat))
    clean('a correct material', graph())
    links = lambda t: next(l for l in t.links if l.to_socket.name == 'Roughness')
    caught('a wire that is switched off', graph(plant=lambda N, b, e, x, t: setattr(links(t), 'is_muted', True)), 'switched off (muted)')
    caught('a node that is wired to nothing', graph(plant=lambda N, b, e, x, t: N.noise(None, 9)), 'wired to nothing')
    mixer = lambda t: next(n for n in t.nodes if n.bl_idname == 'ShaderNodeMix' and n.data_type == 'RGBA')
    caught('a wire into a socket that is not in use', graph(plant=lambda N, b, e, x, t: t.links.new(x, mixer(t).inputs[2])), 'not in use')
    caught('a colour used as a direction',
           graph(plant=lambda N, b, e, x, t: t.links.new(N.mix(x, (0, 0, 1), (1, 0, 0)), b.inputs['Normal'])), 'not a vector')
    caught('a value used as a shader', graph(plant=lambda N, b, e, x, t: t.links.new(x, e.inputs['Surface'])), 'joins a shader to a value')
    caught('a material without an EEVEE output', graph(plant=lambda N, b, e, x, t: setattr(e, 'target', 'CYCLES')), 'no active output for EEVEE')
    caught('an output with nothing connected', graph(plant=lambda N, b, e, x, t: t.links.remove(e.inputs['Surface'].links[0])), 'is not connected')
    caught('an attribute that the mesh does not have',
           graph(plant=lambda N, b, e, x, t: N.put(b.inputs['Coat Weight'], N.attr('LDK_missing', 'Fac'))), 'LDK_missing')
    clean('an attribute that exists', graph(plant=lambda N, b, e, x, t: N.put(b.inputs['Coat Weight'], N.attr('LDK_there', 'Fac'))))
    caught('a missing node group', graph(plant=lambda N, b, e, x, t: N.put(b.inputs['Coat Weight'], _empty_group(N))), 'node group that is missing')
    caught('a missing picture', graph(plant=lambda N, b, e, x, t: N.put(b.inputs['Coat Weight'], N.new('ShaderNodeTexImage').outputs[1])), 'picture')
    caught('a value that is not a number', graph(IOR=float('nan')), 'not a number')
    graph(Emission_Strength=2.)
    caught('a surface that shines by itself', lit_faults(bpy.data.materials['LDK_Test']), 'glows by itself')

    # numbers that reach the shader, measured
    T._world('LDK_StudioWorld')
    cam = T.camera()

    def measured(name, **kw):
        graph(name, **kw)
        data_settings((48, 48))
        got = [p for x, tapped, per, seen in survey(a, cam, [lambda: aim_at(cam, ball)]) if x == name
               for (kind, _), v in zip(tapped, per) for p in value_faults(name, v, kind)]
        bpy.data.materials.remove(bpy.data.materials[name])
        return got
    clean('believable cloth', measured('LDK_Robe_Test'))
    caught('roughness above 1', measured('LDK_Robe_Test', Roughness=1.6), 'roughness leaves 0..1')
    caught('cloth as shiny as plastic', measured('LDK_Robe_Test', Roughness=.15), 'the range of real cloth')
    caught('a robe that is far too bright', measured('LDK_Robe_Test', Base_Color=(.75, .74, .72)), 'the range of real cloth')
    caught('a colour below zero', measured('LDK_Robe_Test', Base_Color=lambda N: N.v('SUBTRACT', (.1, .1, .1), (.3, 0, 0))), 'below zero')
    caught('a colour brighter than snow', measured('LDK_Other', Base_Color=(1.4, 1.4, 1.4)), 'more light than it receives')
    caught('an impossible IOR', measured('LDK_Skin_Test', IOR=3.4, Base_Color=(.3, .2, .15)), 'outside 1 to 2.5')
    caught('metallic cloth', measured('LDK_Wraps_Test', Metallic=1.), 'cloth is metallic')

    v = me.attributes['LDK_there'].data[3]
    v.value = float('inf')
    caught('an attribute with a broken number', mesh_faults(ball), 'not numbers')
    v.value = 0
    clean('a sound mesh', mesh_faults(ball))
    caught('a shader that Cycles refuses', complaints('Cycles: out of SVM stack space, shader "LDK_Test" too big.'), 'too big')

    # pictures
    x = np.full((40, 32, 3), .05, np.float32)
    x[10:30, 8:24] = .4
    face, robe = np.zeros((40, 32), bool), np.zeros((40, 32), bool)
    face[12:20, 10:20], robe[31:39] = True, True
    view = lambda y: np.clip(y, 0, 1) ** (1 / 2.2)
    clean('a normal picture', picture_faults(x, view(x), dict(face=face, robe=robe))[0])
    caught('a black picture', picture_faults(x * 0, x * 0)[0], 'black')
    caught('a burnt-out picture', picture_faults(x * 50, view(x * 50))[0], 'burnt out')
    y = x.copy()
    y[5:9, 5:9] = (1, 0, 1)
    caught('a failed (magenta) shader', picture_faults(y, view(y))[0], 'magenta')
    y = x.copy()
    y[3, 3] = np.nan
    caught('a pixel that is not a number', picture_faults(y, view(x))[0], 'not numbers')
    eye = np.full((60, 60, 3), .15)
    caught('eyes without a catchlight', catch_faults(eye, {'left eye': (30, 30)}, 20)[0], 'no clear catchlight')
    eye[36:41, 22:27] = .9
    clean('eyes with a catchlight', catch_faults(eye, {'left eye': (30, 30)}, 20)[0])
    caught('a grey robe', picture_faults(x, np.where(robe[..., None], .6, view(x)), dict(face=face, robe=robe))[0], 'the robe is at')

    # cameras and the character
    ch = dressed(a)
    s = T.subject(ch)
    cam = T.camera()
    rig = T._empty('LDK_LightRig', (0, 0, 0))
    T.configure('cycles', T.QUALITY['draft'], (200, 250), 1, 'cpu')
    marks, scale = head_marks(ch)
    tree, _, P = world_tree([ch.body] + ch.garments)
    T.pose_camera(cam, rig, s, 'portrait', .5)
    clean('the real portrait camera', face_faults(cam, marks, scale, tree)[0])
    away = cam.matrix_world.to_3x3()
    cam.location += away @ Vector((.25 * scale, 0, 0))
    caught('a camera moved off the face', face_faults(cam, marks, scale, tree)[0], 'not safely inside')
    T.pose_camera(cam, rig, s, 'portrait', .5)
    cam.data.dof.focus_distance += .15 * scale
    caught('focus behind the head', face_faults(cam, marks, scale, tree)[0], 'out of focus')
    T.pose_camera(cam, rig, s, 'portrait', .5)
    eye = Vector((marks['left eye'] + marks['right eye']) / 2)
    T._look(cam, eye - s['fwd'] * .9 * scale, eye)
    caught('a view of the eyes blocked by the hood', face_faults(cam, marks, scale, tree)[0], 'covers the')
    T._look(cam, eye + s['fwd'] * .06 * scale, eye)
    caught('a camera inside the face', face_faults(cam, marks, scale, tree)[0], 'cm from the figure')
    T.pose_camera(cam, rig, s, 'turnaround', .1)
    clean('the real turntable camera', turntable_faults(cam, P)[0])
    cam.data.lens = 120
    caught('a turntable that cuts off the feet', turntable_faults(cam, P)[0], 'touches or leaves')
    before = C.fingerprint(ch)
    v = ch.body.data.vertices[123]
    old = v.co.copy()
    v.co.x += .0005
    caught('a body point moved by half a millimetre', C.compare(before, C.fingerprint(ch)), 'shape:')
    v.co = old
    clean('an unchanged body', C.compare(before, C.fingerprint(ch)))
    kinds = dict(images=(4, 4), curves=('CURVE',), lights=('POINT',), textures=('CLOUDS',), objects=(None,), lightprobes=('SPHERE',))
    simple = ('actions', 'armatures', 'cameras', 'collections', 'hair_curves', 'lattices', 'linestyles', 'masks', 'materials', 'meshes',
              'metaballs', 'palettes', 'particles', 'scenes', 'speakers', 'texts', 'volumes', 'worlds')
    trees = [('node_groups', (k,)) for k in ('ShaderNodeTree', 'CompositorNodeTree', 'GeometryNodeTree', 'TextureNodeTree')]
    planted = list(kinds.items()) + [(k, ()) for k in simple] + trees
    for i, (kind, args) in enumerate(planted):
        for name in (f'LDK_Leftover{i}', f'Mine{i}'):
            getattr(bpy.data, kind).new(name, *args)
    seen = {d.name for _, d in C.made_by_kit()}
    R.check(all(f'LDK_Leftover{i}' in seen for i in range(len(planted))), f'catches leftovers of {len(planted)} different types')
    C.revert()
    lost = [kind for i, (kind, _) in enumerate(planted) if f'Mine{i}' not in getattr(bpy.data, kind)]
    R.check(not C.made_by_kit() and not lost, 'revert removes them all, and nothing of yours', ', '.join(lost))

    # the validator itself: a group that stops half way must never count as passed
    if bpy.app.binary_path:
        b = argparse.Namespace(**{**vars(a), 'limit': .05, 'work': tempfile.mkdtemp(dir=a.work)})
        with contextlib.redirect_stdout(io.StringIO()):
            got = run_child('api', b, True)
        R.check([r['status'] for r in got['results']] == ['fail'], 'catches a group that stops half way', got['results'][0]['detail'])

    # videos
    folder = os.path.join(a.work, 'planted')
    os.makedirs(folder, exist_ok=True)

    def write(kind):
        for i in range(4):
            y = np.ones((40, 32, 4), np.float32)
            wave = .3 + .2 * np.roll(np.sin(np.arange(32) / 5), 0 if kind == 'still' else 3 * i)
            y[..., :3] = 0 if kind == 'black' and i == 2 else wave[None, :, None]
            im = bpy.data.images.new('frame', 32, 40)
            im.pixels.foreach_set(y.ravel())
            im.filepath_raw, im.file_format = os.path.join(folder, f'f_{i:04d}.png'), 'PNG'
            im.save()
            bpy.data.images.remove(im)
        out = os.path.join(a.work, 'planted.mp4')
        T.encode(folder, out)
        return out
    clip = write('good')
    drawn = [picture(p)[..., :3] for p in sorted(glob.glob(os.path.join(folder, 'f_*.png')))]
    clean('a good video', movie_faults(a, clip, (32, 40), 4, T.FPS, drawn)[0])
    caught('a wrong frame count', movie_faults(a, clip, (32, 40), 5, T.FPS)[0], 'number of frames')
    caught('a wrong frame rate', movie_faults(a, clip, (32, 40), 4, 24)[0], 'frame rate')
    caught('shifted colours', movie_faults(a, clip, (32, 40), 4, T.FPS, [d * .7 for d in drawn])[0], 'other colours')
    whole = open(clip, 'rb').read()
    with open(clip, 'wb') as fh:
        fh.write(whole[:len(whole) * 2 // 3])
    caught('a cut-off video', movie_faults(a, clip, (32, 40), 4, T.FPS)[0], 'cut off')
    caught('a black frame in a video', movie_faults(a, write('black'), (32, 40), 4, T.FPS)[0], 'a frame is black')
    caught('a video that does not move', movie_faults(a, write('still'), (32, 40), 4, T.FPS)[0], 'the same picture')


def _empty_group(N):
    """A group node whose graph has been deleted, with one output to wire."""
    g = bpy.data.node_groups.new('validate_gone', 'ShaderNodeTree')
    g.interface.new_socket('x', in_out='OUTPUT', socket_type='NodeSocketFloat')
    n = N.new('ShaderNodeGroup')
    n.node_tree = g
    N.t.links.new(n.outputs[0], next(b for b in N.t.nodes if b.type == 'BSDF_PRINCIPLED').inputs['Coat Weight'])
    n.node_tree = None
    return None


# ---------------------------------------------------------------------------------------------- running the groups

def run_here(name, a):
    """Run one group in this Blender. Returns its results."""
    print(f'\n== {name}: {GROUPS[name].__doc__}', flush=True)
    del R[:]
    t0 = time.time()
    try:
        if BROKEN and name != 'api':
            R.check(False, 'the kit can be loaded', BROKEN)
        else:
            GROUPS[name](a)
    except (Exception, SystemExit) as e:
        traceback.print_exc()
        R.check(False, f'{name} ran to the end', f'{type(e).__name__}: {e}')
    if not R:
        R.check(False, f'{name} checked something')
    return dict(seconds=round(time.time() - t0, 1), results=list(R))


def run_child(name, a, quiet):
    """Run one group in its own Blender, so that a crash cannot hide the other results."""
    note = os.path.join(a.work, name + '.json')
    if os.path.isfile(note):                                        # never mistake old results for new ones
        os.remove(note)
    cmd = [bpy.app.binary_path, '-b', '--factory-startup', '-P', os.path.join(HERE, 'validate.py'), '--', name, '--child', note, '--work', a.work]
    for k in ('file', 'armature', 'body'):
        if getattr(a, k):
            cmd += ['--' + k, getattr(a, k)]
    t0, tail, show, grumble, late = time.time(), [], [], [], []
    p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, errors='replace', start_new_session=True)

    def stop():
        late.append(True)
        try:
            os.killpg(p.pid, 9)                                     # with every Blender that it has started itself
        except (AttributeError, OSError):
            p.kill()
    watch = threading.Timer(a.limit, stop)
    watch.start()
    for line in p.stdout:
        tail = (tail + [line.rstrip()])[-25:]
        if name.startswith('render'):                               # other groups wire extra outputs into the materials
            grumble += complaints(line)
        if line.startswith(tuple(LINE.values()) + ('== ',)):
            show.append(line.rstrip())
            if not quiet:
                print(line.rstrip(), flush=True)
    p.wait()
    watch.cancel()
    if quiet:
        print('\n' + '\n'.join(show), flush=True)
    if os.path.isfile(note):
        out = json.load(open(note))
        if grumble:
            own = Results()
            own.faults(f'{name}: no shader is refused', grumble)
            out['results'] += own
        return out
    print('\n'.join('    | ' + x for x in tail), flush=True)
    own = Results()
    own.check(False, f'{name} ran to the end', f'stopped after {time.time() - t0:.0f} s: longer than --limit {a.limit:.0f}' if late else
              f'Blender stopped with code {p.returncode} after {time.time() - t0:.0f} s')
    return dict(seconds=round(time.time() - t0, 1), results=list(own))


OWN_BODY = ['look-' + k for k in ('merged', 'separate', 'noeyes', 'nohood')]


def chosen(words):
    out = []
    for w in words or GROUPS:
        hit = [g for g in GROUPS if re.fullmatch(re.escape(w) + r'(-.*|\d+)?', g)]
        if not hit:
            raise SystemExit(f'[validate] no group called {w!r}. Groups: ' + ', '.join(GROUPS))
        out += [g for g in hit if g not in out]
    return out


def main():
    p = argparse.ArgumentParser(prog='validate', description='Automatic checks for the look-dev kit.')
    p.add_argument('groups', nargs='*', help='which groups (default: all)')
    p.add_argument('--file', help='check on this .blend instead of the built-in test body; it is only read')
    p.add_argument('--armature')
    p.add_argument('--body')
    p.add_argument('--jobs', type=int, default=1, help='how many groups to run at the same time')
    p.add_argument('--report', help='write all results to this .json file')
    p.add_argument('--limit', type=float, default=1800, help='stop a group that takes longer than this many seconds')
    p.add_argument('--list', action='store_true', help='show the groups and stop')
    p.add_argument('--child', help=argparse.SUPPRESS)
    p.add_argument('--work', help=argparse.SUPPRESS)
    a = p.parse_args(sys.argv[sys.argv.index('--') + 1:] if '--' in sys.argv else [])
    if a.list:
        for g, f in GROUPS.items():
            print(f'{g:22} {f.__doc__}')
        return 0
    if a.file:
        a.file = os.path.abspath(a.file)
        if not os.path.isfile(a.file):
            raise SystemExit(f'[validate] file not found: {a.file}')
    names = chosen(a.groups)
    if a.file and not a.groups:
        own = [g for g in names if g in OWN_BODY]
        names = [g for g in names if g not in OWN_BODY]
        print('[validate] left out with --file, because they build their own test bodies:', ', '.join(own), flush=True)
    if a.child:
        out = run_here(names[0], a)
        with open(a.child + '.part', 'w') as fh:
            json.dump(out, fh)
        os.replace(a.child + '.part', a.child)
        return 0
    mark = hashlib.sha256(open(a.file, 'rb').read()).hexdigest() if a.file else None
    mine = a.work is None
    a.work = a.work or tempfile.mkdtemp(prefix='lookdev_check_')
    os.makedirs(a.work, exist_ok=True)
    t0, done = time.time(), {}
    try:
        if not bpy.app.binary_path:                                 # Blender as a Python module: no second copy to start
            for g in names:
                done[g] = run_here(g, a)
        elif a.jobs <= 1:
            for g in names:
                done[g] = run_child(g, a, False)
        else:
            todo, lock = list(names), threading.Lock()

            def work():
                while True:
                    with lock:
                        if not todo:
                            return
                        g = todo.pop(0)
                    done[g] = run_child(g, a, True)
            crew = [threading.Thread(target=work) for _ in range(a.jobs)]
            [t.start() for t in crew]
            [t.join() for t in crew]
    finally:
        if mine:
            shutil.rmtree(a.work, ignore_errors=True)
    if a.file:
        del R[:]
        R.check(hashlib.sha256(open(a.file, 'rb').read()).hexdigest() == mark, 'the character file on disk was not changed')
        done['file'] = dict(seconds=0, results=list(R))
    count = lambda rows, s: sum(r['status'] == s for r in rows)
    print(f'\n{"group":22}{"ok":>6}{"failed":>8}{"skipped":>9}{"seconds":>9}')
    for g in [g for g in list(names) + ['file'] if g in done]:
        rows = done[g]['results']
        print(f'{g:22}{count(rows, "ok"):>6}{count(rows, "fail"):>8}{count(rows, "skip"):>9}{done[g]["seconds"]:>9.0f}')
    rows = [dict(r, group=g) for g in done for r in done[g]['results']]
    failed, skipped = [r for r in rows if r['status'] == 'fail'], [r for r in rows if r['status'] == 'skip']
    for title, some in (('SKIPPED (not checked on this computer):', skipped), ('FAILED:', failed)):
        if some:
            print('\n' + title)
            if len(some) > 30:
                print(f'  the first 30 of {len(some)}; all of them are in the lines above')
            for r in some[:30]:
                print(f'  {r["group"]}: {r["what"]}' + (f' ({r["detail"]})' if r['detail'] else ''))
    good = count(rows, 'ok')
    title = f'{len(failed)} CHECKS FAILED' if failed else 'ALL CHECKS THAT CAN RUN HERE PASSED' if skipped else 'ALL CHECKS PASSED'
    print(f'\n{title}: {good} ok, {len(failed)} failed, '
          f'{len(skipped)} skipped, {time.time() - t0:.0f} s, Blender {bpy.app.version_string}', flush=True)
    if a.report:
        with open(a.report, 'w') as fh:
            json.dump(dict(blender=bpy.app.version_string, subject=os.path.basename(a.file) if a.file else 'built-in test body',
                           passed=not failed, ok=good, failed=len(failed), skipped=len(skipped), groups=done), fh, indent=1)
    return 1 if failed else 0


if __name__ == '__main__':
    try:
        code = main()
    except SystemExit as e:                                         # wrong options: argparse has already explained
        print(e.code if isinstance(e.code, str) else '', flush=True)
        code = 2 if e.code else 0
    sys.stdout.flush()
    if code:
        os._exit(code)
