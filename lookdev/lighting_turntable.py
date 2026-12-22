"""Cinematic light rigs, cameras and the turnaround / portrait renderer for Athlete V68 (Blender 4.3.2).

One command does everything (applies the look if the file does not have it yet, lights it, renders MP4s):
    blender -b V68.blend -P lookdev/lighting_turntable.py -- --out renders

Useful options (after the `--`):
    --light studio|outdoor     softbox studio with double rim, or low sun on a dusty plain
    --engine cycles|eevee      best quality, or fast
    --quality draft|good|final
    --format 4x5|16x9|9x16|1x1 picture shape; the framing is solved again for each
    --shots turnaround,portrait,eyes    which clips
    --stills                   one PNG per main view instead of video
    --action NAME --frame N    pose to hold (default: an idle action if there is one); --play lets it move
    --no-grade                 leave out the film finish (bloom, vignette, grain)
    --setup-only               just build the lights and camera (what pressing Run in the Text Editor does)

Frames are written as PNG first, then joined into an MP4 by Blender itself. If a render is interrupted, run the same
command again with --resume: finished frames are kept. The .blend that was opened is never saved over, and your own
compositor nodes are never touched: the film finish is applied to the finished frames, outside your scene.
"""
import argparse
import glob
import json
import math
import os
import re
import struct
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
SIZE = 12 / 11                                                      # V68's armature scale: a 1.95 m figure
FORMATS = {'4x5': (4, 5), '16x9': (16, 9), '9x16': (9, 16), '1x1': (1, 1)}
SHOTS = ('turnaround', 'portrait', 'eyes')
# size: picture height (width for 9x16). cycles / eevee: samples. noise: where Cycles may stop early.
# rays, steps: EEVEE soft shadows. trace: EEVEE reflections at 1/n resolution. gi: EEVEE bounce-light quality.
QUALITY = {'draft': dict(size=720, cycles=24, eevee=16, seconds=(4, 3, 2), noise=.03, rays=1, steps=6, trace='2', gi=.25),
           'good': dict(size=1080, cycles=96, eevee=48, seconds=(8, 6, 4), noise=.012, rays=2, steps=8, trace='2', gi=.4),
           'final': dict(size=1440, cycles=256, eevee=96, seconds=(10, 8, 5), noise=.006, rays=3, steps=12, trace='1', gi=.6)}
STILL_ANGLES = {'front': 0, 'three_quarter': 35, 'side': 90, 'back': 180, 'back_three_quarter': 215}
FACE_PARTS = re.compile(r'(?!.*(Strap|Belt|Buckle|Wraps|Fray|Set_))' + C.PREFIX)        # never "in the way" of an eye


# ---------------------------------------------------------------------------------------------- where the character is

def _posed(o, dg):
    e = o.evaluated_get(dg)
    me = e.to_mesh()
    co = np.empty(len(me.vertices) * 3, np.float32)
    me.vertices.foreach_get('co', co)
    m = np.array(e.matrix_world)
    e.to_mesh_clear()
    return co.reshape(-1, 3) @ m[:3, :3].T + m[:3, 3]


def _points(ch, dg):
    """World positions of everything that is worn or skinned, in the current pose."""
    own = [o for o in bpy.data.objects if o.name.startswith(C.PREFIX) and o.type == 'MESH' and '_Set_' not in o.name
           and o.name in bpy.context.view_layer.objects]
    return np.concatenate([_posed(o, dg) for o in [ch.body] + ch.garments + own])


def _head(ch, dg):
    """The matrix that carries the head from its rest place in the armature to where it is now in the world."""
    arm = ch.arm.evaluated_get(dg)
    return arm.matrix_world @ arm.pose.bones['Head'].matrix @ ch.arm.data.bones['Head'].matrix_local.inverted()


def _head_points(ch, dg):
    """Skin and hood: every point that moves with the head bone. A hand held near the face does not count."""
    out = []
    for o in [ch.body] + ch.garments:
        if 'head:' + o.name not in ch._cache:
            g = o.vertex_groups.get('Head')
            ch._cache['head:' + o.name] = np.array(
                [v.index for v in o.data.vertices if any(x.group == g.index and x.weight > .5 for x in v.groups)] if g else [], int)
        ids, P = ch._cache['head:' + o.name], _posed(o, dg)
        out.append(P[ids[ids < len(P)]])
    return np.concatenate(out)


def _outline(P, axis):
    """The farthest point in every 4-degree sector and height slice: enough to frame the figure from any side."""
    d = P[:, :2] - axis[:2]
    z = P[:, 2] - P[:, 2].min()
    key = (np.arctan2(d[:, 0], -d[:, 1]) / (2 * np.pi) % 1 * 89.99).astype(int) * 160 + (z / max(np.ptp(z), 1e-6) * 159).astype(int)
    order = np.lexsort((np.hypot(d[:, 0], d[:, 1]), key))
    last = np.r_[np.where(np.diff(key[order]))[0], len(order) - 1]
    return P[order[last]]


def subject(ch, frames=()):
    """World-space framing data for the current frame: whole figure and head. `frames` widens the figure's outline to
    everything it reaches during those frames, so a moving character stays inside a turntable shot."""
    sc = bpy.context.scene
    now, more = sc.frame_current, []
    for f in frames:
        sc.frame_set(int(f))
        more.append(_points(ch, bpy.context.evaluated_depsgraph_get()))
    if len(frames):
        sc.frame_set(now)
    dg = bpy.context.evaluated_depsgraph_get()
    P = _points(ch, dg)
    turn = _head(ch, dg)
    L = C.landmarks(ch)
    world = lambda p: turn @ Vector(p)
    eye, k = L['eye'], turn.to_scale()[0]
    face = world((0, eye[1] - .012, eye[2] - .022))
    fwd = (turn.to_3x3() @ Vector((0, -1, 0))).normalized()
    lo, hi = P.min(0), P.max(0)
    mid = np.median(P, 0)
    rad = float(np.quantile(np.hypot(P[:, 0] - mid[0], P[:, 1] - mid[1]), .999))
    crown, chin = world((0, L['skull'][1], L['crown'])), world(L['chin'])
    near = _head_points(ch, dg)
    s = dict(front=_yaw(ch.arm.matrix_world.to_3x3() @ Vector((0, -1, 0))), floor=float(lo[2]), height=float(hi[2] - lo[2]),
             centre=Vector((mid[0], mid[1], (lo[2] + hi[2]) / 2)),
             radius=rad, face=face, fwd=fwd, scale=k,
             eye_l=world((eye[0], eye[1] - .014, eye[2])), eye_r=world((-eye[0], eye[1] - .014, eye[2])),
             outline=_outline(np.concatenate([P] + more), mid), crown=crown, chin=chin,
             head_h=(L['crown'] - L['chin'][2]) * k,
             near_head=near[near[:, 2] > (chin.z + face.z) / 2], feet=P[P[:, 2] < lo[2] + .05 * k])
    s['arc'] = _clear_arc(s, dg)
    return s


def follow(ch, s, frames, soft=12):
    """Framing data for every frame of a close-up of a moving character. Camera and lights follow the head the way an
    operator does: smoothly, without copying each step, while the focus stays on the real eye. The picture width and the
    arc of the move are solved once for the whole clip, so nothing jumps."""
    sc, now = bpy.context.scene, bpy.context.scene.frame_current
    every, turn, arcs = sorted(set(frames)), {}, []
    start = np.array(_head(ch, bpy.context.evaluated_depsgraph_get()).inverted())
    for i, f in enumerate(every):
        sc.frame_set(f)
        turn[f] = np.array(_head(ch, bpy.context.evaluated_depsgraph_get())) @ start
        if i % max(1, len(every) // 5) == 0:
            arcs.append(subject(ch)['arc'])
    sc.frame_set(now)
    move = np.array([turn[f] for f in frames])
    carry = lambda p: move[:, :3, :3] @ np.array(p) + move[:, :3, 3]
    eyes = carry(s['eye_l']), carry(s['eye_r'])
    w = np.hanning(2 * soft + 3)[1:-1]
    ease = lambda v: np.stack([np.convolve(np.pad(c, soft, 'edge'), w / w.sum(), 'valid') for c in v.T], 1)
    mid, fwd = ease((eyes[0] + eyes[1]) / 2), ease(move[:, :3, :3] @ np.array(s['fwd']))
    fwd /= np.linalg.norm(fwd, axis=1, keepdims=True)
    mid0, arc = np.array((s['eye_l'] + s['eye_r']) / 2), (max(x[0] for x in arcs), min(x[1] for x in arcs))
    out = []
    for i in range(len(frames)):
        a = _yaw(Vector(fwd[i])) - _yaw(s['fwd'])
        flat = np.array(((math.cos(a), -math.sin(a), 0), (math.sin(a), math.cos(a), 0), (0, 0, 1)))
        put = lambda p: Vector(mid[i] + flat @ (np.array(p) - mid0))
        out.append(dict(s, fwd=Vector(fwd[i]), arc=arc, near_head=(s['near_head'] - mid0) @ flat.T + mid[i],
                        sharp=(Vector(eyes[0][i]), Vector(eyes[1][i])), **{k: put(s[k]) for k in ('face', 'eye_l', 'eye_r', 'crown', 'chin')}))
    return out


def sees(dg, at, eye):
    """True when nothing but the kit's own lashes, brows and hair stands between a camera position and an eye."""
    sc, d = bpy.context.scene, Vector(eye) - Vector(at)
    far, d = d.length - .006, d.normalized()
    p, left = Vector(at), far
    for _ in range(12):
        hit, q, _, _, o, _ = sc.ray_cast(dg, p, d, distance=max(left, 0))
        if not hit:
            return True
        if not FACE_PARTS.match(o.name):
            return False
        left -= (q - p).length + .0005
        p = q + d * .0005
    return True


def _clear_arc(s, dg, want=(-30, 28)):
    """How far the portrait camera may swing to each side (degrees from the face) before the hood covers an eye."""
    yaw = _yaw(s['fwd'])
    d = 1.35 * s['scale'] / SIZE

    def ok(a):
        at = s['face'] + Vector((math.sin(yaw + math.radians(a)), -math.cos(yaw + math.radians(a)), -.02)) * d
        return sees(dg, at, s['eye_l']) and sees(dg, at, s['eye_r'])
    if not ok(0):
        return want                                                 # eyes closed or covered: nothing to solve
    out = []
    for side in want:
        a = 0
        while abs(a) < abs(side) and ok(a + math.copysign(2, side)):
            a += math.copysign(2, side)
        out.append(side if abs(a) >= abs(side) else a - math.copysign(min(3, abs(a)), side))
    return tuple(out)


# ---------------------------------------------------------------------------------------------- light building blocks

def _empty(name, at):
    C.remove(name)
    o = bpy.data.objects.new(name, None)
    o.empty_display_size = .3
    o.location = at
    C.collection().objects.link(o)
    return o


def _softbox(li, core, edge):
    """Cycles: the panel is brightest in the middle and falls to `edge` at its rim, like a real softbox with one lamp
    behind the cloth. The average stays 1, so EEVEE (which has flat panels) gets the same exposure."""
    disk = li.shape in ('DISK', 'ELLIPSE')
    g = np.linspace(-1, 1, 201)
    x, y = np.meshgrid(g, g)
    r = np.hypot(x, y) if disk else (x ** 4 + y ** 4) ** .25
    t = np.clip((r - core) / (1 - core), 0, 1)
    f = edge + (1 - edge) * (1 - t * t * (3 - 2 * t))
    mean = f[r <= 1].mean() if disk else f.mean()
    li.use_nodes = True
    li.node_tree.nodes.clear()
    N = C.Nodes(li.node_tree)
    u, v, _ = N.sep(N.v('SUBTRACT', N.v('SCALE', N.new('ShaderNodeNewGeometry').outputs['Parametric'], scale=2), 1))
    u2, v2 = N.mul(u, u), N.mul(v, v)
    r = N.m('SQRT', N.add(u2, v2)) if disk else N.m('POWER', N.add(N.mul(u2, u2), N.mul(v2, v2)), .25)
    em = N.new('ShaderNodeEmission')
    N.put(em.inputs['Strength'], N.mul(N.mixf(N.smooth(r, core, 1), 1, edge), 1 / mean))
    N.t.links.new(em.outputs[0], N.new('ShaderNodeOutputLight').inputs[0])


def _engine_power(li):
    """A honeycomb grid (`spread`) concentrates a panel's light in Cycles. EEVEE has no grids: give it the brightness that
    the grid produces where the figure stands, about 11 degrees around the panel's axis."""
    if 'ldk_power' in li:
        half, boost = li.spread / 2 if li.type == 'AREA' else math.pi / 2, 1
        if half < math.radians(89):
            boost = (math.tan(half) - .2) / (math.tan(half) - half)
        li.energy = li['ldk_power'] * (boost if bpy.context.scene.render.engine == 'BLENDER_EEVEE_NEXT' else 1)


def _light(name, kind, power, colour, parent, at, target, box=None, grid=None, **props):
    """One light. box=(core, edge): softbox falloff. grid: honeycomb angle in degrees (keeps light off the backdrop)."""
    C.remove(name)
    li = bpy.data.lights.new(name, kind)
    li.color, li['ldk_power'] = colour, power
    for k, v in props.items():
        setattr(li, k, v)
    if kind == 'AREA':
        li.spread = math.radians(grid or 180)
        if box:
            _softbox(li, *box)
    li.use_shadow_jitter, li.shadow_maximum_resolution = True, .0005            # EEVEE: true soft shadows from the panel's size
    li.energy = power
    _engine_power(li)
    o = bpy.data.objects.new(name, li)
    C.collection().objects.link(o)
    o.parent = parent
    o.location = at
    o.rotation_euler = (Vector(target) - Vector(at)).to_track_quat('-Z', 'Y').to_euler()
    return o


def _link(name, lights, things, state):
    """Light linking, which both engines have since 4.3. EXCLUDE keeps lights off some things, as a grip would with
    flags; INCLUDE makes them reach nothing else."""
    if not things:
        return
    c = bpy.data.collections.get(C.PREFIX + name) or bpy.data.collections.new(C.PREFIX + name)
    for o in things:
        if o.name not in c.objects:
            c.objects.link(o)
    for item in c.collection_objects:
        item.light_linking.link_state = state
    for o in lights:
        o.light_linking.receiver_collection = c


def _eyes():
    return [o for o in bpy.data.objects if re.match(C.PREFIX + r'(Eye|Tear|Cornea|Iris|Menisc|Wet|Caruncle)', o.name) and o.type == 'MESH']


def _catchlight(o, whole_face):
    """Make a panel that exists only as a reflection in the eyes: it does not brighten the whites or the skin. When the
    file has eyes of its own, that the kit did not build, it becomes a gentle light for the whole face instead."""
    if _eyes():
        _link('LinkCatchlight', [o], _eyes(), 'INCLUDE')
        o.visible_diffuse, o.data.diffuse_factor = False, 0         # the first is read by Cycles, the second by EEVEE
    else:
        o.data['ldk_power'] = whole_face
        _engine_power(o.data)


def _polar(az, el, dist):
    """az: degrees, 0 = in front of the character (camera side), + = toward the character's left. el: degrees up."""
    a, e = math.radians(az), math.radians(el)
    return Vector((math.sin(a) * math.cos(e), -math.cos(a) * math.cos(e), math.sin(e))) * dist


def _world(name):
    C.remember_scene()
    w = bpy.data.worlds.get(name) or bpy.data.worlds.new(name)
    w.use_nodes = True
    w.node_tree.nodes.clear()
    bpy.context.scene.world = w
    return w, C.Nodes(w.node_tree)


def _set_mesh(name, V, F, mat, parent=None, at=(0, 0, 0), smooth=True, camera_only=False):
    """A piece of the set. camera_only: seen by the camera but casts no shadow and lights nothing."""
    name = C.PREFIX + 'Set_' + name
    C.remove(name)
    me = bpy.data.meshes.new(name)
    me.from_pydata(np.asarray(V, float).tolist(), [], [list(map(int, f)) for f in F])
    me.polygons.foreach_set('use_smooth', np.full(len(me.polygons), smooth))
    me.materials.append(mat)
    o = bpy.data.objects.new(name, me)
    C.collection().objects.link(o)
    o.parent, o.location = parent, at
    if camera_only:
        o.visible_shadow = o.visible_diffuse = o.visible_glossy = o.visible_transmission = o.visible_volume_scatter = False
    return o


def clear_rig():
    for o in [o for o in bpy.data.objects if o.name.startswith(C.PREFIX + 'Light') or o.name.startswith(C.PREFIX + 'Set')]:
        C.remove(o.name)


# ---------------------------------------------------------------------------------------------- studio

def studio(s, face=False):
    """Large soft key, very low fill with a black flag beside it, two strip rims, a low kicker, a hair light and a soft
    eye card, on a dark sweep with a pool of light behind. The whole set hangs on LDK_LightRig, so it turns with the
    camera: the character appears to turn on a table."""
    clear_rig()
    h = s['scale'] / SIZE                                           # light distances and powers follow the figure's size
    rig = _empty(C.PREFIX + 'LightRig', (s['centre'].x, s['centre'].y, s['floor']))
    rig.rotation_euler = (0, 0, _yaw(s['fwd']) if face else s['front'])
    top = (s['face'].z - s['floor']) if face else 1.78 * h
    chest, head = (0, 0, 1.30 * h), (0, 0, top)
    k = h * h
    at = lambda az, el, d, base: Vector(base) + _polar(az, el, d * h)
    P = C.PREFIX + 'Light_'
    tilt = math.degrees(math.asin(max(-.5, min(.5, s['fwd'].z))))   # a lowered head needs lower eye lights
    if face:
        _light(P + 'Key', 'AREA', 45 * k, (1, .915, .82), rig, at(-42, 28, 1.75, head), head, box=(.25, .30), grid=120,
               shape='RECTANGLE', size=.80 * h, size_y=1.05 * h)
        fill = _light(P + 'Fill', 'AREA', 14 * k, (.72, .84, 1), rig, at(40, 2, 2.2, head), head, box=(.1, .2), shape='DISK',
                      size=1.4 * h)
    else:                                                           # gridded and aimed at the head: falls off down the robe
        _light(P + 'Key', 'AREA', 42 * k, (1, .915, .82), rig, at(-42, 33, 2.7, chest), (0, 0, 1.74 * h), box=(.25, .30), grid=80,
               shape='RECTANGLE', size=1.05 * h, size_y=1.45 * h)
        fill = _light(P + 'Fill', 'AREA', 27 * k, (.72, .84, 1), rig, at(44, 6, 3.4, chest), chest, box=(.1, .2), shape='DISK',
                      size=2.0 * h)
    # Eyes: the lids hide the key's reflection, so a small panel near the lens draws one clean catchlight. It is linked to
    # the eyes only and leaves the skin alone. A wide dim card below gives the soft second one and lifts the chin a little.
    catch = _light(P + 'Eye', 'AREA', 5.5 * k, (1, .97, .93), rig, at(-23, 12 + tilt, 1.6, head), head, box=(.6, .5), shape='RECTANGLE',
                   size=.32 * h, size_y=.40 * h)
    _light(P + 'EyeCard', 'AREA', 2.4 * k, (.90, .95, 1), rig, at(18, -24 + tilt, 1.4, head), head, box=(.0, .05), shape='RECTANGLE',
           size=1.3 * h, size_y=.55 * h)
    # Rims draw a thin bright line along hood, shoulders and skirt. For the whole figure they hang higher, farther behind and
    # behind tighter grids, or they would burn a patch into the waist and make the boots the brightest thing in the picture.
    aim, low = (0, 0, (1.45 if face else 1.42) * h), (0, 0, (1.45 if face else 1.05) * h)
    grid, tall = (100, 1.9 * h) if face else (60, 1.5 * h)
    rims = [_light(P + 'RimL', 'AREA', (80 if face else 74) * k, (.70, .84, 1), rig, at(150 if face else 163, 10, 2.6, aim), aim,
                   box=(.5, .4), grid=grid, shape='RECTANGLE', size=.30 * h, size_y=tall),
            _light(P + 'RimR', 'AREA', (54 if face else 50) * k, (1, .85, .68), rig, at(-146 if face else -159, 8, 2.6, aim), aim,
                   box=(.5, .4), grid=grid, shape='RECTANGLE', size=.26 * h, size_y=tall),
            _light(P + 'Kicker', 'AREA', (4 if face else 9) * k, (.78, .88, 1), rig, at(108, -2, 2.1, low), low, box=(.4, .3), grid=80,
                   shape='RECTANGLE', size=.22 * h, size_y=1.5 * h)]
    _light(P + 'Hair', 'AREA', (4.4 if face else 5) * k, (.90, .95, 1), rig, at(172, 68, 1.7, head), head, box=(.3, .3), grid=70,
           shape='DISK', size=.55 * h)
    back = _empty(C.PREFIX + 'LightBack', (0, 0, 0))                # backdrop, floor and their lights always face the lens
    back.parent = rig
    glow = _light(P + 'Backdrop', 'SPOT', (560 if face else 640) * k, (.66, .77, .95), back,
                  ((.25 if face else 0) * h, 2.6 * h, (1.25 if face else .75) * h),
                  ((.30 if face else 0) * h, 5.2 * h, (1.50 if face else 1.05) * h),
                  spot_size=math.radians(104), spot_blend=1, shadow_soft_size=.5 * h)
    glow.data.use_shadow = False
    pool = _light(P + 'Pool', 'SPOT', 760 * k, (.74, .84, 1), back, at(168, 62, 4.0, (0, 0, 0)), (0, 0, 0), spot_size=math.radians(46),
                  spot_blend=1, shadow_soft_size=.35 * h)

    # negative fill: a black flag just out of frame on the shadow side stops the set's own bounce from flattening the face
    mat, N = C.material(C.PREFIX + 'Flag')
    N.output(N.principled(Base_Color=(.004, .004, .004), Roughness=1, Specular_IOR_Level=0).outputs[0])
    q = [(1.25 * h, -.95 * h, 0), (1.45 * h, .35 * h, 0), (1.45 * h, .35 * h, 2.3 * h), (1.25 * h, -.95 * h, 2.3 * h)]
    flag = _set_mesh('Flag', q, [(0, 1, 2, 3)], mat, rig, smooth=False)
    flag.visible_camera = flag.visible_shadow = flag.visible_glossy = False         # wide pictures would show its shadow

    # seamless backdrop: a satin floor running into a wall
    n, prof = 48, []
    for y in np.linspace(-14, 3.4, 18):
        prof.append((y, 0))
    for a in np.linspace(0, 90, 18)[1:]:
        prof.append((3.4 + 1.8 * math.sin(math.radians(a)), 1.8 - 1.8 * math.cos(math.radians(a))))
    prof.append((5.2, 10))
    V = [((x * h), y * h, z * h) for y, z in prof for x in np.linspace(-14, 14, n)]
    F = [(j * n + i, j * n + i + 1, (j + 1) * n + i + 1, (j + 1) * n + i) for j in range(len(prof) - 1) for i in range(n - 1)]
    mat, N = C.material(C.PREFIX + 'Sweep')
    p = N.new('ShaderNodeTexCoord').outputs['Object']
    big, fine = N.noise(p, 1.1, 5, .6), N.noise(p, 9, 6, .65)
    wall = N.smooth(N.sep(p)[2], .05 * h, 1.2 * h)
    c = N.mix(N.add(N.mul(big, .85), N.mul(fine, .15)), (.018, .019, .022), (.034, .036, .041))
    rough = N.mixf(wall, N.add(.30, N.mul(N.smooth(big, .35, .70), .10), N.mul(fine, .05)), .75)    # satin floor, matt wall
    N.output(N.principled(Base_Color=c, Roughness=rough, Specular_IOR_Level=N.mixf(wall, .45, .2),
                          Normal=N.bump(fine, .0012 * h, N.mixf(wall, .08, .5))).outputs[0])
    N.layout()
    floor = _set_mesh('Sweep', V, F, mat, back)
    _catchlight(catch, 2.2 * k)
    _link('LinkRims', rims, [floor] + _eyes(), 'EXCLUDE')           # rims would burn the floor and streak the eyes
    _link('LinkFill', [fill], _eyes(), 'EXCLUDE')                   # its big round reflection would crowd the catchlight
    _link('LinkFloor', [pool], [floor], 'INCLUDE')                  # seats the feet: only the floor, but the figure shades it
    w, N = _world(C.PREFIX + 'StudioWorld')
    bg = N.new('ShaderNodeBackground')
    N.put(bg.inputs['Color'], (.55, .68, 1))
    bg.inputs['Strength'].default_value = .006
    w.node_tree.links.new(bg.outputs[0], N.new('ShaderNodeOutputWorld').inputs[0])
    return dict(rig=rig, exposure=0.)


# ---------------------------------------------------------------------------------------------- outdoor

def _sun_side(N, d):
    """0..1: how closely the view looks toward the sun. Dust in the air is brightest there."""
    toward = N.v('SCALE', N.new('ShaderNodeNewGeometry').outputs['Incoming'], scale=-1)
    return N.sat(N.v('DOT_PRODUCT', toward, tuple(d)))


def _haze_colour(N, near):
    return N.mix(N.m('POWER', near, 2.5), (.26, .185, .175), (1.05, .48, .20))


def outdoor(s, face=False, sun_az=140, sun_el=13):
    """Last light on a dry plain: a low warm sun raking from behind through dusty air, cool sky from above, warm light
    bounced off the ground. The sun stays put while the camera travels round, so every side shows a different light."""
    clear_rig()
    h = s['scale'] / SIZE
    k = h * h
    P = C.PREFIX + 'Light_'
    rig = _empty(C.PREFIX + 'LightRig', (s['centre'].x, s['centre'].y, s['floor']))
    d = _polar(sun_az + math.degrees(s['front']), sun_el, 1)
    # 1.9 degrees wide: the real sun is .53, dust in the air softens its shadows further
    _light(P + 'Sun', 'SUN', 16.0, (1, .62, .33), None, s['centre'] + d * 8, s['centre'], angle=math.radians(1.9))
    top = (s['face'].z - s['floor']) if face else 1.78 * h
    chest, head = (0, 0, 1.30 * h), (0, 0, top)
    # camera-side bounce: what sunlit ground in front of the figure gives the face inside the hood
    _light(P + 'Bounce', 'AREA', (46 if face else 84) * k, (1, .85, .68), rig, Vector(head) + _polar(-34, -6, 2.4 * h), head,
           box=(.2, .2), shape='RECTANGLE', size=1.7 * h, size_y=1.0 * h)
    tilt = math.degrees(math.asin(max(-.5, min(.5, s['fwd'].z))))
    catch = _light(P + 'Eye', 'AREA', 5 * k, (1, .93, .84), rig, Vector(head) + _polar(-20, 11 + tilt, 1.6 * h), head,
                   box=(.4, .3), shape='RECTANGLE', size=.42 * h, size_y=.36 * h)
    _catchlight(catch, 1.6 * k)
    _light(P + 'SkyFill', 'AREA', (92 if face else 58) * k, (.50, .69, 1), rig, Vector(chest) + _polar(48, 52, 3.6 * h), chest,
           box=(.2, .3), shape='DISK', size=2.8 * h)

    w, N = _world(C.PREFIX + 'DuskWorld')
    # painted dusk, the same in both engines: ember at the horizon, dusty rose, then steel blue; brighter near the sun
    dirs = N.v('NORMALIZE', N.new('ShaderNodeTexCoord').outputs['Generated'])
    up = N.sep(dirs)[2]
    col = N.mix(N.smooth(up, -.02, .15), (.62, .30, .16), (.30, .215, .215))
    col = N.mix(N.smooth(up, .07, .40), col, (.078, .115, .190))
    col = N.mix(N.smooth(up, .38, 1.0), col, (.026, .046, .095))
    near = N.sat(N.v('DOT_PRODUCT', dirs, tuple(d)))
    glow = N.add(N.mul(N.m('POWER', near, 4), .42), N.mul(N.m('POWER', near, 26), .95), N.mul(N.m('POWER', near, 420), 5.0))
    col = N.v('ADD', col, N.v('SCALE', (1, .47, .17), scale=glow))
    streak = N.smooth(N.noise(N.v('MULTIPLY', dirs, (1, 1, 6.5)), 2.1, 7, .60, .5), .47, .72)
    lit = N.mix(near, (.20, .17, .20), (1.30, .62, .30))
    col = N.mix(N.mul(streak, N.smooth(up, .03, .16), N.smooth(up, .85, .3), .60), col, lit)
    bg = N.new('ShaderNodeBackground')
    N.put(bg.inputs['Color'], col)
    bg.inputs['Strength'].default_value = .62
    w.node_tree.links.new(bg.outputs[0], N.new('ShaderNodeOutputWorld').inputs[0])
    at = (s['centre'].x, s['centre'].y, s['floor'])
    ground = _ground_set(s, h, d, at)
    _dust(s, h, d, at, ground)
    return dict(rig=rig, exposure=.05)


def _ground_set(s, h, d, at):
    """The plain: centimetre detail at the feet, dunes and two ridge lines far off, and loose stones."""
    rng = np.random.default_rng(11)
    ph = rng.uniform(0, 6.28, (12, 3))

    def ground(x, y):
        r, a = np.hypot(x, y) / h, np.arctan2(x, -y)
        z = sum(np.sin(x / h * f + ph[k, 0]) * np.sin(y / h * f * 1.1 + ph[k, 1]) / f for k, f in enumerate((.35, .8, 1.7, 3.6)))
        z = z * .10 * np.clip((r - 1.0) / 5, 0, 1)
        for n, (R, wide, tall, fs) in enumerate(((48, 14, 1.3, (5, 11, 23)), (165, 45, 10, (3, 7, 19)), (430, 120, 46, (2, 7, 17, 41)))):
            shape = .62 + sum(.42 / (i + 1) ** 1.2 * np.sin(f * a + ph[5 + n, i % 3] * (i + 1)) for i, f in enumerate(fs))
            z = z + np.clip(shape, .05, 2) * tall * np.exp(-((r - R) / wide) ** 2 * np.where(r < R, 1, .2))
        return z * h
    # feet sit in the dust: it rises a few millimetres round the soles and falls away within a few centimetres
    feet = (s['feet'][:, :2] - np.array(at[:2]))
    cells = np.unique((feet / (.008 * h)).round().astype(int), axis=0) * .008 * h
    n_a = 240
    rr = np.r_[0, np.linspace(.012, .60, 50), np.geomspace(.615, 700, 105)] * h
    a = np.linspace(0, 2 * np.pi, n_a, endpoint=False)
    X, Y = np.outer(rr, np.sin(a)), np.outer(rr, -np.cos(a))
    Z = ground(X, Y)
    close = np.where(rr < .75 * h)[0]
    q = np.stack((X[close].ravel(), Y[close].ravel()), 1)
    gap = np.min([np.min(np.linalg.norm(q[:, None] - c[None], axis=2), 1) for c in np.array_split(cells, max(1, len(cells) // 60))], 0)
    ruffle = .6 + .4 * np.sin(q[:, 0] / h * 41 + 1) * np.sin(q[:, 1] / h * 37)
    Z[close] += (.0035 * h + .0085 * h * np.exp(-(gap / (.026 * h)) ** 2) * ruffle).reshape(len(close), n_a) \
        * np.clip(1 - rr[close] / (.75 * h), 0, 1)[:, None] ** .5
    V = np.stack((X, Y, Z), 2).reshape(-1, 3)
    F = [(j * n_a + i, j * n_a + (i + 1) % n_a, (j + 1) * n_a + (i + 1) % n_a, (j + 1) * n_a + i)
         for j in range(len(rr) - 1) for i in range(n_a)]

    mat, N = C.material(C.PREFIX + 'Ground')
    p = N.new('ShaderNodeTexCoord').outputs['Object']
    big, mid, fine = N.noise(p, .35 / h, 5, .6), N.noise(p, 3.2 / h, 6, .62), N.noise(p, 55 / h, 4, .65)
    grit = N.noise(p, 320 / h, 3, .7)
    bend = N.v('ADD', p, N.v('SCALE', N.comb(big, mid, 0), scale=.35 * h))
    bx, by, _ = N.sep(bend)
    ripple = N.m('SINE', N.add(N.mul(bx, 21 / h), N.mul(by, 44 / h)))         # wind ripples about 13 cm apart
    ripple = N.mul(N.add(N.mul(ripple, .5), .5), N.smooth(big, .42, .62))
    pebble = N.mul(N.smooth(N.voronoi(p, 26 / h), .22, .12), N.smooth(N.noise(p, 2.6 / h, 2), .50, .62))
    c = N.mix(N.smooth(N.add(N.mul(big, .5), N.mul(mid, .5)), .38, .62), (.064, .043, .028), (.155, .106, .068))
    c = N.mix(N.mul(fine, .55), c, N.v('MULTIPLY', c, (.50, .47, .44)))
    c = N.tint(c, N.smooth(grit, .60, .75), (1.6, 1.55, 1.5))
    c = N.mix(N.mul(pebble, .7), c, (.095, .082, .070))
    fade = C.detail_fade(N, .003 * h)
    height = N.add(N.mul(mid, .55), N.mul(ripple, .16), N.mul(fine, .20), N.mul(pebble, .22))
    nrm = N.bump(height, .05 * h, .75)
    nrm = N.bump(grit, .0022 * h, N.mul(fade, .7), nrm)
    b = N.principled(Base_Color=c, Roughness=1, Specular_IOR_Level=.05, Normal=nrm)
    # dust haze: far ground melts into the light at the horizon, warmest toward the sun
    dist = N.new('ShaderNodeCameraData').outputs['View Distance']
    haze = N.new('ShaderNodeEmission')
    N.put(haze.inputs['Color'], _haze_colour(N, _sun_side(N, d)))
    N.put(haze.inputs['Strength'], .50)
    mx = N.new('ShaderNodeMixShader')
    lp = N.new('ShaderNodeLightPath').outputs['Is Camera Ray']
    N.put(mx.inputs[0], N.mul(lp, .90, N.inv(N.m('POWER', 2.718, N.m('DIVIDE', dist, -120 * h)))))
    N.put(mx.inputs[1], b.outputs[0])
    N.put(mx.inputs[2], haze.outputs[0])
    N.output(mx.outputs[0])
    N.layout()
    _set_mesh('Ground', V, F, mat, at=at)

    # loose stones, half buried, denser in patches
    t = (1 + 5 ** .5) / 2
    ico = np.array([(-1, t, 0), (1, t, 0), (-1, -t, 0), (1, -t, 0), (0, -1, t), (0, 1, t), (0, -1, -t), (0, 1, -t),
                    (t, 0, -1), (t, 0, 1), (-t, 0, -1), (-t, 0, 1)]) / 1.902
    tri = [(0, 11, 5), (0, 5, 1), (0, 1, 7), (0, 7, 10), (0, 10, 11), (1, 5, 9), (5, 11, 4), (11, 10, 2), (10, 7, 6), (7, 1, 8),
           (3, 9, 4), (3, 4, 2), (3, 2, 6), (3, 6, 8), (3, 8, 9), (4, 9, 5), (2, 4, 11), (6, 2, 10), (8, 6, 7), (9, 8, 1)]
    ball, faces, edge = [tuple(v) for v in ico], [], {}
    for f in tri:                                                   # one subdivision: 42 points a stone
        m = []
        for i in range(3):
            e = tuple(sorted((f[i], f[(i + 1) % 3])))
            if e not in edge:
                v = np.array(ball[e[0]]) + ball[e[1]]
                edge[e] = len(ball)
                ball.append(tuple(v / np.linalg.norm(v)))
            m.append(edge[e])
        faces += [(f[0], m[0], m[2]), (f[1], m[1], m[0]), (f[2], m[2], m[1]), tuple(m)]
    ball = np.array(ball)
    V, F = [], []
    for i in range(520):
        r = .42 + 11 * rng.random() ** 1.7
        a = rng.uniform(0, 6.283)
        x, y = r * math.sin(a) * h, -r * math.cos(a) * h
        size = h * (.0035 + .020 * rng.random() ** 4) * (1 + .16 * r)
        if np.min(np.linalg.norm(cells - (x, y), axis=1)) < size + .03 * h:
            continue                                                # never under or against a foot
        q = ball * (1 + .22 * np.sin(ball @ rng.normal(0, 2.6, 3) + rng.uniform(0, 6))[:, None]) * rng.uniform(.65, 1.15, 3) * (1, 1, .68)
        c, si = math.cos(a * 7), math.sin(a * 7)
        q = np.c_[q[:, 0] * c - q[:, 1] * si, q[:, 0] * si + q[:, 1] * c, q[:, 2]] * size
        F += [tuple(j + len(V) * 42 for j in f) for f in faces]
        V.append(q + (x, y, float(ground(np.array(x), np.array(y))) + size * .16))
    mat, N = C.material(C.PREFIX + 'Stone')
    p = N.new('ShaderNodeTexCoord').outputs['Object']
    n1, n2 = N.noise(p, 34 / h, 4, .6), N.noise(p, 1.9 / h, 2)
    up = N.smooth(N.sep(N.new('ShaderNodeNewGeometry').outputs['Normal'])[2], .35, .95)
    c = N.mix(n2, (.060, .052, .046), (.140, .112, .088))
    c = N.mix(1, c, N.mix(n1, (.65, .65, .65), (1.35, 1.32, 1.28)), 'MULTIPLY')
    c = N.mix(N.mul(up, N.smooth(n1, .35, .6), .65), c, (.150, .104, .068))         # dust settled on top
    N.output(N.principled(Base_Color=c, Roughness=.82, Specular_IOR_Level=.3, Normal=N.bump(n1, .004 * h, .8)).outputs[0])
    N.layout()
    _set_mesh('Stones', np.concatenate(V), F, mat, at=at)
    return ground


def _dust(s, h, d, at, ground):
    """Dust in the air without a noisy volume: two thin curtains far behind the figure and a few hundred lit specks. Both
    glow only when looked at against the sun, are seen by the camera only, and cost next to nothing in either engine."""
    mat, N = C.material(C.PREFIX + 'DustCurtain')
    p = N.new('ShaderNodeTexCoord').outputs['Object']
    z = N.m('DIVIDE', N.sep(p)[2], h)
    near = _sun_side(N, d)
    puff = N.smooth(N.noise(N.v('MULTIPLY', p, (1, 1, 2.4)), .23 / h, 5, .58, .6), .34, .74)
    a = N.mul(puff, N.smooth(z, 4.6, .4), N.smooth(z, -.5, .35), N.add(.10, N.mul(N.m('POWER', near, 3), .42)))
    em = N.new('ShaderNodeEmission')
    N.put(em.inputs['Color'], _haze_colour(N, near))
    N.put(em.inputs['Strength'], .62)
    mx = N.new('ShaderNodeMixShader')
    N.put(mx.inputs[0], a)
    N.put(mx.inputs[1], N.new('ShaderNodeBsdfTransparent').outputs[0])
    N.put(mx.inputs[2], em.outputs[0])
    N.output(mx.outputs[0])
    N.layout()
    mat.surface_render_method = 'BLENDED'
    n, rows = 96, 7
    V, F = [], []
    for R in (15, 30):
        b = len(V)
        for j in range(rows):
            for i in range(n):
                t = 2 * math.pi * i / n
                r = R * (1 + .07 * math.sin(3 * t + R))
                V.append((r * h * math.sin(t), -r * h * math.cos(t), (-.6 + 5.4 * j / (rows - 1)) * h))
        F += [(b + j * n + i, b + j * n + (i + 1) % n, b + (j + 1) * n + (i + 1) % n, b + (j + 1) * n + i)
              for j in range(rows - 1) for i in range(n)]
    _set_mesh('DustCurtain', V, F, mat, at=at, camera_only=True)

    mat, N = C.material(C.PREFIX + 'DustMote')
    near = _sun_side(N, d)
    em = N.new('ShaderNodeEmission')
    N.put(em.inputs['Color'], (1, .58, .28))
    N.put(em.inputs['Strength'], N.add(.12, N.mul(N.m('POWER', near, 5), 5.0)))
    N.output(em.outputs[0])
    N.layout()
    rng = np.random.default_rng(23)
    oct_ = np.array([(1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1)], float)
    fo = [(0, 2, 4), (2, 1, 4), (1, 3, 4), (3, 0, 4), (2, 0, 5), (1, 2, 5), (3, 1, 5), (0, 3, 5)]
    V, F = [], []
    for i in range(650):
        r, t = .5 + 5.5 * rng.random() ** .8, rng.uniform(0, 6.283)
        q = np.array((r * math.sin(t), -r * math.cos(t), .06 + 2.7 * rng.random() ** 1.5)) * h
        F += [tuple(j + i * 6 for j in f) for f in fo]
        V.append(q + oct_ * h * (.0007 + .0017 * rng.random() ** 2))
    _set_mesh('DustMotes', np.concatenate(V), F, mat, at=at, camera_only=True)


LIGHTS = {'studio': studio, 'outdoor': outdoor}


# ---------------------------------------------------------------------------------------------- cameras

def camera():
    C.remember_scene()
    C.remove(C.PREFIX + 'Camera')
    cd = bpy.data.cameras.new(C.PREFIX + 'Camera')
    cd.sensor_width = 36
    cd.clip_start, cd.clip_end = .01, 3000
    o = bpy.data.objects.new(cd.name, cd)
    C.collection().objects.link(o)
    bpy.context.scene.camera = o
    return o


def _look(cam, at, target):
    cam.location = at
    cam.rotation_euler = (Vector(target) - Vector(at)).to_track_quat('-Z', 'Y').to_euler()


def _yaw(v):
    return math.atan2(v.x, -v.y)


def _view(cam):
    """Half width and half height of the picture at 1 m from the camera."""
    r = bpy.context.scene.render
    f, aspect = cam.data.sensor_width / (2 * cam.data.lens), r.resolution_y / r.resolution_x
    return (f, f * aspect) if aspect <= 1 else (f / aspect, f)


def fit_turntable(P, axis, tw, th, pitch, margin):
    """The nearest camera distance, and the height to aim at, that keep every point inside the picture from all sides.
    Both are the same for the whole circle, so the figure neither breathes nor bobs while it turns."""
    need = []
    for a in np.linspace(0, 2 * np.pi, 72, endpoint=False):
        right = np.array((np.cos(a), np.sin(a), 0))
        back = np.array((np.sin(a) * np.cos(pitch), -np.cos(a) * np.cos(pitch), np.sin(pitch)))
        up = np.cross(back, right)
        q = P - axis
        need.append((q @ back, np.abs(q @ right) / (tw * margin), q @ up))
    f, x, y = (np.concatenate(v) for v in zip(*need))
    th = th * margin
    lo, hi = float(P[:, 2].min()), float(P[:, 2].max())
    up_z, back_z = math.cos(pitch), math.sin(pitch)
    for _ in range(40):                                             # equal air above the head and below the feet
        z = (lo + hi) / 2
        dy, df = (z - axis[2]) * up_z, (z - axis[2]) * back_z
        over, under = (f - df + (y - dy) / th).max(), (f - df - (y - dy) / th).max()
        lo, hi = (z, hi) if over > under else (lo, z)
    return max(over, under, (f - df + x).max()), z


def pose_camera(cam, rig, s, shot, t, still_angle=None):
    """Place camera (and the light set that travels with it) for one shot at time t (0..1)."""
    sc = bpy.context.scene
    wide = sc.render.resolution_x / sc.render.resolution_y
    cd, k = cam.data, s['scale']
    ease = t * t * t * (t * (6 * t - 15) + 10)                      # starts and stops without a jerk
    face_yaw = _yaw(s['fwd'])
    mid_eye = (s['eye_l'] + s['eye_r']) / 2
    rig.location = (s['face'].x, s['face'].y, s['floor'])
    rig.rotation_euler = (0, 0, face_yaw)
    if shot == 'turnaround':
        cd.lens = 85
        cd.dof.use_dof = False
        a = s['front'] + (2 * math.pi * t if still_angle is None else math.radians(still_angle))
        key = (round(wide, 4), cd.lens)
        if s.setdefault('fits', {}).get(key) is None:
            axis = np.array((s['centre'].x, s['centre'].y, s['floor']))
            s['fits'][key] = fit_turntable(s['outline'], axis, *_view(cam), pitch=.045, margin=.90)
        d, z = s['fits'][key]
        mid = Vector((s['centre'].x, s['centre'].y, z))
        _look(cam, mid + Vector((math.sin(a) * math.cos(.045), -math.cos(a) * math.cos(.045), math.sin(.045))) * d, mid)
        rig.location = (mid.x, mid.y, s['floor'])
        rig.rotation_euler = (0, 0, a)
    else:
        lo, hi = s['arc']
        if shot == 'portrait':
            cd.lens, stop = 90, 5.6
            deg = lo + (hi - lo) * ease if still_angle is None else min(max(still_angle, lo), hi)
            around = s['near_head']
        else:
            cd.lens, stop = 100, 11
            lo, hi = max(lo, -15), min(hi, 15)
            deg = lo + (hi - lo) * ease if still_angle is None else min(max(still_angle, lo), hi)
        a = face_yaw + math.radians(deg)
        right = Vector((math.cos(a), math.sin(a), 0))
        tw, th = _view(cam)
        if shot == 'portrait':
            # head height fills a set part of the picture, unless the hood would then touch the sides anywhere on the way
            sweep = face_yaw + np.radians(np.linspace(lo, hi, 5))
            across = np.abs((around - np.array(mid_eye))[:, :2] @ np.array((np.cos(sweep), np.sin(sweep))))
            side = float(across.max()) if len(around) else .12 * k
            high = max(s['head_h'] / (.50 if wide > 1.2 else .46), 2 * side * 1.10 / wide)
            line, room = .10, .10 if wide > 1.2 else .035
            high *= 1.09 - .09 * ease                               # slow push in
        else:
            across = (s['eye_l'] - s['eye_r']).length + .036 * k    # corner to corner
            high = max(across / .78 / wide, .080 * k)
            line, room = .06, 0
        d = high / 2 / th
        pitch = -.02 + min(0., s['fwd'].z) * (.55 if shot == 'portrait' else .8)     # meet a lowered face part of the way
        # eyes above the middle, and a little empty space on the side the face looks to
        tgt = mid_eye - Vector((0, 0, line * high)) + right * (s['fwd'].dot(right) * room * high * wide)
        _look(cam, tgt + Vector((math.sin(a) * d, -math.cos(a) * d, pitch * d)), tgt)
        cd.dof.use_dof = True
        lens = cam.matrix_basis.inverted()
        cd.dof.focus_distance = min(-(lens @ e).z for e in s.get('sharp', (s['eye_l'], s['eye_r'])))        # the near eye
        cd.dof.aperture_fstop = stop / k * SIZE                     # same look at any character size
        cd.dof.aperture_blades = 9
    for back in rig.children:
        if back.name == C.PREFIX + 'LightBack':
            back.rotation_euler = (0, 0, a - rig.rotation_euler.z)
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
                return 'GPU'
        if want == 'gpu':
            raise SystemExit('[lookdev] --device gpu: no supported graphics card found')
    bpy.context.scene.cycles.device = 'CPU'
    C.log('rendering on the processor (CPU)')
    return 'CPU'


def picture_size(fmt, size):
    """(width, height) in even pixels. `size` is the height, except for 9x16 where it is the width."""
    w, h = FORMATS[fmt]
    k = size / (w if fmt == '9x16' else h)
    return int(w * k) // 2 * 2, int(h * k) // 2 * 2


def configure(engine, q, size, samples, device):
    """Render settings for one engine and quality preset. Everything is set explicitly, so old settings in the opened
    file cannot leak into the result."""
    C.remember_scene()
    sc, r = bpy.context.scene, bpy.context.scene.render
    r.engine = 'CYCLES' if engine == 'cycles' else 'BLENDER_EEVEE_NEXT'
    r.resolution_x, r.resolution_y, r.resolution_percentage = *size, 100
    r.pixel_aspect_x = r.pixel_aspect_y = 1
    r.use_border = r.use_crop_to_border = False
    r.fps, r.fps_base = FPS, 1
    r.film_transparent = False
    r.filter_size = 1.5
    r.use_motion_blur = False
    r.use_simplify = False
    r.image_settings.file_format = 'PNG'
    r.image_settings.color_mode, r.image_settings.color_depth = 'RGB', '8'
    r.dither_intensity = 1                                          # hides banding in the dark backdrop
    r.use_compositing = r.use_sequencer = False                     # your own compositor nodes stay as they are, unused
    r.hair_type, r.hair_subdiv = 'STRIP', 1
    vs = sc.view_settings
    vs.view_transform = 'AgX'
    try:
        vs.look = 'AgX - Medium High Contrast'
    except TypeError:
        C.log('this Blender has no "Medium High Contrast" look; using plain AgX')
    vs.gamma = 1
    if engine == 'cycles':
        c = sc.cycles
        c.samples = samples or q['cycles']
        c.use_adaptive_sampling, c.adaptive_threshold, c.adaptive_min_samples = True, q['noise'], 0
        c.use_light_tree = True                                     # ten lights: picks the ones that matter per point
        c.max_bounces, c.diffuse_bounces, c.glossy_bounces = 12, 4, 4
        c.transmission_bounces, c.volume_bounces = 12, 0            # cornea and tear film need 6
        c.transparent_max_bounces = 32                              # hair cards, lashes and dust curtains overlap
        c.caustics_reflective = c.caustics_refractive = False
        c.sample_clamp_direct, c.sample_clamp_indirect, c.blur_glossy = 0, 4, 1     # no fireflies, highlights untouched
        c.pixel_filter_type, c.filter_width = 'BLACKMAN_HARRIS', 1.5
        c.seed, c.use_animated_seed = 0, False                      # videos set a new seed per frame, see render_all
        c.film_exposure = 1
        sc.cycles_curves.shape, sc.cycles_curves.subdivisions = 'RIBBONS', 2
        c.use_denoising = False
        try:
            c.denoiser = 'OPENIMAGEDENOISE'
            c.use_denoising = True
            c.denoising_input_passes, c.denoising_prefilter = 'RGB_ALBEDO_NORMAL', 'ACCURATE'      # keeps weave, pores, hair
        except TypeError:
            C.log('this Blender build has no denoiser; use more --samples')
        r.use_persistent_data = True
        pick_device(device)
    else:
        e = sc.eevee
        e.taa_render_samples = samples or q['eevee']
        e.use_raytracing, e.ray_tracing_method = True, 'SCREEN'
        rt = e.ray_tracing_options
        rt.resolution_scale, rt.trace_max_roughness, rt.screen_trace_quality = q['trace'], .5, q['gi']
        rt.use_denoise = rt.denoise_spatial = rt.denoise_temporal = rt.denoise_bilateral = True
        e.use_shadows, e.shadow_pool_size, e.shadow_resolution_scale = True, '1024', 1
        e.shadow_ray_count, e.shadow_step_count = q['rays'], q['steps']
        e.light_threshold = .005
        e.use_fast_gi, e.fast_gi_method, e.fast_gi_resolution = True, 'GLOBAL_ILLUMINATION', q['trace']
        e.fast_gi_quality, e.fast_gi_ray_count, e.fast_gi_step_count = q['gi'], q['rays'] + 1, q['steps']
        e.clamp_surface_direct, e.clamp_surface_indirect = 0, 6
        e.use_overscan, e.overscan_size = True, 5                   # reflections and bounce light do not fade at the edges
        e.use_bokeh_jittered = False
    for li in bpy.data.lights:
        if li.name.startswith(C.PREFIX):
            _engine_power(li)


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


# ---------------------------------------------------------------------------------------------- film finish

def _blur(a, sigma):
    """Gaussian blur of an H x W x 3 picture (mirrored edges). Wide blurs run on a shrunken copy."""
    k = max(1, int(sigma // 2.5))
    H, W = a.shape[:2]
    pad = np.pad(a, ((0, -H % k), (0, -W % k), (0, 0)), 'edge')
    q = pad.reshape(pad.shape[0] // k, k, pad.shape[1] // k, k, 3).mean((1, 3))
    s = sigma / k
    for ax in (0, 1):
        n = q.shape[ax]
        m = min(int(s * 4) + 1, n - 1)
        q = np.concatenate((np.flip(q.take(range(1, m + 1), ax), ax), q, np.flip(q.take(range(n - m - 1, n - 1), ax), ax)), ax)
        f = np.exp(-2 * (np.pi * s * np.fft.rfftfreq(n + 2 * m)) ** 2)
        q = np.fft.irfft(np.fft.rfft(q, axis=ax) * f.reshape((-1, 1, 1) if ax == 0 else (1, -1, 1)), n + 2 * m, ax)
        q = q.take(range(m, m + n), ax)
    if k == 1:
        return q[:H, :W].astype(np.float32)
    for ax, size in ((0, H), (1, W)):
        x = np.clip((np.arange(size) + .5) / k - .5, 0, q.shape[ax] - 1)
        i = np.minimum(x.astype(int), max(q.shape[ax] - 2, 0))
        w = (x - i).reshape((-1, 1, 1) if ax == 0 else (1, -1, 1))
        q = q.take(i, ax) * (1 - w) + q.take(np.minimum(i + 1, q.shape[ax] - 1), ax) * w
    return q.astype(np.float32)


def film_finish(rgb, seed, bloom=.055, vignette=.16, grain=.036):
    """Soft highlight bloom, slight vignette and fine grain on one scene-linear picture (H x W x 3).

    Bloom is a fixed share of the light spread over three widths, the way a diffusion filter works, so nothing switches
    on or off between frames. Grain has the same strength in every frame and only its pattern changes; the pattern comes
    from the frame number, so a frame that is rendered again after a crash is identical."""
    a = np.maximum(np.nan_to_num(rgb.astype(np.float32), posinf=1e3), 0)
    H, W = a.shape[:2]
    if bloom:
        soft = sum(w * _blur(a, H * s) for w, s in ((.5, .0035), (.3, .014), (.2, .055)))
        a = a + (soft - a) * bloom * np.array((1.12, 1, .90), np.float32)          # film glows slightly warm
    y, x = np.ogrid[-1:1:H * 1j, -1:1:W * 1j]
    long = max(H, W)
    r2 = ((x * W / long) ** 2 + (y * H / long) ** 2) / ((W / long) ** 2 + (H / long) ** 2)
    a *= (1 - vignette * r2 ** 1.4)[..., None].astype(np.float32)
    if grain:
        g = np.random.default_rng(1000 + seed).standard_normal((H, W, 4), np.float32)
        soft = min(.5, .28 * H / 1080)                              # grain grows with the picture, never below a pixel
        for ax in (0, 1):
            g = g * (1 - soft) + (np.roll(g, 1, ax) + np.roll(g, -1, ax)) * soft / 2
        g = (g - g.mean((0, 1))) / g.std((0, 1))
        g = g[..., :1] * .85 + g[..., 1:] * .35                     # mostly brightness, a little colour
        lum = a.mean(2, keepdims=True)
        amount = grain * (1 - .65 * np.clip(lum / 2.5, 0, 1))       # highlights stay clean
        a = np.maximum((a + .004) * np.exp(g * amount - amount ** 2 / 2) - .004, 0)
    return a


def _finish_file(src, dst, seed):
    """Linear EXR in, graded PNG out, through Blender's own AgX transform."""
    sc = bpy.context.scene
    img = bpy.data.images.load(src)
    w, h = img.size
    a = np.empty(w * h * img.channels, np.float32)
    img.pixels.foreach_get(a)
    space = img.colorspace_settings.name
    n = img.channels
    bpy.data.images.remove(img)
    out = np.ones((h, w, 4), np.float32)
    # exposure is applied by the view transform later; bloom is linear, so its strength does not depend on it
    out[..., :3] = film_finish(a.reshape(h, w, n)[..., :3] * 2 ** sc.view_settings.exposure, seed) / 2 ** sc.view_settings.exposure
    img = bpy.data.images.new(C.PREFIX + 'Frame', w, h, float_buffer=True)
    img.colorspace_settings.name = space
    img.pixels.foreach_set(out.ravel())
    img.update()
    s = sc.render.image_settings
    s.file_format, s.color_mode, s.color_depth = 'PNG', 'RGB', '8'
    img.save_render(dst, scene=sc)
    bpy.data.images.remove(img)


def shoot(path, grade=True, seed=0):
    """Render the current view to a PNG. A half-written frame is never left under the final name."""
    sc = bpy.context.scene
    r, s = sc.render, sc.render.image_settings
    part = path + ('.part.exr' if grade else '.part.png')
    if grade:
        s.file_format, s.color_mode, s.color_depth, s.exr_codec = 'OPEN_EXR', 'RGB', '16', 'ZIP'
    else:
        s.file_format, s.color_mode, s.color_depth = 'PNG', 'RGB', '8'
    if r.engine == 'CYCLES':
        sc.cycles.seed = seed
    r.filepath = part
    try:
        bpy.ops.render.render(write_still=True)
    except RuntimeError as e:
        if r.engine != 'CYCLES' or sc.cycles.device != 'GPU':
            raise
        C.log('the graphics card could not render this:', str(e).strip(), '- trying again on the processor')
        sc.cycles.device = 'CPU'
        bpy.ops.render.render(write_still=True)
    if not os.path.isfile(part):
        raise SystemExit('[lookdev] Blender did not write the picture ' + part)
    if grade:
        _finish_file(part, path + '.part.png', seed)
        os.remove(part)
    os.replace(path + '.part.png', path)


# ---------------------------------------------------------------------------------------------- output

def _tagged_header(sps, tags):
    """The H.264 stream header with colour tags written into it (ITU-T H.264, 7.3.2.1.1 and E.1.1)."""
    bits = ''.join(f'{x:08b}' for x in sps.replace(b'\0\0\3', b'\0\0')[1:]).rstrip('0')[:-1]       # without the end marker
    at = 24

    def u(n):
        nonlocal at
        at += n
        return int(bits[at - n:at], 2)

    def ue():
        n = 0
        while not u(1):
            n += 1
        return (1 << n) - 1 + (u(n) if n else 0)
    ue()
    if sps[1] in (100, 110, 122, 244, 44, 83, 86, 118, 128):
        if ue() == 3:
            u(1)
        ue(), ue(), u(1)
        if u(1):
            raise ValueError('scaling lists')
    ue()
    order = ue()
    if order == 0:
        ue()
    elif order == 1:
        u(1), ue(), ue(), [ue() for _ in range(ue())]
    ue(), u(1), ue(), ue()
    if not u(1):
        u(1)
    u(1)
    if u(1):
        ue(), ue(), ue(), ue()
    colour = '1' + '101' + '0' + '1' + ''.join(f'{t:08b}' for t in tags)    # any format, limited range, colours follow
    if u(1):
        if u(1) and u(8) == 255:
            u(32)
        if u(1):
            u(1)
        if u(1):
            raise ValueError('has tags already')
        bits = bits[:at - 1] + colour + bits[at:]
    else:
        bits = bits[:at - 1] + '1' + '00' + colour + '000000'
    bits += '1'
    bits += '0' * (-len(bits) % 8)
    out = sps[:1] + bytes(int(bits[i:i + 8], 2) for i in range(0, len(bits), 8))
    return re.sub(rb'\0\0(?=[\0-\3])', b'\0\0\3', out)


def tag_colours(path, tags=(1, 13, 6)):
    """Blender converts to video colours with the BT.601 matrix and does not say so. Players then guess, most guess BT.709,
    and skin turns orange. This writes the truth into the finished MP4, in both places where players look: Rec.709
    primaries, sRGB curve, BT.601 matrix. The pictures themselves are not touched."""
    d = open(path, 'rb').read()

    def box(name, lo, hi):
        while lo + 8 <= hi:
            n = struct.unpack_from('>I', d, lo)[0]
            if n < 8:
                break
            if d[lo + 4:lo + 8] == name:
                return lo, lo + n
            lo += n
        raise ValueError(f'no {name.decode()}')
    chain, lo, hi = [], 0, len(d)
    for name, skip in ((b'moov', 8), (b'trak', 8), (b'mdia', 8), (b'minf', 8), (b'stbl', 8), (b'stsd', 16), (b'avc1', 86)):
        a, b = box(name, lo, hi)
        chain.append(a)
        lo, hi = a + skip, b
    if b'mdat' in d[chain[0]:]:
        raise ValueError('the pictures come after the index')
    a, b = box(b'avcC', lo, hi)
    n = struct.unpack_from('>H', d, a + 14)[0]
    sps = _tagged_header(d[a + 16:a + 16 + n], tags)
    conf = d[a + 8:a + 14] + struct.pack('>H', len(sps)) + sps + d[a + 16 + n:b]
    new = struct.pack('>I', len(conf) + 8) + b'avcC' + conf + struct.pack('>I4s4s3HB', 19, b'colr', b'nclx', *tags, 0)
    out = bytearray(d[:a] + new + d[b:])
    for c in chain:
        struct.pack_into('>I', out, c, struct.unpack_from('>I', d, c)[0] + len(new) - (b - a))
    with open(path, 'wb') as fh:
        fh.write(out)


def encode(pattern_dir, out):
    """Join PNG frames into an H.264 MP4 with Blender's own encoder (no other program needed)."""
    frames = sorted(glob.glob(os.path.join(pattern_dir, 'f_[0-9]*[0-9].png')))
    img = bpy.data.images.load(frames[0])
    w, h = img.size
    bpy.data.images.remove(img)
    part = os.path.abspath(out) + '.part.mp4'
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
    r.dither_intensity = 0
    r.image_settings.file_format = 'FFMPEG'
    r.image_settings.color_mode = 'RGB'
    r.ffmpeg.format, r.ffmpeg.codec = 'MPEG4', 'H264'
    r.ffmpeg.constant_rate_factor, r.ffmpeg.ffmpeg_preset = 'HIGH', 'GOOD'
    r.ffmpeg.gopsize, r.ffmpeg.audio_codec = 15, 'NONE'
    r.use_file_extension = False
    r.filepath = part
    bpy.ops.render.render(animation=True, scene=sc.name)
    bpy.data.scenes.remove(sc)
    if not os.path.isfile(part) or os.path.getsize(part) < 1000:
        raise SystemExit('[lookdev] The video could not be written; the PNG frames are in ' + pattern_dir)
    try:
        tag_colours(part)
    except (ValueError, IndexError, struct.error) as e:             # still a good video, only without the tags
        C.log('colour tags were not added:', e)
    os.replace(part, out)
    C.log(f'video: {out} ({len(frames)} frames, {w}x{h}, {os.path.getsize(out) / 1e6:.1f} MB)')


def _number(v):
    return re.fullmatch(r'-?\d+(\.\d+)?', v)


def _minutes(sec):
    return f'{sec:.0f} s' if sec < 90 else f'{sec / 60:.0f} min' if sec < 5400 else f'{sec / 3600:.1f} hours'


def render_all(ch, a):
    q = QUALITY[a.quality]
    size = picture_size(a.format, a.size or q['size'])
    act, f0 = choose_pose(ch, a.action, a.frame)
    lo, hi = act.frame_range if act else (f0, f0)
    s = subject(ch, np.linspace(lo, hi, 9) if a.play and act else ())
    out = os.path.abspath(a.out)
    os.makedirs(out, exist_ok=True)
    cam = camera()
    sc = bpy.context.scene
    jobs = [(light, shot) for light in a.light.split(',') for shot in a.shots.split(',')]
    length = lambda shot: max(2, int(round((a.seconds or q['seconds'][SHOTS.index(shot)]) * FPS)))
    waiting = sum(length(shot) for _, shot in jobs)
    made = []
    for light, shot in jobs:
        L = LIGHTS[light](s, face=shot != 'turnaround')
        configure(a.engine, q, size, a.samples, a.device)
        sc.view_settings.exposure = L['exposure'] + a.exposure
        tag = f'{shot}_{light}_{a.engine}' + ('' if a.format == '4x5' else '_' + a.format)
        if a.stills:
            views = STILL_ANGLES if shot == 'turnaround' else {'': 24 if shot == 'portrait' else 6}
            if a.views and (shot == 'turnaround' or _number(a.views.split(',')[0])):
                views = {v: float(v) if _number(v) else STILL_ANGLES[v] for v in a.views.split(',')}
            for name, ang in views.items():
                pose_camera(cam, L['rig'], s, shot, 0, ang)
                path = os.path.join(out, tag + (f'_{name}' if name else '') + '.png')
                t0 = time.time()
                shoot(path, not a.no_grade)
                C.log(f'still: {path} ({time.time() - t0:.0f} s)')
                made.append(path)
            continue
        n = length(shot)
        folder = os.path.join(out, 'frames_' + tag)
        os.makedirs(folder, exist_ok=True)
        skip = ('resume', 'out', 'device', 'save', 'light', 'shots')
        key = json.dumps([n, size, act.name if act else None, f0, bpy.data.filepath,
                          {k: v for k, v in sorted(vars(a).items()) if k not in skip}])
        note = os.path.join(folder, 'settings.json')
        keep = a.resume and os.path.isfile(note) and open(note).read() == key
        for old in glob.glob(os.path.join(folder, 'f_*' if not keep else 'f_*.part.*')):
            os.remove(old)
        if not keep:
            with open(note, 'w') as fh:
                fh.write(key)
        C.log(f'{tag}: {n} frames at {size[0]}x{size[1]}')
        t0, done, track = time.time(), 0, None
        if a.play and act:
            play = [int(lo + (f0 - lo + i) % max(1, hi - lo)) for i in range(n)]
            track = follow(ch, s, play) if shot != 'turnaround' else None
        for i in range(n):
            waiting -= 1
            path = os.path.join(folder, f'f_{i:04d}.png')
            if keep and os.path.isfile(path) and os.path.getsize(path) > 0:
                continue
            if a.play and act:
                sc.frame_set(play[i])
            pose_camera(cam, L['rig'], track[i] if track else s, shot, i / n if shot == 'turnaround' else i / (n - 1))
            # A new noise pattern each frame: a fixed one sticks to the picture like a dirty window while things move.
            shoot(path, not a.no_grade, seed=i)
            done += 1
            if done in (1, 5) or done % 30 == 0:
                per = (time.time() - t0) / done
                C.log(f'  frame {i + 1}/{n}, {per:.1f} s each, about {_minutes(per * waiting)} left for everything')
        mp4 = os.path.join(out, tag + '.mp4')
        encode(folder, mp4)
        made.append(mp4)
    return made


def arguments():
    p = argparse.ArgumentParser(prog='lighting_turntable')
    p.add_argument('--out', default='lookdev_renders')
    p.add_argument('--light', default='studio', help='studio, outdoor or studio,outdoor')
    p.add_argument('--engine', choices=('cycles', 'eevee'), default='cycles')
    p.add_argument('--quality', choices=QUALITY, default='good')
    p.add_argument('--format', choices=FORMATS, default='4x5', help='picture shape')
    p.add_argument('--shots', default='turnaround,portrait', help='any of turnaround,portrait,eyes')
    p.add_argument('--stills', action='store_true')
    p.add_argument('--views', help='with --stills: ' + ','.join(STILL_ANGLES) + ', or camera angles in degrees')
    p.add_argument('--size', type=int, help='picture height in pixels (width for 9x16)')
    p.add_argument('--samples', type=int)
    p.add_argument('--seconds', type=float)
    p.add_argument('--exposure', type=float, default=0.)
    p.add_argument('--no-grade', action='store_true', help='no bloom, vignette or grain')
    p.add_argument('--device', choices=('auto', 'gpu', 'cpu'), default='auto')
    p.add_argument('--action')
    p.add_argument('--frame', type=int)
    p.add_argument('--play', action='store_true')
    p.add_argument('--resume', action='store_true')
    p.add_argument('--no-look', action='store_true', help='light the file as it is, without applying the look')
    p.add_argument('--setup-only', action='store_true')
    p.add_argument('--save', help='write the lit scene to a new .blend')
    apply_all.add_arguments(p)
    return p


def main():
    p = arguments()
    a = p.parse_args(apply_all.script_args())
    for s, ok in ((a.light, LIGHTS), (a.shots, SHOTS), (a.views or 'front', STILL_ANGLES)):
        bad = [x for x in s.split(',') if x not in ok and not (ok is STILL_ANGLES and _number(x))]
        if bad:
            p.error(f'unknown {bad}; choose from {list(ok)}')
    if a.no_look or C.PREFIX + 'Skin' in bpy.data.materials:
        ch = C.find_character(a.armature, a.body)
    else:
        ch = apply_all.apply(a)
    if a.setup_only or not bpy.app.background:
        choose_pose(ch, a.action, a.frame)
        s = subject(ch)
        shot = a.shots.split(',')[0]
        configure(a.engine, QUALITY[a.quality], picture_size(a.format, a.size or QUALITY[a.quality]['size']), a.samples, a.device)
        L = LIGHTS[a.light.split(',')[0]](s, face=shot != 'turnaround')
        bpy.context.scene.view_settings.exposure = L['exposure'] + a.exposure
        pose_camera(camera(), L['rig'], s, shot, 0, 24)
        C.log('lights and camera are set up. Press F12 to render this view.')
    else:
        for f in render_all(ch, a):
            C.log('done:', f)
    if a.save:
        apply_all.safe_save(a.save)


if __name__ == '__main__':
    main()
