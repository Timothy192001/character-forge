"""Put every clip of the game's GLB on the armature of the open file, in memory, and say what each one is.

  clips = game_clips.collect(arm)                                 # a list of Clip

First come the 13 names the game asks for: its twelve moves and Break-Free. Nine of them are clips of the bending kit as
they are. Four are copies of polished Water & Stone clips (Water Jet, Tidal Rush, Dodge, Break-Free), fitted to the way
the game plays a clip, see fitted(). After them come the twelve polished clips under their own names.

A clip that is already in the file is used as it is. Only missing ones are built, and nothing that was there is changed.

The kit's two single Rock Gauntlets blows are left out on purpose: when the game finds both, it cuts from one to the other
in the middle of the move and a hand jumps half a metre. Without them it plays the whole chain, which lands a right fist on
frame 25 and a left fist on frame 41, as the game expects.
"""
import os
import sys
from dataclasses import dataclass

import bpy
import numpy as np
from mathutils import Euler, Quaternion

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for _p in ('character-design/v68_bending', 'animations/water_stone'):
    if os.path.join(ROOT, _p) not in sys.path:
        sys.path.insert(0, os.path.join(ROOT, _p))

import build_water_stone                                          # noqa: E402
import ws_moves                                                   # noqa: E402
import ws_rig                                                     # noqa: E402
from v68kit import bake, moves as kit_moves                       # noqa: E402

# What the game plays (its src/game/v68-moves.ts): the clip, its length in frames, and the frames its effects start on.
MOVES = {
    'Bend_E01_Splitstone_v01': (46, {20: 'wedge', 24: 'split'}),
    'Bend_E02_StoneWall_v01': (49, {14: 'stomp', 22: 'wall', 38: 'release'}),
    'Bend_E03_SlabShot_v01': (37, {6: 'slab', 20: 'launch'}),
    'Bend_E04_RockGauntlets_v01': (58, {13: 'gloves', 25: 'uppercut', 41: 'hammer', 49: 'off'}),
    'Bend_S01_EarthBlock_v01': (43, {12: 'block', 22: 'impact', 30: 'push', 36: 'off'}),
    'Bend_S02_MountainSpikes_v01': (50, {18: 'spikes', 29: 'wave2', 40: 'off'}),
    'Bend_S03_StoneRide_v01': (73, {11: 'ride', 63: 'land'}),
    'Bend_S04_Dodge_v01': (31, {4: 'slip', 21: 'recover'}),
    'Bend_W01_WaterJet_v01': (43, {8: 'gather', 21: 'jet', 29: 'off'}),
    'Bend_W02_IceWall_v01': (49, {8: 'gather', 18: 'waterWall', 23: 'freeze', 37: 'off'}),
    'Bend_W03_IceSpikes_v01': (46, {6: 'gather', 16: 'right', 22: 'left', 29: 'right'}),
    'Bend_W04_TidalRush_v01': (61, {8: 'sphere', 27: 'rush', 40: 'off'}),
    'Bend_R01_BreakFree_v01': (54, {1: 'shell', 6: 'crack', 16: 'crack', 26: 'burst'}),
}
GUARD = 'Bend_E01_Splitstone_v01'                                 # between moves the game holds the first frame of this clip

# The names that get a polished clip. The others keep the kit's: the polished Ice Wall freezes seven frames after the game
# does, the polished Ice Spikes come out of the floor where the game throws three darts, and the polished Stone Ride turns
# right round on a slab that the game does not turn.
POLISHED = {
    'Bend_W01_WaterJet_v01': dict(clip='BendWS_W01_WaterJet_v02'),
    'Bend_W04_TidalRush_v01': dict(clip='BendWS_W04_TidalRush_v02', carried=(27, 40)),
    'Bend_S04_Dodge_v01': dict(clip='BendWS_S04_Dodge_v02', carried=(4, 21)),
    'Bend_R01_BreakFree_v01': dict(clip='BendWS_S05_BreakFree_v02',
                                   times={1: 1, 16: 19.4, 21: 27, 26: 32.3, 33: 38.7, 54: 66}),
}
NAMES = [*MOVES, *(n.replace('Bend_', 'BendGame_') for n in POLISHED), *(m.action for m in ws_moves.library())]    # all it can build
# How far the first three frames of these clips go over to the guard. The last ones do the same backwards, after one more
# frame of 1, so that a clip comes to rest as softly as before. A longer change would make the standing feet creep.
FADE = [1, .79, .21]


@dataclass
class Clip:
    name: str                                                     # its name in the GLB, which may differ from the action's
    action: bpy.types.Action
    frames: int                                                   # it has a key on each frame from 1 to this one, 30 a second
    source: str                                                   # where the motion comes from
    events: dict                                                  # {frame: name}
    for_game: bool                                                # the game asks for this name


def collect(arm, log=print):
    """All clips for the GLB, in order. Builds what the file does not have yet."""
    had = set(bpy.data.actions.keys())
    kit = {m.action: m for m in kit_moves.library()}
    polished = {m.action: m for m in ws_moves.library()}
    missing = {m.name for name, m in polished.items() if name not in had}
    if missing:
        build_water_stone.build(arm, missing, log=log)
    own = [Clip(name, whole(bpy.data.actions[name], m.frames), m.frames, 'Water & Stone: ' + m.title,
                {e['frame']: e['name'] for e in m.events}, False) for name, m in polished.items()]
    solver = bake.solver_for(arm)
    game = []
    for name, (frames, events) in MOVES.items():
        if name in POLISHED:
            action, source = fitted(arm, name), 'Water & Stone: ' + polished[POLISHED[name]['clip']].title
        else:
            action = bpy.data.actions.get(name) or bake.bake(arm, kit[name], *solver)[0]
            source = 'bending kit: ' + kit[name].title
        game.append(Clip(name, whole(action, frames), frames, source, events, True))
    log(f'[game] {len(game + own)} clips, {sum(c.action.name in had for c in game + own)} of them were in the file already.')
    return game + own


def whole(action, frames):
    """The action, if its keys run exactly from frame 1 to the last frame it should have."""
    first, last = action.curve_frame_range
    if (first, last) != (1, frames):
        raise ws_rig.RigError(f'{action.name} runs from frame {first:g} to {last:g} in this file, but it has to run from 1 '
                              f'to {frames}. Rename it in Blender, so that it is built again.')
    return action


def fitted(arm, name):
    """A copy of a polished clip that does what the game expects under this name.

    1. The game's effects start on fixed frames. A clip that gets there later plays faster (times: game frame -> its own).
    2. The game throws the position of the root away and moves the character itself, between two frames (carried). All of
       the root's own travel goes between the same frames, and the pelvis makes up for it: the body moves as before, and
       in the game the standing feet stay where they are.
    3. The game holds the guard between moves and cuts to and from it. These clips start and end up to 25 mm away from it,
       so their first and last frames ease into exactly that pose.
    """
    new = name.replace('Bend_', 'BendGame_')                      # the file may have the kit's clip under the game's name
    if new in bpy.data.actions:
        return bpy.data.actions[new]
    how, frames = POLISHED[name], np.arange(1, MOVES[name][0] + 1)
    source = bpy.data.actions[how['clip']]
    own = np.arange(1, source.curve_frame_range[1] + 1)
    rot, loc = read(arm, source, own)
    if 'times' in how:
        at = spline(list(how['times']), list(how['times'].values()), frames)[:, 0]
        rot, loc = ({b: spline(own, v, at) for b, v in part.items()} for part in (rot, loc))
    if 'carried' in how:                                          # the root does not turn in these clips
        start, end = how['carried']
        u = np.clip((frames - start) / (end - start), 0, 1)
        travel = loc['root'][-1] * (u * u * (3 - 2 * u))[:, None]
        rest = {b: arm.data.bones[b].matrix_local.to_3x3() for b in loc}
        loc['pelvis'] += (loc['root'] - travel) @ np.array(rest['pelvis'].inverted() @ rest['root']).T
        loc['root'] = travel
    guard_rot, guard_loc = read(arm, bpy.data.actions[GUARD], [1])
    for end, step, fade in ((0, 1, FADE), (-1, -1, [1, *FADE])):
        outer = end + step * np.arange(len(fade))
        for b, q in rot.items():
            off = Quaternion(guard_rot[b][0]) @ Quaternion(q[end]).inverted()
            for i, part in zip(outer, fade):
                q[i] = Quaternion().slerp(off, part) @ Quaternion(q[i])
        loc['pelvis'][outer] += np.outer(fade, guard_loc['pelvis'][0] - loc['pelvis'][end])
    return write(arm, new, rot, loc)


def read(arm, action, frames):
    """Rotation (w x y z) of every bone and position of root and pelvis as the action keys them, one row per frame."""
    rot, loc = {}, {}
    for b in ws_rig.BONES:
        bone = arm.pose.bones[b]

        def rows(what, size):
            curves = [action.fcurves.find(bone.path_from_id(what), index=i) for i in range(size)]
            return np.array([[c.evaluate(f) for c in curves] for f in frames])
        if bone.rotation_mode == 'QUATERNION':
            q = rows('rotation_quaternion', 4)
        else:
            q = np.array([Euler(v, bone.rotation_mode).to_quaternion() for v in rows('rotation_euler', 3)])
        q /= np.linalg.norm(q, axis=1, keepdims=True)
        rot[b] = q * np.cumprod(np.r_[1, np.where((q[1:] * q[:-1]).sum(1) < 0, -1, 1)])[:, None]       # no change of sign
        if b in ('root', 'pelvis'):
            loc[b] = rows('location', 3)
    return rot, loc


def spline(x, y, at):
    """The smooth curve through the points (x, y), read at the places at: one row for each."""
    x, y, at = np.asarray(x, float), np.asarray(y, float).reshape(len(x), -1), np.asarray(at, float)
    h = np.diff(x)
    bend = np.zeros_like(y)                                       # how much the curve bends in each point; not at the ends
    bend[1:-1] = np.linalg.solve(np.diag(2 * (h[:-1] + h[1:])) + np.diag(h[1:-1], 1) + np.diag(h[1:-1], -1),
                                 6 * np.diff(np.diff(y, axis=0) / h[:, None], axis=0))
    i = np.clip(np.searchsorted(x, at, 'right') - 1, 0, len(h) - 1)
    h, a, b = h[i][:, None], (x[i + 1] - at)[:, None], (at - x[i])[:, None]
    return (bend[i] * (a ** 3 / h - a * h) + bend[i + 1] * (b ** 3 / h - b * h)) / 6 + (y[i] * a + y[i + 1] * b) / h


def write(arm, name, rot, loc):
    """A new action with a key on every frame, each bone in its own rotation mode."""
    act = bpy.data.actions.new(name)
    act.use_fake_user = True
    n = len(loc['root'])
    for b in ws_rig.BONES:
        bone = arm.pose.bones[b]
        tracks = [ws_rig.channels([Quaternion(q).normalized() for q in rot[b]], bone.rotation_mode)]
        if b in loc:
            tracks.append(('location', loc[b]))
        for what, rows in tracks:
            for i, column in enumerate(rows.T):
                curve = act.fcurves.new(bone.path_from_id(what), index=i, action_group=b)
                curve.keyframe_points.add(n)
                curve.keyframe_points.foreach_set('co', np.c_[np.arange(1, n + 1), column].ravel())
                curve.keyframe_points.foreach_set('interpolation', [1] * n)                             # straight lines
                curve.update()
    act.use_frame_range = True
    act.frame_start, act.frame_end = 1, n
    return act
