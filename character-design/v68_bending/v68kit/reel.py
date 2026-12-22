"""Labelled 30 fps demo reel: three hero chapters, then the other moves, each without and then with effects."""
import json
import os
import shutil
import subprocess
import bpy
import numpy as np
from mathutils import Vector
from . import fx, lighting as L

HEROES = [('HERO 1   Splitstone Wedge', ['E01_Splitstone']),
          ('HERO 2   Stone Wall + Rock Gauntlets', ['E02E04_WallGauntlets_Chain', 'E04_RockGauntlets_Uppercut', 'E04_RockGauntlets_Hammer']),
          ('HERO 3   Water Jet + Tidal Rush', ['W01W04_JetTide_Chain']),
          ('REMAINING MOVES', ['E03_SlabShot', 'S01_EarthBlock', 'S02_MountainSpikes', 'S03_StoneRide', 'S04_Dodge', 'S04_Dodge_Mirror',
                               'W02_IceWall', 'W03_IceSpikes', 'W05_RisingColumn', 'W05_RisingColumnLift', 'R01_BreakFree'])]
VIEWS = {'S03_StoneRide': (46, 9, 6.0), 'W04_TidalRush': (52, 9, 6.0), 'W01W04_JetTide_Chain': (50, 9, 6.2), 'S02_MountainSpikes': (32, 12, 6.2),
         'S04_Dodge': (18, 8, 5.4), 'S04_Dodge_Mirror': (-18, 8, 5.4), 'R01_BreakFree': (22, 8, 5.4), 'W05_RisingColumn': (-46, 9, 7.2),
         'W05_RisingColumnLift': (38, 5, 7.6), 'E03_SlabShot': (50, 8, 5.8), 'E01_Splitstone': (48, 9, 5.6)}
TITLE_FRAMES, HOLD = 24, 5


def plan(ids):
    """Every reel frame: (clip number, chapter, move id or None, effects on?, move frame)."""
    out, clip = [], 0
    for ch, moves in HEROES:
        moves = [m for m in moves if m in ids]
        if not moves:
            continue
        out += [(clip, ch, moves[0], False, None)] * TITLE_FRAMES
        clip += 1
        for m in moves:
            for on in (False, True):
                out += [(clip, ch, m, on, f) for f in list(range(1, ids[m].frames + 1)) + [ids[m].frames] * HOLD]
                clip += 1
    return out


class Hud:
    """Text locked to the camera: move title, effects state, frame number and events."""

    def __init__(self, cam):
        self.cam, self.o = cam, {}
        m = bpy.data.materials.get('HUD') or bpy.data.materials.new('HUD')
        m.use_nodes = True
        b = m.node_tree.nodes['Principled BSDF']
        b.inputs['Base Color'].default_value = (0, 0, 0, 1)
        b.inputs['Emission Color'].default_value, b.inputs['Emission Strength'].default_value = (1, .96, .88, 1), 1.6
        r = bpy.context.scene.render
        w = 36 / cam.data.lens
        h = w * r.resolution_y / r.resolution_x
        for n, x, y, size, al in (('title', -.46, .40, .036, 'LEFT'), ('state', -.46, .345, .024, 'LEFT'), ('frame', .46, -.45, .030, 'RIGHT'),
                                  ('event', -.46, -.45, .030, 'LEFT'), ('big', 0, .02, .060, 'CENTER'), ('sub', 0, -.07, .028, 'CENTER')):
            c = bpy.data.curves.new('HUD_' + n, 'FONT')
            c.size, c.align_x = size * w, al
            c.materials.append(m)
            o = bpy.data.objects.new('HUD_' + n, c)
            bpy.context.scene.collection.objects.link(o)
            o.parent, o.location = cam, (x * w, y * h, -1.0)
            for k in ('visible_shadow', 'visible_diffuse', 'visible_glossy', 'visible_transmission', 'visible_volume_scatter'):
                setattr(o, k, False)
            self.o[n] = c

    def set(self, **kw):
        for n, c in self.o.items():
            c.body = kw.get(n, '')


def render(arm, built, out_dir, engine='CYCLES', quality='draft', res=(960, 540), shard=(0, 1), step=1, threads=0, light='studio', limit=None):
    """Render the reel frames of one shard as PNGs. built: [(move, action, joints)]."""
    s = L.preset(engine, quality, res)
    s.frame_start, s.frame_end = -10, 200
    s.render.use_persistent_data = False                         # cached scenes can leave stale (black) objects between clips
    if threads:
        s.render.threads_mode, s.render.threads = 'FIXED', threads
    L.rig(light)
    for l in bpy.data.collections['LD_Studio' if light == 'studio' else 'LD_Daylight'].objects:
        l['reel_home'] = list(l.location)
    cam = L.camera('action')
    hud = Hud(cam)
    B = {m.id: (m, a, j) for m, a, j in built}
    P = plan({k: v[0] for k, v in B.items()})
    if limit:
        P = [p for p in P if p[2] in limit]
    os.makedirs(out_dir, exist_ok=True)
    from .bake import Preview
    fxs, current, last_png, last_key = {}, None, None, None
    # whole clips go to one shard, so each process only builds what it needs
    clips = sorted({p[0] for p in P}, key=lambda c: -sum(q[0] == c for q in P))
    load = [0] * shard[1]
    owner = {}
    for c in clips:
        k = int(np.argmin(load))
        owner[c] = k
        load[k] += len({q[4] for q in P if q[0] == c})
    with Preview(arm) as pv:
        for i, (clip, ch, mid, on, f) in enumerate(P):
            if owner[clip] != shard[0] or i % step:
                continue
            path = os.path.join(out_dir, f'frame_{i // step:05d}.png')
            key = (clip, f)
            if key == last_key and last_png and os.path.exists(last_png):
                shutil.copyfile(last_png, path)
                continue
            last_key, last_png = key, path
            if os.path.exists(path) and os.path.getsize(path) > 1000:     # resume after an interruption
                continue
            m, act, J = B[mid]
            if (mid, on) != current:
                current = (mid, on)
                pv.play(act)
                for c in fxs.values():
                    c.hide_render = c.hide_viewport = True
                if on:
                    if mid not in fxs:
                        fxs[mid] = fx.build(m, J)
                    fxs[mid].hide_render = fxs[mid].hide_viewport = False
            fr = f or 1
            s.frame_set(fr)
            # smooth follow camera and lights: average hip position over about a second
            c = np.mean([J[int(np.clip(k, 1, m.frames)) - 1]['pelvis'] for k in range(fr - 14, fr + 15)], 0)
            az, el, d = VIEWS.get(mid, (38, 8, 5.2))
            wide = max((c[2] - 1.02), 0)
            L.aim(cam, (c[0] * .9, c[1] - .55, 1.02 + wide * .85), az, el, d)
            for l in bpy.data.objects:
                if 'reel_home' in l and l.type == 'LIGHT':
                    l.location = Vector(l['reel_home']) + Vector((c[0], c[1], 0))
            if f is None:
                hud.set(big=ch, sub='V68 bending moves   30 fps')
            else:
                ev = [e['name'] for e in sorted(m.events, key=lambda e: e['frame']) if e['frame'] <= f <= e['frame'] + 5 and e['name'] != 'CHAIN_BLEND']
                hud.set(title=f"{m.id.split('_')[0]}   {m.title}", state='EFFECTS ON' if on else 'EFFECTS OFF', frame=f'frame {f:02d} / {m.frames}',
                        event=ev[-1].replace('_', ' ') if ev else '')
            s.render.filepath = path
            bpy.ops.render.render(write_still=True)
    return len(P) // step


def encode(frames_dir, out, fps=30):
    """PNG frames -> H.264 MP4, with ffmpeg if it is installed, otherwise with Blender's own encoder."""
    n = len([f for f in os.listdir(frames_dir) if f.startswith('frame_') and f.endswith('.png')])
    want = [f'frame_{i:05d}.png' for i in range(n)]
    gone = [f for f in want if not os.path.exists(os.path.join(frames_dir, f))]
    if gone or not n:
        raise SystemExit(f'Reel is missing frames (first: {gone[0] if gone else "all"}); run the render again to fill the gaps.')
    exe = shutil.which('ffmpeg')
    if exe:
        subprocess.run([exe, '-y', '-loglevel', 'error', '-framerate', str(fps), '-i', os.path.join(frames_dir, 'frame_%05d.png'),
                        '-c:v', 'libx264', '-pix_fmt', 'yuv420p', '-crf', '19', '-preset', 'slow', '-movflags', '+faststart', out], check=True)
        return out
    sc = bpy.data.scenes.new('LD_Encode')
    im = bpy.data.images.load(os.path.join(frames_dir, want[0]))
    sc.render.resolution_x, sc.render.resolution_y = im.size
    sc.render.fps, sc.frame_start, sc.frame_end = fps, 1, n
    sc.view_settings.view_transform = 'Standard'
    ed = sc.sequence_editor_create()
    strips = ed.strips if hasattr(ed, 'strips') else ed.sequences
    st = strips.new_image('reel', os.path.join(frames_dir, want[0]), channel=1, frame_start=1)
    for f in want[1:]:
        st.elements.append(f)
    ims = sc.render.image_settings
    if hasattr(ims, 'media_type'):
        ims.media_type = 'VIDEO'
    ims.file_format = 'FFMPEG'
    ff = sc.render.ffmpeg
    ff.format, ff.codec, ff.constant_rate_factor, ff.gopsize = 'MPEG4', 'H264', 'HIGH', 15
    sc.render.filepath = out
    sc.render.use_file_extension = False
    with bpy.context.temp_override(scene=sc):
        bpy.ops.render.render(animation=True, scene=sc.name)
    bpy.data.scenes.remove(sc)
    return out
