"""Labelled 30 fps demo reel: three hero chapters, then the other moves, each without and then with effects.

  plan()    every reel frame: which picture it shows and what it is called
  render()  the clean pictures, without text. Several processes share the work; pictures that are still valid are kept,
            so after changing one move only that move is rendered again
  encode()  titles, frame numbers and an event timeline on top, in Blender's own video editor, written as H.264 MP4
"""
import hashlib
import json
import os
import re
import bpy
import numpy as np
from mathutils import Vector
from . import fx, lighting as L
from .bake import Preview

CHAPTERS = [('HERO 1', 'Splitstone Wedge', ['E01_Splitstone']),
            ('HERO 2', 'Stone Wall + Rock Gauntlets', ['E02E04_WallGauntlets_Chain', 'E04_RockGauntlets_Uppercut', 'E04_RockGauntlets_Hammer']),
            ('HERO 3', 'Water Jet + Tidal Rush', ['W01W04_JetTide_Chain']),
            ('THE OTHER MOVES', 'Earth, stance, water and reaction',
             ['E03_SlabShot', 'S01_EarthBlock', 'S02_MountainSpikes', 'S03_StoneRide', 'S04_Dodge', 'S04_Dodge_Mirror',
              'W02_IceWall', 'W03_IceSpikes', 'W05_RisingColumn', 'W05_RisingColumnLift', 'R01_BreakFree'])]
# camera per move: degrees round the character (0 = from the front), degrees up, distance in metres
VIEWS = {'S03_StoneRide': (46, 9, 6.0), 'W04_TidalRush': (52, 9, 6.0), 'W01W04_JetTide_Chain': (50, 9, 6.2), 'S02_MountainSpikes': (32, 12, 6.2),
         'S04_Dodge': (18, 8, 5.4), 'S04_Dodge_Mirror': (-18, 8, 5.4), 'R01_BreakFree': (22, 8, 5.4), 'W05_RisingColumn': (-46, 9, 7.2),
         'W05_RisingColumnLift': (38, 5, 7.6), 'E03_SlabShot': (50, 8, 5.8), 'E01_Splitstone': (48, 9, 5.6)}
TITLE_FRAMES, HOLD = 30, 6
AMBER, WHITE, GREY = (1., .60, .16), (1., .97, .92), (.66, .68, .72)
LOOK_FILES = ('lookdev.py', 'lighting.py', 'textures.py', 'refrig.py')


def plan(lib, only=None, step=1):
    """The running order, one dict per reel frame. lib: {move id: move}."""
    out = []
    for no, title, ids in CHAPTERS:
        ids = [i for i in ids if i in lib and (not only or i in only)]
        if not ids:
            continue
        out += [dict(chapter=no, title=title, move=ids[0], on=False, f=1, clip=ids[0] + ' title')] * TITLE_FRAMES
        for i in ids:
            n = lib[i].frames
            for on in (False, True):
                out += [dict(move=i, on=on, f=f, clip=f'{i} {on}') for f in (*range(1, n + 1), *[n] * HOLD)]
    return out[::step]


def curve_values(action):
    """All key values of an action, for telling whether it changed."""
    if hasattr(action, 'fcurves'):
        curves = action.fcurves
    else:
        curves = [c for layer in action.layers for strip in layer.strips for bag in strip.channelbags for c in bag.fcurves]
    out = []
    for c in curves:
        a = np.empty(len(c.keyframe_points) * 2, np.float32)
        c.keyframe_points.foreach_get('co', a)
        out.append(a)
    return np.concatenate(out).round(5).tobytes()


def stamps(built, settings):
    """{move id: (stamp of the plain pictures, stamp of the pictures with effects)}. A new stamp means: render again."""
    here = os.path.dirname(os.path.abspath(__file__))
    read = lambda n: open(os.path.join(here, n), 'rb').read()
    look = b''.join(map(read, LOOK_FILES))
    out = {}
    for m, act, _ in built:
        a = hashlib.sha256(look + json.dumps([settings, VIEWS.get(m.id)], sort_keys=True, default=str).encode() + curve_values(act)).hexdigest()[:8]
        b = hashlib.sha256(read('fx.py') + (a + json.dumps([m.fx, m.events], sort_keys=True, default=str)).encode()).hexdigest()[:8]
        out[m.id] = (a, b)
    return out


def picture(stamp, move, on, f):
    return f'{move}-{"fx" if on else "plain"}-{stamp[move][on]}-{f:03d}.png'


def prune(folder, stamp):
    """Remove pictures of older versions of the moves (only files this module made)."""
    keep = {f'{m}-{k}-{s}' for m, v in stamp.items() for k, s in zip(('plain', 'fx'), v)}
    for n in os.listdir(folder):
        hit = re.fullmatch(r'(\w+-(?:plain|fx)-[0-9a-f]{8})-\d{3}\.(?:png|same)', n)
        if hit and hit[1] not in keep:
            os.remove(os.path.join(folder, n))


def render(arm, built, folder, P, stamp, engine='CYCLES', quality='draft', res=(960, 540), shard=(0, 1), threads=0, light='studio'):
    """Render this process's share of the pictures. built: [(move, action, joints)]."""
    s = L.preset(engine, quality, res)
    s.frame_start, s.frame_end = -10, 200
    s.render.use_persistent_data = False                         # cached scenes can leave stale (black) objects between clips
    if threads:
        s.render.threads_mode, s.render.threads = 'FIXED', threads
    L.rig(light)
    if hasattr(s.world, 'cycles'):
        s.world.cycles.sampling_method = 'NONE'                  # the soft backdrop needs no light sampling of its own (faster)
    lamps = {l: l.location.copy() for l in bpy.data.collections['LD_Studio' if light == 'studio' else 'LD_Daylight'].objects if l.type == 'LIGHT'}
    cam = L.camera('action')
    B = {m.id: (m, a, j) for m, a, j in built}
    todo = sorted({(p['move'], p['on'], p['f']) for p in P})[shard[0]::shard[1]]
    fxs, current = {}, None
    with Preview(arm) as pv:
        for mid, on, f in todo:
            path = os.path.join(folder, picture(stamp, mid, on, f))
            if os.path.exists(path[:-3] + 'same') or os.path.exists(path) and os.path.getsize(path) > 1000:
                continue                                         # already there from an earlier run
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
            s.frame_set(f)
            if on and all(o.hide_render for o in fxs[mid].objects):
                open(path[:-3] + 'same', 'w').close()            # no effect in view yet: the plain picture does it
                plain = path.replace(picture(stamp, mid, True, f), picture(stamp, mid, False, f))
                if (mid, False, f) in {(p['move'], p['on'], p['f']) for p in P}:
                    continue
                path = plain
            # smooth follow camera and lights: average hip position over about a second
            c = np.mean([J[int(np.clip(k, 1, m.frames)) - 1]['pelvis'] for k in range(f - 14, f + 15)], 0)
            az, el, d = VIEWS.get(mid, (38, 8, 5.2))
            L.aim(cam, (c[0] * .9, c[1] - .55, 1.02 + max(c[2] - 1.02, 0) * .85), az, el, d)
            for l, home in lamps.items():
                l.location = home + Vector((c[0], c[1], 0))
            s.render.filepath = path
            bpy.ops.render.render(write_still=True)


# -- titles, numbers and timeline ---------------------------------------------------------------------
class Overlay:
    """Text and bars in the video editor. Positions are fractions of the picture, sizes are pixels at 540 lines."""

    def __init__(self, scene, res):
        self.sc, self.res, self.u, self.n = scene, res, res[1] / 540, 0
        ed = scene.sequence_editor_create()
        self.strips = ed.strips if hasattr(ed, 'strips') else ed.sequences
        fonts = bpy.utils.system_resource('DATAFILES', path='fonts')
        self.font = {k: bpy.data.fonts.load(os.path.join(fonts, n), check_existing=True) if os.path.exists(os.path.join(fonts, n)) else None
                     for k, n in (('text', 'Inter.woff2'), ('mono', 'DejaVuSansMono.woff2'))}

    def effect(self, kind, ch, a, b):
        self.n += 1
        end = dict(length=b - a) if bpy.app.version >= (5, 0, 0) else dict(frame_end=b)
        t = self.strips.new_effect(f'{kind.lower()}_{self.n}', kind, ch, frame_start=a, **end)
        t.blend_type = 'ALPHA_OVER'
        return t

    def text(self, words, x, y, size, ch, a, b, color=WHITE, align='LEFT', font='text'):
        t = self.effect('TEXT', ch, a, b)
        t.text, t.font_size, t.location, t.color = words, size * self.u, (x, y), (*color, 1)
        t.use_shadow, t.shadow_color = True, (0, 0, 0, .75)
        if self.font[font]:
            t.font = self.font[font]
        for k, v in (('align_x', align), ('align_y', 'BOTTOM'), ('anchor_x', align), ('anchor_y', 'BOTTOM'), ('alignment_x', align)):
            if hasattr(t, k):                                    # the names differ between Blender versions
                setattr(t, k, v)

    def bar(self, x0, x1, y, high, ch, a, b, color=WHITE, alpha=1.):
        t = self.effect('COLOR', ch, a, b)
        t.color, t.blend_alpha = color, alpha
        t.transform.scale_x, t.transform.scale_y = x1 - x0, high * self.u / self.res[1]
        t.transform.offset_x, t.transform.offset_y = ((x0 + x1) / 2 - .5) * self.res[0], (y - .5) * self.res[1]
        return t


def label(name):
    return name.replace('_', ' ').replace('STEP L', 'LEFT STEP').replace('STEP R', 'RIGHT STEP')


def titles(o, P, lib):
    """All overlays for the plan."""
    i, x0, x1, y = 0, .04, .96, .052
    while i < len(P):
        k = i
        while k < len(P) and P[k]['clip'] == P[i]['clip']:
            k += 1
        p, a, b = P[i], i + 1, k + 1
        m = lib[p['move']]
        if 'title' in p:
            o.bar(0, 1, .5, 540, 2, a, b, (0, 0, 0), .62)
            o.text(p['chapter'], .5, .56, 20, 3, a, b, AMBER, 'CENTER')
            o.text(p['title'], .5, .47, 40, 4, a, b, WHITE, 'CENTER')
            o.text('V68 bending moves   /   30 frames per second', .5, .415, 15, 5, a, b, GREY, 'CENTER')
            i = k
            continue
        o.text(f"{m.id.split('_')[0]}   {m.title}", x0, .895, 28, 2, a, b)
        o.text('EFFECTS ON' if p['on'] else 'EFFECTS OFF', x0, .858, 15, 3, a, b, AMBER if p['on'] else GREY)
        at = lambda f: x0 + (x1 - x0) * (f - 1) / max(m.frames - 1, 1)
        o.bar(x0, x1, y, 2, 4, a, b, WHITE, .28)
        ev = sorted((e for e in m.events if e['name'] != 'CHAIN_BLEND'), key=lambda e: e['frame'])
        for j, e in enumerate(ev):                                # ticks: amber = effect trigger, grey = body and feet
            o.bar(at(e['frame']) - .0011, at(e['frame']) + .0011, y, 11 if e['kind'] == 'fx' else 6, 5 + j, a, b, AMBER if e['kind'] == 'fx' else GREY, .95)
        top = 6 + len(ev)
        head = o.bar(0, .0045, y, 15, top, a, b, WHITE)
        shown = last = None
        for n in range(i, k):
            f = P[n]['f']
            head.transform.offset_x = (at(f) - .5) * o.res[0]
            head.transform.keyframe_insert('offset_x', frame=n + 1)
            now = [e for e in ev if e['frame'] <= f <= e['frame'] + 6]
            now = now[-1] if now else None
            if now is not shown:
                if shown:
                    o.text(label(shown['name']), x0, .078, 20, top + 1, since, n + 1, AMBER if shown['kind'] == 'fx' else WHITE)
                shown, since = now, n + 1
            if f != last:
                e = n
                while e < k and P[e]['f'] == f:
                    e += 1
                o.text(f'frame {f:02d} / {m.frames}', x1, .078, 18, top + 2, n + 1, e + 1, WHITE, 'RIGHT', 'mono')
                last = f
        if shown:
            o.text(label(shown['name']), x0, .078, 20, top + 1, since, b, AMBER if shown['kind'] == 'fx' else WHITE)
        i = k


def encode(P, folder, stamp, lib, out, res, fps=30):
    """Pictures + overlays -> H.264 MP4 with Blender's own encoder (nothing else needs to be installed)."""
    names = []
    for p in P:
        n = picture(stamp, p['move'], p['on'], p['f'])
        if os.path.exists(os.path.join(folder, n[:-3] + 'same')):
            n = picture(stamp, p['move'], False, p['f'])
        names.append(n)
    gone = [n for n in dict.fromkeys(names) if not os.path.exists(os.path.join(folder, n))]
    if gone or not names:
        raise SystemExit(f'Reel is missing {len(gone)} picture(s) (first: {gone[0] if gone else "all"}); run the same command again to fill the gaps.')
    sc = bpy.data.scenes.new('LD_Encode')
    r = sc.render
    r.resolution_x, r.resolution_y, r.resolution_percentage, r.fps = res[0], res[1], 100, fps
    sc.frame_start, sc.frame_end = 1, len(P)
    sc.view_settings.view_transform = 'Standard'
    o = Overlay(sc, res)
    st = o.strips.new_image('pictures', os.path.join(folder, names[0]), channel=1, frame_start=1)
    for n in names[1:]:
        st.elements.append(n)
    titles(o, P, lib)
    ims = r.image_settings
    if hasattr(ims, 'media_type'):
        ims.media_type = 'VIDEO'
    ims.file_format = 'FFMPEG'
    ff = r.ffmpeg
    ff.format, ff.codec, ff.constant_rate_factor, ff.ffmpeg_preset, ff.gopsize, ff.audio_codec = 'MPEG4', 'H264', 'HIGH', 'GOOD', 15, 'NONE'
    r.filepath, r.use_file_extension = out, False
    bpy.ops.render.render(animation=True, scene=sc.name)
    bpy.data.scenes.remove(sc)
    return out
