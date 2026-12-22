"""Multi-angle MP4 demo reel with the test results on screen, rendered headless in Blender 4.3.2.

Every action is rendered from several cameras into picture sequences; Blender's own video editor then lays them out
with the results and writes an H.264 MP4. qa_cameras.py has the views, qa_stage.py the studio, qa_hud.py the drawing.
"""
import glob
import hashlib
import os
import shutil
import tempfile
import time

import bpy
import numpy as np

import qa_cameras as cams
import qa_rigfile
import ws_rig
from qa_cameras import H, LAYOUTS, NAMES, PANES, VIEWS, W         # noqa: F401  other tools read VIEWS and PANES from here
from qa_hud import BAD, CARD, DIM, GOOD, INK, LINE, MARK, PAGE, SERIES, Canvas, Reel, shown
from motion_quality import runs_of
from qa_limits import SKIN, show, used
from qa_stage import Effects, Stage

TAIL = 24                                                         # frames to hold each result on screen
CURVES = ('foot_slide_mm', 'ground_penetration_mm', 'hood_margin_mm')
BOARD = ('foot_slide_mm', 'ground_penetration_mm', 'joint_violations', 'hood_margin_mm', *SKIN, 'chest_turn_deg', 'com_low_pct',
         'dodge_clearance_mm', 'loop_jump_mm', 'cue_error_frames', 'whip_faults', 'balance_mm', 'skirt_margin_mm',
         'recovery_mm', 'pop_deg', 'face_visible_pct', 'silhouette_pct')
OFF = (.20, .24, .29)                                             # a contact light that is off
# joints that must stay in the picture, with the room that body and cloth take around them (m)
OUTLINE = {'Head': .19, 'pelvis': .28, **{f'{b}_{s}': r for s in 'lr' for b, r in (
    ('middle_04_leaf', .04), ('lowerarm', .10), ('calf', .16), ('foot', .10), ('ball', .10))}}
HANDS = {f'{b}_{s}': r for s in 'lr' for b, r in (('hand', .07), ('middle_04_leaf', .03))}


def options(p):
    """What only the showcase can do."""
    p.add_argument('--stills', action='store_true', help='render the key frames as pictures')
    p.add_argument('--layout', choices=sorted(LAYOUTS), default='reel', help='which views share the screen (default: reel)')
    p.add_argument('--save-rig', metavar='FILE', help='write a .blend copy with cameras, lights and markers, ready to play')
    p.add_argument('--video', action='store_true', help='write the MP4 reel')


def render_options(p):
    """How pictures are made; the comparison has these as well."""
    p.add_argument('--views', nargs='+', choices=list(VIEWS), metavar='VIEW', help='your own choice of: ' + ', '.join(VIEWS))
    p.add_argument('--slow', action='store_true', help='play every clip again at half speed')
    p.add_argument('--no-fx', action='store_true', help='leave out the preview water, ice and stone')
    p.add_argument('--samples', type=int, default=6, help='Cycles samples per pixel (default 6)')
    p.add_argument('--denoise', action='store_true', help='denoise each frame (smoother, about three times slower)')
    p.add_argument('--engine', choices=('CYCLES', 'BLENDER_EEVEE_NEXT'), default='CYCLES',
                   help='CYCLES works everywhere; EEVEE is faster but needs a GPU or display')
    p.add_argument('--frames-dir', help='keep and reuse rendered frames here')
    p.add_argument('--render-only', action='store_true', help='render the frames but do not write the MP4')
    p.add_argument('--compose-only', action='store_true', help='write the MP4 from frames already in --frames-dir')
    p.add_argument('--share', metavar='K/N', help='do nothing but render share K of N of the clips into --frames-dir, so that '
                   'several Blenders can work at once; finish with --compose-only')


def check_options(a):
    """Settle the views and refuse combinations that cannot work, before any slow step starts."""
    a.fit_height = True
    a.video = a.video or a.render_only or a.compose_only
    if (a.render_only or a.compose_only or a.share) and not a.frames_dir:
        raise ws_rig.RigError('--render-only, --compose-only and --share need --frames-dir.')
    if a.share:
        share_of([], a.share)
    cams.use(tuple(dict.fromkeys(a.views or LAYOUTS[a.layout])))
    if getattr(a, 'save_rig', None):
        qa_rigfile.check_path(a.save_rig)


def share_of(actions, part):
    """'2/4' -> the clips the second of four processes should work on; every share has about the same number of frames."""
    try:
        k, n = (int(x) for x in part.split('/'))
        assert 1 <= k <= n
    except (ValueError, AssertionError):
        raise ws_rig.RigError(f'--share {part}: expected something like 1/4, 2/4, 3/4 or 4/4') from None
    bins = [[] for _ in range(n)]
    for x in sorted(actions, key=lambda x: -x[1]['frames'][1]):
        min(bins, key=lambda b: sum(m['frames'][1] for _, m in b)).append(x)
    return [x for x in actions if x in bins[k - 1]]


def render_share(arm, actions, a):
    """--share: nothing but the pictures of these clips; the process that composes does the tests and the report."""
    print(f'Share {a.share}: ' + (', '.join(m['title'] for _, m in actions) or 'nothing left to do'))
    render(arm, actions, a, os.path.abspath(a.frames_dir), every_frame(actions))
    return 0


def every_frame(actions):
    return {act.name: (range(1, m['frames'][1] + 1), list(PANES)) for act, m in actions}


# ---------------------------------------------------------------- rendering

def anchors(arm):
    """Where the hands and the platform are now, for the effects."""
    mw, pb = arm.matrix_world, arm.pose.bones
    root = mw @ pb['root'].matrix @ (mw @ arm.data.bones['root'].matrix_local).inverted()
    return {'l': (mw @ pb['middle_01_l'].matrix).translation, 'r': (mw @ pb['middle_01_r'].matrix).translation,
            'root': (root.translation, root.to_quaternion())}


def camera_targets(arm, play, meta, fit_height=True):
    """Smooth camera targets for every view of the action that is loaded in play: {view: (frames, 3)}"""
    P = {b: [] for b in (*OUTLINE, *HANDS, 'pelvis')}
    for f in range(meta['frames'][1]):
        play.frame(f + meta.get('first_frame', 1))
        for b, v in P.items():
            v.append((arm.matrix_world @ arm.pose.bones[b].matrix).translation[:])
    P = {b: np.array(v) for b, v in P.items()}
    P['Head'] = P['Head'] + (0, 0, .13)                           # from the joint to the middle of the hood
    return {v: cams.track(v, P['pelvis'], np.stack([P[b] for b in who], 1), np.array(list(who.values())), fit_height)
            for v in PANES for who in [HANDS if v == 'hands' else OUTLINE]}


def stamp(action, meta, view, a):
    """Fingerprint of everything that decides how a frame looks, so that old frames are never shown as new ones."""
    m = hashlib.sha256()
    for c in action.fcurves:
        co = np.empty(len(c.keyframe_points) * 2, np.float32)
        c.keyframe_points.foreach_get('co', co)
        m.update(f'{c.data_path}{c.array_index}'.encode() + co.tobytes())
    m.update(repr((VIEWS[view], PANES[view][2:], a.engine, a.samples, a.denoise, a.no_fx, getattr(a, 'fit_height', False),
                   [] if a.no_fx else [(e['name'], e['frame']) for e in meta['events']])).encode())
    return m.hexdigest()[:20]


def prepare_folder(folder, view, key):
    """Drop frames of this view that were made from another version of the action or another picture size."""
    path = os.path.join(folder, view + '.key')
    old = open(path).read() if os.path.exists(path) else None
    if old != key:
        for f in glob.glob(os.path.join(glob.escape(folder), f'{view}_[0-9]*.png')):
            os.remove(f)
        os.makedirs(folder, exist_ok=True)
        with open(path, 'w') as f:
            f.write(key)


def render(arm, actions, a, out, jobs):
    """jobs: {action name: (frames, views)}. Writes <out>/<action>/<view>_<frame>.png and skips frames that are there."""
    st = Stage(arm, a)
    try:
        with shown(st.scene), ws_rig.Playback(arm) as play:
            threat = ws_rig.rest_world(arm)['spine_03'][2] - .05
            for act, meta in actions:
                frames, views = jobs[act.name]
                folder = os.path.join(out, act.name)
                for v in views:
                    prepare_folder(folder, v, stamp(act, meta, v, a))
                play.play(act)
                fx = None if a.no_fx else Effects(st, meta, threat)
                target = camera_targets(arm, play, meta, getattr(a, 'fit_height', False))
                t = time.time()
                for f in frames:
                    todo = [(v, p) for v in views if not os.path.exists(p := os.path.join(folder, f'{v}_{f:04d}.png'))]
                    if not todo:
                        continue
                    play.frame(f + meta.get('first_frame', 1) - 1)
                    if fx:
                        fx.update(f, anchors(arm))
                    for v, path in todo:
                        st.look(v, target[v][f - 1])
                        st.scene.render.filepath = path
                        bpy.ops.render.render(write_still=True, scene=st.scene.name)
                if fx:
                    fx.clear()
                print(f'  rendered {act.name}: {len(frames)} frames x {len(views)} views in {time.time() - t:.0f} s')
    finally:
        st.close()


# ---------------------------------------------------------------- one clip on screen

def board(res, most=10):
    """The checks worth showing: failed ones first, then the usual ones. Of the four gaps between body parts only the tightest."""
    m = res['metrics']
    worst = max((k for k in SKIN if k in m), key=lambda k: share(m[k], m[k]['value']), default=None)
    m = {k: x for k, x in m.items() if k not in SKIN or k == worst}
    bad = [k for k, x in m.items() if x['gate'] and not x['pass']]
    return (bad + [k for k in BOARD if k in m and k not in bad])[:most]


def bound(x):
    """'≤ 20'"""
    return ('≤ ' if x['rule'] == 'max' else '≥ ') + show(x['limit'])


def share(row, value):
    return used(row['rule'], row['limit'], value)


def rows_for_labels(marks, x0, x1, width, rows=2):
    """Place event names beside their ticks without overlap: {index: (row, x)}. No room at all: the name is left out."""
    placed, free = {}, []
    for i in reversed(range(len(marks))):                         # from the right, so a tick never crosses a name
        x, w = marks[i][0], width(marks[i][1])
        for r, start in [(r, s) for r in range(rows) for s in (x + 3, x - 3 - w)]:
            if start >= x0 and start + w <= min([x1] + [other - 4 for other, row in free if row >= r]):
                placed[i] = (r, start)
                free.append((min(x, start), r))
                break
    return placed


def feet_and_events(plate, reel, meta, per, x0, x1, y, rows=2):
    """Bars that show when each foot is planted (left above right) with the event ticks and names under them.

    y is the middle between the bars. Returns the names as (text, x, y).
    """
    n = meta['frames'][1]
    at = lambda f: x0 + (x1 - x0) * (f - 1) / max(n - 1, 1)
    for s, yy in (('l', y + 1.5), ('r', y - 6.5)):
        plate.box(x0, yy, x1 - x0, 5, OFF, 2)
        for p, q in runs_of(per[f'planted_{s}']):                 # planted from frame p + 1 to frame q
            plate.box(at(p + 1), yy, max(at(q) - at(p + 1), 3), 5, MARK, 2)
    marks = [(at(e['frame']), nice(e['name'])) for e in meta['events']]
    spots = rows_for_labels(marks, x0, x1, lambda s: reel.width(s, 13))
    for i, (x, _) in enumerate(marks):
        end = y - 10 if i not in spots else y - 24 - 16 * spots[i][0]
        plate.box(x - .75, end, 1.5, y + 8 - end, INK)
    return [(marks[i][1], x, y - 19 - 16 * r) for i, (r, x) in spots.items()]


def nice(event):
    """'JET_ON' -> 'Jet on'"""
    return event.replace('_', ' ').capitalize()


def timeline(plate, reel, meta, res, x0, x1, y):
    """Graph, foot contacts and event ticks between x0 and x1. Returns the texts that belong to it."""
    n = meta['frames'][1]
    top, low, high = 1.25, y + 62, y + 118
    lim = low + (high - low) / top
    plate.box(x0, lim, x1 - x0, high - lim, BAD, alpha=.10)
    plate.box(x0, low - 1, x1 - x0, 1, LINE)
    plate.dashes(x0, x1, lim, DIM)
    for k, color in zip(CURVES, SERIES):
        v = [min(share(res['metrics'][k], q), top) for q in res['per_frame'][k]]
        plate.line([(x0 + (x1 - x0) * f / max(n - 1, 1), low + (high - low) * q / top) for f, q in enumerate(v)], color, 2.)
    return [('limit', x1 + 7, lim, DIM), ('feet', x1 + 7, y + 49, DIM)] + \
        [(*w, INK) for w in feet_and_events(plate, reel, meta, res['per_frame'], x0, x1, y + 49)]


def board_cells(plate, reel, res):
    """Paint the ticks and crosses; returns the texts: worst value of the whole clip against its limit."""
    out = []
    for i, k in enumerate(board(res)):
        x, y, q = 794 + (i // 5) * 242, 138 - (i % 5) * 28, res['metrics'][k]
        plate.sign(q['pass'], x + 6, y)
        value = show(q['value'], q['unit'].replace('deg/f²', 'deg').replace('mm/f', 'mm'))
        out += [(q['label'], x + 18, y, dict(color=DIM, room=158 - reel.width(value, 13, True))),
                (value, x + 184, y, dict(color=INK if q['pass'] else BAD, align='RIGHT', bold=True)),
                (bound(q), x + 190, y, dict(color=DIM))]
    return out


def live_numbers(reel, res, a, z, hold):
    """What changes from frame to frame: frame number, contact lights, slide per foot, the graph's three values."""
    m, per, n = res['metrics'], res['per_frame'], res['frames']
    side = dict(size=13, align='RIGHT')
    reel.live([f'Frame {f} of {n}' for f in range(1, n + 1)], 20, 138, a, hold, z, size=15, bold=True)
    reel.live([f'{(f - 1) / 30:.2f} s' for f in range(1, n + 1)], 232, 138, a, hold, z, color=DIM, **side)
    for s, name, y in (('l', 'Left foot', 111), ('r', 'Right foot', 87)):
        down = [bool(v) for v in per[f'planted_{s}']]
        reel.lamp(down, 28, y, a, hold, z)
        reel.live([f'{name} {"down" if d else "in the air"}' for d in down], 44, y, a, hold, z, size=13)
        reel.live([(f'slid {show(v, "mm")}' if d else '', INK if v <= m['foot_slide_mm']['limit'] else BAD)
                   for v, d in zip(per[f'foot_slide_{s}_mm'], down)], 232, y, a, hold, z, **side)
    reel.text('Joints over their limit', 20, 57, a, z, 13, DIM)
    reel.live([(show(v), INK if v <= 0 else BAD) for v in per['joint_violations']], 232, 57, a, hold, z, **side)
    if 'face_visible_pct' in per:
        reel.text('Face visible', 20, 31, a, z, 13, DIM)
        reel.live([show(v, '%') for v in per['face_visible_pct']], 232, 31, a, hold, z, **side)
    for x, k in zip((280, 440, 614), CURVES):
        reel.live([(f"{m[k]['label']} {show(v, 'mm')}", INK if share(m[k], v) <= 1 else BAD) for v in per[k]],
                  x, 140, a, hold, z, size=13)


def chapter(reel, meta, res, folder, count='', hold=1):
    """One clip with everything around it. hold=2 plays it at half speed."""
    n, ok, head = meta['frames'][1], res['pass'], H - cams.TOP
    plate = Canvas(W, H)
    plate.box(1162, head + 13, 110, 38, GOOD if ok else BAD, 8)
    for x, w in ((8, 236), (252, 520), (780, 492)):
        plate.box(x, 8, w, cams.BAND - 16, CARD, 8)
    for x, color in zip((264, 424, 598), SERIES):
        plate.box(x, 135, 10, 10, color, 2)
    plate.disc(28, 111, 6.5, OFF)
    plate.disc(28, 87, 6.5, OFF)
    cells = board_cells(plate, reel, res)
    words = timeline(plate, reel, meta, res, 264, 728, 8)

    a, z = reel.begin(plate, n * hold + TAIL)
    for v, box in PANES.items():
        reel.picture([os.path.join(folder, f'{v}_{f:04d}.png') for f in range(1, n + 1)], *box, a, z, hold=hold)
        reel.label(NAMES[v], box[0] + 8, box[1] + box[3] - 18, a, z)
    reel.text(meta['title'] + ('  (half speed)' if hold > 1 else ''), 20, head + 40, a, z, 28, room=900, bold=True)
    reel.text(meta['purpose'], 20, head + 14, a, z, 15, DIM, room=900)
    reel.text('PASS' if ok else 'FAIL', 1217, head + 32, a, z, 22, PAGE, 'CENTER', bold=True)
    gates = [x['pass'] for x in res['metrics'].values() if x['gate']]
    reel.text(count, 1150, head + 42, a, z, 14, DIM, 'RIGHT')
    reel.text(f'{sum(gates)} of {len(gates)} checks pass', 1150, head + 22, a, z, 14, INK, 'RIGHT')
    for s, x, y, look in cells:
        reel.text(s, x, y, a, z, 13, **look)
    for s, x, y, color in words:
        reel.text(s, x, y, a, z, 13, color)
    live_numbers(reel, res, a, z, hold)
    reel.playhead(264, 728, 48, 80, a, n * hold, z)
    callouts(reel, meta, next(iter(PANES.values())), a, z, hold)


def callouts(reel, meta, box, a, z, hold=1):
    """The name of each effect, on the picture in box, when it fires. a is the video frame of clip frame 1."""
    x, y, w, _ = box
    ev = sorted(meta['events'], key=lambda e: e['frame'])
    ch = reel.slot('shade'), reel.slot('text')
    for e, nx in zip(ev, ev[1:] + [None]):
        s = a + (e['frame'] - 1) * hold
        stop = min(s + 16, a + (nx['frame'] - 1) * hold if nx else z)
        if stop > s:
            reel.label(nice(e['name']), x + w - 10, y + 24, s, stop, 17, 'RIGHT', PAGE, MARK, 1., True, room=w - 40, ch=ch)


def title_card(reel, results, heading, standin, frames=90):
    ok, some = sum(r['pass'] for r in results), results[:24]
    plate = Canvas(W, H)
    plate.box(80, 402, 60, 4, MARK, 2)
    rows = (len(some) + 1) // 2 if len(some) > 5 else len(some)
    pitch = min(34, 290 / max(rows, 1))
    spot = lambda i: (80 + (i // rows) * 580, 366 - (i % rows) * pitch)
    for i, r in enumerate(some):
        plate.sign(r['pass'], spot(i)[0] + 7, spot(i)[1], 6)
    a, z = reel.begin(plate, frames)
    reel.text(heading, 80, 590, a, z, 54, room=1120, bold=True)
    reel.text(f"{len(results)} {'clip' if len(results) == 1 else 'clips'}, 30 frames per second, 65-bone Athlete V68 rig", 80, 528, a, z, 22, DIM)
    reel.text(f"{'All' if ok == len(results) else ok} {'' if ok == len(results) else 'of '}{len(results)} pass every motion and robe check"
              if len(results) > 1 else ('Passes' if ok else 'Does not pass') + ' every motion and robe check',
              80, 470, a, z, 28, INK, bold=True)
    if standin:
        reel.text('Shown on the test body with a preview robe, not on the final Athlete V68', 80, 432, a, z, 16, DIM)
    for i, r in enumerate(some):
        x, y = spot(i)
        t = reel.text(r['title'], x + 26, y, a, z, 17, room=230)
        note = 'pass' if r['pass'] else ', '.join(p.split(':')[0].lower() for p in r['problems'])
        reel.text(note, x + 40 + max(reel.width(t.text, t.font_size), 200), y, a, z, 14, DIM, room=290)


# ---------------------------------------------------------------- all of it

def make(arm, actions, results, a, out):
    """Everything the options ask for: a playable rig file, stills, the reel."""
    res, views = {r['action']: r for r in results}, list(PANES)
    if a.save_rig:
        qa_rigfile.save(arm, actions, a, views, camera_targets)
    if a.stills:
        d = os.path.join(out, 'stills')
        jobs = {act.name: (sorted({1, meta['frames'][1], *meta['hero_frames'], *(e['frame'] for e in meta['events'])}), views)
                for act, meta in actions}
        render(arm, actions, a, d, jobs)
        print(f'Stills in {d}')
    if not a.video:
        return None
    frames = os.path.abspath(a.frames_dir) if a.frames_dir else tempfile.mkdtemp(prefix='wsqa_')
    work = tempfile.mkdtemp(prefix='wsqa_hud_')
    try:
        if not a.compose_only:
            render(arm, actions, a, frames, every_frame(actions))
        if a.render_only:
            return None
        own = all(m['code'] for _, m in actions)
        path = os.path.join(out, 'water_stone_showcase.mp4' if own else 'showcase.mp4')
        t = time.time()
        reel = Reel(path, work)
        title_card(reel, results, 'Water & Stone bending' if own else 'Motion check', arm.name.startswith('STANDIN_'))
        for i, (act, meta) in enumerate(actions):
            for hold in (1, 2) if a.slow else (1,):
                chapter(reel, meta, res[act.name], os.path.join(frames, act.name), f'Clip {i + 1} of {len(actions)}', hold)
        length = (reel.t - 1) / 30
        reel.write()
        print(f'Showcase: {path} ({length:.0f} s, {os.path.getsize(path) / 1e6:.1f} MB, put together in {time.time() - t:.0f} s)')
        return path
    finally:
        shutil.rmtree(work, ignore_errors=True)
        if not a.frames_dir:
            shutil.rmtree(frames, ignore_errors=True)


def check_frames(actions, a):
    """--compose-only: every frame must be there and must show this version of the action. Asked before the slow tests."""
    for act, m in actions if a.compose_only else ():
        folder = os.path.join(a.frames_dir, act.name)
        for v in PANES:
            key = os.path.join(folder, v + '.key')
            if not os.path.exists(key) or open(key).read() != stamp(act, m, v, a):
                raise ws_rig.RigError(f'The {NAMES[v]} frames of {act.name} are missing or show another version; render them again.')
            gone = [f for f in range(1, m['frames'][1] + 1) if not os.path.exists(os.path.join(folder, f'{v}_{f:04d}.png'))]
            if gone:
                raise ws_rig.RigError(f'{len(gone)} {NAMES[v]} frames of {act.name} are missing, first: {gone[0]}')
