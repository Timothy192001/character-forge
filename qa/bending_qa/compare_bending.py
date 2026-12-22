"""Two versions of the same move side by side and in step, with both sets of numbers (headless Blender 4.3.2).

  blender -b NEW.blend -P qa/bending_qa/compare_bending.py -- --with OLD.blend --only W01 --out compare --video

--with is one of
  another .blend     the actions with the same move name are taken from it, whatever their version number
  a name or pattern  actions in the open file, such as "*_v01" or "Bend_E01_RockPunch"
  a video            such as a screen recording; say where each move is in it: --start W01=3.2 S04=1:05.5
--sync JET_ON        keeps that event in step instead of the first frame (or per move: --sync W01=JET_ON S04=DODGE_APEX)

Writes comparison.md, comparison.json and, with --video, comparison.mp4. Exit code: 0 = done, 1 = something that passed
before now fails, 2 = could not run. Actions from other files are only borrowed; the open .blend is never saved.
"""
import argparse
import fnmatch
import json
import math
import os
import shutil
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import bpy                                                        # noqa: E402

import run_bending_qa as qa                                       # noqa: E402  (also puts the kit on the path)
import build_water_stone as builder                               # noqa: E402
import qa_cameras as cams                                         # noqa: E402
import qa_diff                                                    # noqa: E402
import showcase                                                   # noqa: E402
import ws_rig                                                     # noqa: E402
from qa_cameras import H, W                                       # noqa: E402
from qa_hud import BAD, CARD, DIM, GOOD, INK, MARK, PAGE, Canvas, Reel, shown     # noqa: E402
from qa_limits import show                                        # noqa: E402

MOVIES = ('.mp4', '.mov', '.m4v', '.avi', '.mkv', '.webm')
BAND = 198                                                        # height of the numbers under the pictures
HALVES = ((0, 638), (642, 638))                                   # x and width of the left and the right side


# ---------------------------------------------------------------- the other version

def borrow(path, wanted):
    """Load actions from another .blend. Returns {temporary action: its name over there}."""
    if not os.path.exists(path):
        raise ws_rig.RigError(f'File not found: {path}')
    with bpy.data.libraries.load(path, link=False) as (src, dst):
        names = [n for n in src.actions if qa_diff.stem(n) in wanted]
        if not names:
            raise ws_rig.RigError(f'{os.path.basename(path)} has none of these moves. It has: '
                                  + (', '.join(src.actions[:12]) or 'no actions'))
        dst.actions = list(names)                                 # Blender swaps the names in its list for the actions
    return {a: n for a, n in zip(dst.actions, names) if a}


def per_move(words, what):
    """['W01=3.2', 'JET_ON'] -> {'W01': '3.2', None: 'JET_ON'}"""
    out = {}
    for w in words or ():
        k, eq, v = w.rpartition('=')
        if eq and not (k and v):
            raise ws_rig.RigError(f'--{what} {w}: expected MOVE=VALUE')
        out[k or None] = v
    return out


def for_move(table, meta):
    """Look a move up by code (W01), by name (WaterJet) or by the entry for all."""
    parts = meta['action'].split('_')
    return next((table[k] for k in (meta['action'], *(parts[2:3]), meta['code'], None) if k in table), None)


def movie_frames(path, start, count, folder, name, size, turn=0):
    """Pictures of a video from `start` seconds on, one per 1/30 s, whatever its own frame rate."""
    sc = bpy.data.scenes.new('WSQA_Movie')
    try:
        r = sc.render
        r.resolution_x, r.resolution_y, r.resolution_percentage = *size, 100
        r.image_settings.file_format, r.use_sequencer = 'PNG', True
        sc.view_settings.view_transform = 'Standard'
        sc.sequence_editor_create()
        s = sc.sequence_editor.sequences.new_movie(name='m', filepath=path, channel=1, frame_start=1, fit_method='ORIGINAL')
        e, n = s.elements[0], s.frame_final_duration
        if not e.orig_fps or n < 2:
            raise ws_rig.RigError(f'Blender cannot read this video: {path}')
        fps = e.orig_fps
        if start >= n / fps or start < 0:
            raise ws_rig.RigError(f'{os.path.basename(path)} is {n / fps:.1f} s long, but a move should start at {start:.1f} s.')
        wide, tall = (e.orig_height, e.orig_width) if turn % 180 else (e.orig_width, e.orig_height)
        s.transform.scale_x = s.transform.scale_y = min(size[0] / wide, size[1] / tall)
        s.transform.rotation = math.radians(turn)
        out = []
        with shown(sc):
            for i in range(count):
                f = min(max(round((start + i / 30) * fps) + 1, 1), n)
                out.append(os.path.join(folder, f'{name}_{f:06d}.png'))
                if not os.path.exists(out[-1]):
                    sc.frame_set(f)
                    r.filepath = out[-1]
                    bpy.ops.render.render(write_still=True, scene=sc.name)
        return out
    finally:
        bpy.data.scenes.remove(sc)


# ---------------------------------------------------------------- one move on screen

def chapter(reel, move, sides, views, count, hold=1):
    """sides: (before, now), each {name, meta, result or None, files: {view: [one file per video frame]}, wait}."""
    rows, n = move['metrics'], move['frames']
    plate = Canvas(W, H)
    plate.box(8, 8, W - 16, 112, CARD, 8)
    texts = []
    for (x, w), s in zip(HALVES, sides):
        plate.box(x + 8, 126, w - 16, 66, CARD, 8)
        if s['result']:
            words = showcase.feet_and_events(plate, reel, s['meta'], s['result']['per_frame'], x + 150, x + w - 22, 176)
            texts += [(t, tx, ty, dict(size=13)) for t, tx, ty in words]
        else:
            texts.append(('A video has no numbers to compare.', x + 20, 159, dict(size=14, color=DIM)))
    paired = sides[0]['result'] is not None
    for i, k in enumerate(qa_diff.notable(rows, 12)):
        r, x, y = rows[k], 22 + (i // 4) * 420, 103 - (i % 4) * 25
        texts.append((r['label'], x, y, dict(size=13, color=DIM, room=125)))
        unit = r['unit'].replace('deg/f²', 'deg').replace('mm/f', 'mm')
        now = dict(size=13, bold=True, color=INK if r['now_pass'] else BAD)
        if paired and r['before'] is not None:
            texts.append((show(r['before'], unit), x + 205, y, dict(size=13, align='RIGHT', color=INK if r['before_pass'] else BAD)))
            plate.arrow(x + 212, x + 224, y, DIM)
        texts.append((show(r['now'], unit), x + 232, y, now))
        good = r['change'] in qa_diff.GOOD
        word = qa_diff.WORDS[r['change']] if paired else ('≤ ' if r['rule'] == 'max' else '≥ ') + show(r['limit'], unit)
        texts.append((word, x + 312, y, dict(size=13, color=GOOD if paired and good else BAD if paired and r['change'] in qa_diff.POOR else DIM)))

    a, z = reel.begin(plate, n * hold + showcase.TAIL)
    head = H - cams.TOP
    reel.text(move['title'] + ('  (half speed)' if hold > 1 else ''), 20, head + 40, a, z, 28, room=860, bold=True)
    s = move['sync']
    reel.text('Both sides are in step at ' + (showcase.nice(s['event']) if s['event'] else 'the first frame'), 20, head + 14, a, z, 15, DIM, room=860)
    reel.text(count, W - 20, head + 42, a, z, 14, DIM, 'RIGHT')
    if paired:
        reel.text(qa_diff.tally(rows), W - 20, head + 18, a, z, 17, INK, 'RIGHT', room=380, bold=True)
    for (x, w), s, word in zip(HALVES, sides, ('Before', 'Now')):
        boxes = cams.arrange(views if s['result'] else ('video',), (x, BAND, w, H - cams.TOP - BAND))
        for v, box in boxes.items():
            reel.picture(s['files'][v], *box, a, z, hold=hold)
            if s['result']:
                reel.label(cams.NAMES[v], box[0] + 8, BAND + 18, a, z, 13)
        top = H - cams.TOP - 22
        reel.label(word, x + 8, top, a, z, 17, back=INK, color=PAGE, alpha=1., bold=True)
        used = 8 + reel.width(word, 17, True) + 14 + 6
        reel.label(s['name'], x + used, top, a, z, 13, room=w - used - 90)
        if s['result']:
            ok, m = s['result']['pass'], s['meta']['frames'][1]
            reel.label('PASS' if ok else 'FAIL', x + w - 8, top, a, z, 17, 'RIGHT', PAGE, GOOD if ok else BAD, 1., True)
            per, wait = s['result']['per_frame'], s['wait']
            at = [min(max(f - wait, 0), m - 1) for f in range(n)]
            reel.live([f'Frame {f + 1} of {m}' for f in at], x + 20, 176, a, hold, z, size=13, bold=True)
            reel.live([f"slide {show(per['foot_slide_mm'][f], 'mm')}" for f in at], x + 20, 156, a, hold, z, size=13, color=DIM)
            reel.live([f"hood gap {show(per['hood_margin_mm'][f], 'mm')}" for f in at], x + 20, 138, a, hold, z, size=13, color=DIM)
            reel.playhead(x + 150, x + w - 22, 167, 20, a + wait * hold, m * hold, z, since=a)
            showcase.callouts(reel, s['meta'], (x, BAND + 26, w, 0), a + wait * hold, z, hold)       # above the names of the views
    for t, x, y, look in texts:
        reel.text(t, x, y, a, z, **look)


def title_card(reel, rep, standin, frames=90):
    plate = Canvas(W, H)
    plate.box(80, 432, 60, 4, MARK, 2)
    a, z = reel.begin(plate, frames)
    reel.text('Before and now', 80, 600, a, z, 54, bold=True)
    reel.text(f"Left, before: {rep['before_source']}", 80, 536, a, z, 20, DIM, room=1120)
    reel.text(f"Right, now: {rep['now_source']}", 80, 504, a, z, 20, DIM, room=1120)
    if standin:
        reel.text('Shown on the test body with a preview robe, not on the final Athlete V68', 80, 464, a, z, 16, DIM)
    moves = rep['moves'][:24]
    rows = (len(moves) + 1) // 2 if len(moves) > 8 else len(moves)
    pitch = min(36, 380 / max(rows, 1))
    for i, m in enumerate(moves):
        x, y = 80 + (i // rows) * 580, 396 - (i % rows) * pitch
        reel.text(m['title'], x, y, a, z, 18, room=215)
        reel.text('' if m['before']['pass'] is None else qa_diff.tally(m['metrics']), x + 230, y, a, z, 15, DIM, room=310)


# ---------------------------------------------------------------- all of it

def options():
    p = argparse.ArgumentParser(prog='compare_bending.py', description='Two versions of the same move side by side.')
    qa.test_options(p)
    p.add_argument('--video', action='store_true', help='write the MP4 as well')
    showcase.render_options(p)
    p.add_argument('--with', dest='other', required=True, metavar='SOURCE', help='a .blend, an action name or pattern, or a video')
    p.add_argument('--sync', nargs='+', metavar='EVENT', help='event to keep in step, for all moves or as W01=JET_ON')
    p.add_argument('--start', nargs='+', metavar='W01=SECONDS', help='video only: when each move starts (or reaches --sync)')
    p.add_argument('--turn', type=int, choices=(0, 90, 180, 270), default=0, help='video only: rotate it clockwise')
    p.set_defaults(out='compare', views=['hero', 'side'])
    return p


def main():
    a = options().parse_args(builder.script_args())
    out = os.path.abspath(a.out)
    showcase.check_options(a)
    views = tuple(cams.PANES)
    if len(views) > 4:
        raise ws_rig.RigError('Choose at most four --views; every picture is shown twice.')
    cams.PANES.update(cams.arrange(views, (*HALVES[0][:1], BAND, HALVES[0][1], H - cams.TOP - BAND)))
    arm = builder.prepare(a)
    before = ws_rig.fingerprint(arm)
    now = qa.matching(a.match) if a.match else qa.collect(arm, set(a.only) if a.only else None, a.rebuild)[0]
    movie = a.other if a.other.lower().endswith(MOVIES) else None
    borrowed, sync, starts = {}, per_move(a.sync, 'sync'), per_move(a.start, 'start')
    try:
        if movie:
            if not os.path.exists(movie):
                raise ws_rig.RigError(f'File not found: {movie}')
            now = [x for x in now if for_move(starts, x[1]) is not None]
            if not now:
                raise ws_rig.RigError('Say where the moves are in the video, for example --start W01=3.2 S04=1:05.5')
            pairs = [(x, None) for x in now]
        else:
            if a.other.endswith('.blend'):
                old = borrowed = borrow(os.path.abspath(a.other), {qa_diff.stem(x.name) for x, _ in now})
            else:
                old = [x for x in bpy.data.actions if fnmatch.fnmatchcase(x.name, a.other) and qa.on_rig(x)]
            table = {x.name: x for x in old}
            byname = {x.name: (x, m) for x, m in now}
            pairs = [(byname[n], (table[o], {**qa.read_meta(table[o]), 'action': o, 'shown': borrowed.get(table[o], o)}))
                     for n, o in qa_diff.pair(list(byname), list(table))]
            if not pairs:
                raise ws_rig.RigError(f'Nothing to compare: {a.other} has no other version of ' + ', '.join(byname))
        both = [x for pair in pairs for x in pair if x]
        if a.share:
            return showcase.render_share(arm, showcase.share_of(both, a.share), a)
        showcase.check_frames(both, a)
        rep, work = compare(arm, pairs, a, sync, starts, movie)
        os.makedirs(out, exist_ok=True)
        with open(os.path.join(out, 'comparison.json'), 'w', encoding='utf-8') as f:
            json.dump(rep, f, indent=1)
        with open(os.path.join(out, 'comparison.md'), 'w', encoding='utf-8') as f:
            f.write(qa_diff.markdown(rep))
        print('Comparison:', os.path.join(out, 'comparison.md'))
        for m in rep['moves']:
            print(f"  {m['title']:24s} " + ('against the video' if movie else qa_diff.tally(m['metrics'])))
        if a.video:
            film(arm, work, rep, a, views, movie, out)
    finally:
        for x in borrowed:
            bpy.data.actions.remove(x)
    after = ws_rig.fingerprint(arm)
    if any(before[k] != after.get(k) for k in before):
        raise ws_rig.RigError('Existing animation or mesh data changed while comparing.')
    return int(any(r['change'] == 'broken' and r['gate'] for m in rep['moves'] for r in m['metrics'].values()))


def compare(arm, pairs, a, sync, starts, movie):
    """Measure both sides. Returns (comparison.json, what the film needs)."""
    acts = [x for new, old in pairs for x in (old, new) if x]
    res = {r['action']: r for r in qa.run(arm, acts, a.garments, gate_garment=a.gate_garment, body=a.body)}
    moves, work = [], []
    for new, old in pairs:
        meta, om = new[1], old and old[1]
        event = for_move(sync, meta)
        at = lambda m: next((e['frame'] for e in m['events'] if e['name'] == event), None)
        fn, fo = at(meta), at(om) if om else 1
        if event and (fn is None or fo is None):
            print(f"  {meta['title']}: no event {event} on both sides; in step at the first frame instead")
            event = None
        if not event:
            fn = fo = 1
        length, wait, old_wait = qa_diff.align(meta['frames'][1], om['frames'][1] if om else 1, fn, fo if om else fn)
        start = qa_diff.seconds(for_move(starts, meta)) - (fn - 1) / 30 if movie else 0
        r, o = res[meta['action']], old and res[om['action']]
        moves.append({'code': meta['code'], 'title': meta['title'], 'frames': length,
                      'before': {'name': om['shown'] if om else os.path.basename(movie), 'pass': o and o['pass']},
                      'now': {'name': meta['action'], 'pass': r['pass']}, 'metrics': qa_diff.compare(o, r),
                      'sync': {'event': event, 'now_frame': fn, 'before_frame': fo}})
        work.append((new, old, r, o, wait, old_wait, start))
    src = os.path.basename(movie or a.other) if movie or a.other.endswith('.blend') else f'{a.other} in the same file'
    here = os.path.basename(bpy.data.filepath) or 'the actions built from this folder'
    return {'schema': qa_diff.SCHEMA, 'before_source': src, 'now_source': here, 'rig': arm.name,
            'standin': arm.name.startswith('STANDIN_'), 'blender': bpy.app.version_string, 'moves': moves}, work


def film(arm, work, rep, a, views, movie, out):
    frames = os.path.abspath(a.frames_dir) if a.frames_dir else tempfile.mkdtemp(prefix='wsqa_')
    tmp = tempfile.mkdtemp(prefix='wsqa_hud_')
    try:
        acts = [x for new, old, *_ in work for x in (old, new) if x]
        if not a.compose_only:
            showcase.render(arm, acts, a, frames, showcase.every_frame(acts))
        if a.render_only:
            return
        reel = Reel(os.path.join(out, 'comparison.mp4'), tmp)
        title_card(reel, rep, rep['standin'])
        for i, (move, (new, old, r, o, wait, old_wait, start)) in enumerate(zip(rep['moves'], work)):
            def side(x, result, w):
                n, name = x[1]['frames'][1], x[0].name
                clip = [min(max(f - w, 1), n) for f in range(1, move['frames'] + 1)]
                return {'name': x[1].get('shown', name), 'meta': x[1], 'result': result, 'wait': w,
                        'files': {v: [os.path.join(frames, name, f'{v}_{f:04d}.png') for f in clip] for v in views}}
            left = side(old, o, old_wait) if old else {
                'name': os.path.basename(movie), 'result': None,
                'files': {'video': movie_frames(movie, start, move['frames'], os.path.join(tmp, 'movie'), f'm{i}',
                                                (HALVES[0][1], H - cams.TOP - BAND), a.turn)}}
            for hold in (1, 2) if a.slow else (1,):
                chapter(reel, move, (left, side(new, r, wait)), views, f'Move {i + 1} of {len(work)}', hold)
        length = (reel.t - 1) / 30
        reel.write()
        print(f"Video: {os.path.join(out, 'comparison.mp4')} ({length:.0f} s)")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
        if not a.frames_dir:
            shutil.rmtree(frames, ignore_errors=True)


if __name__ == '__main__':
    qa.finish(main)
