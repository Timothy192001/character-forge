"""The pictures: nothing overlaps on screen, and small videos are really made, read back and looked at (inside Blender 4.3.2)."""
import glob
import json
import os
import subprocess
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import support                                                    # noqa: E402

import bpy                                                        # noqa: E402
import numpy as np                                                # noqa: E402

import compare_bending                                            # noqa: E402
import good_motion                                                # noqa: E402
import qa_cameras as cams                                         # noqa: E402
import qa_diff                                                    # noqa: E402
import qa_limits as lim                                           # noqa: E402
import run_bending_qa as qa                                       # noqa: E402
import showcase                                                   # noqa: E402
import ws_moves                                                   # noqa: E402
import ws_rig                                                     # noqa: E402
from qa_cameras import BAND, H, TOP, W                            # noqa: E402
from qa_hud import BAD, GOOD, Canvas, Reel                        # noqa: E402

LONG = 'The Exceedingly Long Name Of A Move That Nobody Would Ever Want To Say Aloud Twice In A Row'


def result(meta, bad=False):
    """A made-up test result, with the widest numbers that can happen if bad."""
    n, rows = meta['frames'][1], {}
    for k, c in lim.limits_for(meta).items():
        value = {'max': 1234.5, 'min': -1234.5}[c.rule] if bad else c.limit
        rows[k] = {'value': value, 'limit': c.limit, 'rule': c.rule, 'unit': c.unit, 'gate': c.gate, 'pass': lim.verdict(c, value), 'frame': n, 'label': c.label}
    line = lambda k: [rows[k]['value'] * (f % 7) / 6 for f in range(n)]
    per = {k: line(k) for k in showcase.CURVES}
    per.update(foot_slide_l_mm=line('foot_slide_mm'), foot_slide_r_mm=line('foot_slide_mm'), joint_violations=[1234 * bad] * n,
               face_visible_pct=[100.] * n, planted_l=[f % 9 > 3 for f in range(n)], planted_r=[f % 5 > 1 for f in range(n)])
    return {'action': meta['action'], 'title': meta['title'], 'pass': not bad, 'frames': n, 'metrics': rows, 'per_frame': per,
            'problems': [f'{x["label"]}: too much' for x in rows.values() if not x['pass']]}


def nasty(n=60):
    """A clip whose texts are all too long and whose events crowd together."""
    names = ('SHOCKWAVE_LEAVES_THE_GROUND', 'A', 'WATER_GATHERS_AROUND_BOTH_HANDS', 'ON', 'IMPACT_WITH_A_LONG_NAME', 'OFF', 'RECOVERED')
    return {'action': 'BendWS_W01_' + LONG.replace(' ', '') + '_v02', 'code': 'W01', 'title': LONG, 'purpose': (LONG + ', ') * 4, 'mirrored': True, 'fps': 30,
            'frames': [1, n], 'events': [{'name': x, 'frame': f} for x, f in zip(names, (1, 2, 5, 30, 31, 32, n))], 'hero_frames': [], 'platform': False}


class Screens(unittest.TestCase):
    """Every text has its own place, inside the picture and at least 13 pixels high, whatever the clip is called."""

    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        for v in cams.VIEWS:                                      # stands for the rendered frames
            Canvas(8, 8).save(os.path.join(cls.tmp.name, f'{v}_0001.png'))

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def tearDown(self):
        cams.use(cams.LAYOUTS['reel'])

    def reel(self, draw, what, cut=True):
        """Draw on a new timeline and look for overlaps; cut: texts may be shortened."""
        r = Reel('unused.mp4', self.tmp.name)
        try:
            draw(r)
            self.assertGreater(len(r.words), 5)
            self.assertEqual(r.clashes()[:5], [], what)
            if not cut:
                self.assertEqual({s for *_, s, _ in r.words if '…' in s}, set(), what)
        finally:
            r.close()

    def test_every_clip_of_the_kit(self):
        for m in ws_moves.library():
            meta = {'action': m.action, 'code': m.code, 'title': m.title, 'purpose': m.purpose, 'frames': [1, m.frames], 'events': m.events, 'platform': m.platform}
            self.reel(lambda r: showcase.chapter(r, meta, result(meta), self.tmp.name, 'Clip 10 of 12'), m.title, cut=False)

    def test_worst_case_in_every_layout(self):
        meta = nasty()
        for name, views in cams.LAYOUTS.items():
            cams.use(views)
            self.reel(lambda r: showcase.chapter(r, meta, result(meta, True), self.tmp.name, 'Clip 88 of 88', 2), name)

    def test_title_cards(self):
        for n in (1, 2, 5, 6, 12, 13, 24, 40):
            for bad in (False, True):
                some = [{**result(nasty(3), bad), 'title': LONG if bad else 'Rising Water Column'} for _ in range(n)]
                self.reel(lambda r: showcase.title_card(r, some, 'Water & Stone bending', True), (n, bad))
                row = {'title': some[0]['title'], 'before': {'pass': not bad}, 'metrics': qa_diff.compare(result(nasty(3), True), some[0])}
                rep = {'before_source': LONG * 2, 'now_source': 'New.blend', 'moves': [row] * n}
                self.reel(lambda r: compare_bending.title_card(r, rep, True), ('comparison', n, bad))

    def test_comparisons(self):
        meta = nasty()
        for views in (('hero',), ('hero', 'side'), ('hero', 'side', 'back', 'top')):
            files = {v: [os.path.join(self.tmp.name, f'{v}_0001.png')] * 70 for v in (*views, 'hero')}
            side = lambda bad, wait: {'name': meta['action'], 'meta': meta, 'result': result(meta, bad), 'files': files, 'wait': wait}
            film = {'name': LONG + '.mp4', 'result': None, 'files': {'video': files['hero']}}
            for left in (side(True, 0), side(False, 10), film):
                now = side(left['result'] is None or left['result']['pass'], 4)
                move = {'title': LONG, 'frames': 70, 'metrics': qa_diff.compare(left['result'], now['result']), 'sync': {'event': 'IMPACT_WITH_A_LONG_NAME'}}
                self.reel(lambda r: compare_bending.chapter(r, move, (left, now), views, 'Move 88 of 88', 2), (views, left['name'][:9]))


# ---------------------------------------------------------------- real videos

def blender(script, *options, file=None):
    """Start a script the way a person would. Returns (exit code, output)."""
    cmd = [bpy.app.binary_path, '-b', *([file] if file else ['--factory-startup']), '-P', os.path.join(support.QA, script), '--', *options]
    p = subprocess.run(cmd, capture_output=True, text=True, errors='replace')
    return p.returncode, p.stdout + p.stderr


def pixels(path):
    """A picture as (height, width, 3), the first row at the bottom."""
    im = bpy.data.images.load(path)
    a = np.empty(im.size[0] * im.size[1] * 4, np.float32)
    im.pixels.foreach_get(a)
    a = a.reshape(im.size[1], im.size[0], 4)[..., :3]
    bpy.data.images.remove(im)
    return a


class Videos(unittest.TestCase):
    """Two versions of a tiny clip, filmed and compared by separate Blenders that are started like Tim starts them."""

    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.at = lambda _, *p: os.path.join(cls.tmp.name, *p)
        cls.arm, body = support.standin()
        for version, n, hit in ((1, 10, 7), (2, 8, 4)):
            m = good_motion.strike(body)
            m.cut(n)
            m.meta['events'] = [{'name': 'HIT', 'frame': hit, 'cue': 'low'}]
            act = ws_rig.write_action(cls.arm, f'BendWS_W01_Tiny_v0{version}', m.frames, [], {'ws_metadata': json.dumps({**m.meta, 'action': f'BendWS_W01_Tiny_v0{version}'})})
            act.use_fake_user = True
        cls.blend, cls.old = cls.at(None, 'tiny.blend'), cls.at(None, 'old.blend')
        bpy.ops.wm.save_as_mainfile(filepath=cls.blend, copy=True)
        bpy.data.actions.remove(bpy.data.actions['BendWS_W01_Tiny_v02'])      # an older file: the same name, another motion
        bpy.data.actions['BendWS_W01_Tiny_v01'].name = 'BendWS_W01_Tiny_v02'
        bpy.ops.wm.save_as_mainfile(filepath=cls.old, copy=True)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def film(self, path, frames, *look):
        """Size, speed and length of a video; returns the wanted frames as pictures."""
        clip = bpy.data.movieclips.load(path)
        self.assertEqual((tuple(clip.size), round(clip.fps, 3), clip.frame_duration), ((W, H), 30., frames))
        bpy.data.movieclips.remove(clip)
        name = os.path.basename(path)[:-4]
        return [pixels(compare_bending.movie_frames(path, (f - 1) / 30, 1, self.tmp.name, name, (W, H))[0]) for f in look]

    def lively(self, picture, x, y, w, h, what):
        """Something can be seen in this part of the picture."""
        part = picture[y:y + h, x:x + w]
        self.assertGreater(part.mean(), .03, what + ' is black')
        self.assertGreater(part.std(), .02, what + ' is empty')

    def test_reel_in_shares(self):
        """Two Blenders share the work, a third puts the reel together; a second round has nothing left to render."""
        frames, out = self.at('frames'), self.at('out')
        common = ('--match', 'BendWS_W01_Tiny_*', '--samples', '1', '--views', 'hero', 'side', '--frames-dir', frames, '--out', out)
        work = [subprocess.Popen([bpy.app.binary_path, '-b', self.blend, '-P', os.path.join(support.QA, 'run_bending_qa.py'), '--', *common, '--share', f'{k}/2'],
                                 stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL) for k in (1, 2)]
        self.assertEqual([p.wait() for p in work], [0, 0])
        made = {f: os.path.getmtime(f) for f in glob.glob(os.path.join(frames, '*', '*.png'))}
        self.assertEqual(len(made), 2 * (10 + 8))
        code, text = blender('run_bending_qa.py', *common, '--compose-only', '--slow', file=self.blend)
        self.assertEqual(code, 1, text)                           # such a short clip cannot pass every check, and must say so
        self.assertEqual(made, {f: os.path.getmtime(f) for f in glob.glob(os.path.join(frames, '*', '*.png'))})
        length = 90 + sum(n + 24 + 2 * n + 24 for n in (10, 8))
        title, a, b, end = self.film(os.path.join(out, 'water_stone_showcase.mp4'), length, 45, 92, 99, length)
        self.lively(title, 80, 300, 900, 330, 'title card')
        cams.use(('hero', 'side'))
        for v, box in cams.PANES.items():
            self.lively(a, *box, v)
        cams.use(cams.LAYOUTS['reel'])
        self.lively(a, 0, 0, W, BAND, 'numbers')
        self.lively(end, 0, 0, W, BAND, 'last frame')
        self.assertGreater(np.abs(a[BAND:H - TOP] - b[BAND:H - TOP]).max(), .2, 'the figure does not move')
        self.assertGreater(np.abs(a[:BAND] - b[:BAND]).max(), .2, 'the numbers do not change')
        chip = a[H - TOP + 16:H - TOP + 20, 1170:1264].mean((0, 1))
        self.assertLess(np.abs(chip - BAD).max(), .06)            # FAIL is red, not green
        self.assertGreater(np.abs(chip - GOOD).max(), .3)

        with open(os.path.join(out, 'report.json'), encoding='utf-8') as f:
            self.assertFalse(json.load(f)['passed'])
        code, text = blender('run_bending_qa.py', *common, '--samples', '2', '--compose-only', file=self.blend)
        self.assertEqual(code, 2)                                 # frames made with other settings are not passed off as new
        self.assertIn('missing or show another version', text)

    def test_comparison(self):
        """With an older file, and with another action in the same file: the same numbers."""
        out, moves = self.at('versions'), []
        for other, *more in (('*_Tiny_v01',), (self.old, '--samples', '1', '--views', 'hero', '--video')):
            code, text = blender('compare_bending.py', '--match', '*_Tiny_v02', '--with', other, '--sync', 'HIT', '--out', out, *more, file=self.blend)
            self.assertIn(code, (0, 1), text)
            with open(os.path.join(out, 'comparison.json'), encoding='utf-8') as f:
                moves += json.load(f)['moves']
        self.assertEqual([m.pop('before')['name'] for m in moves], ['BendWS_W01_Tiny_v01', 'BendWS_W01_Tiny_v02'])
        self.assertEqual(moves[0], moves[1])
        move = moves[0]
        self.assertEqual((move['sync'], move['frames']), ({'event': 'HIT', 'now_frame': 4, 'before_frame': 7}, 11))
        self.assertEqual(code, int(any(r['gate'] and r['change'] == 'broken' for r in move['metrics'].values())))
        title, a, b = self.film(os.path.join(out, 'comparison.mp4'), 90 + 11 + 24, 45, 91, 101)
        self.lively(title, 80, 380, 900, 250, 'title card')
        for x, w in compare_bending.HALVES:
            self.lively(a, x, compare_bending.BAND, w, H - TOP - compare_bending.BAND, 'half')
            self.assertGreater(np.abs(a - b)[compare_bending.BAND:H - TOP, x:x + w].max(), .2, 'one half stands still')

    def test_comparison_with_a_recording(self):
        """A 60 frames-per-second upright video beside the clip: the right moment, the whole picture."""
        sc = bpy.data.scenes.new('Recording')
        sc.sequence_editor_create()
        r = sc.render
        r.resolution_x, r.resolution_y, r.fps, r.use_sequencer, r.filepath = 180, 320, 60, True, self.at('phone.mp4')
        r.image_settings.file_format = 'FFMPEG'
        r.ffmpeg.format, r.ffmpeg.codec, r.ffmpeg.constant_rate_factor, r.ffmpeg.audio_codec = 'MPEG4', 'H264', 'HIGH', 'NONE'
        sc.view_settings.view_transform = 'Standard'
        sc.frame_end = 60
        for f in range(60):                                       # every frame is a little brighter than the one before
            s = sc.sequence_editor.sequences.new_effect(name=str(f), type='COLOR', channel=1, frame_start=f + 1, frame_end=f + 2)
            s.color = [f / 60] * 3
        bpy.ops.render.render(animation=True, scene=sc.name)
        bpy.data.scenes.remove(sc)
        files = compare_bending.movie_frames(self.at('phone.mp4'), .5, 4, self.tmp.name, 'phone', (320, 320))
        grey = [pixels(f)[160, 160, 0] * 60 for f in files]
        self.assertLess(np.abs(np.subtract(grey, (30, 32, 34, 36))).max(), .8)
        side = pixels(files[0])[160]
        self.assertEqual((side[60, 0] > .3, side[80, 0] > .3), (False, True))       # upright, with empty space beside it
        lying = pixels(compare_bending.movie_frames(self.at('phone.mp4'), .5, 1, self.tmp.name, 'lying', (320, 320), 90)[0])
        self.assertEqual((lying[60, 160, 0] > .3, lying[160, 10, 0] > .3), (False, True))

        out = self.at('recording')
        code, text = blender('compare_bending.py', '--match', '*_Tiny_v02', '--with', self.at('phone.mp4'), '--start', 'Tiny=0.4', '--samples', '1',
                             '--out', out, '--video', file=self.blend)
        self.assertEqual(code, 0, text)
        a, = self.film(os.path.join(out, 'comparison.mp4'), 90 + 8 + 24, 95)
        band = compare_bending.BAND
        self.assertGreater(a[band + 200, 319].mean(), .3)
        self.lively(a, 642, band, 638, H - TOP - band, 'our side')

    def test_exit_codes(self):
        """0 = all passed, 1 = a check failed (see above), 2 = could not run."""
        jobs = {0: (None, '--standin', '--only', 'Dodge'), 2: (None, '--only', 'Dodge')}
        for want, (file, *options) in jobs.items():
            code, text = blender('run_bending_qa.py', *options, '--out', self.at(f'exit{want}'), file=file)
            self.assertEqual(code, want, text)
        self.assertIn('ERROR:', text)


class RigFile(unittest.TestCase):
    """--save-rig: the copy opens, plays the same motion in front of every camera and leaves the original alone."""

    def test_opens_and_plays(self):
        with tempfile.TemporaryDirectory() as tmp:
            arm, body = support.standin()
            m = good_motion.dodge(body)
            m.cut(20)
            act = ws_rig.write_action(arm, 'BendWS_S04_TinyDodge_v01', m.frames, [], {'ws_metadata': json.dumps({**m.meta, 'action': 'BendWS_S04_TinyDodge_v01'})})
            act.use_fake_user = True
            path, args = os.path.join(tmp, 'rig.blend'), qa.options().parse_args(['--views', 'hero', 'top', '--save-rig', os.path.join(tmp, 'rig.blend')])
            showcase.check_options(args)
            try:
                showcase.make(arm, [(act, qa.read_meta(act))], [], args, tmp)
            finally:
                cams.use(cams.LAYOUTS['reel'])
            bpy.ops.wm.open_mainfile(filepath=path)
            sc = bpy.context.window.scene
            self.assertEqual((sc.name, sc.frame_end), ('Bending showcase', 2 * (20 + 15)))
            marks = [(m.frame, m.camera.name) for m in sorted(sc.timeline_markers, key=lambda m: m.frame) if m.camera]
            self.assertEqual(marks, [(1, 'WSQA_Camera front 3/4'), (36, 'WSQA_Camera top')])
            arm, twin, disc = (bpy.data.objects[n] for n in ('STANDIN_AthleteV68', 'Showcase_STANDIN_AthleteV68', 'WSQA_Platform'))
            self.assertIs(arm.data, twin.data)
            self.assertFalse(arm.animation_data and (arm.animation_data.action or len(arm.animation_data.nla_tracks)))
            for f in (1, 12, 47):                                 # the twin really does the move, in both views
                sc.frame_set(f)
                want = m.frames[(f - 1) % 35][1]
                now = twin.evaluated_get(bpy.context.evaluated_depsgraph_get())
                for b in ('hand_l', 'Head', 'foot_r'):
                    self.assertLess((now.matrix_world @ now.pose.bones[b].head - type(now.location)(want[b])).length, 1e-4, (f, b))
                self.assertFalse(disc.evaluated_get(bpy.context.evaluated_depsgraph_get()).hide_viewport)
                self.assertEqual(sc.camera.name, 'WSQA_Camera front 3/4' if f < 36 else 'WSQA_Camera top')


if __name__ == '__main__':
    support.main(__name__)
