"""Everything that is drawn around the pictures: a small canvas for shapes and graphs, and the video timeline.

Shapes are painted with numpy into one background plate per clip; numbers and the moving playhead are strips in
Blender's own video editor, which also lays out the pictures and writes the MP4. No outside tools are needed.
"""
import os
from contextlib import contextmanager

import blf
import bpy
import numpy as np

from qa_cameras import H, W

hexa = lambda s: tuple(int(s[i:i+2], 16) / 255 for i in (1, 3, 5))
PAGE, CARD, LINE = hexa('#0b0f15'), hexa('#10161e'), hexa('#2a323d')
INK, DIM = hexa('#f2f4f7'), hexa('#9fabb9')
GOOD, BAD, MARK = hexa('#2fbf5b'), hexa('#ff6b61'), hexa('#f5b83d')            # always with a sign or a word, never alone
SERIES = (hexa('#3987e5'), hexa('#d95926'), hexa('#9085e9'))                   # checked for colour-blind viewers on CARD
LEAST = 13                                                        # smallest text in the 1280 x 720 picture


class Canvas:
    """A picture with y counted from the bottom, painted at twice its size and then averaged for smooth edges."""

    def __init__(self, w, h, color=PAGE, up=2):
        self.w, self.h, self.up = w, h, up
        self.px = np.empty((h * up, w * up, 3), np.float32)
        self.px[:] = color

    def _paint(self, x0, y0, x1, y1, cover, color, alpha=1.):
        """cover(x, y) -> 0..1 on a grid of pixel centres inside the given bounds."""
        u = self.up
        a, b = max(int(x0 * u) - 1, 0), min(int(np.ceil(x1 * u)) + 1, self.w * u)
        c, d = max(int(y0 * u) - 1, 0), min(int(np.ceil(y1 * u)) + 1, self.h * u)
        if a >= b or c >= d:
            return
        x, y = np.meshgrid((np.arange(a, b) + .5) / u, (np.arange(c, d) + .5) / u)
        k = (np.clip(cover(x, y), 0, 1) * alpha)[..., None]
        self.px[c:d, a:b] = self.px[c:d, a:b] * (1 - k) + np.array(color, np.float32) * k

    def box(self, x, y, w, h, color, r=0., alpha=1.):
        cx, cy = x + w / 2, y + h / 2

        def cover(px, py):
            dx, dy = np.abs(px - cx) - (w / 2 - r), np.abs(py - cy) - (h / 2 - r)
            return .5 - self.up * (np.hypot(np.maximum(dx, 0), np.maximum(dy, 0)) + np.minimum(np.maximum(dx, dy), 0) - r)
        self._paint(x, y, x + w, y + h, cover, color, alpha)

    def line(self, pts, color, width=2., alpha=1.):
        pts = np.asarray(pts, float)
        pad = width
        x0, y0 = pts.min(0) - pad
        x1, y1 = pts.max(0) + pad

        def cover(px, py):
            best = np.full(px.shape, np.inf)
            for a, b in zip(pts[:-1], pts[1:]):
                d = b - a
                t = np.clip(((px - a[0]) * d[0] + (py - a[1]) * d[1]) / max(d @ d, 1e-9), 0, 1)
                best = np.minimum(best, np.hypot(px - a[0] - d[0] * t, py - a[1] - d[1] * t))
            return .5 - self.up * (best - width / 2)
        self._paint(x0, y0, x1, y1, cover, color, alpha)

    def dashes(self, x0, x1, y, color, width=1.5, on=6, off=4):
        for x in np.arange(x0, x1, on + off):
            self.box(x, y - width / 2, min(on, x1 - x), width, color)

    def disc(self, x, y, r, color):
        self.box(x - r, y - r, 2 * r, 2 * r, color, r)

    def sign(self, ok, x, y, s=5.):
        """A tick or a cross centred on x, y."""
        if ok:
            self.line([(x - s, y), (x - s * .25, y - s * .75), (x + s, y + s * .8)], GOOD, 2.)
        else:
            self.line([(x - s * .8, y - s * .8), (x + s * .8, y + s * .8)], BAD, 2.2)
            self.line([(x - s * .8, y + s * .8), (x + s * .8, y - s * .8)], BAD, 2.2)

    def arrow(self, x0, x1, y, color):
        self.line([(x0, y), (x1, y)], color, 1.5)
        self.line([(x1 - 4, y + 4), (x1, y), (x1 - 4, y - 4)], color, 1.5)

    def save(self, path):
        u = self.up
        a = self.px.reshape(self.h, u, self.w, u, 3).mean((1, 3))
        im = bpy.data.images.new('WSQA_canvas', self.w, self.h, alpha=False)
        im.pixels.foreach_set(np.dstack([a, np.ones(a.shape[:2])]).astype(np.float32).ravel())
        os.makedirs(os.path.dirname(path), exist_ok=True)
        im.filepath_raw, im.file_format = path, 'PNG'
        im.save()
        bpy.data.images.remove(im)
        return path


@contextmanager
def shown(scene):
    """Make this the scene in Blender's window for a while; videos stay black in any other scene."""
    old = bpy.context.window.scene
    bpy.context.window.scene = scene
    try:
        yield scene
    finally:
        bpy.context.window.scene = old


def runs(values):
    """(start, end) of every stretch of equal neighbours, end not included."""
    i = 0
    for j in range(1, len(values) + 1):
        if j == len(values) or values[j] != values[i]:
            yield i, j
            i = j


class Reel:
    """A video timeline. Places are pixels from the bottom left; times are video frames, the end is not included."""

    LAYERS = {'back': 1, 'picture': 2, 'shade': 11, 'text': 33}   # first channel of each; Blender has 128

    def __init__(self, path, folder):
        sc = self.sc = bpy.data.scenes.new('WSQA_Reel')
        sc.sequence_editor_create()
        self.sq, self.folder, self.path = sc.sequence_editor.sequences, folder, path
        r = sc.render
        r.resolution_x, r.resolution_y, r.resolution_percentage = W, H, 100
        r.fps, r.fps_base = 30, 1
        r.use_sequencer = True
        r.image_settings.file_format = 'FFMPEG'
        r.ffmpeg.format, r.ffmpeg.codec = 'MPEG4', 'H264'
        r.ffmpeg.constant_rate_factor, r.ffmpeg.ffmpeg_preset = 'HIGH', 'GOOD'
        r.ffmpeg.gopsize, r.ffmpeg.audio_codec = 15, 'NONE'
        r.filepath = path
        sc.view_settings.view_transform = 'Standard'
        fonts = bpy.utils.system_resource('DATAFILES', path='fonts')
        inter = os.path.join(fonts, 'Inter.woff2')
        self.font = bpy.data.fonts.load(inter, check_existing=True) if os.path.exists(inter) else None
        self.face = blf.load(inter if self.font else os.path.join(fonts, 'DejaVuSansMono.woff2'))
        self.t, self.n, self.used, self.words = 1, 0, dict(self.LAYERS), []

    # ---- text that always fits
    def width(self, s, size, bold=False):
        blf.size(self.face, size)
        return blf.dimensions(self.face, s)[0] * (1.09 if bold else 1.)

    def fit(self, s, size, room, least=LEAST, bold=False):
        """Shrink the text until it fits into room pixels; if it still does not at the least size, shorten it."""
        while size > least and self.width(s, size, bold) > room:
            size -= .5
        while len(s) > 1 and self.width(s, size, bold) > room:
            s = s.rstrip('…')[:-1].rstrip() + '…'
        return s, size

    # ---- strips
    def slot(self, layer):
        """A channel that is free until the next chapter."""
        ch = self.used[layer]
        self.used[layer] += 1
        top = min((v for v in self.LAYERS.values() if v > self.LAYERS[layer]), default=129)
        if ch >= top:
            raise RuntimeError(f'Too many things on screen at once ({layer}).')
        return ch

    def begin(self, plate, frames):
        """Start a chapter of this many video frames on a background picture. Returns (first frame, end)."""
        a, z = self.t, self.t + frames
        self.used, self.t = dict(self.LAYERS), z
        self.picture([plate.save(os.path.join(self.folder, f'plate_{a:05d}.png'))], 0, 0, W, H, a, z, 'back')
        return a, z

    def _strip(self, kind, a, b, ch):
        self.n += 1
        s = self.sq.new_effect(name=f's{self.n}', type=kind, channel=ch, frame_start=a, frame_end=b)
        s.blend_type = 'ALPHA_OVER'
        return s

    def text(self, s, x, y, a, b, size=15, color=INK, align='LEFT', room=None, bold=False, ch=None):
        if room:
            s, size = self.fit(s, size, room, bold=bold)
        t = self._strip('TEXT', a, b, ch or self.slot('text'))
        t.text, t.font_size, t.color, t.location = s, size, (*color, 1), (x / W, y / H)
        if self.font:
            t.font = self.font
        t.use_bold = bold
        if hasattr(t, 'anchor_x'):                                # Blender 4.4 renamed these
            t.anchor_x, t.anchor_y, t.alignment_x = align, 'CENTER', align
        else:
            t.align_x, t.align_y = align, 'CENTER'
        t.use_shadow = False
        w = self.width(s, size, bold)
        x0 = x - {'LEFT': 0, 'CENTER': w / 2, 'RIGHT': w}[align]
        self.words.append((a, b, x0, y - size * .6, x0 + w, y + size * .6, s, size))
        return t

    def live(self, values, x, y, a, hold, z, **k):
        """One text per clip frame, or (text, colour); equal neighbours share a strip. The last one stays until z."""
        ch = self.slot('text')
        for i, j in runs(values):
            s, color = values[i] if isinstance(values[i], tuple) else (values[i], k.get('color', INK))
            if s:
                self.text(s, x, y, a + i * hold, z if j == len(values) else a + j * hold, ch=ch, **{**k, 'color': color})

    def lamp(self, on, x, y, a, hold, z, r=6.5):
        """A light at x, y that is lit on the clip frames where on is true. The plate shows it switched off."""
        path, size, ch = os.path.join(self.folder, 'lamp.png'), 18, self.slot('shade')
        if not os.path.exists(path):
            c = Canvas(size, size, CARD)
            c.disc(size / 2, size / 2, r, MARK)
            c.save(path)
        for i, j in runs(on):
            if on[i]:
                self.picture([path], x - size // 2, y - size // 2, size, size, a + i * hold, z if j == len(on) else a + j * hold, ch=ch)

    def fill(self, color, x, y, w, h, a, b, alpha=1., layer='shade', ch=None):
        c = self._strip('COLOR', a, b, ch or self.slot(layer))
        c.color, c.blend_alpha = color, alpha
        c.transform.scale_x, c.transform.scale_y = w / W, h / H
        c.transform.offset_x, c.transform.offset_y = x + w / 2 - W / 2, y + h / 2 - H / 2
        return c

    def label(self, s, x, y, a, b, size=14, align='LEFT', color=INK, back=PAGE, alpha=.62, bold=False, room=None, ch=None):
        """Text on its own small box, for use on top of pictures. ch: (box, text) channels to reuse."""
        s, size = self.fit(s, size, room or W, bold=bold)
        w = self.width(s, size, bold) + 14
        x0 = x - {'LEFT': 0, 'CENTER': w / 2, 'RIGHT': w}[align]
        self.fill(back, x0, y - size * .85, w, size * 1.7, a, b, alpha, ch=ch and ch[0])
        self.text(s, x0 + 7, y, a, b, size, color, bold=bold, ch=ch and ch[1])

    def picture(self, files, x, y, w, h, a, z, layer='picture', hold=1, ch=None):
        """An image sequence at its own size, centred on the box; every file stays for hold frames, the last until z."""
        names = [f for f in files for _ in range(hold)]
        names += [files[-1]] * (z - a - len(names)) if len(files) > 1 else []
        self.n += 1
        s = self.sq.new_image(name=f'p{self.n}', filepath=names[0], channel=ch or self.slot(layer), frame_start=a,
                              fit_method='ORIGINAL')
        for f in names[1:z-a]:
            s.elements.append(os.path.basename(f))
        s.frame_final_end = z
        s.colorspace_settings.name = 'sRGB'
        s.transform.offset_x, s.transform.offset_y = x + w / 2 - W / 2, y + h / 2 - H / 2
        s.blend_type = 'ALPHA_OVER'
        return s

    def playhead(self, x0, x1, y, h, a, frames, z, since=None):
        """A thin line that travels from x0 to x1 in this many video frames from a on; it waits before and after."""
        s = self.fill(INK, x0 - 1, y, 2, h, a if since is None else since, z)
        for f, x in ((a, x0), (a + frames - 1, x1)):
            s.transform.offset_x = x - W / 2
            s.transform.keyframe_insert('offset_x', frame=f)
        path = s.transform.path_from_id('offset_x')
        for c in self.sc.animation_data.action.fcurves:
            if c.data_path == path:
                for k in c.keyframe_points:
                    k.interpolation = 'LINEAR'

    # ---- checks and output
    def clashes(self):
        """Texts that overlap in time and place, run off the picture or are too small to read."""
        bad = []
        for i, (a, b, x0, y0, x1, y1, s, size) in enumerate(self.words):
            if x0 < 0 or x1 > W or y0 < 0 or y1 > H or size < LEAST:
                bad.append(f'{s!r} is off the picture or too small')
            for c, d, u0, v0, u1, v1, r, _ in self.words[:i]:
                if a < d and c < b and x0 < u1 and u0 < x1 and y0 < v1 and v0 < y1:
                    bad.append(f'{s!r} overlaps {r!r} at video frame {max(a, c)}')
        return bad

    def close(self):
        act = self.sc.animation_data and self.sc.animation_data.action
        bpy.data.scenes.remove(self.sc)
        if act:
            bpy.data.actions.remove(act)

    def write(self):
        self.sc.frame_start, self.sc.frame_end = 1, self.t - 1
        try:
            with shown(self.sc):
                bpy.ops.render.render(animation=True, scene=self.sc.name)
        finally:
            self.close()
        if not os.path.exists(self.path) or os.path.getsize(self.path) < 5000:
            raise OSError(f'The video was not written: {self.path}')
