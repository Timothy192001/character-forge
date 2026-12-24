"""The skin of a fighter: one set of 2048 px pictures for everything that is ever bare (head, ears, neck, hands, wrists).

MakeHuman's photo skins (CC0) spend most of their pixels on parts that clothes cover, and light, make-up and shaved heads are
baked in. So the bare parts get a layout of their own in which the face has 0.2 mm per pixel, the photo gives only the natural
unevenness of real skin (its light is taken out), and the rest is painted from places on the face that are the same for
everybody: `Q`, the point's place on MakeHuman's neutral head (dm). Colour, relief and gloss come from the same marks, so a pore
is a pit, a freckle is not.

Pictures: colour (occlusion tinted red, as light bleeds through skin), normal map, and occlusion / roughness.
"""
import copy
import hashlib
import json
import os
import subprocess
import tempfile
from functools import lru_cache
from pathlib import Path

import numpy as np

import body as human
from body import N, SKIN, base_mesh, step, unit
from parts import Material, Part, vertex_normals
from thin import bent, thin

SIZE = 2048
SOURCE = Path(__file__).read_bytes()                            # finished pictures are kept until this program changes
SKINS = os.path.join(human.rig.ROOT, 'assets', 'makehuman', 'system', 'skins')
HEAD, EAR, HAND, NECK, WRIST = range(5)
BODY = 5                                                          # trunk and arms: pictures of their own, see skin_body.py
# MakeHuman's picture: mirror line of the head, sum of both hands' u
MIDDLE_V, HAND_U = .4833, 1.1245
EAR_AT, EAR_R = np.array([.846, .625]), .0225
NAILS = {1: (8182, 8183, 8184, 8185), 2: (7508, 7509, 8230, 7511, 7510, 8231),
         3: (7692, 7693, 7694, 7695, 7696, 7697, 8268, 8269),
         # quads of the left hand's nails, thumb first ...
         4: (7880, 7881, 7882, 7883, 8306, 8307), 5: (8066, 8067, 8068, 8069, 8344, 8345)}
SLIT = 12394                                                      # from this quad on: the dark gap between the lips
NAIL_EDGE = (8180, 8181, 7506, 7507, 8420, 8421, 7878, 7879, 8064, 8065)                    # ... and of their free white edges


# ------------------------------------------------------------------------------------------------ the layout

@lru_cache(None)
def islands():
    """The number of the connected piece of MakeHuman's picture that each skin quad lies in."""
    ft = human.skin_faces()[1]
    new = np.arange(len(base_mesh()[1]))
    while True:
        low = new[ft].min(1)
        after = new.copy()
        for k in range(4):
            np.minimum.at(after, ft[:, k], low)
        after = after[after]
        if (after == new).all():
            return np.unique(new[ft[:, 0]], return_inverse=True)[1]
        new = after


def _stretch(lo, hi, soft, pixels):
    """A map from a picture coordinate to pixels that gives the range `soft` full size and the rest a third of it."""
    x = np.linspace(lo, hi, 2000)
    a, b, fade = soft
    w = .3 + .7 * step((x - a + fade) / fade) * (1 - step((x - b) / fade))
    y = np.concatenate([[0], np.cumsum((w[1:] + w[:-1]) / 2)])
    return lambda v: np.interp(v, x, y / y[-1] * pixels)


@lru_cache(None)
def layout():
    """Which quads are ever bare, and where they lie in our picture: (numbers of the quads, piece of each, (q, 4, 2) pixels, y
    down)."""
    v, vt = base_mesh()[:2]
    f, ft = human.skin_faces()
    uv, c, isle = vt[ft], v[f].mean(1), islands()
    J, ground = human.human_joints(v)
    piece = np.full(len(f), -1)
    head = isle == isle[np.argmin(np.linalg.norm(c - v[human.CROWN], axis=1))]
    piece[head] = HEAD
    middle = uv.mean(1)
    ear = middle.copy()
    ear[:, 1] = MIDDLE_V + np.abs(ear[:, 1] - MIDDLE_V)
    piece[head & (np.linalg.norm(ear - EAR_AT, axis=1) < EAR_R)] = EAR
    trunk = isle == isle[np.argmin(np.linalg.norm(c - v[4116], axis=1))]
    piece[trunk & (c[:, 1] > 5.35) & (np.abs(c[:, 0]) < 1.45)] = NECK
    out = np.zeros((len(f), 4, 2))
    across, down = (_stretch(.1435, .8752, (MIDDLE_V - .125, MIDDLE_V + .125, .06), SIZE - 8),
                    _stretch(.6355, .994, (.765, .994, .05), 1372))
    out[piece == HEAD] = np.stack([4 + across(uv[..., 1]), 4 + down(uv[..., 0])], -1)[piece == HEAD]
    k = piece == EAR
    e = uv[k].copy()
    e[..., 1] = MIDDLE_V + np.abs(e[..., 1] - MIDDLE_V)
    e = (e - EAR_AT) / (EAR_R + .004) * 170
    out[k] = np.stack([1850 + e[..., 1], 1560 + e[..., 0]], -1)
    k = piece == NECK
    n = uv[k]
    out[k] = np.stack([672 + (n[..., 0] - n[..., 0].min()) / np.ptp(n[..., 0]) * 990,
                       1384 + (n[..., 1].max() - n[..., 1]) / np.ptp(n[..., 1]) * 412], -1)
    for s, sg in (('l', 1), ('r', -1)):
        wrist, elbow = J[f'{s}-hand'] * 10 + [0, ground, 0], J[f'{s}-elbow'] * 10 + [0, ground, 0]
        hand = (isle == isle[np.argmin(np.linalg.norm(c - J[f'{s}-finger-3-3'] * 10 - [0, ground, 0], axis=1))])
        arm = trunk & (np.linalg.norm(c - wrist, axis=1) < 1.3) & ((c - wrist) @ unit(wrist - elbow) > -.8)
        piece[hand], piece[arm] = HAND, WRIST
        h, a = uv[hand].copy(), uv[arm].copy()
        if sg < 0:
            h[..., 0], a[..., 0] = HAND_U - h[..., 0], .7612 - a[..., 0]
        out[hand] = np.stack([4 + (h[..., 0] - .5665) * 3080, SIZE - 4 - (h[..., 1] - .0112) * 3300], -1)
        out[arm] = np.stack([1760 + (a[..., 0] - .7078) * 4200, SIZE - 4 - (a[..., 1] - .7925) * 4200], -1)
    use = np.where(piece >= 0)[0]
    return use, piece[use], out[use]


def raster(places, tris, size=SIZE):
    """For every pixel the triangle that covers it (-1: none) and the shares of its three corners. places: (v, 2) pixels, y
    down."""
    owner, share = np.full(size * size, -1, np.int32), np.zeros((size * size, 3), np.float32)
    p = places[tris]
    lo, hi = np.floor(p.min(1)).astype(int).clip(0, size - 1), np.ceil(p.max(1)).astype(int).clip(1, size)
    area = (p[:, 1, 0] - p[:, 0, 0]) * (p[:, 2, 1] - p[:, 0, 1]) - (p[:, 1, 1] - p[:, 0, 1]) * (p[:, 2, 0] - p[:, 0, 0])
    span = (hi - lo).max(1)
    for n in (4, 8, 16, 32, 64, 128, 256, 512):
        group = np.where((span <= n) & (span > (n // 2 if n > 4 else -1)) & (np.abs(area) > 1e-9))[0]
        y, x = np.divmod(np.arange(n * n), n)
        for a in range(0, len(group), max(1, 400000 // (n * n))):
            g = group[a:a + max(1, 400000 // (n * n))]
            px, py = lo[g, 0, None] + x, lo[g, 1, None] + y
            dx, dy, q = px + .5 - p[g, 0, 0, None], py + .5 - p[g, 0, 1, None], p[g]
            s1 = (dx * (q[:, 2, 1] - q[:, 0, 1])[:, None] - dy * (q[:, 2, 0] - q[:, 0, 0])[:, None]) / area[g, None]
            s2 = (dy * (q[:, 1, 0] - q[:, 0, 0])[:, None] - dx * (q[:, 1, 1] - q[:, 0, 1])[:, None]) / area[g, None]
            ok = (s1 > -1e-3) & (s2 > -1e-3) & (s1 + s2 < 1.001) & (px < size) & (py < size)
            at = (py * size + px)[ok]
            owner[at] = np.broadcast_to(g[:, None], ok.shape)[ok]
            share[at] = np.stack([1 - s1 - s2, s1, s2], -1)[ok]
    return owner.reshape(size, size), share.reshape(size, size, 3)


# ------------------------------------------------------------------------------------------------ picture tools

def box(x, r):
    """Mean over 2r + 1 pixels, both ways."""
    for axis in (0, 1):
        n = x.shape[axis]
        c = np.cumsum(np.concatenate([np.zeros_like(x.take([0], axis)), x], axis), axis, dtype=np.float64)
        a, b = np.clip(np.arange(n) - r, 0, n), np.clip(np.arange(n) + r + 1, 0, n)
        x = ((c.take(b, axis) - c.take(a, axis)) / (2 * r + 1)).astype(np.float32)
    return x


def blur(x, r, mask=None):
    """Soft blur; with a mask only over the marked pixels."""
    if mask is None:
        return box(box(x, r), r)
    m = mask.astype(np.float32)
    w = blur(m, r)
    if x.ndim == 3:
        m, w = m[..., None], w[..., None]
    return blur(x * m, r) / np.maximum(w, 1e-4)


def flood(x, mask):
    """Fill the empty places from their surroundings, near ones first, so that no foreign colour bleeds into the small mip
    levels."""
    x, w = np.where(mask[..., None], x, 0).astype(np.float32), mask.astype(np.float32)
    levels = [(x, w)]
    while x.shape[0] > 1:
        x, w = (a.reshape(a.shape[0] // 2, 2, a.shape[1] // 2, 2, *a.shape[2:]).sum((1, 3)) for a in (x, w))
        x, w = x / np.maximum(w, 1)[..., None], np.minimum(w, 1)
        levels.append((x, w))
        x = x * w[..., None]
    out = levels[-1][0]
    for x, w in reversed(levels[:-1]):
        out = out.repeat(2, 0).repeat(2, 1)
        out = np.where(w[..., None] > 0, x, out)
    return out


def linear(c):
    c = np.asarray(c, np.float32)
    return np.where(c <= .04045, c / 12.92, ((c + .055) / 1.055) ** 2.4)


def srgb(c):
    c = np.clip(c, 0, 1)
    return np.where(c <= .0031308, c * 12.92, 1.055 * c ** (1 / 2.4) - .055)


def look_up(picture, uv):
    """Smooth values of a picture (h, w, c) at places uv (v up)."""
    h, w = picture.shape[:2]
    x, y = uv[..., 0] * w - .5, (1 - uv[..., 1]) * h - .5
    i, j = np.floor(x).astype(int), np.floor(y).astype(int)
    a, b = (x - i)[..., None].astype(np.float32), (y - j)[..., None].astype(np.float32)
    at = lambda jj, ii: picture[jj.clip(0, h - 1), ii.clip(0, w - 1)]
    return (at(j, i) * (1 - a) + at(j, i + 1) * a) * (1 - b) + (at(j + 1, i) * (1 - a) + at(j + 1, i + 1) * a) * b


# -------------------------------------------------------------------------- noise that lives on the body, not in the picture

def _hash(i, seed):
    h = (i[..., 0].astype(np.uint32) * np.uint32(73856093)) ^ (i[..., 1].astype(np.uint32) * np.uint32(19349663)) ^ (
        i[..., 2].astype(np.uint32) * np.uint32(83492791)) ^ np.uint32(seed * 2654435761 % 2 ** 32)
    h = (h ^ (h >> np.uint32(15))) * np.uint32(2246822519)
    h = (h ^ (h >> np.uint32(13))) * np.uint32(3266489917)
    return h ^ (h >> np.uint32(16))


def noise(p, size, seed=0, octaves=1):
    """Smooth noise in -1..1 with lumps of about `size` metres."""
    out, amp, total = np.zeros(len(p), np.float32), 1., 0.
    for o in range(octaves):
        x = p / (size / 2 ** o)
        i = np.floor(x).astype(np.int32)
        t = (x - i).astype(np.float32)
        t = t * t * t * (t * (t * 6 - 15) + 10)
        s = np.zeros(len(p), np.float32)
        for c in range(8):
            d = np.array([c & 1, c >> 1 & 1, c >> 2], np.int32)
            w = np.prod(np.where(d, t, 1 - t), 1)
            s += w * (_hash(i + d, seed + o * 17).astype(np.float32) * np.float32(2 / 2 ** 32) - 1)
        out, total, amp = out + amp * s, total + amp, amp / 2
    return out / total * 1.6


def dots(p, size, seed=0):
    """Scattered points about `size` metres apart: the distance to the next one (metres) and a random number 0..1 that belongs to
    it."""
    x = p / size
    first = np.floor(x - .5).astype(np.int32)
    best, name = np.full(len(p), 9, np.float32), np.zeros(len(p), np.float32)
    for c in range(8):
        i = first + np.array([c & 1, c >> 1 & 1, c >> 2], np.int32)
        d = np.zeros(len(p), np.float32)
        for k in range(3):
            r = _hash(i, seed * 5 + k + 1).astype(np.float32) / 2 ** 32
            d += (x[:, k] - i[:, k] - .5 - .8 * (r - .5)) ** 2
        near = d < best
        best = np.where(near, d, best)
        name = np.where(near, _hash(i, seed * 5 + 4).astype(np.float32) / 2 ** 32, name)
    return np.sqrt(best) * size, name


# -------------------------------------------------------------------------- what the painter knows about every pixel

class Canvas:
    """All covered pixels as flat lists: `on` (their numbers), `piece`, `quad` (of human.skin_faces), `Q` (place on the neutral
    head or hand, dm), `P` (place on this person, m), `uv` (place in MakeHuman's picture), `shade` (0 open .. 1 hidden), `right`
    and `down` (one pixel's step on the skin, m)."""

    def __init__(self, person, hidden, laid=None):
        v, vt = base_mesh()[:2]
        f, ft = human.skin_faces()
        use, piece, place = laid or layout()
        # right ear, hand and wrist share the left one's
        once = np.isin(piece, (HEAD, NECK, BODY)) | (v[f[use]][:, :, 0].mean(1) > 0)
        use, piece, place = use[once], piece[once], place[once]
        corner = np.arange(len(use) * 4).reshape(-1, 4)
        tris = np.concatenate([corner[:, [0, 1, 2]], corner[:, [0, 2, 3]]])
        owner, share = raster(place.reshape(-1, 2), tris)
        self.mask = owner >= 0
        self.on = np.flatnonzero(self.mask)
        self.owner, s = owner.ravel()[self.on], share.reshape(-1, 3)[self.on]
        spread = lambda a: np.einsum('nk,nkc->nc', s, np.asarray(a, np.float32)[tris][self.owner])
        self.piece, self.quad = np.r_[piece, piece][self.owner], np.r_[use, use][self.owner]
        ids = f[use].ravel()
        self.Q, self.P, self.uv = spread(v[ids]), spread(person.design[ids]), spread(vt[ft[use]].reshape(-1, 2))
        self.N = unit(spread(vertex_normals(v[:SKIN], person.tris)[ids]))
        self.shade = spread(hidden[ids, None])[:, 0]
        xy, p = place.reshape(-1, 2)[tris], person.design[ids][tris]
        e, g = xy[:, 1:] - xy[:, :1], p[:, 1:] - p[:, :1]         # (t, 2, 2) pixels and (t, 2, 3) metres: g = e @ [right, down]
        det = e[:, 0, 0] * e[:, 1, 1] - e[:, 0, 1] * e[:, 1, 0]
        inv = (np.stack([np.stack([e[:, 1, 1], -e[:, 0, 1]], -1), np.stack([-e[:, 1, 0], e[:, 0, 0]], -1)], 1)
               / np.where(np.abs(det) < 1e-9, 1, det)[:, None, None])
        step_ = (inv @ g).astype(np.float32)
        self.right, self.down = (self.flat(blur(self.image(step_[self.owner, k]), 3, self.mask)) for k in (0, 1))

    def image(self, values, empty=0.):
        """A flat list -> the 2048 px picture."""
        out = np.full((SIZE * SIZE,) + values.shape[1:], empty, np.float32)
        out[self.on] = values
        return out.reshape((SIZE, SIZE) + values.shape[1:])

    def flat(self, picture):
        return picture.reshape((-1,) + picture.shape[2:])[self.on]

    def blob(self, x, y, rx, ry, z=1.0):
        """A soft patch on both sides of the face (x >= 0) around (x, y), only on the front of the head."""
        d = ((np.abs(self.Q[:, 0]) - x) / rx) ** 2 + ((self.Q[:, 1] - y) / ry) ** 2
        return np.exp(-d) * (self.Q[:, 2] > z) * (self.piece == HEAD)


def hidden_from_sky(points, normals, occluders, reach=.3):
    """How much of the sky is hidden from every point, 0..1. occluders: [(points, tris)]; their triangles count as small discs.
    Two rounds, because what is dark itself hides less light."""
    c, n = [], []
    for p, t in occluders:
        q = p[t]
        near = (np.abs(q.mean(1)[:, None] - np.array([points.min(0), points.max(0)]).mean(0)).max((1, 2))
                < np.ptp(points, 0).max() / 2 + reach)
        c.append(q.mean(1)[near])
        n.append(np.cross(q[near, 1] - q[near, 0], q[near, 2] - q[near, 0]) / 2)
    c, n = np.concatenate(c), np.concatenate(n)
    area = np.linalg.norm(n, axis=1)
    c, n, area = c[area > 1e-9], unit(n[area > 1e-9]), area[area > 1e-9]
    c2, cn = (c ** 2).sum(1), (c * n).sum(1)

    def seen(at, up, own):
        out = np.zeros(len(at))
        try:                                                      # the same sum in C, which takes a moment; without a compiler as below
            from garments_cloth import f64, machine
            machine().sky(len(at), f64(at), f64(up), len(c), f64(c), f64(n), f64(area), f64(np.broadcast_to(own, len(c))), reach, out)
            return out
        except (OSError, subprocess.CalledProcessError):
            pass
        for a in range(0, len(at), 512):
            o, u = at[a:a + 512], up[a:a + 512]
            r2 = np.maximum(c2 + (o ** 2).sum(1)[:, None] - 2 * o @ c.T, 1e-12)
            face = np.clip(u @ c.T - (u * o).sum(1)[:, None], 0, None) * np.clip(o @ n.T - cn, 0, None) / r2
            out[a:a + 512] = (face * area * own / (np.pi * r2 + area) * (r2 < reach * reach)).sum(1)
        return np.clip(out, 0, 1)
    return seen(points + normals * 5e-4, normals, 1 - .6 * seen(c + n * 5e-4, n, 1.))


@lru_cache(4)
def photo(name):
    from PIL import Image
    folder = os.path.join(SKINS, name)
    file = next(f for f in sorted(os.listdir(folder)) if f.endswith('.png'))
    return linear(np.asarray(Image.open(os.path.join(folder, file)).convert('RGB'), np.float32) / 255)


# ------------------------------------------------------------------------------------------------ painting

# what more blood / more pigment takes from the light
BLOOD, BROWN = np.array([.10, .46, .36], np.float32), np.array([.34, .60, .92], np.float32)
UPPER_LIP = np.array([[-.285, 6.612], [-.25, 6.624], [-.2, 6.652], [-.15, 6.677], [-.1, 6.695], [-.05, 6.701], [0, 6.687],
                      [.05, 6.701], [.1, 6.695], [.15, 6.677], [.2, 6.652], [.25, 6.624], [.285, 6.612]])
LOWER_LIP = np.array([[-.285, 6.608], [-.25, 6.590], [-.2, 6.550], [-.15, 6.520], [-.1, 6.502], [-.05, 6.493], [0, 6.491],
                      [.05, 6.493], [.1, 6.502], [.15, 6.520], [.2, 6.550], [.25, 6.590], [.285, 6.608]])
# where things lie on every head: degrees round the head from the front, height on the neutral head (dm); the sideburns come extra
HAIRLINE = np.array([[0, 8.03], [7, 8.05], [16, 8.08], [26, 8.08], [34, 8.02], [42, 7.87], [49, 7.71], [56, 7.58], [62, 7.47],
                     [69, 7.39], [76, 7.365], [92, 7.365], [106, 7.35], [114, 7.28], [122, 7.10], [135, 6.88], [150, 6.76],
                     [180, 6.72]])
CHEEK_LINE = np.array([[0, 6.83], [9, 6.83], [15, 6.76], [22, 6.70], [32, 6.72], [48, 6.80], [62, 6.92], [74, 7.08], [82, 7.25],
                       [90, 7.3]])
JAW_LINE = np.array([[0, 6.13], [30, 6.13], [50, 6.2], [70, 6.36], [82, 6.55], [90, 6.7]])


def around(Q):
    """Degrees around the head (0 = straight ahead, 90 = ear, 180 = back)."""
    return np.degrees(np.arctan2(np.abs(Q[:, 0]), Q[:, 2] - .55))


def lines(Q, strokes, axes=(0, 1)):
    """Distance (dm) to the nearest of some drawn lines [[(a, b), ...], ...] in two of the face's axes, and the place 0..1 along
    it."""
    best, where = np.full(len(Q), 9, np.float32), np.zeros(len(Q), np.float32)
    q = Q[:, list(axes)]
    for s in strokes:
        s = np.asarray(s, np.float32)
        near = np.flatnonzero(((q > s.min(0) - .2) & (q < s.max(0) + .2)).all(1))
        long = np.r_[0, np.cumsum(np.linalg.norm(np.diff(s, axis=0), axis=1))]
        for k in range(len(s) - 1):
            d = s[k + 1] - s[k]
            t = np.clip(((q[near] - s[k]) @ d) / max(d @ d, 1e-9), 0, 1)
            r = np.linalg.norm(q[near] - s[k] - t[:, None] * d, axis=1)
            better = r < best[near]
            best[near[better]] = r[better]
            where[near[better]] = ((long[k] + t * (long[k + 1] - long[k])) / long[-1])[better]
    return best, where


def lips(Q, soft=.012):
    x, y = Q[:, 0], Q[:, 1]
    inside = np.minimum(np.interp(x, *UPPER_LIP.T) - y, y - np.interp(x, *LOWER_LIP.T))
    return step(inside / (2 * soft) + .5) * (np.abs(x) < .285) * (Q[:, 2] > 1.3)


def hairline(degrees, recede=0.):
    """Height (dm) of the edge of the hair, `degrees` round the head. recede > 0: it draws back at the corners of the forehead, as
    with men and age; < 0: it is lower and rounder, as with many women."""
    a = np.abs(degrees)
    corner = np.exp(-((a - 34) / 9) ** 2) if recede > 0 else np.exp(-((a - 24) / 22) ** 2)
    return np.interp(a, *HAIRLINE.T) + .11 * recede * corner


def hair_zone(Q, wobble=0., recede=0.):
    """0 on bare skin .. 1 inside the hair: a finger's breadth of thinner hair, not an edge."""
    return step((Q[:, 1] - hairline(around(Q), recede) + wobble) / .2 + .25)


def sideburn_zone(Q, low=6.92):
    """In front of the ear: as wide as the hair above, narrower and thinner towards the beard, without an edge."""
    a, down = around(Q), np.clip((7.56 - Q[:, 1]) / (7.56 - low), 0, 1)
    return step((a - 50 - 14 * down) / 16) * step((82 - 4 * down - a) / 11) * step((7.70 - Q[:, 1]) / .12) * step((1 - down) / .7)


def beard_zone(Q, wobble=0.):
    """Where a beard grows: cheeks below a line from the sideburn to the mouth, moustache, chin, down to the throat; not on the
    lips."""
    a, y = around(Q), Q[:, 1]
    zone = (step((np.interp(a, *CHEEK_LINE.T) - y + wobble) / .20 + .3)
            * step((y - np.interp(a, *JAW_LINE.T) + wobble) / .14 + .4) * step((92 - a) / 16))
    # the bald spots beside the soul patch
    bare = np.exp(-((np.abs(Q[:, 0]) - .13) / .06) ** 2 - ((y - 6.44) / .045) ** 2) * .8
    return zone * (1 - lips(Q, .02)) * (1 - bare) * (1 - .55 * np.exp(-(Q[:, 0] / .025) ** 2) * (y > 6.68))


# where the photos show hair
SHAVED = np.array([[0, 7.98], [20, 7.98], [34, 7.85], [44, 7.55], [54, 7.30], [66, 7.14], [80, 7.0], [92, 6.86], [112, 6.8],
                   [128, 6.56], [180, 6.5]])


def photo_tone(c, name, tone, even=.62):
    """The photo's natural unevenness on the wanted skin colour: its large light and shade are mostly taken out, its large
    differences of hue and all its small marks stay."""
    raw = np.log(look_up(photo(name), c.uv) + .004)
    out = np.zeros_like(raw)
    plain = ((c.piece == HEAD) & (c.Q[:, 1] < 7.95) & (c.Q[:, 1] > 6.3) & (c.Q[:, 2] > .9) & (lips(c.Q, .03) < .1)
             & (c.shade < .25))
    middle = {k: raw[(c.piece == k) if k > EAR else plain].mean(0) for k in range(5)}
    rare = np.ones(len(raw)) * (1 - lips(c.Q, .03)) * (1 - .9 * (c.shade > .5)) + 1e-3
    small = blur(c.image(np.c_[raw * rare[:, None], rare]), 44)
    low = c.flat(small[..., :3] / np.maximum(small[..., 3:], 1e-3))
    for k in range(5):
        m = c.piece == k
        big, fine = low[m] - middle[k], raw[m] - low[m]
        light = big.mean(1, keepdims=True)
        fine = np.where(fine > 0, .2 * np.tanh(fine / .2), fine)
        out[m] = (big - light + light * (1 - even)) * (k != HAND) + fine
    bare = 1 - step((c.Q[:, 1] - np.interp(around(c.Q), *SHAVED.T)) / .16) * (c.piece == HEAD)
    return np.log(linear(np.array(tone, np.float32) / 255)) + out * bare[:, None], (raw - low).mean(1) * bare


def heal(c, values):
    """Where two pieces meet on the body they must have one colour: pull both to the mean, fading out over three centimetres."""
    out = values.copy()
    for this, other in ((EAR, HEAD), (NECK, HEAD), (WRIST, HAND)):
        t, o = np.flatnonzero(c.piece == this), np.flatnonzero(c.piece == other)
        grid = lambda i, s: np.floor(c.P[i] / s).astype(int)
        cells = {}
        for i, g in zip(o[::3], map(tuple, grid(o[::3], .002))):
            cells.setdefault(g, i)
        border = [(i, cells[g]) for i, g in zip(t[::3], map(tuple, grid(t[::3], .002))) if g in cells]
        if not border:
            continue
        i, k = np.array(border[::max(1, len(border) // 160)]).T
        gap = values[k] - values[i]
        for s in range(0, len(t), 100000):
            j = t[s:s + 100000]
            d2 = ((c.P[j][:, None] - c.P[i][None]) ** 2).sum(2)
            w = 1 / (d2 + 1e-6)
            out[j] += (w @ gap) / w.sum(1, keepdims=True) * np.exp(-np.sqrt(d2.min(1)) / .03)[:, None]
    return out


# places on the face (dm) of the lines that age and expression draw: [lines], width (mm), depth (mm)
WRINKLES = {
    'forehead': ([[(-.36, 7.70), (-.2, 7.665), (0, 7.655), (.2, 7.67), (.35, 7.70)],
                  [(-.4, 7.80), (-.2, 7.77), (0, 7.755), (.22, 7.77), (.39, 7.79)],
                  [(-.3, 7.89), (-.1, 7.875), (.1, 7.87), (.31, 7.885)]], 1.35, .10),
    'frown': ([[(.052, 7.41), (.06, 7.46), (.058, 7.53)], [(-.056, 7.415), (-.064, 7.47), (-.055, 7.52)]], 1.1, .12),
    'crow': ([[(s * .47, 7.31), (s * .53, 7.35), (s * .57, 7.365)] for s in (-1, 1)]
             + [[(s * .475, 7.285), (s * .54, 7.287), (s * .585, 7.275)] for s in (-1, 1)]
             + [[(s * .465, 7.262), (s * .52, 7.235), (s * .56, 7.20)] for s in (-1, 1)], .55, .12),
    'under eye': ([[(s * .185, 7.262), (s * .24, 7.222), (s * .32, 7.203), (s * .41, 7.217), (s * .45, 7.24)] for s in (-1, 1)]
                  + [[(s * .2, 7.215), (s * .27, 7.165), (s * .34, 7.14)] for s in (-1, 1)], .7, .09),
    'cheek fold': ([[(s * .188, 6.95), (s * .232, 6.87), (s * .282, 6.77), (s * .315, 6.67), (s * .325, 6.6)] for s in (-1, 1)],
                   1.6, .26),
    'chin': ([[(-.13, 6.44), (-.06, 6.425), (.05, 6.423), (.12, 6.435)]], 1.4, .12),
}
# the eyebrow from the nose outwards: distance from the middle of the face,
BROW_AT = np.array([.105, .15, .22, .30, .38, .45, .52])
BROW_FLAT = np.array([7.424, 7.436, 7.450, 7.458, 7.453, 7.437, 7.408])   # height of a straight, low brow,
BROW_ARCH = np.array([.000, .006, .020, .034, .036, .024, -.004])         # what an arched one has more,
BROW_WIDTH = np.array([.024, .034, .038, .036, .030, .020, .007])         # and half its width


def strokes(c, density, way, length, seed, strength=1., bend=0., loose=.16):
    """Fine short hairs drawn on the skin. density: hairs per cm2 at every pixel; way: their direction in space (n, 3); length in
    metres. Returns how much of every pixel they cover, 0..1."""
    rng = np.random.default_rng(seed)
    cell = np.linalg.norm(np.cross(c.right, c.down), axis=1) * 1e4
    pick = np.flatnonzero(rng.random(len(density)) < density * cell)
    y, x = np.divmod(c.on[pick], SIZE)
    r, d, w = c.right[pick], c.down[pick], unit(way[pick] + rng.normal(0, loose, (len(pick), 3)))
    long = length * rng.uniform(.6, 1.25, len(pick))
    along = np.stack([(w * r).sum(1) / (r * r).sum(1), (w * d).sum(1) / (d * d).sum(1)], 1) * long[:, None]
    along *= np.minimum(1, 26 / np.maximum(np.linalg.norm(along, axis=1), 1e-6))[:, None]
    curve = np.stack([-along[:, 1], along[:, 0]], 1) * (rng.normal(0, .12, len(pick)) + bend)[:, None]
    ink, total = rng.uniform(.6, 1, len(pick)), np.zeros(SIZE * SIZE, np.float32)
    n = int(np.ceil(np.percentile(np.linalg.norm(along, axis=1), 95) * 1.3)) + 2 if len(pick) else 0
    for t in np.linspace(0, 1, n):
        px = x + along[:, 0] * t + curve[:, 0] * t * t
        py = y + along[:, 1] * t + curve[:, 1] * t * t
        i, j = np.floor(px).astype(int), np.floor(py).astype(int)
        a, b = px - i, py - j
        v = ink * (1 - .65 * t) * np.linalg.norm(along, axis=1) / max(n - 1, 1)
        for di, dj, k in ((0, 0, (1 - a) * (1 - b)), (1, 0, a * (1 - b)), (0, 1, (1 - a) * b), (1, 1, a * b)):
            ok = (i + di >= 0) & (i + di < SIZE) & (j + dj >= 0) & (j + dj < SIZE)
            total += np.bincount(((j + dj) * SIZE + i + di)[ok], (v * k)[ok], SIZE * SIZE).astype(np.float32)
    return np.clip(1 - np.exp(-1.15 * strength * total[c.on]), 0, 1)


def brow_middle(x, arch):
    return np.interp(x, BROW_AT, BROW_FLAT + arch * BROW_ARCH)


def brow_zone(Q, width=1., arch=.4, wobble=0.):
    """0..1 inside the eyebrows, and how far along them (0 at the nose, 1 at the temple)."""
    x = np.abs(Q[:, 0]) + wobble
    d = np.abs(Q[:, 1] - brow_middle(x, arch)) / np.maximum(np.interp(x, BROW_AT, BROW_WIDTH) * width, 1e-3)
    return (step((1.25 - d) / .7) * step((x - .095) / .03) * step((.53 - x) / .09) * (Q[:, 2] > .9),
            np.clip((x - .105) / .415, 0, 1))


def hand_marks(c):
    """What the painter needs for the left hand, from its joints and nails in the neutral mesh: relief (m) of knuckle folds,
    tendons and creases; blood; how far a pixel faces the back of the hand (0 palm .. 1 back); nail plates; their free edges; the groove
    round each nail."""
    m = np.flatnonzero(c.piece == HAND)
    q, n = c.Q[m], c.N[m]
    v, f = base_mesh()[0], human.skin_faces()[0]
    J, ground = human.human_joints(v)
    at = lambda f_, k: J[f'l-finger-{f_}-{k}'] * 10 + [0, ground, 0]
    wrist = J['l-hand'] * 10 + [0, ground, 0]
    facing = {k: unit(np.cross(v[f[list(g), 2]] - v[f[list(g), 0]], v[f[list(g), 3]] - v[f[list(g), 1]]).sum(0))
              for k, g in NAILS.items()}
    across, back = unit(at(2, 1) - at(5, 1)), unit(np.cross(unit(at(3, 1) - wrist), unit(at(2, 1) - at(5, 1))))
    back = back if back @ facing[3] > 0 else -back
    reach = np.empty((len(q), 5), np.float32)                     # distance to the bones of each finger
    for k in range(1, 6):
        bones = [(at(k, a), at(k, a + 1) - at(k, a)) for a in (1, 2, 3)]
        reach[:, k - 1] = np.min([np.linalg.norm(q - p - np.clip((q - p) @ w / (w @ w), 0, 1)[:, None] * w, axis=1)
                                  for p, w in bones], 0)
    own = reach.argmin(1)                                         # the finger a pixel belongs to
    out_ = np.clip(((q - wrist) @ unit(at(3, 1) - wrist)) / np.linalg.norm(at(3, 1) - wrist), 0, 1.4)
    mine = np.where((own == 0)[:, None], step((.2 - reach[:, :1]) / .1 + .3), step((out_ - .9) / .3)[:, None])
    up = unit(back + mine * (np.array([facing[k + 1] for k in range(5)])[own] - back))
    top = step((n * up).sum(1) / .8 + .42)
    relief, blood = np.zeros(len(m), np.float32), np.zeros(len(m), np.float32)
    wave = noise(c.P[m], .004, 41) * .008
    for k in range(1, 6):
        for a in (1, 2, 3):
            joint, along = at(k, a), unit(at(k, a + 1) - at(k, a))
            t = (q - joint) @ along + wave
            near = (own == k - 1) * np.exp(-(np.linalg.norm(np.cross(q - joint, along), axis=1) / .11) ** 4)
            if a > 1:
                window = np.exp(-(t / (.036 if a == 2 else .026)) ** 2) * near
                relief += window * top * (.00014 - (.5 - .5 * np.cos(t / .0165 * 2 * np.pi)) ** 1.5 * .00030)
                relief -= near * (1 - top) * (np.exp(-(t / .007) ** 2) * .00046 + .5 * np.exp(-((t - .022) / .005) ** 2) * .00020)
            blood += near * top * np.exp(-(t / .05) ** 2) * (.45 if a == 1 else .28)
        blood += (1 - top) * np.exp(-(np.linalg.norm(q - at(k, 4), axis=1) / .1) ** 2) * .4
        if k > 1:                                                 # the tendon from the wrist to the knuckle
            a, b = wrist + across * (3.4 - k) * .045, at(k, 1)
            t = np.clip((q - a) @ (b - a) / ((b - a) @ (b - a)), 0, 1)
            relief += (top * np.exp(-(np.linalg.norm(np.cross(q - a, unit(b - a)), axis=1) / .032) ** 2) * step((t - .25) / .4)
                       * step((1 - t) / .12) * .0009)
    # the lines of the palm: above the fingers' roots, across the middle, and round the ball of the thumb
    flat = np.stack([(q - wrist) @ across, (q - wrist) @ unit(at(3, 1) - wrist)], 1) + noise(c.P[m], .007, 43)[:, None] * .008
    on = lambda k, share, aside=0.: [(at(k, 1) + share * (wrist - at(k, 1)) - wrist) @ across + aside, (at(k, 1) + share * (wrist - at(k, 1)) - wrist)
                                     @ unit(at(3, 1) - wrist)]
    for path, deep in (([on(5, .24, -.09), on(4, .22), on(3, .15), on(2, .02, -.09)], 1.), ([on(2, .24, .10), on(3, .36), on(4, .50), on(5, .60)], .8),
                       ([on(2, .22, .10), on(2, .42, -.05), on(3, .66, .03), on(3, .92, .08)], 1.1)):
        path = np.array(path)
        for _ in range(3):                                        # cut the corners: a soft curve
            p, n_ = path[:-1], path[1:]
            path = np.concatenate([path[:1], np.stack([.75 * p + .25 * n_, .25 * p + .75 * n_], 1).reshape(-1, 2), path[-1:]])
        far, t = lines(flat, [path])
        relief -= (1 - top) * deep * np.exp(-(far / .0068) ** 2) * step(t / .1) * step((1 - t) / .2) * .00026
    out = [np.zeros(len(c.Q), np.float32) for _ in range(3)]
    for o, x in zip(out, (relief, blood, top)):
        o[m] = x
    plate, edge = (c.flat(blur(c.image(np.isin(c.quad, g).astype(np.float32)), 1)) for g in (sum(NAILS.values(), ()), NAIL_EDGE))
    wide = c.flat(blur(c.image((np.isin(c.quad, (*sum(NAILS.values(), ()), *NAIL_EDGE))).astype(np.float32)), 4))
    return *out, plate, edge, 4 * wide * (1 - wide) * (1 - np.clip(plate + edge, 0, 1))


def paint(person, look, hidden, hair=(30, 24, 21)):
    """The three pictures of a person's skin. look: the recipe's `skin` settings; hidden: per skin point how much of the sky is
    covered."""
    look = dict(photo='middleage_caucasian_male', tone=(190, 145, 120), lips=(150, 95, 85), red=1., brown=1., age=.4, tired=.3,
                pores=1., shadow=0., stubble=0., stubble_length=1.4, chin=1., cheek=1., sideburns=0., recede=0., roots=0.,
                fringe=.05, swept=1, cropped=0., brows=1., brow_width=1., brow_arch=.4, freckles=0., moles=0., relief=1.,
                scars=(), palm=(200, 150, 126), nails=(205, 160, 140), seed=1) | look
    c = Canvas(person, hidden)
    Q, P, seed = c.Q, c.P, look['seed']
    face, ear, hand, x = c.piece == HEAD, c.piece == EAR, c.piece == HAND, np.abs(c.Q[:, 0])
    front = face & (Q[:, 2] > .9)
    soft, mid, small = noise(P, .013, seed), noise(P, .0045, seed + 1), noise(P, .0016, seed + 2)
    knuckle, hand_blood, top, nail, nail_edge, fold_ = hand_marks(c)
    a, marks = photo_tone(c, look['photo'], look['tone'])
    palm = np.log(linear(np.array(look['palm'], np.float32) / 255)) - np.log(linear(np.array(look['tone'], np.float32) / 255))
    a[hand] += (1 - top[hand, None]) * palm
    a = heal(c, a)
    mouth, scalp = lips(Q, .02) * face, hair_zone(Q, .02 * soft + .02 * mid, look['recede']) * face
    beard = beard_zone(Q, .05 * soft + .03 * mid) * face
    brow, brow_at = brow_zone(Q, look['brow_width'], look['brow_arch'], .01 * soft)
    brow = brow * face

    # lips: their own colour, darker towards the corners and the line between them, no hard edge
    tint = (np.log(linear(np.array(look['lips'], np.float32) / 255)) + marks[:, None] * .7 + .07 * (Q[:, 1:2] < 6.6)
            - .05 * (Q[:, 1:2] > 6.62))
    tint = tint - .30 * np.exp(-((Q[:, 1:2] - 6.612) / .009) ** 2) - .14 * step((np.abs(Q[:, :1]) - .16) / .12)
    a += (mouth * (.86 + .1 * small))[:, None] * (tint - a)
    a -= (c.quad >= SLIT)[:, None] * np.float32([.9, 1.3, 1.3])

    # blood: nose, cheeks, ears, chin, knuckles, and blotches everywhere
    blood = (.42 * c.blob(0, 6.93, .19, .12) + .30 * c.blob(.42, 7.03, .2, .17) + .30 * c.blob(.18, 6.9, .045, .07)
             + .14 * c.blob(0, 6.36, .12, .08) + .13 * c.blob(.32, 7.29, .17, .07)
             + .5 * step((x - .70) / .12) * (ear | face) * (np.abs(Q[:, 1] - 7.1) < .5) + 1.1 * hand_blood
             + .12 * soft + .08 * mid)
    a -= (blood * look['red'])[:, None] * BLOOD

    # pigment: around the eyes, fine unevenness, freckles, moles
    brown = .55 * look['tired'] * (c.blob(.30, 7.24, .15, .075) + .8 * c.blob(.215, 7.31, .06, .07)
                                   + .5 * c.blob(.33, 7.36, .15, .05)) + .035 * mid + .06 * small
    if look['freckles']:
        d, name = dots(P, .0042, seed + 7)
        sun = c.blob(.2, 7.06, .34, .17) + .45 * c.blob(0, 7.7, .4, .2) + .25 * (top * hand) + .15 * front
        brown += (look['freckles'] * step((name - 1 + .75 * np.clip(sun, 0, 1)) / .12)
                  * step((.0011 * (.45 + name % .1 * 9) - d) / .0006 + .3) * (.35 + name % .037 * 12))
    if look['moles']:
        d, name = dots(P, .017, seed + 8)
        spots = (step((.0010 * (.5 + name % .1 * 9) - d) / .0004 + .4) * (name < .16 * look['moles'])
                 * (front | (c.piece == NECK) | hand) * (1 - mouth))
        brown += .9 * spots
    a -= (brown * look['brown'])[:, None] * BROWN

    # relief, in metres
    d, name = dots(P, .00105, seed + 3)
    oily = .25 + .75 * np.clip(c.blob(0, 6.98, .22, .16) + .75 * c.blob(.3, 6.98, .2, .16) + .5 * c.blob(0, 7.7, .35, .25)
                               + .5 * c.blob(0, 6.35, .2, .12), 0, 1)
    lids = np.clip(c.blob(.32, 7.3, .16, .055), 0, 1)
    pores = oily * (face * (1 - mouth) * (1 - lids) * (1 - .6 * scalp) + .35 * ear + .3 * (c.piece == NECK)) * look['pores']
    height = -pores * np.exp(-(d / (.00024 + .0002 * name)) ** 2) * (.00006 + .00008 * name)
    height += (noise(P, .0009, seed + 4) * .000022 + noise(P, .0021, seed + 5) * .000026) * (1 - mouth) * (1 + .8 * hand)
    height += (np.clip(marks, -.35, .2) * np.where(hand, .00055, .00030)
               * (1 - .8 * np.maximum(beard * (look['shadow'] > 0), scalp)) * (1 - .5 * mouth))
    height *= look['relief']
    warped = Q + np.stack([noise(P, .009, seed + 21), noise(P, .009, seed + 22), np.zeros(len(P), np.float32)], 1) * .008
    for name_, (drawn, width, depth) in WRINKLES.items():
        far, at = lines(warped, drawn)
        w = width * .01
        fold = np.sqrt(np.clip(np.sin(np.pi * np.clip(at, 0, 1)), 0, 1)) * front * depth * .001 * (.25 + look['age'])
        height += fold * (.35 * np.exp(-((far - 1.9 * w) / w) ** 2) - np.exp(-(far / w) ** 2))
        a -= (np.exp(-(far / (1.3 * w)) ** 2) * fold * 650)[:, None] * np.float32([.6, .85, .85])
    ridge = np.cos((Q[:, 0] + .006 * noise(P, .006, seed + 23)) / .0135 * 2 * np.pi + 1.5 * mid)
    height += mouth * (.00004 * ridge * (.5 + .5 * soft) - .00004)
    height += knuckle - .00016 * fold_
    # skin folds are darker and redder than they are deep, or they vanish in soft light
    a -= (np.clip(-knuckle / .00030, 0, 1.2) + .7 * fold_)[:, None] * np.float32([.16, .30, .30])

    # scars: a pale, smooth, slightly raised line without pores or hairs
    scar = np.zeros(len(Q), np.float32)
    for s in look['scars']:
        far, at = lines(warped, [s['line']])
        w = s.get('width', 1.) * .01 * (.55 + .45 * np.sin(np.pi * np.clip(at, .03, .97))) * (1 + .25 * mid)
        k = np.exp(-(far / w) ** 2) * front
        scar = np.maximum(scar, k)
        height += ((.00013 * np.exp(-(far / w) ** 2) - .00012 * np.exp(-((far - 1.7 * w) / (.7 * w)) ** 2)) * front
                   * step(at / .06) * step((1 - at) / .06))
    a += (scar * .8)[:, None] * (np.array([.16, -.04, -.02], np.float32) + .10)

    # hairs: shadow under the skin first, then fine strokes
    down = np.tile(np.float32([0, -1, .1]), (len(Q), 1))
    side = np.sign(Q[:, 0])
    ink, clear = np.log(linear(np.array(hair, np.float32) / 255)), 1 - scar
    # how much of every pixel's colour is ink in the end: `inked` of the face, `scalped` of what grows with the hair (looks.py)
    skin_left, scalp_left, fringe = np.ones(len(Q), np.float32), np.ones(len(Q), np.float32), np.zeros(len(Q), np.float32)
    under = np.log(np.float32([.74, .80, .86]))
    a += (beard * look['shadow'] * clear)[:, None] * under
    gloss = np.zeros(len(Q), np.float32)
    if look['stubble']:
        way = down.copy()
        upper = (Q[:, 1] > 6.66) & (x < .3)
        way[upper] = np.stack([side * (.25 + 1.6 * x), -np.ones(len(Q)), np.zeros(len(Q))], 1)[upper]
        middle = np.clip(step((.30 - x) / .1) * (Q[:, 1] < 6.9), 0, 1)
        thick = beard * clear * look['stubble'] * (look['cheek'] + (look['chin'] - look['cheek']) * middle)
        a += (np.clip(thick - 1, 0, 1) * .45)[:, None] * (ink - a)
        skin_left *= 1 - np.clip(thick - 1, 0, 1) * .45
        for part, long, extra in ((1 - middle, 1., 31), (middle, 1. + .8 * (look['chin'] > 1.2), 34)):
            k = strokes(c, thick * part * 85, way, look['stubble_length'] * long * .001, seed + extra, .6)
            a += k[:, None] * (ink - a) * .92
            skin_left *= 1 - k * .92
            height += k * .00005
            gloss += k * .1
    from_crown = P - np.float32([0, person.landmarks['crown'][1] - .012, person.landmarks['ear_l'][2] - .02])
    if look['cropped']:
        way = from_crown + np.float32([0, 0, .06]) * (Q[:, 1:2] > 8) - np.float32([0, .05, 0])
        a += (scalp ** 2 * .66 * look['cropped'])[:, None] * (ink - a)
        scalp_left *= 1 - scalp ** 2 * .66 * look['cropped']
        k = strokes(c, scalp * 260 * look['cropped'], way, .0017, seed + 32, .6, .1)
        a += k[:, None] * (ink - a) * .9
        height += k * .00008
        scalp_left *= 1 - k * .9
    # the first centimetre of the hair is painted; there the modelled hair begins
    if look['roots']:
        inside = Q[:, 1] - hairline(around(Q), look['recede']) + .025 * soft
        # the shade below its edge
        a -= (step((inside + look['fringe']) / .16) * face * .34)[:, None] * np.float32([.8, 1., 1.05])
        a += (step((inside + .02) / .15) * face * .80 * look['roots'])[:, None] * (ink - a)
        scalp_left *= 1 - step((inside + .02) / .15) * face * .80 * look['roots']
        fringe = step((inside + look['fringe']) / .16) * face
        first = step((inside + .09) / .17) * step((.35 - inside) / .1) * face
        k = strokes(c, first * 170 * look['roots'], np.where(Q[:, 1:2] > 7.5, -from_crown, from_crown) if look['swept']
                    else from_crown, .0060, seed + 35, .5, .1, .12)
        a += k[:, None] * (ink - a) * .85
        scalp_left *= 1 - k * .85
    if look['sideburns']:
        burn = sideburn_zone(Q) * face
        a += (burn ** 2 * .40 * look['sideburns'])[:, None] * (ink - a)
        scalp_left *= 1 - burn ** 2 * .40 * look['sideburns']
        k = strokes(c, burn * 130 * look['sideburns'], down + np.float32([0, 0, -.3]), .0036, seed + 36, .55)
        a += k[:, None] * (ink - a) * .88
        scalp_left *= 1 - k * .88
        height += k * .00006
    if look['brows']:
        lift = np.interp(brow_at, [0, .15, .4, .7, 1], [1.3, .8, .28, -.12, -.5])
        way = np.stack([side * 1., lift + .5 * np.clip((brow_middle(x, look['brow_arch']) - Q[:, 1]) / .04, -1, 1),
                        -.35 * brow_at], 1).astype(np.float32)
        full = brow * clear * look['brows'] * np.interp(brow_at, [0, .12, .6, 1], [.55, 1, 1, .55])
        a += (full * .24)[:, None] * (ink - a)
        skin_left *= 1 - full * .24
        k = strokes(c, full * 150, way, .0050, seed + 33, .5, loose=.09)
        a += k[:, None] * (ink - a) * .88
        skin_left *= 1 - k * .88
        height += k * .00006

    plate = np.log(linear(np.array(look['nails'], np.float32) / 255))
    a += np.clip(nail + nail_edge, 0, 1)[:, None] * (plate + nail_edge[:, None] * [.10, .16, .20] - a) * .8

    # light that has come through the skin: covered places turn red before they turn dark
    a -= (np.clip(c.shade * (1 - .6 * mouth), 0, 1) ** 1.3)[:, None] * np.float32([.10, .50, .52])

    oily = np.clip(c.blob(0, 7.0, .17, .2) + .8 * c.blob(0, 7.72, .4, .2), 0, 1)
    rough = (np.where(face, .53, .56) + .05 * mid + .05 * small - .12 * oily + .05 * c.blob(.47, 6.85, .2, .2) - .15 * mouth
             + .12 * beard * (look['stubble'] > 0) + .10 * scalp * (look['cropped'] + look['roots'] > 0) - .06 * lids
             - .2 * np.clip(nail + nail_edge, 0, 1) + .06 * hand + gloss)
    c.inked, c.scalped, c.palm, c.mouth = 1 - skin_left, 1 - scalp_left, hand * (1 - top), mouth
    c.fringe = fringe
    c.nail = .8 * np.clip(nail + nail_edge, 0, 1)
    rough += .08 * pores * np.exp(-(d / .0004) ** 2) + .06 * soft
    return c, np.exp(a), height, np.clip(rough, .3, .9)


def pictures(c, colour, height, rough):
    """Colour, normal map and occlusion / roughness as 8-bit pictures, with their colours carried over the edges of the pieces."""
    h, mask = c.image(height), c.mask
    right, down = (c.image(np.linalg.norm(v, axis=1), 1.) for v in (c.right, c.down))
    slope = []
    for axis, pixel in ((1, right), (0, down)):
        ok = mask & np.roll(mask, 1, axis) & np.roll(mask, -1, axis)
        slope.append(np.where(ok, (np.roll(h, -1, axis) - np.roll(h, 1, axis)) / 2 / np.maximum(pixel, 5e-5), 0))
    normal = unit(np.stack([-slope[0], slope[1], np.ones_like(h)], -1)).astype(np.float32)
    orm = np.stack([1 - .8 * np.clip(c.shade, 0, 1), rough, np.zeros(len(rough), np.float32)], 1)
    as8 = lambda x: np.clip(np.round(x * 255), 0, 255).astype(np.uint8)
    return (as8(srgb(flood(c.image(colour), mask))), as8(np.where(mask[..., None], normal, [0, 0, 1]) * .5 + .5),
            as8(flood(c.image(orm), mask)))


# ------------------------------------------------------------------------------------------------ the part for the game file

ARM = [N[f'{b}_{s}'] for s in 'lr'
       for b in ('lowerarm', 'hand', *(f'{f}_0{k}' for f in ('thumb', 'index', 'middle', 'ring', 'pinky') for k in (1, 2, 3)))]


def shade(person, occluders):
    """How much light the body itself and the clothes keep off every bare point (0..1). Hands are only shaded by their own arm and
    cuff, because they are never for long where the rest pose has them."""
    use, piece, _ = layout()
    f, out = human.skin_faces()[0][use], np.zeros(SKIN)
    for pieces, near in (((HEAD, EAR, NECK), lambda j, w: np.ones(len(j), bool)),
                         ((HAND, WRIST), lambda j, w: np.where(np.isin(j, ARM), w, 0).sum(1) > .5)):
        i = np.unique(f[np.isin(piece, pieces)])
        things = [(p, t[near(j, w)[t].all(1)]) for p, t, j,
                  w in [(person.design, person.tris, person.joints, person.weights), *occluders]]
        out[i] = hidden_from_sky(person.design[i], person.design_normals[i], [x for x in things if len(x[1])])
    return out


_painted = {}                                                     # skin_body.py asks for the same picture a moment later


def painted(person, look, occluders):
    """paint() with the shade of the clothes, once for each fighter."""
    mark = id(person.points), json.dumps(look, sort_keys=True)
    if mark not in _painted:
        _painted.clear()
        _painted[mark] = person.points, paint(person, look, shade(person, occluders), look.get('hair', (30, 24, 21)))
    return _painted[mark][1]


def build(person, look, covered=None, occluders=(), triangles=8600, hood=False):
    """-> ([Part], {name: Material}). look: the recipe's `skin` settings; covered: (13380,) bool, points that no pose ever shows;
    occluders: clothes in the design pose as (points, tris, joints, weights)."""
    import faces                                                  # it needs this module itself
    look = dict(look)
    use, piece, place = layout()
    f = human.skin_faces()[0][use]
    key = hashlib.sha1(json.dumps(look, sort_keys=True).encode() + SOURCE)
    for a in (person.design, *(x for o in occluders for x in o[:2])):
        key.update(np.round(a, 5).tobytes())
    # painting takes a minute; the clothes change more often
    file = os.path.join(tempfile.gettempdir(), f'forge_skin_{key.hexdigest()[:20]}.npz')
    if not os.path.exists(file):
        np.savez(file[:-4] + '.new.npz',
                 *pictures(*painted(person, look, occluders)))
        os.replace(file[:-4] + '.new.npz', file)
    done = np.load(file)
    corner = np.arange(len(use) * 4).reshape(-1, 4)
    bare = (np.ones(len(use), bool) if covered is None else ~covered[f].all(1))
    # in the wide collar of a hood the skin would end in steps that show: it runs on a little there, deeper and deeper under the cloth
    sunk, front = np.zeros(SKIN), person.design[f].mean(1)[:, 2] > person.design_world[N['neck_01'], 2, 3]
    if covered is not None and hood:
        for deep in (.003, .008):
            have = np.isin(np.arange(SKIN), f[bare])
            more = ~bare & (piece == NECK) & front & have[f].any(1)
            sunk[np.setdiff1d(f[more], f[bare])] = deep
            bare = bare | more
    person = copy.copy(person)
    person.points = person.points - sunk[:, None] * person.normals
    tris = np.concatenate([corner[bare][:, [0, 1, 2]], corner[bare][:, [0, 2, 3]]])
    ids, uv = f.ravel(), place.reshape(-1, 2) / SIZE
    tris = tris[[len(set(t)) == 3 for t in ids[tris]]]
    # the lips can part: the strip between them hangs on the lower one alone
    strip = np.isin(ids, faces.lips()[0]) & np.repeat(use >= SLIT, 4)
    # one point per place in the picture
    _, first, same = np.unique(np.c_[ids, strip, np.round(uv * 1e5)], axis=0, return_index=True, return_inverse=True)
    ids, uv, strip, tris = ids[first], uv[first], strip[first], same.reshape(-1)[tris]
    kind = np.full(SKIN, -1)
    kind[f.ravel()] = np.repeat(piece, 4)
    Q = base_mesh()[0][:SKIN]
    hairy = hair_zone(Q) * (kind == HEAD)
    matters = np.choose(kind.clip(0), [1, 1.5, 1.6, .7, .7]) * np.where((kind == HEAD) & (Q[:, 2] > .6), 4, 1) * (1 - .9 * hairy)
    # the lids and lips bend most of all, and a fist lies near the eye of the camera
    matters = matters * np.where((kind == HEAD) & (np.linalg.norm((Q - [0, 7.28, 0]) * [0, 1, 0] + (np.abs(Q) - [.31, 0, 0]) * [1, 0, 0], axis=1) < .22)
                                 & (Q[:, 2] > .9), 1.6, 1)
    # cords of the neck and the skin under a dropping jaw must not come through a collar: what lies near cloth below the chin keeps still
    still, low = np.zeros(SKIN), np.flatnonzero(person.design[:, 1] < person.landmarks['chin'][1] + .012)
    cloth = np.concatenate([o[0] for o in occluders]) if len(occluders) else np.zeros((0, 3))
    neck = person.design_world[N['neck_01'], :3, 3]
    low, cloth = (x[np.linalg.norm(q - neck, axis=1) < .20] for x, q in ((low, person.design[low]), (cloth, cloth)))
    for k in np.array_split(low, max(len(low) // 200, 1)) if len(cloth) else ():
        still[k] = 1 - step((np.linalg.norm(person.design[k][:, None] - cloth[None], axis=2).min(1) - .006) / .016)
    still = human.smooth(still[:, None], 3)[:, 0]
    after = faces.of_skin(person, ids, strip, still)
    tris = thin([person.design[ids], sum(after[k][0] for k in ('blink', 'effort', 'effort_mouth')) - 2 * person.design[ids],
                 human.pose(person.points[ids], person.joints[ids], person.weights[ids], bent())], tris,
                np.unique(ids + SKIN * strip, return_inverse=True)[1], uv, person.design_normals[ids], triangles, matters[ids])
    soft = {'KHR_materials_sheen': {'sheenColorFactor': look.get('sheen', [.05, .03, .025]), 'sheenRoughnessFactor': .45},
            'KHR_materials_specular': {'specularFactor': .6}}
    return [Part('Skin', person.points[ids], tris, person.joints[ids], person.weights[ids], 'skin', uv=uv,
                 normals=person.normals[ids], kind='skin', more={'closed': faces.shapes(person)[2]},
                 shapes={k: faces.rest(person, person.joints[ids], person.weights[ids], person.design[ids], p, person.design_normals[ids], n)
                         for k, (p, n) in after.items()})], {
        'skin': Material(color=done['arr_0'], normal=done['arr_1'], orm=done['arr_2'], occlusion=True, extensions=soft)}
