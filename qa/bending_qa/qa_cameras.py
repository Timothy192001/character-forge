"""Where each view looks from, how the views share the screen, and how the cameras ride along (no Blender needed)."""
import math

import numpy as np

W, H = 1280, 720
TOP, BAND, GAP = 64, 160, 4                                       # title bar, results band, space between pictures
# degrees around the character (0 = in front, + to its left), distance and rise in metres, lens in mm
VIEWS = {'hero': (38, 5.5, .45, 50), 'front': (0, 5.6, .25, 50), 'side': (90, 5.6, .20, 50), 'back': (-140, 5.6, .90, 50),
         'top': (0, .40, 5.3, 50), 'hands': (32, 2.5, .20, 50)}
NAMES = {'hero': 'front 3/4', 'front': 'front', 'side': 'side', 'back': 'back 3/4', 'top': 'top', 'hands': 'hands close-up'}
LAYOUTS = {'reel': ('hero', 'side', 'back'), 'quad': ('front', 'side', 'back', 'top'),
           'six': ('hero', 'front', 'side', 'back', 'top', 'hands'), 'detail': ('hero', 'hands'), 'single': ('hero',)}
SENSOR = 24.                                                      # mm, vertical: a picture's height never changes the size


def arrange(views, box=(0, BAND, W, H - TOP - BAND)):
    """Share a box between views: {view: (x, y, width, height)}, y from the bottom. Two rows from five views on."""
    x0, y0, w, h = box
    n = -(-len(views) // 2)
    rows = [views] if len(views) < 5 else [views[:n], views[n:]]
    rh = (h - GAP * (len(rows) - 1)) // len(rows)
    out = {}
    for r, row in enumerate(rows):
        share = [1.55 if v == 'hero' and len(row) == 3 and len(rows) == 1 else 1. for v in row]
        free, x = w - GAP * (len(row) - 1), x0
        for i, v in enumerate(row):
            pw = round(free * share[i] / sum(share)) if i < len(row) - 1 else x0 + w - x
            out[v] = (x, y0 + h - (r + 1) * rh - r * GAP, pw, rh)
            x += pw + GAP
    return out


PANES = arrange(LAYOUTS['reel'])


def use(views):
    """Lay these views out on screen from now on."""
    new = arrange(tuple(views))
    PANES.clear()
    PANES.update(new)


def place(view, focus):
    """Camera position for a view of the point focus, and the lens."""
    yaw, dist, rise, lens = VIEWS[view]
    a = math.radians(yaw)
    return np.asarray(focus, float) + (math.sin(a) * dist, -math.cos(a) * dist, rise), lens


def axes(view):
    """Right, up and forward of the picture, as world directions."""
    fwd = -place(view, (0, 0, 0))[0]
    dist = np.linalg.norm(fwd)
    right = np.cross(fwd, (0, 0, 1))
    right /= np.linalg.norm(right)
    return right, np.cross(right, fwd / dist), fwd / dist, dist


def reach(view, fit_height=True):
    """Half the width and half the height that the picture shows, per metre of distance."""
    w, h = PANES[view][2:]
    k = SENSOR / 2 / h if fit_height else 18. / max(w, h)         # Blender's own rule: 36 mm along the longer side
    return w * k / VIEWS[view][3], h * k / VIEWS[view][3]


def smooth(v, sigma):
    n = int(3 * sigma) + 1
    k = np.exp(-.5 * (np.arange(-n, n + 1) / sigma) ** 2)
    return np.convolve(np.pad(v, n, 'edge'), k / k.sum(), 'valid')


def follow(ideal, low, high):
    """One coordinate of a calm camera: the laziest path that never lets anything leave the picture.

    ideal: where the subject would be in the middle; low, high: how far the camera may be off on each frame before
    something is cut. It starts and ends close to the ideal and uses the freedom in between to move little and early.
    """
    n = np.arange(len(ideal))
    k = np.clip(np.minimum(n, n[::-1]) / 12., .1, 1.)
    mid = (low + high) / 2
    low, high = np.minimum(low, mid), np.maximum(high, mid)       # where there is no room at all it takes the middle
    c = np.clip(ideal, low, high)
    low, high = c - k * (c - low), c + k * (high - c)
    for sigma in (12, 6, 3, 2):
        for _ in range(25):
            c = np.clip(smooth(c, sigma), low, high)
    return smooth(c, 1.5)


def track(view, pelvis, points, sizes, fit_height=True):
    """What the camera of a view looks at, per frame. All in world metres.

    pelvis (N, 3); points (N, K, 3) have to stay in the picture together with a ball of sizes (K,) around each.
    """
    (r, u, d, dist), half = axes(view), reach(view, fit_height)
    middle = points.mean(1) if view == 'hands' else pelvis + (0, -.10, 1.02 - pelvis[0, 2])
    depth = dist + (points - pelvis[:, None]) @ d
    out = follow(pelvis @ d, pelvis @ d - .35, pelvis @ d + .35)[:, None] * d
    for axis, h in ((r, half[0]), (u, half[1])):
        p, room = points @ axis, np.maximum(depth * h * .97 - sizes, 0)
        out += follow(middle @ axis, (p - room).max(1), (p + room).min(1))[:, None] * axis
    return out
