"""Rotations for many frames at once: every function takes and returns arrays whose last axes are (3,) or (3, 3)."""
import numpy as np

from rig import matrix_quat, quat_matrix

X, Y, Z = np.eye(3)


def dot(a, b):
    return (a * b).sum(-1)


def unit(v):
    v = np.asarray(v, float)
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-12)


def turn(m, v):
    """Matrices times vectors."""
    return np.einsum('...ij,...j->...i', m, v)


def back(m):
    """The inverse of rotations."""
    return np.swapaxes(m, -1, -2)


def rot(axis, deg):
    a = np.radians(np.asarray(deg, float))
    axis = np.broadcast_to(unit(axis), np.broadcast_shapes(np.shape(axis), a.shape + (3,)))
    a = np.broadcast_to(a, axis.shape[:-1])
    x, y, z = np.moveaxis(axis, -1, 0)
    c, s = np.cos(a), np.sin(a)
    t = 1 - c
    return np.moveaxis(np.array([[t*x*x + c, t*x*y - s*z, t*x*z + s*y], [t*x*y + s*z, t*y*y + c, t*y*z - s*x],
                                 [t*x*z - s*y, t*y*z + s*x, t*z*z + c]]), (0, 1), (-2, -1))


def rotvec(m):
    """Axis times angle in radians, 0 to 180 degrees."""
    q = matrix_quat(m)
    q = np.where(q[..., 3:] < 0, -q, q)
    s = np.linalg.norm(q[..., :3], axis=-1, keepdims=True)
    a = 2 * np.arctan2(s, q[..., 3:])
    return q[..., :3] * np.where(s > 1e-9, a / np.maximum(s, 1e-12), 2.)


def part(m, f):
    """The share f of a rotation."""
    v = rotvec(m)
    a = np.linalg.norm(v, axis=-1)
    return rot(np.where(a[..., None] > 1e-9, v, Z), np.degrees(a) * f)


def mix(a, b, f):
    """From rotation a (f = 0) to rotation b (f = 1) the short way."""
    return a @ part(back(a) @ b, f)


def ypr(v):
    """Yaw (+ left), pitch (+ forward), roll (+ left) in degrees -> matrices."""
    v = np.asarray(v, float)
    return rot(Z, v[..., 0]) @ rot(X, v[..., 1]) @ rot(Y, v[..., 2])


def swing_twist(m, axis):
    """m = swing @ twist, with the twist about axis. Returns (swing, twist in degrees)."""
    q = matrix_quat(m)
    t = (np.degrees(2 * np.arctan2(q[..., :3] @ axis, q[..., 3])) + 180) % 360 - 180
    return m @ back(rot(axis, t)), t


def frame(d, h):
    """Rotation whose first column is d and whose second is h made square to it."""
    d = unit(d)
    h = np.broadcast_to(h, d.shape)
    h = unit(h - d * dot(h, d)[..., None])
    return np.stack([d, h, np.cross(d, h)], -1)


def between(a, b):
    """The smallest rotation that turns direction a into direction b."""
    a, b = np.broadcast_arrays(unit(a), unit(b))
    v = np.cross(a, b)
    s = np.linalg.norm(v, axis=-1)
    return rot(np.where(s[..., None] > 1e-9, v, X), np.degrees(np.arctan2(s, dot(a, b))))


def two_bone(a, target, l1, l2, pole, min_bend, max_bend):
    """Middle joint and reachable end of a two-bone limb from a to target that bends towards pole."""
    d = target - a
    r = np.linalg.norm(d, axis=-1)
    u = d / np.maximum(r, 1e-9)[..., None]
    reach = lambda deg: np.sqrt(l1*l1 + l2*l2 + 2*l1*l2*np.cos(np.radians(deg)))
    r = np.clip(r, reach(max_bend), reach(min_bend))
    p = pole - u * dot(pole, u)[..., None]
    n = np.linalg.norm(p, axis=-1)[..., None]
    p = unit(np.where(n < 1e-6, np.cross(u, X), p))
    k = (l1*l1 - l2*l2 + r*r) / (2 * r)
    return a + u * k[..., None] + p * np.sqrt(np.maximum(l1*l1 - k*k, 0.))[..., None], a + u * r[..., None]


def smooth(a, sigma, loop=False):
    """Gaussian blur over frames; a loop runs on into its own first frame (its last frame repeats the first one)."""
    a = np.asarray(a, float)
    n = min(int(4 * sigma) + 1, len(a) - 2 if loop else 10 ** 9)
    d = np.arange(-n, n + 1)
    k = np.exp(-.5 * (d / sigma) ** 2)
    k /= k.sum()
    ends = (a[-n-1:-1], a[1:n+1]) if loop else (np.repeat(a[:1], n, 0), np.repeat(a[-1:], n, 0))
    pad = np.concatenate([ends[0], a, ends[1]])
    return np.apply_along_axis(lambda q: np.convolve(q, k, 'valid'), 0, pad)
