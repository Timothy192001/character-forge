"""Fewer triangles where nobody sees the difference.

The skin mesh has the same small quads everywhere. A game wants them in the face and at the finger joints, not on the back of a
hand or on a scalp under hair. `thin` takes points away one by one, always the one whose loss changes the least, measured in every
pose given (so that a finger keeps the rings that let it bend), in the shading and in the place on the picture. What stays are
points of the original: their weights, normals and picture places are untouched. Edges of the mesh and of picture pieces stay as
they are.
"""
import heapq
from functools import lru_cache

import numpy as np

import rig
from body import N, unit


@lru_cache(None)
def bent():
    """The bones with clenched hands and a head that looks down over its shoulder: a pose that the thinned skin must be able to
    follow."""
    turn = np.tile(np.eye(3), (len(rig.BONES), 1, 1))

    def bend(bone, x, y=0):
        a, b = np.radians((x, y))
        turn[N[bone]] = np.array([[np.cos(b), 0, np.sin(b)], [0, 1, 0], [-np.sin(b), 0, np.cos(b)]]) @ [[1, 0, 0],
                [0, np.cos(a), -np.sin(a)], [0, np.sin(a), np.cos(a)]]
    for s in 'lr':
        for f in ('index', 'middle', 'ring', 'pinky'):
            for k in (1, 2, 3):
                bend(f'{f}_0{k}_{s}', 70)
        for k in (2, 3):
            bend(f'thumb_0{k}_{s}', 35)
    bend('neck_01', 20, 20)
    bend('Head', 20, 25)
    return rig.pose_world(rig.matrix_quat(rig.quat_matrix(rig.REST_Q) @ turn)[None])[0]


def quadrics(space, tris, weight):
    """For every point the sum over its triangles of 'squared distance to the plane of this triangle', in a space of any
    dimension."""
    p = space[tris]
    a, b = p[:, 1] - p[:, 0], p[:, 2] - p[:, 0]
    e1 = a / np.maximum(np.linalg.norm(a, axis=1, keepdims=True), 1e-12)
    b = b - (b * e1).sum(1, keepdims=True) * e1
    e2 = b / np.maximum(np.linalg.norm(b, axis=1, keepdims=True), 1e-12)
    A = np.eye(space.shape[1]) - e1[:, :, None] * e1[:, None] - e2[:, :, None] * e2[:, None]
    d1, d2 = (p[:, 0] * e1).sum(1), (p[:, 0] * e2).sum(1)
    B = d1[:, None] * e1 + d2[:, None] * e2 - p[:, 0]
    C = (p[:, 0] ** 2).sum(1) - d1 ** 2 - d2 ** 2
    out = [np.zeros((len(space),) + x.shape[1:]) for x in (A, B, C)]
    for k in range(3):
        for o, x in zip(out, (A, B, C)):
            np.add.at(o, tris[:, k], x * weight.reshape(-1, *[1] * (x.ndim - 1)))
    return out


def thin(poses, tris, same, uv, normals, goal, importance, uv_size=.35, shading=.0035):
    """-> triangles, at most `goal` of them. poses: [(n, 3)] the points in every pose that counts; same: (n,) number of the place
    on the body (points that differ only in their picture place share it); importance: (n,) how much an error counts there;
    uv_size: metres that one picture width stands for; shading: metres that a normal turned by one radian counts as."""
    place = lambda x: np.stack([np.bincount(same, x[:, k]) / np.bincount(same) for k in range(x.shape[1])], 1)
    body = np.concatenate([place(p) for p in poses], 1) / np.sqrt(len(poses))
    space = np.concatenate([body, place(uv) * uv_size, place(normals) * shading], 1)
    t = same[tris]
    p = body[t]
    e, f = p[:, 1] - p[:, 0], p[:, 2] - p[:, 0]
    area = .5 * np.sqrt(np.maximum((e ** 2).sum(1) * (f ** 2).sum(1) - (e * f).sum(1) ** 2, 0))
    A, B, C = quadrics(space, t, area * place(importance[:, None].astype(float))[t].mean((1, 2)))
    n = len(space)
    around = [set() for _ in range(n)]                            # the triangles at every point
    for k, x in enumerate(t):
        for i in x:
            around[i].add(k)
    corner = [list(x) for x in tris]                              # triangles by picture point ...
    where = [list(x) for x in t]                                  # ... and by place
    edge, count = np.unique(np.sort(np.concatenate([t[:, [0, 1]], t[:, [1, 2]], t[:, [2, 0]]]), 1), axis=0, return_counts=True)
    fixed = np.bincount(np.unique(np.c_[same, np.arange(len(same))], axis=0)[:, 0], minlength=n) > 1
    fixed[edge[count != 2].ravel()] = True
    near = lambda i: {x for k in around[i] for x in where[k]} - {i}

    def cost(u, v):
        x = space[v]
        return float(x @ (A[u] + A[v]) @ x + 2 * (B[u] + B[v]) @ x + C[u] + C[v])

    def best(u):
        if fixed[u]:
            return None
        return min((cost(u, v), v) for v in near(u))
    turn = np.zeros(n, int)
    heap = [(*best(u), u, 0) for u in range(n) if not fixed[u] and around[u]]
    heapq.heapify(heap)
    left, sides = len(t), body.reshape(n, -1, 3)
    while left > goal and heap:
        c, v, u, age = heapq.heappop(heap)
        if age != turn[u] or not around[u]:
            continue
        others = sorted(near(u), key=lambda w: cost(u, w))
        for v in others:
            if len(near(u) & near(v)) != 2 or len({corner[k][where[k].index(v)] for k in around[u] if v in where[k]}) != 1:
                continue
            stay = [k for k in around[u] if v not in where[k]]
            old = np.array([where[k] for k in stay])
            new = np.where(old == u, v, old)
            q0, q1 = sides[old], sides[new]                       # (triangles, 3 corners, poses, 3)
            n0, n1 = (np.cross(q[:, 1] - q[:, 0], q[:, 2] - q[:, 0]) for q in (q0, q1))
            long = max(((q1[:, a] - q1[:, b]) ** 2).sum(-1).max() for a, b in ((0, 1), (1, 2), (2, 0)))
            if ((unit(n0) * unit(n1)).sum(-1) < .55).any() or (np.linalg.norm(n1, axis=-1) < .06 * long).any():
                continue
            break
        else:
            turn[u] += 1
            continue
        if cost(u, v) > c * 1.0001 + 1e-15:                       # the cheapest way is barred: wait until the next one is due
            heapq.heappush(heap, (cost(u, v), v, u, age))
            continue
        mine = next(corner[k][where[k].index(v)] for k in around[u] if v in where[k])
        for k in list(around[u]):
            if v in where[k]:
                for i in where[k]:
                    if i != u:
                        around[i].discard(k)
                left -= 1
            else:
                i = where[k].index(u)
                where[k][i], corner[k][i] = v, mine
                around[v].add(k)
        around[u] = set()
        A[v] += A[u]
        B[v] += B[u]
        C[v] += C[u]
        turn[u] += 1
        for w in near(v) | {v}:
            turn[w] += 1
            if not fixed[w]:
                heapq.heappush(heap, (*best(w), w, turn[w]))
    keep = sorted(set().union(*around))
    return np.array([corner[k] for k in keep])
