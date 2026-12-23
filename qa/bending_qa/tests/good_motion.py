"""Three simple test motions that pass every check, made here from scratch (numpy only).

They do not use the animation kit, so the tests of the checks stay the same whatever happens to the clips:
  strike   steps into a palm strike: hips, chest, hand, fingertips
  dodge    a platform carries the body off the line of a shot while it sinks and turns all the way round
  idle     sways and breathes in a loop
A pose is {bone: 3x3 world rotation away from rest} and {bone: joint position in world metres}, one per frame.
"""
import copy

import numpy as np

X, Y, Z = np.eye(3)


def unit(v):
    return np.asarray(v, float) / np.linalg.norm(v)


def rot(axis, deg):
    """Right-handed: + about Z turns to the left, + about X leans forward."""
    k = np.cross(np.eye(3), unit(axis))
    a = np.radians(deg)
    return np.eye(3) + np.sin(a) * k + (1 - np.cos(a)) * k @ k


def frame(along, hinge):
    a = unit(along)
    h = unit(hinge - a * (hinge @ a))
    return np.column_stack([a, h, np.cross(a, h)])


def keys(f, *points):
    """Smooth from key to key, standing still for a moment at each: keys(f, (1, 0.), (10, 5.), ...)"""
    for (a, u), (b, v) in zip(points, points[1:]):
        if f <= b:
            t = np.clip((f - a) / (b - a), 0, 1)
            return np.asarray(u, float) + (np.asarray(v, float) - u) * (t ** 3 * (10 - 15 * t + 6 * t * t))
    return np.asarray(points[-1][1], float)


class Body:
    """Forward kinematics and simple limbs for the 65 bones. P0: rest joints in world metres."""

    def __init__(self, P0, parent):
        self.P0, self.parent = P0, parent
        self.off = {b: P0[b] - P0[p] if p else P0[b] for b, p in parent.items()}
        self.under = {b: [c for c in parent if b in self.line(c)] for b in parent}

    def line(self, b):
        while b:
            yield b
            b = self.parent[b]

    def pose(self, turns, pelvis, root=None):
        """turns: {bone: world rotation}; every other bone moves with its parent. Returns (D, P)."""
        D, P = {'root': np.eye(3)}, {'root': self.P0['root'] if root is None else root}
        for b, p in self.parent.items():
            if p:
                D[b] = turns.get(b, D[p])
                P[b] = P[p] + D[p] @ self.off[b] if b != 'pelvis' else np.asarray(pelvis, float)
        return D, P

    def bend(self, D, P, a, b, c, target, pole):
        """Turn bones a and b so that joint c reaches target (or points at it), the middle joint towards pole."""
        l1, l2 = np.linalg.norm(self.off[b]), np.linalg.norm(self.off[c])
        d = target - P[a]
        r = np.clip(np.linalg.norm(d), abs(l1 - l2) + .02, (l1 + l2) * .998)
        u = unit(d)
        side = pole - u * (pole @ u)
        side = unit(side) if np.linalg.norm(side) > 1e-6 else unit(np.cross(u, X + Y))
        k = (l1 * l1 - l2 * l2 + r * r) / (2 * r)
        mid = P[a] + u * k + side * np.sqrt(l1 * l1 - k * k)
        hinge, rest = np.cross(mid - P[a], P[a] + u * r - mid), np.cross(self.off[b], -Z)
        h0 = X if a.startswith('thigh') else rest if a.endswith('l') else -rest
        hinge = hinge if not a.startswith('thigh') or hinge @ X > 0 else -hinge
        h0 = X if a.startswith('thigh') else Z * (-1 if a.endswith('l') else 1)
        D[a] = frame(mid - P[a], hinge) @ frame(self.off[b], h0).T
        D[b] = frame(P[a] + u * r - mid, hinge) @ frame(self.off[c], h0).T

    def stand(self, pelvis, hips, chest, hands, flick, feet, head, sink=0.):
        """One pose. hands: {side: place from the chest joint, in chest axes}, flick: {side: degrees the wrist bends back}."""
        turn = lambda k: rot(Z, hips + (chest - hips) * k)
        T = {'pelvis': turn(0), 'spine_01': turn(.33), 'spine_02': turn(.67), 'spine_03': turn(1.),
             'neck_01': rot(Z, chest + (head - chest) * .5), 'Head': rot(Z, head)}
        D, P = self.pose(T, pelvis - np.array([0, 0, sink]))
        for s, sg in (('l', 1), ('r', -1)):
            foot, yaw = feet[s]
            T[f'foot_{s}'] = F = rot(Z, yaw)
            ankle = foot - F @ self.off[f'ball_{s}']
            self.bend(T, P, f'thigh_{s}', f'calf_{s}', f'foot_{s}', ankle, F @ -Y + sg * .1 * X)
            C = T['spine_03']
            self.bend(T, P, f'upperarm_{s}', f'lowerarm_{s}', f'hand_{s}', P['spine_03'] + C @ hands[s],
                      C @ np.array([sg * .55, .35, -1.]))
            fore = T[f'lowerarm_{s}'] @ self.off[f'hand_{s}']
            across = unit(np.cross(Z, unit(fore)))
            palm = frame(rot(across, flick[s]) @ unit(fore), across)
            T[f'hand_{s}'] = palm @ frame(sg * X, -Y * sg).T
        return self.pose(T, P['pelvis'])


FEET = {'l': (np.array([.165, -.21, .0265]), 0.), 'r': (np.array([-.165, .11, .0265]), 30.)}
READY = {'l': np.array([.20, -.38, .02]), 'r': np.array([-.17, -.34, -.04])}


class Motion:
    """Frames and the notes an animator would hand over with them."""

    def __init__(self, action, title, frames, events, **more):
        n = len(frames)
        self.frames = frames
        self.meta = {'action': action, 'code': action.split('_')[1], 'title': title, 'purpose': 'A motion made for the tests',
                     'fps': 30, 'mirrored': False, 'frames': [1, n], 'hero_frames': [], 'events': events, 'platform': False,
                     'contacts': {s: {'planted': [[1, n]], 'pivot': []} for s in 'lr'}, 'platform_track': None,
                     'root_travel': [0., 0., 0.], 'gaze_target': [[0., -4., 1.62]] * n, **more}

    def copy(self):
        return copy.deepcopy(self)

    def move(self, fn, only=None):
        """Add fn(frame) metres to every joint (or those in only) on every frame."""
        for f, (_, P) in enumerate(self.frames, 1):
            for b in only or P:
                P[b] = P[b] + np.asarray(fn(f), float)

    def turn(self, body, bone, fn):
        """Turn a bone and everything on it by the world rotation fn(frame)."""
        for f, (D, P) in enumerate(self.frames, 1):
            R, at = fn(f), P[bone].copy()
            for b in body.under[bone]:
                D[b], P[b] = R @ D[b], at + R @ (P[b] - at)

    def reach(self, body, side, place, pole=(0, .3, -1), fingers=None):
        """Put a wrist at a world position on every frame. place: fn(D, P); fingers: where they point."""
        for D, P in self.frames:
            body.bend(D, P, f'upperarm_{side}', f'lowerarm_{side}', f'hand_{side}', place(D, P), np.array(pole, float))
            if fingers is not None:
                to = unit(fingers)
                D[f'hand_{side}'] = frame(to, Y if abs(to @ Y) < .9 else Z) @ frame(X if side == 'l' else -X, -Z).T
            for b in body.under[f'hand_{side}'][1:]:
                D[b] = D[f'hand_{side}']
            for b in body.under[f'upperarm_{side}'][1:]:
                p = body.parent[b]
                P[b] = P[p] + D[p] @ body.off[b]

    def step(self, body, side, path, tip=None):
        """Carry a foot by path(frame) metres, the leg follows; tip(frame): degrees the toes point up."""
        thigh, calf, foot = f'thigh_{side}', f'calf_{side}', f'foot_{side}'
        for f, (D, P) in enumerate(self.frames, 1):
            body.bend(D, P, thigh, calf, foot, P[foot] + path(f), D[foot] @ -Y)
            turned = rot(X, -tip(f)) if tip else np.eye(3)
            for b in body.under[foot]:
                D[b] = turned @ D[b]
            for b in body.under[thigh][1:]:
                P[b] = P[body.parent[b]] + D[body.parent[b]] @ body.off[b]

    def freeze(self, a=1, b=None):
        """Hold frame a until frame b."""
        for i in range(a, b or len(self.frames)):
            self.frames[i] = copy.deepcopy(self.frames[a - 1])

    def cut(self, n):
        """Stop after n frames."""
        self.frames = self.frames[:n]
        m = self.meta
        m['frames'], m['gaze_target'] = [1, n], m['gaze_target'][:n]
        m['events'], m['hero_frames'] = [e for e in m['events'] if e['frame'] <= n], [f for f in m['hero_frames'] if f <= n]
        for c in m['contacts'].values():
            c['planted'] = [[a, min(b, n)] for a, b in c['planted'] if a < n]


def strike(body):
    hips = lambda f: keys(f, (1, 12.), (14, 22.), (23, -6.), (45, 12.))
    chest = lambda f: keys(f, (1, 20.), (15.5, 48.), (25, -10.), (45, 20.))
    at = body.P0['pelvis']
    out = []
    for f in range(1, 46):
        pel = at + keys(f, (1, (.0, .0, -.03)), (12, (-.01, .025, -.06)), (30, (.01, -.034, -.045)), (45, (.0, .0, -.03)))
        lead = keys(f, (1, READY['l']), (16, (.24, -.24, -.05)), (27, (.14, -.40, .05)), (45, READY['l']))
        out.append(body.stand(pel, hips(f), chest(f), {'l': lead, 'r': READY['r']},
                              {'l': keys(f, (1, 40.), (19, -5.), (28, 62.), (45, 40.)), 'r': 45.}, FEET, 0.))
    return Motion('BendWS_W01_QAStrike_test', 'Test strike', out,
                  [{'frame': 9, 'name': 'LOAD', 'cue': 'low'}, {'frame': 21, 'name': 'HIT', 'hand': 'l', 'cue': 'snap', 'strike': 15}],
                  hero_frames=[25])


def dodge(body):
    n = 57
    out, gaze = [], []
    for f in range(1, n + 1):
        yaw = float(keys(f, (6, 0.), (52, -360.)))
        away = yaw + 18.                                          # where the chest faces; the head stays on the target as
        gone = (away + 180) % 360 - 180                           # long as the neck can, then finds it again
        neck = -gone / (1 + (abs(gone) / 70) ** 6) ** (1 / 6) if not -265 < away < -95 else np.interp(away, (-265, -95), (-68.3, 68.3))
        D, P = body.stand(body.P0['pelvis'] + (0, .02, -.03), 6., 18., READY, {'l': 45., 'r': 45.}, FEET, float(neck) + 18.,
                          sink=float(keys(f, (1, 0.), (26, .15), (32, .15), (n, 0.))))
        R, T = rot(Z, yaw), np.array([keys(f, (1, 0.), (n, .85)), 0, 0])
        out.append(({b: R @ m for b, m in D.items()}, {b: R @ v + T for b, v in P.items()}))
        gaze.append([float(T[0]), -4., 1.62])
    return Motion('BendWS_S04_Dodge_test', 'Test dodge', out,
                  [{'frame': 21, 'name': 'EVADE_ON', 'cue': 'clear'}, {'frame': 45, 'name': 'DODGE_APEX'}, {'frame': 48, 'name': 'EVADE_OFF'}],
                  platform=True, hero_frames=[8], gaze_target=gaze)


def idle(body):
    n, out = 41, []
    for f in range(1, n + 1):
        a = 2 * np.pi * (f - 1) / (n - 1)
        sway = np.array([.012 * np.sin(a), .006 * np.sin(2 * a), -.03 - .008 * (1 - np.cos(a))])
        hands = {s: READY[s] + np.array([0, .004 * np.sin(a), .010 * np.sin(a + k)]) for s, k in (('l', 0.), ('r', .7))}
        out.append(body.stand(body.P0['pelvis'] + sway, 12., 18. - 2 * np.sin(a), hands, {'l': 42., 'r': 45.}, FEET, 0.))
    return Motion('BendWS_I00_CombatIdle_test', 'Test idle', out, [{'frame': 1, 'name': 'IDLE_LOOP'}])
