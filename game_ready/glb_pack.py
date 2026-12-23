"""Put the clips into Blender's GLB and store the numbers compactly. Plain numpy, runs with or without Blender.

Blender writes the meshes, the skeleton and the materials. The clips come in as one rotation (and position) per bone and
frame. A bone that keeps still gets a single key, a bone that never leaves its rest position gets no position track, and
two names for the same motion share one copy. Everything stays core glTF 2.0: no extension, no decoder in the game.
"""
import copy
import json
import struct

import numpy as np

FPS = 30
SIZE = {'SCALAR': 1, 'VEC2': 2, 'VEC3': 3, 'VEC4': 4, 'MAT4': 16}
KIND = {5120: np.int8, 5121: np.uint8, 5122: np.int16, 5123: np.uint16, 5125: np.uint32, 5126: np.float32}
CODE = {np.dtype(v): k for k, v in KIND.items()}
VERTICES, INDICES = 34962, 34963


class Glb:
    """A .glb file: j is its description, array(i) gives the numbers of accessor i (normalised ones as floats)."""

    def __init__(self, path):
        with open(path, 'rb') as f:
            raw = f.read()
        magic, version, size = struct.unpack_from('<4sII', raw)
        if magic != b'glTF' or version != 2 or size != len(raw):
            raise ValueError(f'{path} is not a complete glTF 2.0 .glb file')
        n = struct.unpack_from('<I', raw, 12)[0]
        self.j = json.loads(raw[20:20 + n])
        self.bin = raw[28 + n:28 + n + struct.unpack_from('<I', raw, 20 + n)[0]] if len(raw) > 20 + n else b''

    def view(self, i):
        v = self.j['bufferViews'][i]
        o = v.get('byteOffset', 0)
        return self.bin[o:o + v['byteLength']]

    def array(self, i, floats=True):
        a = self.j['accessors'][i]
        if 'sparse' in a:                                         # only some rows are written down, the others are 0
            s, n = a['sparse'], SIZE[a['type']]
            at = lambda q, kind, size: np.frombuffer(self.view(q['bufferView']), kind, s['count'] * size, q.get('byteOffset', 0))
            out = np.zeros((a['count'], n), KIND[a['componentType']])
            out[at(s['indices'], KIND[s['indices']['componentType']], 1)] = at(s['values'], out.dtype, n).reshape(-1, n)
            return out
        v, dt, n = self.j['bufferViews'][a['bufferView']], np.dtype(KIND[a['componentType']]), SIZE[a['type']]
        step = v.get('byteStride') or dt.itemsize * n
        start = v.get('byteOffset', 0) + a.get('byteOffset', 0)
        out = np.ndarray((a['count'], n), dt, self.bin, start, (step, dt.itemsize)).copy()
        return np.maximum(out / np.iinfo(dt).max, -1) if floats and a.get('normalized') else out


class Writer:
    """Collects numbers for a new file. The same numbers are stored once, however often they are used."""

    def __init__(self):
        self.views, self.accessors, self.bin, self.seen = [], [], bytearray(), {}
        self.pools = {}                                           # animation numbers: many accessors in two views

    def view(self, data, target=None):
        self.bin += b'\0' * (-len(self.bin) % 4)
        self.views.append({'buffer': 0, 'byteOffset': len(self.bin), 'byteLength': len(data), **({'target': target} if target else {})})
        self.bin += data
        return len(self.views) - 1

    def accessor(self, a, kind, target=None, normalized=False, bounds=False, pool=False):
        a = np.ascontiguousarray(a).reshape(-1, SIZE[kind])
        key = (a.tobytes(), a.dtype.str, kind, target, normalized)
        if key in self.seen:
            return self.seen[key]
        acc = {'componentType': CODE[a.dtype], 'count': len(a), 'type': kind}
        if normalized:
            acc['normalized'] = True
        if bounds:
            acc.update(min=a.min(0).tolist(), max=a.max(0).tolist())
        if pool:
            data = self.pools.setdefault(a.dtype.str, bytearray())
            acc.update(bufferView=a.dtype.str, byteOffset=len(data))
            data += a.tobytes()
        else:
            acc['bufferView'] = self.view(a.tobytes(), target)
        self.accessors.append(acc)
        self.seen[key] = len(self.accessors) - 1
        return self.seen[key]

    def sparse(self, a, rows):
        """An accessor (n, 3) of floats that is 0 everywhere but in some rows: how a face moves, for example."""
        a, rows = np.ascontiguousarray(a, np.float32), np.asarray(rows if len(rows) else [0])
        low, kind = np.minimum(a.min(0), 0), np.uint16 if len(a) < 65536 else np.uint32
        rows = rows.astype(kind)
        key = 'rows', rows.tobytes()                              # a move and its turned normals name the same rows
        if key not in self.seen:
            self.seen[key] = self.view(key[1])
        self.accessors.append({'componentType': 5126, 'count': len(a), 'type': 'VEC3', 'min': low.tolist(), 'max': np.maximum(a.max(0), 0).tolist(),
                               'sparse': {'count': len(rows), 'indices': {'bufferView': self.seen[key], 'componentType': CODE[np.dtype(kind)]},
                                          'values': {'bufferView': self.view(a[rows].tobytes())}}})
        return len(self.accessors) - 1

    def save(self, path, j):
        at = {k: self.view(bytes(v)) for k, v in self.pools.items()}
        for a in self.accessors:
            if 'bufferView' not in a:                             # sparse
                continue
            a['bufferView'] = at.get(a['bufferView'], a['bufferView'])
        self.bin += b'\0' * (-len(self.bin) % 4)
        j = {**j, 'accessors': self.accessors, 'bufferViews': self.views, 'buffers': [{'byteLength': len(self.bin)}]}
        text = json.dumps(j, separators=(',', ':'), ensure_ascii=False).encode()
        text += b' ' * (-len(text) % 4)
        with open(path, 'wb') as f:
            f.write(struct.pack('<4sII', b'glTF', 2, 28 + len(text) + len(self.bin)))
            f.write(struct.pack('<I4s', len(text), b'JSON') + text + struct.pack('<I4s', len(self.bin), b'BIN\0') + self.bin)


def whole(weights):
    """Bone weights as 16-bit numbers that add up to exactly 65535, as glTF wants it."""
    w = np.maximum(weights, 0)
    w = w / np.maximum(w.sum(1, keepdims=True), 1e-9) * 65535
    out = np.floor(w).astype(np.int64)
    out[np.arange(len(out)), w.argmax(1)] += 65535 - out.sum(1)
    return out.astype(np.uint16)


def add_meshes(old, new, j):
    """Copy the meshes: bones as bytes, weights as 16-bit numbers, texture coordinates too where they lie within the picture."""
    for mesh in j.get('meshes', []):
        for p in mesh['primitives']:
            for name, i in p['attributes'].items():
                a, kind = old.array(i), old.j['accessors'][i]['type']
                if name.startswith('JOINTS'):
                    a, norm = a.astype(np.uint8), False
                elif name.startswith('WEIGHTS'):
                    a, norm = whole(a), True
                elif name.startswith('TEXCOORD') and a.min() >= 0 and a.max() <= 1:
                    a, norm = np.round(a * 65535).astype(np.uint16), True
                else:
                    a, norm = a.astype(np.float32), False
                p['attributes'][name] = new.accessor(a, kind, VERTICES, norm, bounds=name == 'POSITION')
            if 'indices' in p:
                a = old.array(p['indices'])
                p['indices'] = new.accessor(a.astype(np.uint16 if a.max() < 65535 else np.uint32), 'SCALAR', INDICES)


def turned(a, b):
    """Angle between rotations (x, y, z, w) in degrees."""
    return np.degrees(2 * np.arccos(np.clip(np.abs((a * b).sum(-1)), 0, 1)))


def add_clips(new, j, clips):
    """clips: [{'name', 'rotation': {bone: (frames, 4)}, 'translation': {bone: (frames, 3)}, 'extras'}], x y z w and metres."""
    node = {n.get('name'): i for i, n in enumerate(j['nodes'])}
    rest = {b: np.array(j['nodes'][i].get('rotation', (0, 0, 0, 1.))) for b, i in node.items()}
    place = {b: np.array(j['nodes'][i].get('translation', (0, 0, 0.))) for b, i in node.items()}
    asleep = {b for b in clips[0]['rotation'] if all(turned(c['rotation'][b], rest[b]).max() < .02 for c in clips)}
    j['animations'] = []
    for c in clips:
        samplers, channels = [], []

        def track(bone, path, a, kind, normalized):
            a = a[:1] if (a == a[0]).all() else a
            t = new.accessor((np.arange(len(a)) / FPS).astype(np.float32), 'SCALAR', bounds=True, pool=True)
            samplers.append({'input': t, 'output': new.accessor(a, kind, normalized=normalized, pool=True), 'interpolation': 'LINEAR'})
            channels.append({'sampler': len(samplers) - 1, 'target': {'node': node[bone], 'path': path}})
        for bone, q in c['rotation'].items():
            if bone in asleep:
                continue
            q = q / np.linalg.norm(q, axis=1, keepdims=True)
            flip = np.cumprod(np.r_[1, np.where((q[1:] * q[:-1]).sum(1) < 0, -1, 1)])        # no change of sign on the way
            q = q * flip[:, None]
            if turned(q, q[0]).max() < .005:
                q = q[:1]
            track(bone, 'rotation', np.round(q * 32767).astype(np.int16), 'VEC4', True)
        for bone, p in c['translation'].items():
            if np.abs(p - place[bone]).max() > 2e-5:
                track(bone, 'translation', np.asarray(p, np.float32), 'VEC3', False)
        j['animations'].append({'name': c['name'], 'channels': channels, 'samplers': samplers, 'extras': c.get('extras', {})})


def pack(source, target, clips, extras=None):
    """Blender's GLB plus the clips -> the finished GLB."""
    old, new = Glb(source), Writer()
    j = {k: copy.deepcopy(v) for k, v in old.j.items() if k not in ('accessors', 'bufferViews', 'buffers', 'animations')}
    add_meshes(old, new, j)
    for s in j['skins']:
        s['inverseBindMatrices'] = new.accessor(old.array(s['inverseBindMatrices']), 'MAT4')
    add_clips(new, j, clips)
    for image in j.get('images', []):
        image['bufferView'] = new.view(old.view(image['bufferView']))
    if extras:
        j['asset'] = {**j['asset'], 'extras': extras}
    new.save(target, j)
    return Glb(target)


# ------------------------------------------------------------------------------------------ playing the finished file

def matrices(t, q, s):
    """Positions, rotations (x y z w) and sizes, one per frame -> 4 x 4 matrices."""
    x, y, z, w = np.moveaxis(q, -1, 0)
    m = np.zeros((len(q), 4, 4))
    m[:, :3, :3] = np.moveaxis(np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                                         [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                                         [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]]), -1, 0) * s[:, None]
    m[:, :3, 3], m[:, 3, 3] = t, 1
    return m


def play(glb, clip=None):
    """Where a clip puts every node of the file: (frames, nodes, 4, 4), as a game engine works it out. No clip: the rest pose."""
    frames, moved = 1, {}
    if clip:
        an = next(a for a in glb.j['animations'] if a['name'] == clip)
        for c in an['channels']:
            t, v = (glb.array(an['samplers'][c['sampler']][k]) for k in ('input', 'output'))
            moved[c['target']['node'], c['target']['path']] = np.round(t[:, 0] * FPS).astype(int), v
            frames = max(frames, int(np.round(t[-1, 0] * FPS)) + 1)
    out = np.zeros((frames, len(glb.j['nodes']), 4, 4))

    def walk(i, parent):
        n, local = glb.j['nodes'][i], []
        for path, usual in (('translation', (0, 0, 0)), ('rotation', (0, 0, 0, 1)), ('scale', (1, 1, 1))):
            at, v = moved.get((i, path), (np.zeros(1, int), np.array([n.get(path, usual)], float)))
            if len(at) not in (1, frames):
                raise ValueError(f"{clip}: {n.get('name')} has {len(at)} keys for {frames} frames")
            local.append(np.broadcast_to(v, (frames, v.shape[1])))
        q = local[1] / np.linalg.norm(local[1], axis=1, keepdims=True)
        out[:, i] = parent @ matrices(local[0], q, local[2])
        for k in n.get('children', []):
            walk(k, out[:, i])
    for i in glb.j['scenes'][glb.j.get('scene', 0)]['nodes']:
        walk(i, np.eye(4)[None])
    return out


def skinned(glb, world):
    """All points of all meshes, moved by the bones; world is one frame of play()."""
    out = []
    for n in glb.j['nodes']:
        if 'mesh' not in n:
            continue
        s = glb.j['skins'][n['skin']]
        m = world[s['joints']] @ glb.array(s['inverseBindMatrices']).reshape(-1, 4, 4).transpose(0, 2, 1)
        for p in glb.j['meshes'][n['mesh']]['primitives']:
            v, b, w = (glb.array(p['attributes'][k]) for k in ('POSITION', 'JOINTS_0', 'WEIGHTS_0'))
            out.append(np.einsum('vb,vbij,vj->vi', w, m[b.astype(int)], np.c_[v, np.ones(len(v))])[:, :3])
    return np.vstack(out)
