"""Write solved clips into a .glb that holds nothing but the skeleton and its clips. Plain glTF 2.0, about 25 KB a clip."""
import os
import sys

import numpy as np

import rig
from glb_pack import Writer, add_clips

sys.path.insert(0, os.path.join(rig.HERE, 'fighters'))
from parts import skeleton                                        # noqa: E402


def as_track(s, name=None):
    """One solved clip the way glb_pack wants it."""
    clip = s.clip
    return dict(name=name or clip.name, rotation={b: s.rot[:, i] for i, b in enumerate(rig.BONES)}, translation=dict(s.loc),
                extras=dict(frames=s.frames, fps=rig.FPS, loop=bool(clip.loop), events={str(e['frame']): e['name'] for e in clip.events}))


def write_pack(path, tracks, title='clips'):
    """tracks: from as_track(). Two names for the same motion share one copy of the numbers."""
    w = Writer()
    j = {'asset': {'version': '2.0', 'generator': 'Character Forge'}, 'scene': 0, 'scenes': [{'name': title, 'nodes': [0]}],
         'nodes': skeleton(rig.SCALE)}
    ibm = w.accessor(np.swapaxes(rig.IBM, 1, 2).reshape(-1, 16).astype(np.float32), 'MAT4')
    j['skins'] = [{'name': 'rig65', 'inverseBindMatrices': ibm, 'joints': [i + 1 for i in range(len(rig.BONES))], 'skeleton': 1}]
    add_clips(w, j, tracks)
    w.save(path, j)
    return os.path.getsize(path)
