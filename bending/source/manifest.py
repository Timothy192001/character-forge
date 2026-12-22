"""Solve every clip, write the packs and animation-manifest.json, and keep the numbers of the checks next to them."""
import json
import os
from concurrent.futures import ProcessPoolExecutor

import numpy as np

import catalog
import checks
import packs
import rig

FPS = rig.FPS
AXES = rig.AXES                                                   # motion axes -> x left, y up, z forward


def when(frame):
    return round((frame - 1) / FPS, 4)


def place(s, at, frames):
    """Where a bone or a spot in front of the fighter is, in metres from where the fighter stood on frame 1: [left, up, forward]."""
    if at is None:
        return None
    if isinstance(at, str):
        return [round(float(v), 3) for v in AXES @ s.P[at][np.array(frames) - 1].mean(0)]
    return [round(float(at[0]), 3), round(float(at[2]), 3), round(float(at[1]), 3)]


def entry(s, pack):
    """Everything the game has to know about one clip."""
    c, n = s.clip, s.frames
    (x, y, z, yaw), first = s.root[-1] - s.root[0], s.root[0]
    num = lambda v, k=3: round(float(v), k) + 0.
    out = dict(pack=pack, title=c.title, frames=n, fps=FPS, duration=when(n), loop=bool(c.loop),
               root_motion=dict(left=num(x), up=num(z), forward=num(y), turn=num(yaw, 1)))
    if any(c.belt):
        out['speed'] = dict(left=num(c.belt[0]), forward=num(c.belt[1]))
    fx = []
    for e in sorted(c.events, key=lambda e: e['frame']):
        bone = f"hand_{e['hand']}" if e.get('hand') in ('l', 'r') else f"foot_{e['foot']}" if e.get('foot') in ('l', 'r') else e.get('bone')
        spot = place(s, bone if bone else e.get('at'), [e['frame']])
        more = {k: v for k, v in e.items() if k not in ('frame', 'name', 'hand', 'foot', 'bone', 'at')}
        fx.append({k: v for k, v in dict(name=e['name'], frame=e['frame'], time=when(e['frame']), bone=bone, position=spot, **more).items()
                   if v is not None})
    out['fx'] = fx
    out['hitboxes'] = []
    for h in c.hits:
        bone = h['at'] if isinstance(h['at'], str) else None
        box = dict(label=h['label'], start=h['start'], end=h['end'], time=[when(h['start']), when(h['end'])], bone=bone,
                   position=place(s, h['at'], range(h['start'], h['end'] + 1)), radius=h['size'],
                   **{k: h[k] for k in ('reach', 'damage', 'push') if k in h})
        out['hitboxes'].append({k: v for k, v in box.items() if v is not None})
    out['cancel'] = [dict(start=w['start'], end=w['end'], time=[when(w['start']), when(w['end'])], into=w['into']) for w in c.cancels]
    if c.follow_up:
        w = c.follow_up
        out['combo'] = dict(clip=w['clip'], start=w['start'], end=w['end'], time=[when(w['start']), when(w['end'])])
    if c.windows:
        out['windows'] = c.windows
    out['stamina'], out['cooldown'] = c.stamina, c.cooldown
    name = lambda v: 'guard' if v == 'guard' else f'{v[0]}@{v[1]}' if isinstance(v, tuple) else 'own'
    out['start_pose'], out['end_pose'] = ('own', 'own') if c.loop else (name(c.starts), name(c.finishes))
    out['blend_in'] = c.blend
    out['contacts'] = {k: v['planted'] for k, v in c.contacts().items()}
    if s.riding.any():                                            # frames in which a slab, a wave or the air carries the fighter
        i = np.flatnonzero(s.riding)
        out['rides'] = [[int(r[0]) + 1, int(r[-1]) + 1] for r in np.split(i, np.flatnonzero(np.diff(i) > 1) + 1)]
    if c.aliases:
        out['aliases'] = list(c.aliases)
    return out


def work(name):
    """In a process of its own: solve one clip and hand back what the files need."""
    import clips
    try:
        s = clips.get(name)
    except KeyError as e:
        return name, None, None, None, e.args[0]
    pack = catalog.PACK_OF.get(name, 'game')
    track = packs.as_track(s)
    track['rotation'] = {b: q.astype(np.float32) for b, q in track['rotation'].items()}
    return name, track, entry(s, pack), checks.check(s), None


def solve_all(names, jobs=None):
    out = {}
    with ProcessPoolExecutor(jobs or os.cpu_count()) as pool:
        for name, track, info, row, wrong in pool.map(work, names):
            if wrong:
                print(wrong)
            else:
                out[name] = track, info, row
    return out


def build(folder):
    """bending/packs/*.glb and bending/animation-manifest.json from bending/source/moves/."""
    done = solve_all([*catalog.PACK_OF, *catalog.GAME_ONLY])
    rows = [done[n][2] for n in done]
    bad = checks.table(rows)
    table, sizes = {}, {}
    for d in ('packs', 'game'):
        os.makedirs(os.path.join(folder, d), exist_ok=True)
    for pack, (title, names) in catalog.PACKS.items():
        have = [n for n in names if n in done]
        if not have:
            continue
        size = packs.write_pack(os.path.join(folder, 'packs', f'{pack}.glb'), [done[n][0] for n in have], title)
        table[pack] = dict(title=title, file=f'packs/{pack}.glb', bytes=size, clips=have)
        print(f'packs/{pack}.glb  {len(have)} clips, {size / 1e6:.2f} MB')
    manifest = dict(
        version=1, fps=FPS,
        about='Times are in seconds and frames count from 1: time = (frame - 1) / 30. Places are [left, up, forward] in metres from where the '
              'fighter stood on frame 1, for a fighter of 1.96 m (scale 1.0909); multiply by scale / 1.0909 for the others.',
        rig=dict(bones=65, scale=rig.SCALE, files='x left, y up, z forward (glTF)', blender='+Z up, the fighter looks along -Y',
                 root_motion='on the bone `root`; loops stay in place and give their `speed` in m/s'),
        packs=table, clips={n: done[n][1] for n in catalog.PACK_OF if n in done})
    extra = [n for n in catalog.GAME_ONLY if n in done]
    if extra:                                                     # only for the one-file version of the game as it is today
        packs.write_pack(os.path.join(folder, 'game', 'first_version.glb'), [done[n][0] for n in extra], 'Clips of the first version')
        manifest |= dict(game_pack='game/first_version.glb', game_clips={n: done[n][1] for n in extra})
    path = os.path.join(folder, 'animation-manifest.json')
    with open(path, 'w') as f:
        f.write(compact(manifest))
    keep = lambda r: {k: (round(float(v), 2) if isinstance(v, (float, np.floating)) else v) for k, v in r.items() if k not in ('at', 'travel')}
    here = os.path.join(rig.HERE, 'qa') if os.path.realpath(folder) == os.path.realpath(os.path.join(rig.ROOT, 'bending')) else folder
    with open(os.path.join(here, 'clips.json'), 'w') as f:
        json.dump([keep(r) for r in rows], f, indent=0, default=str)
    print(f'animation-manifest.json  {len(manifest["clips"])} clips of 100')
    return done, bad


def compact(j, depth=3):
    """JSON with one line per small thing, so that people can read it and git can compare it."""
    def write(v, level):
        if isinstance(v, dict) and level < depth and v:
            pad = ' ' * (level + 1)
            return '{\n' + ',\n'.join(f'{pad}{json.dumps(k)}: {write(x, level + 1)}' for k, x in v.items()) + '\n' + ' ' * level + '}'
        return json.dumps(v, ensure_ascii=False)
    return write(j, 0) + '\n'
