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
        return [round(float(v), 3) + 0. for v in AXES @ s.P[at][np.array(frames) - 1].mean(0)]
    return [round(float(at[0]), 3), round(float(at[2]), 3), round(float(at[1]), 3)]


def effects(s, name):
    """Every effect with its frame, time and place: the marks of the move itself, then the words for dust, flames and the like."""
    out = []
    for e in sorted(s.clip.events, key=lambda e: e['frame']):
        bone = f"hand_{e['hand']}" if e.get('hand') in ('l', 'r') else f"foot_{e['foot']}" if e.get('foot') in ('l', 'r') else e.get('bone')
        more = {k: v for k, v in e.items() if k not in ('frame', 'name', 'hand', 'foot', 'bone', 'at')}
        out.append(dict(name=e['name'], frame=e['frame'], time=when(e['frame']), bone=bone, position=place(s, bone or e.get('at'), [e['frame']]), **more))
    for frame, words in sorted(catalog.CUES.get(name, ())):
        side = next((k for k in ('left', 'right') if k in words), None)
        bone = f"{'foot' if 'foot' in words else 'hand'}_{side[0]}" if side else None
        x, y, _, _ = s.root[frame - 1]
        up = 0. if any(w in words for w in ('dust', 'grit', 'ground', 'step', 'feet')) else 1.1
        out.append(dict(name=words, frame=frame, time=when(frame), bone=bone, position=place(s, bone or (x, y, up), [frame]), cue=True))
    return [{k: v for k, v in e.items() if v is not None} for e in out]


def entry(s, name, pack):
    """Everything the game has to know about one clip."""
    c, n = s.clip, s.frames
    (x, y, z, yaw) = s.root[-1] - s.root[0]
    num = lambda v, k=3: round(float(v), k) + 0.
    out = dict(pack=pack, file=catalog.FILE_OF[pack], role=catalog.ROLE_OF.get(name), title=c.title, frames=n, fps=FPS, duration=when(n),
               loop=bool(c.loop), root_motion=dict(left=num(x), up=num(z), forward=num(y), yaw_deg=num(yaw, 1)))
    if out['role'] is None:
        del out['role']
    if any(c.belt):
        out['speed'] = dict(left=num(c.belt[0]), forward=num(c.belt[1]))
    out['fx'] = effects(s, name)
    if c.hits:
        out['hit'] = [min(h['start'] for h in c.hits), max(h['end'] for h in c.hits)]
    if c.cancels:
        out['cancel'] = [min(a for a, _ in c.cancels), max(b for _, b in c.cancels)]
    if c.follow_up:
        out['combo'], out['combo_clip'] = [c.follow_up['start'], c.follow_up['end']], c.follow_up['clip']
    if c.windows:
        out['windows'] = c.windows
    out['stamina'], out['cooldown'] = c.stamina, c.cooldown
    out['hitboxes'] = []
    for h in c.hits:
        bone = h['at'] if isinstance(h['at'], str) else None
        box = dict(label=h['label'], start=h['start'], end=h['end'], time=[when(h['start']), when(h['end'])], bone=bone,
                   position=place(s, h['at'], range(h['start'], h['end'] + 1)), radius=h['size'],
                   **{k: h[k] for k in ('reach', 'damage', 'push') if k in h})
        out['hitboxes'].append({k: v for k, v in box.items() if v is not None})
    ends = lambda v: 'guard' if v == 'guard' else f'{v[0]}@{v[1]}' if isinstance(v, tuple) else 'own'
    out['start_pose'], out['end_pose'] = ('own', 'own') if c.loop else (ends(c.starts), ends(c.finishes))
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
    pack = catalog.PACK_OF.get(name) or catalog.BESIDE_OF[name]
    track = packs.as_track(s)
    track['rotation'] = {b: q.astype(np.float32) for b, q in track['rotation'].items()}
    return name, track, entry(s, name, pack), checks.check(s), None


def solve_all(names, jobs=None):
    out = {}
    with ProcessPoolExecutor(jobs or os.cpu_count()) as pool:
        for name, track, info, row, wrong in pool.map(work, names):
            if wrong:
                print(wrong)
            else:
                out[name] = track, info, row
    return out


def fighters(folder):
    """The five fighters the way the game asks for them, from what build_fighters.py has noted down."""
    path = os.path.join(folder, 'fighters', 'fighters.json')
    if not os.path.exists(path):
        return []
    with open(path) as f:
        table = json.load(f)['fighters']
    return [dict(id=k, name=v['title'], file=v['file'], bends=catalog.BENDS[k], scale=v['scale'], height=v['height'], **hooded(k)) for k, v in table.items()]


def outfits(folder):
    """What the fighters can wear instead of their robes. A list of its own, so that a game which asks for five characters still finds five."""
    path = os.path.join(folder, 'fighters', 'fighters.json')
    if not os.path.exists(path):
        return []
    with open(path) as f:
        table = json.load(f).get('outfits', {})
    return [dict(id=k, name=v['title'], of=v['of'], file=v['file'], scale=v['scale'], height=v['height'], **hooded(k)) for k, v in table.items()]


def gear(folder):
    """What can be put on over any outfit: the items, and the file of each fighter in which they are."""
    path = os.path.join(folder, 'gear', 'gear.json')
    if not os.path.exists(path):
        return {}
    with open(path) as f:
        table = json.load(f)
    items = next(iter(table.values()))['items']
    return dict(items={k: dict(name=v['title'], slot=v['slot'], hides=v['hides']) for k, v in items.items()}, files={k: v['file'] for k, v in table.items()},
                **({'more': dict(outfits=more[0]['outfits'], files={k: v['more']['file'] for k, v in table.items()})} if (more := [v['more'] for v in table.values() if 'more' in v]) else {}))


def read(folder, *way):
    path = os.path.join(folder, *way)
    if not os.path.exists(path):
        return {}
    with open(path) as f:
        return json.load(f)


def skins(folder):
    """The skin tones on offer, and what is needed to give them to each fighter: skins.json, as looks.py wrote it."""
    return read(folder, 'skins', 'skins.json')


def hair(folder):
    """Hairstyles, hair colours and the file of each fighter in which the styles are."""
    table = read(folder, 'hair', 'hair.json')
    if not table:
        return {}
    import sys
    sys.path.insert(0, os.path.join(rig.HERE, 'fighters'))
    import hair_styles as h
    return dict(styles={k: dict(name=n, scalp=s, fade=f) for k, (n, s, f) in h.STYLES.items()}, colours={k: dict(name=n, rgb=list(c)) for k, (n, c) in h.COLOURS.items()},
                picture=list(h.NEUTRAL), files={k: v['file'] for k, v in table.items()})


def hooded(name):
    """{'hood': True} for clothes with a raised hood: there hair has to lie flat."""
    import sys
    sys.path.insert(0, os.path.join(rig.HERE, 'fighters'))
    import recipes
    hood = recipes.everyone()[name]['outfit']['wear'].get('hood')
    return {'hood': True} if hood is not None and not hood.get('down') else {}


def list_fighters(folder):
    """Write only the fighters, outfits, gear, skin tones and hair anew into a finished manifest; packs and clips stay as they are."""
    path = os.path.join(folder, 'animation-manifest.json')
    with open(path) as f:
        old = json.load(f)
    new = {}
    for k, v in old.items():
        if k not in ('outfits', 'gear', 'skins', 'hair'):
            new[k] = fighters(folder) if k == 'characters' else v
        if k == 'characters':
            new['outfits'], new['gear'], new['skins'], new['hair'] = outfits(folder), gear(folder), skins(folder), hair(folder)
    with open(path, 'w') as f:
        f.write(compact(new))
    print(f"animation-manifest.json  {len(new['characters'])} fighters, {len(new['outfits'])} other outfits, {len(new['gear'].get('items', {}))} pieces of gear, "
          f"{len(new['skins'].get('tones', {}))} skin tones, {len(new['hair'].get('styles', {}))} hairstyles")


def build(folder):
    """bending/packs/*.glb and bending/animation-manifest.json from bending/source/moves/."""
    done = solve_all([*catalog.PACK_OF, *catalog.BESIDE_OF])
    rows = [done[n][2] for n in done]
    bad = checks.table(rows)
    table = {}
    os.makedirs(os.path.join(folder, 'packs'), exist_ok=True)
    for pack, (title, names) in {**catalog.PACKS, **catalog.BESIDE}.items():
        have = [n for n in names if n in done]
        if have:
            size = packs.write_pack(os.path.join(folder, catalog.FILE_OF[pack]), [done[n][0] for n in have], title)
            table[pack] = dict(title=title, file=catalog.FILE_OF[pack], bytes=size, clips=have)
            print(f'{catalog.FILE_OF[pack]}  {len(have)} clips, {size / 1e6:.2f} MB')
    manifest = dict(
        version=1, fps=FPS, frame_base=1,
        about='Frames count from 1: time in seconds = (frame - 1) / 30. Windows are [first frame, last frame]. Places are [left, up, forward] in '
              'metres from where the fighter stood on frame 1, for a fighter of scale 1.0909; multiply by scale / 1.0909 for the others.',
        rig=dict(bones=65, cloth_bones=list(rig.DRAPE), scale=rig.SCALE, up='+Y', front='+Z', root_motion='on the bone root; loops stay in place and give their speed in m/s'),
        characters=fighters(folder), outfits=outfits(folder), gear=gear(folder), skins=skins(folder), hair=hair(folder), packs=table,
        clips={n: done[n][1] for n in catalog.ROLE_OF if n in done},
        extra_clips={n: {**done[n][1], 'needed_by_game': False} for n in catalog.EXTRA_CLIPS if n in done})
    path = os.path.join(folder, 'animation-manifest.json')
    with open(path, 'w') as f:
        f.write(compact(manifest))
    with open(os.path.join(folder, 'CLIPS.md'), 'w') as f:
        f.write(clip_list(manifest))
    keep = lambda r: {k: (round(float(v), 2) if isinstance(v, (float, np.floating)) else v) for k, v in r.items() if k not in ('at', 'travel')}
    here = os.path.join(rig.HERE, 'qa') if os.path.realpath(folder) == os.path.realpath(os.path.join(rig.ROOT, 'bending')) else folder
    with open(os.path.join(here, 'clips.json'), 'w') as f:
        json.dump([keep(r) for r in rows], f, indent=0, default=str)
    print(f'animation-manifest.json  {len(manifest["clips"])} clips of 100, {len(manifest["extra_clips"])} beside them')
    return done, bad


def clip_list(m):
    """CLIPS.md: the manifest as tables to read."""
    def row(name, c):
        r, span = c['root_motion'], lambda w: f'{w[0]}–{w[1]}' if w else ''
        way = [f'{abs(r[k]):.2f} m {a if r[k] > 0 else b}' for k, a, b in (('forward', 'forward', 'back'), ('left', 'left', 'right')) if abs(r[k]) >= .01]
        way += [f'{abs(r["yaw_deg"]):.0f}° {"left" if r["yaw_deg"] > 0 else "right"}'] if abs(r['yaw_deg']) >= 1 else []
        going = f'{np.hypot(c["speed"]["left"], c["speed"]["forward"]):.1f} m/s' if c.get('speed') else ''
        marks = ', '.join(f'{x["name"]} {x["frame"]}' for x in c['fx'] if not x.get('cue'))
        return [f'`{name}`', c['title'], f'{c["duration"]:.2f}' + (' loop' if c['loop'] else ''), going or ', '.join(way), marks, span(c.get('hit')), span(c.get('cancel')),
                f'{span(c["combo"])} → `{c["combo_clip"]}`' if c.get('combo') and c.get('combo_clip') else span(c.get('combo')), f'{c.get("stamina") or 0:g}', f'{c.get("cooldown") or 0:g}']
    head = ['Clip', 'What it is', 'Seconds', 'Travel', 'Effects (frame)', 'Hits', 'Cancel', 'Next blow', 'Stamina', 'Cooldown']
    out = ['# All clips', '', 'Made by `clips.py build` from the same data as `animation-manifest.json`. Frames count from 1, 30 a second.',
           'A minus before the stamina means the move gives some back.', '']
    for pack, p in m['packs'].items():
        have = {**m['clips'], **m['extra_clips']}
        out += [f'## {p["title"]} ({len(p["clips"])})', '', f'`{p["file"]}`', '', '| ' + ' | '.join(head) + ' |', '|' + ' --- |' * len(head)]
        out += ['| ' + ' | '.join(row(n, have[n])) + ' |' for n in p['clips']] + ['']
    return '\n'.join(out)


def compact(j, depth=3):
    """JSON with one line per small thing, so that people can read it and git can compare it."""
    def write(v, level):
        if isinstance(v, dict) and level < depth and v:
            pad = ' ' * (level + 1)
            return '{\n' + ',\n'.join(f'{pad}{json.dumps(k)}: {write(x, level + 1)}' for k, x in v.items()) + '\n' + ' ' * level + '}'
        return json.dumps(v, ensure_ascii=False)
    return write(j, 0) + '\n'
