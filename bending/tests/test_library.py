"""Are the finished files what the manifest promises?   python3 bending/tests/test_library.py      (Python, numpy; no Blender)

Reads only what a game reads: bending/animation-manifest.json, bending/packs/*.glb and bending/fighters/*.glb.
"""
import json
import os
import re
import sys
import unittest

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', 'source'))
import rig                                                        # noqa: E402
import catalog                                                    # noqa: E402
import manifest                                                   # noqa: E402
from glb_pack import Glb                                          # noqa: E402

HOME = os.environ.get('FORGE_BENDING', os.path.join(rig.ROOT, 'bending'))
FIGHTERS = ('earth', 'stone', 'water', 'fire', 'air')
CLOTHES = 'battlegear', 'samurai', 'warrior', 'monk', 'wanderer', 'soldier', 'royal'
OUTFITS = tuple(f'{f}_{o}' for o in CLOTHES for f in FIGHTERS)    # the same people without their robes
# what every outfit is made of; what a robe has (coat, hood, pendant) is in none of the first two
PARTS = {'battlegear': {'Tunic', 'Trousers', 'Boots', 'Bracers', 'ShoulderGuard', 'Sash', 'Belt'},
         'samurai': {'Tunic', 'Trousers', 'Boots', 'Bracers', 'ShoulderGuard', 'Sash', 'Belt', 'Cuirass', 'Tassets', 'Greaves', 'Plates'},
         'warrior': {'SkinBody', 'Trousers', 'Boots', 'Sash', 'Belt'}, 'monk': {'Tunic', 'Trousers', 'Boots', 'Sash', 'Belt'},
         'wanderer': {'Trousers', 'Boots', 'Sash', 'Belt'}, 'soldier': {'Tunic', 'Vest', 'Trousers', 'Boots', 'Belt'}, 'royal': {'Coat', 'Trousers', 'Boots', 'Sash', 'Belt'}}
TONES = 'fair', 'beige', 'olive', 'golden', 'brown', 'ebony'
STYLES = 'shaved', 'buzz', 'crop', 'topknot', 'swept', 'braids', 'locs', 'ponytail'
GEAR = dict(forged='arms', kote='arms', wraps='arms', menpo='face', headband='head', pauldrons='shoulders', cape='back')      # what goes over any outfit
# The counts that were asked for, with the moves an element has beyond the 100, and the clips in packs of their own: thirteen extras, six of the double jump.
COUNT = dict(locomotion=22, defence=20, earth_stone=22, water_ice=18, fire=21, air=21, extras=13, acrobatics=6)
# What the game that is there today plays: old name -> frames, {frame: event}, stamina, cooldown (elemental-bastions, v68-moves.ts).
GAME = {
    'Bend_E01_Splitstone_v01': (46, {20: 'wedge', 24: 'split'}, 18, 2), 'Bend_E02_StoneWall_v01': (49, {14: 'stomp', 22: 'wall', 38: 'release'}, 22, 4),
    'Bend_E03_SlabShot_v01': (37, {6: 'slab', 20: 'launch'}, 14, 1.5),
    'Bend_E04_RockGauntlets_v01': (58, {13: 'gloves', 25: 'uppercut', 41: 'hammer', 49: 'off'}, 22, 3),
    'Bend_S01_EarthBlock_v01': (43, {12: 'block', 22: 'impact', 30: 'push', 36: 'off'}, 12, 2),
    'Bend_S02_MountainSpikes_v01': (50, {18: 'spikes', 29: 'wave2', 40: 'off'}, 26, 4), 'Bend_S03_StoneRide_v01': (73, {11: 'ride', 63: 'land'}, 24, 5),
    'Bend_S04_Dodge_v01': (31, {4: 'slip', 21: 'recover'}, 12, 1.6), 'Bend_W01_WaterJet_v01': (43, {8: 'gather', 21: 'jet', 29: 'off'}, 15, 1.7),
    'Bend_W02_IceWall_v01': (49, {8: 'gather', 18: 'waterWall', 23: 'freeze', 37: 'off'}, 22, 4),
    'Bend_W03_IceSpikes_v01': (46, {6: 'gather', 16: 'right', 22: 'left', 29: 'right'}, 20, 3),
    'Bend_W04_TidalRush_v01': (61, {8: 'sphere', 27: 'rush', 40: 'off'}, 32, 6), 'Bend_R01_BreakFree_v01': (54, {1: 'shell', 6: 'crack', 16: 'crack', 26: 'burst'}, 0, 0)}


def play(g, name, frames):
    """Bone matrices of a clip as the file has them: (frames, 78, 4, 4), file axes, size 1."""
    an = next(a for a in g.j['animations'] if a['name'] == name)
    rot, loc = np.tile(rig.REST_Q, (frames, 1, 1)), {b: np.tile(rig.REST_T[rig.INDEX[b]], (frames, 1)) for b in ('root', 'pelvis')}
    for c in an['channels']:
        b, v = g.j['nodes'][c['target']['node']]['name'], g.array(an['samplers'][c['sampler']]['output']).astype(float)
        if c['target']['path'] == 'rotation':
            rot[:, rig.INDEX[b]] = v
        else:
            loc[b] = np.broadcast_to(v, (frames, 3))
    return rig.pose_world(rot, loc), rot, loc


class Library(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with open(os.path.join(HOME, 'animation-manifest.json')) as f:
            cls.m = json.load(f)
        cls.clips = {**cls.m['clips'], **cls.m['extra_clips']}
        cls.packs = {k: Glb(os.path.join(HOME, p['file'])) for k, p in cls.m['packs'].items()}

    def test_exactly_the_100_clips(self):
        self.assertEqual(len(self.m['clips']), 100)
        self.assertEqual({k: len(p['clips']) for k, p in self.m['packs'].items()}, COUNT)
        self.assertEqual(list(self.m['clips']), list(catalog.ROLE_OF))
        self.assertEqual(list(self.m['extra_clips']), catalog.EXTRA_CLIPS)
        self.assertEqual({n for p in self.m['packs'].values() for n in p['clips']}, set(self.clips))
        for k, p in self.m['packs'].items():
            self.assertEqual([a['name'] for a in self.packs[k].j['animations']], p['clips'], 'pack ' + k)
            self.assertEqual(p['bytes'], os.path.getsize(os.path.join(HOME, p['file'])))
            for name in p['clips']:
                self.assertEqual((self.clips[name]['pack'], self.clips[name]['file']), (k, p['file']))

    def test_the_list_to_read_is_up_to_date(self):
        with open(os.path.join(HOME, 'CLIPS.md')) as f:
            self.assertEqual(f.read(), manifest.clip_list(self.m))

    def test_the_guides_name_only_moves_that_exist(self):
        known = set(self.clips) | {a for c in self.clips.values() for a in c.get('aliases', [])}
        starts = '|'.join(sorted({n.split('_')[0] for n in known}))
        for guide in ('README.md', 'source/moves/GUIDE.md', 'game/bending-library.ts', 'source/clips.py'):
            with open(os.path.join(rig.ROOT, 'bending', guide), encoding='utf-8') as f:
                named = set(re.findall(rf'\b(?:{starts})_\w+', f.read()))
            self.assertLessEqual(named, known, guide)

    def test_each_of_the_100_plays_one_role_of_the_game(self):
        roles = [c['role'] for c in self.m['clips'].values()]
        self.assertEqual(len(set(roles)), 100)
        self.assertFalse([n for n, c in self.m['extra_clips'].items() if 'role' in c or c['needed_by_game'] is not False])

    def test_no_two_files_have_the_same_name(self):
        """The game takes files of the same name in different folders for one file."""
        names = [os.path.basename(p['file']) for p in self.m['packs'].values()] + [os.path.basename(c['file']) for c in self.m['characters'] + self.m['outfits']]
        names += [os.path.basename(f) for t in (self.m['gear'], self.m['gear']['more'], self.m['hair']) for f in t['files'].values()]
        self.assertEqual(len(set(names)), len(names))

    def test_the_five_characters_are_listed(self):
        self.assertEqual({c['id'] for c in self.m['characters']}, set(FIGHTERS))
        for c in self.m['characters']:
            self.assertTrue(os.path.exists(os.path.join(HOME, c['file'])))
            self.assertTrue(c['name'] and c['bends'] and 1.5 < c['height'] < 2.1 and .8 < c['scale'] < 1.2)

    def test_every_fighter_has_every_outfit(self):
        self.assertEqual({c['id']: c['of'] for c in self.m['outfits']}, {n: n.split('_')[0] for n in OUTFITS})
        person = {c['id']: c for c in self.m['characters']}
        for c in self.m['outfits']:
            self.assertTrue(os.path.exists(os.path.join(HOME, c['file'])))
            self.assertEqual(c['scale'], person[c['of']]['scale'], 'the moves would not fit')
            self.assertLess(abs(c['height'] - person[c['of']]['height']), .03)

    def test_every_field_is_there_and_makes_sense(self):
        for name, c in self.clips.items():
            with self.subTest(clip=name):
                n = c['frames']
                self.assertEqual(c['fps'], 30)
                self.assertAlmostEqual(c['duration'], (n - 1) / 30, 3)
                self.assertIsInstance(c['loop'], bool)
                self.assertEqual(set(c['root_motion']), {'left', 'up', 'forward', 'yaw_deg'})
                self.assertTrue(0 <= c['cooldown'] <= 60 and -100 <= c['stamina'] <= 100)
                self.assertIn(c['start_pose'].split('@')[0], ('guard', 'own', *self.clips))
                self.assertIn(c['end_pose'].split('@')[0], ('guard', 'own', *self.clips))
                for fx in c['fx']:
                    self.assertTrue(fx['name'] and 1 <= fx['frame'] <= n)
                    self.assertAlmostEqual(fx['time'], (fx['frame'] - 1) / 30, 3)
                for w in c['hitboxes']:
                    self.assertTrue(1 <= w['start'] <= w['end'] <= n)
                    self.assertAlmostEqual(w['time'][0], (w['start'] - 1) / 30, 3)
                    self.assertAlmostEqual(w['time'][1], (w['end'] - 1) / 30, 3)
                for what in ('hit', 'cancel', 'combo'):
                    if what in c:
                        a, b = c[what]
                        self.assertTrue(1 <= a <= b <= n, what)
                self.assertEqual('hit' in c, bool(c['hitboxes']))
                if 'hit' in c:
                    self.assertEqual(c['hit'], [min(h['start'] for h in c['hitboxes']), max(h['end'] for h in c['hitboxes'])])
                self.assertEqual('combo' in c, 'combo_clip' in c)
                for h in c['hitboxes']:
                    self.assertTrue(0 < h['radius'] <= 6 and ('bone' in h or 'position' in h))
                    self.assertIn(h.get('bone', 'root'), rig.BONES)
                for fx in c['fx']:
                    self.assertIn(fx.get('bone', 'root'), rig.BONES)
                    self.assertIs(fx.get('cue', True), True)
                if 'combo' in c:
                    self.assertIn(c['combo_clip'], self.clips)
                for kind, spans in c.get('windows', {}).items():
                    self.assertIn(kind, ('immune', 'block', 'armor'))
                    self.assertTrue(all(1 <= a <= b <= n for a, b in spans))

    def test_attacks_can_hit_and_every_one_shot_can_be_left(self):
        for name, c in self.clips.items():
            with self.subTest(clip=name):
                if c['loop']:
                    continue
                if c['pack'] in ('earth_stone', 'water_ice', 'fire', 'air'):
                    self.assertTrue(c['fx'], 'a bending move without an effect')
                if c['end_pose'] == 'guard':
                    self.assertIn('cancel', c, 'nothing says when the next move may start')

    def test_lengths_and_keys(self):
        for name, c in self.clips.items():
            with self.subTest(clip=name):
                g = self.packs[c['pack']]
                an = next(a for a in g.j['animations'] if a['name'] == name)
                self.assertEqual(an['extras']['frames'], c['frames'])
                longest = 0
                for s in an['samplers']:
                    t = g.array(s['input'])[:, 0]
                    self.assertIn(len(t), (1, c['frames']))
                    self.assertLess(np.abs(t - np.arange(len(t)) / 30).max(), 1e-6)
                    self.assertEqual(s.get('interpolation', 'LINEAR'), 'LINEAR')
                    longest = max(longest, t[-1])
                self.assertAlmostEqual(float(longest), c['duration'], 3)

    def test_rotations_are_clean(self):
        for name, c in self.clips.items():
            with self.subTest(clip=name):
                _, rot, loc = play(self.packs[c['pack']], name, c['frames'])
                self.assertTrue(np.isfinite(rot).all())
                self.assertLess(np.abs(np.linalg.norm(rot, axis=2) - 1).max(), 1e-3)
                self.assertGreater((rot[1:] * rot[:-1]).sum(2).min(), 0, 'a rotation changes its sign on the way')
                self.assertGreater(float(np.abs(np.diff(rot, axis=0)).max()), 1e-3, 'nothing moves')

    def test_the_root_goes_where_the_manifest_says(self):
        for name, c in self.clips.items():
            with self.subTest(clip=name):
                W, _, loc = play(self.packs[c['pack']], name, c['frames'])
                x, y, z = (loc['root'][-1] - loc['root'][0]) * rig.SCALE
                m = c['root_motion']
                self.assertLess(max(abs(x - m['left']), abs(y - m['up']), abs(z - m['forward'])), 2e-3)
                turn = W[:, rig.INDEX['root'], :3, :3] @ rig.REST[rig.INDEX['root'], :3, :3].T
                yaw = np.degrees(np.unwrap(np.arctan2(turn[:, 0, 2], turn[:, 2, 2])))
                self.assertLess(abs(yaw[-1] - yaw[0] - m['yaw_deg']), .3)
                if c['loop']:
                    self.assertEqual((m['left'], m['up'], m['forward'], m['yaw_deg']), (0, 0, 0, 0))

    def test_loops_close(self):
        for name, c in self.clips.items():
            with self.subTest(clip=name):
                if c['loop']:
                    W, rot, _ = play(self.packs[c['pack']], name, c['frames'])
                    self.assertLess(np.linalg.norm(W[0, :, :3, 3] - W[-1, :, :3, 3], axis=1).max(), .010)
                    self.assertLess(np.degrees(2 * np.arccos(np.clip(np.abs((rot[0] * rot[-1]).sum(1)), 0, 1))).max(), 3, 'a joint is turned the other way')
                    jolt = np.linalg.norm(np.diff(W[:, :, :3, 3], 2, axis=0), axis=2).max(1)
                    seam = np.linalg.norm((W[1] - W[0] - W[-1] + W[-2])[:, :3, 3], axis=1).max()
                    self.assertLess(seam, jolt.max() + .004, 'the speed jumps at the seam more than anywhere else')

    def test_poses_join(self):
        """guard = the same pose everywhere; Name@frame = exactly that pose of that clip."""
        def pose(name, frame):
            c = self.clips[name]
            _, rot, loc = play(self.packs[c['pack']], name, c['frames'])
            rot, k = rot[frame - 1].copy(), rig.INDEX['root']
            rot[k] = rig.REST_Q[k]                                # where the fighter stands and faces is another matter
            return rig.pose_world(rot[None], {'pelvis': loc['pelvis'][frame - 1][None], 'root': np.zeros((1, 3))})[0, :, :3, 3]
        guard = pose('Bend_E04_RockGauntlets_v01', 1)
        for name, c in self.clips.items():
            with self.subTest(clip=name):
                for what, frame in ((c['start_pose'], 1), (c['end_pose'], c['frames'])):
                    if what == 'own':
                        continue
                    other = guard if what == 'guard' else pose(what.split('@')[0], int(what.split('@')[1]))
                    self.assertLess(np.linalg.norm(pose(name, frame) - other, axis=1).max(), .010, f'{what} at frame {frame}')

    def test_the_game_of_today_finds_its_moves(self):
        names = {a: n for n, c in self.clips.items() for a in [*c.get('aliases', []), n] if a.startswith('Bend_')}
        self.assertEqual(set(names), set(GAME))
        for old, (frames, events, stamina, cooldown) in GAME.items():
            c = self.clips[names[old]]
            with self.subTest(move=old):
                self.assertEqual(c['frames'], frames)
                have = {(fx['frame'], fx['name']) for fx in c['fx']}
                self.assertLessEqual(set(events.items()), have)
                self.assertEqual((c['stamina'], c['cooldown']), (stamina, cooldown))
                self.assertEqual((c['start_pose'], c['end_pose']), ('guard', 'guard'))
                if old != 'Bend_S03_StoneRide_v01':               # there the slab travels, and the game moves the fighter instead
                    m = c['root_motion']
                    self.assertLess(max(abs(m[k]) for k in ('left', 'up', 'forward')), .03, 'the game drops the travel of the root')

    def test_the_double_jump_leads_into_the_ground_pound(self):
        for name in catalog.ACROBATICS[:4]:
            with self.subTest(clip=name):
                c = self.clips[name]
                land = next(fx['frame'] for fx in c['fx'] if fx['name'] == 'land')
                self.assertEqual((c['start_pose'], c['end_pose'], c['combo_clip']), ('Jump_Apex@1', 'guard', 'GroundPound_Drop'))
                self.assertLess(c['combo'][1], land)
                self.assertEqual(min(a for spans in c['contacts'].values() for a, _ in spans), land, 'the mark is not on the first touch')
                self.assertAlmostEqual(c['root_motion']['up'], -1.2, delta=.1)
        way = {n: self.clips[n]['root_motion'] for n in catalog.ACROBATICS}
        self.assertGreater(way['DoubleJump_FrontFlip']['forward'], 1)
        self.assertLess(way['DoubleJump_BackFlip']['forward'], -1)
        self.assertGreater(way['DoubleJump_SideFlip_Left']['left'], 1)
        self.assertLess(way['DoubleJump_SideFlip_Right']['left'], -1)
        drop, hit = self.clips['GroundPound_Drop'], self.clips['GroundPound_Impact']
        self.assertEqual(hit['start_pose'], f"GroundPound_Drop@{drop['frames']}")
        height = lambda n, i: play(self.packs['acrobatics'], n, self.clips[n]['frames'])[0][i, rig.INDEX['pelvis'], 1, 3] * rig.SCALE
        self.assertAlmostEqual(height('GroundPound_Drop', -1), height('GroundPound_Impact', 0), delta=.02)
        blow = next(fx['frame'] for fx in hit['fx'] if fx['name'] == 'impact')
        self.assertEqual(blow, hit['hit'][0])
        fist = play(self.packs['acrobatics'], 'GroundPound_Impact', hit['frames'])[0][:, rig.INDEX['hand_r'], 1, 3] * rig.SCALE
        self.assertLess(fist[blow - 1], .16)                      # the wrist: the knuckles are on the ground
        self.assertLess(fist[blow:blow + 18].max(), .18, 'the fist comes off the ground again')
        self.assertGreater(fist[blow - 3], fist[blow - 1] + .3, 'the fist is not on its way down')

    def test_the_gear_fits_every_outfit(self):
        """Every item is there for every outfit, on the same bones, and what it takes the place of can be found by its name."""
        gear = self.m['gear']
        self.assertEqual({k: v['slot'] for k, v in gear['items'].items()}, GEAR)
        self.assertEqual(set(gear['files']), set(FIGHTERS))
        with open(os.path.join(HOME, 'gear', 'gear.json')) as f:
            table = json.load(f)
        size = {c['id']: c['scale'] for c in self.m['characters']}
        more = gear['more']
        self.assertEqual(set(more['files']), set(FIGHTERS))
        self.assertEqual(('robe', 'battlegear', 'samurai', *more['outfits']), ('robe', *CLOTHES))
        jobs = [(who, f, ('robe', 'battlegear', 'samurai'), table[who]) for who, f in gear['files'].items()]
        jobs += [(who, f, tuple(more['outfits']), table[who]['more']) for who, f in more['files'].items()]
        for who, file, outfits, entry in jobs:
            path = os.path.join(HOME, file)
            g = Glb(path)
            skin = g.j['skins'][0]
            self.assertEqual([g.j['nodes'][n]['name'] for n in skin['joints']], rig.BONES)
            ibm = np.swapaxes(g.array(skin['inverseBindMatrices']).reshape(-1, 4, 4), 1, 2)
            self.assertLess(np.abs(ibm - rig.IBM).max(), 2e-4)
            self.assertEqual(g.j['nodes'][0]['scale'], [size[who]] * 3)
            self.assertLess(os.path.getsize(path), 5e6)
            self.assertLessEqual(len(g.j['materials']), 6)
            count = {}
            for m in g.j['meshes']:
                x = m['extras']
                for p in m['primitives']:
                    a = p['attributes']
                    key = x['item'], x['outfit']
                    count[key] = count.get(key, 0) + g.j['accessors'][p['indices']]['count'] // 3
                    self.assertLess(np.abs(g.array(a['WEIGHTS_0']).sum(1) - 1).max(), 1e-4)
                    self.assertTrue(np.isfinite(g.array(a['POSITION'])).all())
                    self.assertLess(np.abs(np.linalg.norm(g.array(a['NORMAL']), axis=1) - 1).max(), 1e-3)
                    if x['item'] != 'cape':
                        used = g.array(a['JOINTS_0'])[g.array(a['WEIGHTS_0']) > .01]
                        self.assertLess(used.max(), len(rig.BODY), f"{m['name']} hangs on the bones of the robe")
            self.assertEqual(set(count), {(i, o) for i in GEAR for o in outfits})
            self.assertEqual(count, {(i, o): n for i, v in entry['items'].items() for o, n in v['triangles'].items()})
            self.assertLessEqual(max(count.values()), 9000)
        for name in FIGHTERS + OUTFITS:                           # nothing is left on the arms below other gauntlets
            g = Glb(os.path.join(HOME, 'fighters', f'{name}.glb'))
            names = {m['name'] for m in g.j['meshes']}
            self.assertTrue([n for n in names if n.startswith(tuple(gear['items']['forged']['hides']))], name)
            if 'ShoulderGuard' in names:
                self.assertIn('ShoulderGuard', gear['items']['pauldrons']['hides'])

    def test_the_hairstyles_hang_on_the_head(self):
        """Every style for every head, on the same bones; what lies on the skull moves with the head alone and has a shape for hood and headband."""
        hair, size = self.m['hair'], {c['id']: c['scale'] for c in self.m['characters']}
        self.assertEqual(set(hair['styles']), set(STYLES))
        self.assertGreaterEqual(len(hair['colours']), 6)
        for c in hair['colours'].values():
            self.assertTrue(c['name'] and len(c['rgb']) == 3 and all(0 <= x <= 255 for x in c['rgb']))
        self.assertEqual(set(hair['files']), set(FIGHTERS))
        for who, file in hair['files'].items():
            g = Glb(os.path.join(HOME, file))
            skin = g.j['skins'][0]
            self.assertEqual([g.j['nodes'][n]['name'] for n in skin['joints']], rig.BONES)
            ibm = np.swapaxes(g.array(skin['inverseBindMatrices']).reshape(-1, 4, 4), 1, 2)
            self.assertLess(np.abs(ibm - rig.IBM).max(), 2e-4)
            self.assertEqual(g.j['nodes'][0]['scale'], [size[who]] * 3)
            self.assertLess(os.path.getsize(os.path.join(HOME, file)), 5e6)
            self.assertEqual(len(g.j['materials']), 1)
            count = {}
            for m in g.j['meshes']:
                with self.subTest(fighter=who, mesh=m['name']):
                    x = m['extras']
                    for p in m['primitives']:
                        a = p['attributes']
                        w = g.array(a['WEIGHTS_0'])
                        used = {rig.BONES[k] for k in np.unique(g.array(a['JOINTS_0'])[w > .001])}
                        count[x['style']] = count.get(x['style'], 0) + g.j['accessors'][p['indices']]['count'] // 3
                        self.assertLess(np.abs(w.sum(1) - 1).max(), 1e-4)
                        self.assertTrue(np.isfinite(g.array(a['POSITION'])).all())
                        self.assertLess(np.abs(np.linalg.norm(g.array(a['NORMAL']), axis=1) - 1).max(), 1e-3)
                        if x.get('loose'):
                            self.assertLessEqual(used, {'Head', 'neck_01', 'spine_03', 'clavicle_l', 'clavicle_r'})
                        else:
                            self.assertEqual(used, {'Head'})
                            self.assertEqual(m['extras']['targetNames'], ['hood', 'band'])
                            self.assertEqual(len(p['targets']), 2)
            self.assertEqual(set(count), set(STYLES) - {'shaved'})
            self.assertLessEqual(max(count.values()), 11000)

    def test_the_skin_tones(self):
        """Six tones from light to deep for everyone, without a second fighter: two small pictures say what is lips, palms, nails and painted hair."""
        light = lambda c: float(np.dot(np.array(c) / 255, (.2126, .7152, .0722)))
        skins = self.m['skins']
        self.assertEqual(tuple(skins['tones']), TONES)
        for t in skins['tones'].values():
            self.assertTrue(t['name'] and t['tone'][0] > t['tone'][1] > t['tone'][2] > 0, 'not a colour of skin')
        steps = [light(skins['tones'][t]['tone']) for t in TONES]
        self.assertTrue(all(a > b + .03 for a, b in zip(steps, steps[1:])), 'the tones do not go from light to deep')
        self.assertEqual(set(skins['of']), set(FIGHTERS))
        for who, own in skins['of'].items():
            files = [os.path.join(HOME, own['masks'][k]) for k in ('ink', 'zones')]
            self.assertLess(sum(map(os.path.getsize, files)), 4e5)
            self.assertLess(own['fade'][0], own['fade'][1])
        for name in OUTFITS:                                      # the bare trunk is a part of its own, with the same shading as the face
            if name.endswith('_warrior'):
                g = Glb(os.path.join(HOME, 'fighters', f'{name}.glb'))
                p = next(m for m in g.j['meshes'] if m['name'] == 'SkinBody')['primitives'][0]
                m = g.j['materials'][p['material']]
                self.assertTrue({'normalTexture'} <= set(m) and {'baseColorTexture', 'metallicRoughnessTexture'} <= set(m['pbrMetallicRoughness']), 'no full set of pictures')

    def test_fighters_share_the_skeleton(self):
        with open(os.path.join(HOME, 'fighters', 'fighters.json')) as f:
            table = json.load(f)
        self.assertEqual(set(table['fighters']), set(FIGHTERS))
        self.assertEqual(set(table['outfits']), set(OUTFITS))
        for name in FIGHTERS + OUTFITS:
            with self.subTest(fighter=name):
                g = Glb(os.path.join(HOME, 'fighters', f'{name}.glb'))
                skin = g.j['skins'][0]
                self.assertEqual([g.j['nodes'][n]['name'] for n in skin['joints']], rig.BONES)
                ibm = np.swapaxes(g.array(skin['inverseBindMatrices']).reshape(-1, 4, 4), 1, 2)
                self.assertLess(np.abs(ibm - rig.IBM).max(), 2e-4)
                for i, b in enumerate(rig.BONES):
                    node = g.j['nodes'][skin['joints'][i]]
                    self.assertLess(np.abs(np.array(node['translation']) - rig.REST_T[i]).max(), 1e-5)
                    self.assertGreater(abs(np.dot(node['rotation'], rig.REST_Q[i])), 1 - 1e-6)
                worn = {m['name']: np.unique(g.array(p['attributes']['JOINTS_0'])[g.array(p['attributes']['WEIGHTS_0']) > .01]) for m in g.j['meshes']
                        for p in m['primitives']}
                cloth = {n for n, used in worn.items() if used.max() >= len(rig.BODY)}
                if name in FIGHTERS:
                    self.assertTrue({'Coat', 'SashEnds'} <= cloth, 'the robe has lost its cloth bones')
                else:
                    outfit = name.split('_')[1]
                    self.assertTrue(PARTS[outfit] <= set(worn), f'{PARTS[outfit] - set(worn)} missing')
                    if outfit != 'soldier':
                        self.assertIn('SashEnds', cloth, 'the sash has lost its cloth bones')
                    if outfit in ('battlegear', 'samurai', 'warrior', 'soldier'):
                        self.assertFalse({'Coat', 'Hood', 'Pendant'} & set(worn), 'part of a robe')
                    else:
                        self.assertIn('Coat', cloth, 'the skirt has lost its cloth bones')
                    if outfit == 'warrior':                       # bare above the belt: the men entirely, the women with a wrap around the chest
                        self.assertNotIn('Tunic', worn)
                        self.assertEqual('ChestWrap' in worn, name.split('_')[0] in ('water', 'air'))
                self.assertLessEqual(len(g.j['materials']), 10)
                self.assertLessEqual(sum(g.j['accessors'][p['indices']]['count'] // 3 for m in g.j['meshes'] for p in m['primitives']), 45000)
                self.assertLess(os.path.getsize(os.path.join(HOME, 'fighters', f'{name}.glb')), 8e6)
                self.assertTrue(all(n.startswith(('Coat', 'Sash', 'Hood', 'Pendant')) for n in cloth), 'only loose cloth hangs on cloth bones')
                low, high = np.inf, -np.inf
                for m in g.j['meshes']:
                    for p in m['primitives']:
                        a = p['attributes']
                        self.assertNotIn('JOINTS_1', a)
                        w, j = g.array(a['WEIGHTS_0']), g.array(a['JOINTS_0'])
                        self.assertLess(np.abs(w.sum(1) - 1).max(), 1e-4)
                        self.assertLess(j.max(), len(rig.BONES))
                        n = g.array(a['NORMAL'])
                        self.assertLess(np.abs(np.linalg.norm(n, axis=1) - 1).max(), 1e-3)
                        y = g.array(a['POSITION'])[:, 1]
                        low, high = min(low, y.min()), max(high, y.max())
                self.assertLess(abs(low + rig.SOLE), .002, 'the soles are not on the floor')
                self.assertTrue(1.7 < high - low < 2.0)
                self.assertFalse(set(g.j.get('extensionsRequired', [])), 'needs an extension')
                self.assertTrue(all('uri' not in x for x in [*g.j['buffers'], *g.j.get('images', [])]))


if __name__ == '__main__':
    unittest.main(verbosity=1)
