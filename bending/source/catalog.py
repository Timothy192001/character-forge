"""The clips: which pack each one is in, which of the game's 100 roles it plays, and the effect words the game sets off by itself.

What a clip does and what the game needs to know about it (effects, blows, windows, stamina) stands next to its motion in
moves/<pack>.py. This list only says what has to exist, so that a missing or doubled clip is noticed.
"""
# pack: (title, {clip: role}). The roles are those of elemental-bastions, docs/forge-drop-in.md.
LIBRARY = {
    'locomotion': ('Locomotion & footwork', {
        'Idle_Earth': 'idle.earth', 'Idle_Stone': 'idle.stone', 'Idle_Water': 'idle.water', 'Idle_Fire': 'idle.fire', 'Idle_Air': 'idle.air',
        'Walk_Forward': 'walk.f', 'Walk_Back': 'walk.b', 'Walk_Left': 'walk.l', 'Walk_Right': 'walk.r',
        'Jog_Forward': 'jog.f', 'Jog_Back': 'jog.b', 'Jog_Left': 'jog.l', 'Jog_Right': 'jog.r',
        'Sprint_Loop': 'sprint', 'Sprint_Start': 'start', 'Sprint_Stop': 'stop', 'Pivot_90': 'pivot.90', 'Pivot_180': 'pivot.180',
        'Jump_Start': 'jump', 'Jump_Apex': 'apex', 'Land_Soft': 'land.soft', 'Land_Roll': 'land.roll'}),
    'defence': ('Dodges, blocks & recoveries', {
        'Dodge_Torso_Spin': 'dodge.spin', 'Evade_Forward': 'dash.f', 'Evade_Back': 'dash.b', 'Evade_Left': 'dash.l', 'Evade_Right': 'dash.r',
        'Duck': 'duck', 'Backflip': 'backflip',
        'Guard_Earth': 'guard.earth', 'Guard_Water': 'guard.water', 'Guard_Fire': 'guard.fire', 'Guard_Air': 'guard.air',
        'Hit_Front': 'hit.front', 'Hit_Back': 'hit.back', 'Hit_Left': 'hit.left', 'Hit_Right': 'hit.right',
        'Knockback': 'knockback', 'Knockdown': 'knockdown', 'Kip_Up': 'kipup', 'Break_Free': 'breakfree', 'Stamina_Recover': 'recover'}),
    'earth_stone': ('Earth & stone bending', {
        'Earth_Splitstone': 'earth.splitstone', 'Earth_Stone_Wall': 'earth.wall',
        'Earth_Slab_Shot_Quick': 'earth.slab', 'Earth_Slab_Shot_Charged': 'earth.slab.charged',
        'Stone_Gauntlets_Equip': 'earth.gauntlets', 'Stone_Gauntlets_Uppercut': 'earth.gauntlets.uppercut',
        'Stone_Gauntlets_Hook': 'earth.gauntlets.hook', 'Stone_Gauntlets_Double_Hammer': 'earth.gauntlets.hammer',
        'Earth_Block': 'stone.block', 'Stone_Mountain_Spikes_Twin_Fist': 'stone.spikes', 'Stone_Mountain_Spikes_Line': 'stone.spikes.line',
        'Stone_Ride_Mount': 'stone.ride.mount', 'Stone_Ride_Surf': 'stone.ride.surf', 'Stone_Ride_Lean_Left': 'stone.ride.leanL',
        'Stone_Ride_Lean_Right': 'stone.ride.leanR', 'Stone_Ride_Dismount': 'stone.ride.dismount',
        'Earth_Seismic_Stomp': 'earth.stomp', 'Earth_Boulder_Hurl': 'earth.boulder', 'Earth_Ground_Fissure': 'earth.fissure',
        'Earth_Pillar_Launch': 'earth.pillar', 'Earth_Rock_Shield_Push': 'earth.shield', 'Earth_Finisher': 'earth.finisher'}),
    'water_ice': ('Water & ice bending', {
        'Water_Jet_Burst': 'water.jet', 'Water_Jet_Sweep': 'water.jet.sweep', 'Ice_Wall': 'ice.wall',
        'Ice_Spikes_Thrust': 'ice.spikes', 'Ice_Spikes_Barrage': 'ice.spikes.barrage',
        'Water_Tidal_Rush_Sphere': 'water.tide.sphere', 'Water_Tidal_Rush_Surge': 'water.tide.surge',
        'Water_Whip_1': 'water.whip.1', 'Water_Whip_2': 'water.whip.2', 'Water_Whip_3': 'water.whip.3', 'Water_Whip_4': 'water.whip.4',
        'Ice_Frost_Nova': 'ice.nova', 'Water_Wave_Surf': 'water.surf', 'Water_Ring_Shield': 'water.ring', 'Water_Healing_Stance': 'water.heal',
        'Water_Mist_Step': 'water.mist', 'Ice_Prison': 'ice.prison', 'Water_Tsunami_Finisher': 'water.finisher'}),
    'fire': ('Fire bending', {
        'Fire_Jab_Left': 'fire.jab.l', 'Fire_Jab_Right': 'fire.jab.r', 'Fire_Spin_Kick': 'fire.kick', 'Fire_Arc_Sweep': 'fire.arc.l',
        'Fire_Arc_Rising': 'fire.arc.r', 'Fire_Jet_Dash': 'fire.dash', 'Fire_Fireball': 'fire.ball', 'Fire_Lightning_Draw': 'fire.lightning',
        'Fire_Finisher': 'fire.finisher'}),
    'air': ('Air bending', {
        'Air_Gale_Push': 'air.push', 'Air_Cyclone_Spin': 'air.cyclone', 'Air_Scooter': 'air.scooter', 'Air_Wind_Leap': 'air.leap',
        'Air_Dive_Slam': 'air.slam', 'Air_Wind_Blade': 'air.blade', 'Air_Vacuum_Pull': 'air.vacuum', 'Air_Deflect_Vortex': 'air.deflect',
        'Air_Duel_Emote': 'air.emote'}),
}
# More moves in the same packs. The game has no role for them: it plays them when its code asks for them by name.
MORE = {
    'fire': ['Fire_Roundhouse_Kick', 'Fire_Spinning_Heel_Kick', 'Fire_Axe_Kick', 'Fire_Tornado_Kick', 'Fire_Low_Sweep_Kick', 'Fire_Wall', 'Fire_Whip_Lash',
             'Fire_Shield_Disperse', 'Fire_Combustion_Blast', 'Fire_Lightning_Charged', 'Fire_Jet_Hover', 'Fire_Combo_Barrage'],
    'air': ['Air_Crescent_Kick', 'Air_Butterfly_Kick', 'Air_Tornado_Sweep_Kick', 'Air_Flying_Double_Kick', 'Air_Back_Snap_Kick',
            'Air_Blade_Volley', 'Air_Wind_Tunnel', 'Air_Cyclone_Shield', 'Air_Updraft_Launch', 'Air_Glider_Hover', 'Air_Spiral_Counter', 'Air_Hurricane_Finisher'],
}
PACKS = {p: (title, [*roles, *MORE.get(p, [])]) for p, (title, roles) in LIBRARY.items()}
PACK_OF = {n: p for p, (_, names) in PACKS.items() for n in names}
# A pack must not have the file name of a fighter: the game would take the two for the same thing.
FILE_OF = {p: f"packs/{p}{'_bending' if p in ('fire', 'air') else ''}.glb" for p in (*PACKS, 'extras', 'acrobatics')}
ROLE_OF = {n: r for _, roles in LIBRARY.values() for n, r in roles.items()}
assert len(ROLE_OF) == 100 == len(set(ROLE_OF.values())), 'the library has exactly 100 clips, each with a role of its own'
assert len(PACK_OF) == 100 + sum(map(len, MORE.values())), 'a clip is listed twice'

# Thirteen more, in a pack of their own (packs/extras.glb): quick parries to go with the held guards, a rising water column, the whole Tidal Rush
# in one clip, the pose before a match, the way out of the ice straight into a dash, a flying kick, a water spout, and three that only exist in
# the game's first version (elemental-bastions, codex/v68-combat). Its other clips are second names of library clips, see the `aliases` of the clips.
EXTRAS = ['Parry_Earth', 'Parry_Water', 'Parry_Fire', 'Parry_Air', 'Water_Rising_Column', 'Water_Tidal_Rush',
          'Match_Intro', 'Break_Free_Dash', 'Stone_Aerial_Kick', 'Water_Spout',
          'Bend_E04_RockGauntlets_v01', 'Bend_S03_StoneRide_v01', 'Bend_S04_Dodge_v01']
# The second jump (packs/acrobatics.glb): a flip for each direction that is held, and the dive that attack makes out of any of them.
ACROBATICS = ['DoubleJump_FrontFlip', 'DoubleJump_BackFlip', 'DoubleJump_SideFlip_Left', 'DoubleJump_SideFlip_Right', 'GroundPound_Drop', 'GroundPound_Impact']
BESIDE = {'extras': ('Extras beside the 100', EXTRAS), 'acrobatics': ('Double-jump flips & ground pound', ACROBATICS)}      # packs without a role in the game
BESIDE_OF = {n: p for p, (_, names) in BESIDE.items() for n in names}
EXTRA_CLIPS = [*(n for names in MORE.values() for n in names), *BESIDE_OF]    # every clip that is not one of the 100
HOME_OF = {'Parry': 'defence', 'Break': 'defence', 'Match': 'locomotion', 'Stone': 'earth_stone', 'Water': 'water_ice', 'Bend': 'game',
           'DoubleJump': 'acrobatics', 'GroundPound': 'acrobatics'}   # moves/<this>.py makes an extra clip


def source_of(name):
    """The module in moves/ that makes a clip, or None."""
    return PACK_OF.get(name) or (HOME_OF[name.split('_')[0]] if name in BESIDE_OF else None)


# Dust, flames, spray, gusts: words that elemental-bastions knows on any clip (its docs/forge-drop-in.md), for the clips it has no effects
# of its own for. (frame, words); they stand in the manifest beside the effects of the clip, marked "cue".
CUES = {
    'Sprint_Loop': [(1, 'small dust'), (10, 'small dust')], 'Sprint_Start': [(4, 'dust'), (4, 'swish')], 'Sprint_Stop': [(14, 'grit')],
    'Jump_Start': [(14, 'small dust'), (14, 'swish')], 'Land_Soft': [(1, 'dust'), (1, 'step')], 'Land_Roll': [(1, 'dust'), (1, 'step'), (11, 'swish')],
    'Evade_Forward': [(4, 'swish'), (16, 'small dust')], 'Evade_Back': [(4, 'swish'), (16, 'small dust')],
    'Evade_Left': [(4, 'swish'), (16, 'small dust')], 'Evade_Right': [(4, 'swish'), (16, 'small dust')],
    'Duck': [(5, 'swish')], 'Backflip': [(12, 'small dust'), (14, 'swish'), (32, 'dust'), (32, 'step')],
    'Knockback': [(13, 'dust'), (22, 'small dust')], 'Knockdown': [(20, 'big dust'), (20, 'small shake')], 'Kip_Up': [(25, 'small dust'), (25, 'step')],
    'Match_Intro': [(47, 'small dust'), (63, 'dust'), (63, 'step')],
    'Break_Free_Dash': [(26, 'big frost hands'), (26, 'small shake'), (28, 'swish'), (35, 'small dust')],
    'Stone_Aerial_Kick': [(14, 'dust'), (26, 'swish'), (38, 'dust'), (38, 'small shake')],
    'DoubleJump_FrontFlip': [(4, 'swish'), (4, 'small dust'), (29, 'dust'), (29, 'step')], 'DoubleJump_BackFlip': [(5, 'swish'), (5, 'small dust'), (29, 'dust'), (29, 'step')],
    'DoubleJump_SideFlip_Left': [(5, 'swish'), (5, 'small dust'), (28, 'small dust'), (28, 'step'), (31, 'dust'), (31, 'step')],
    'DoubleJump_SideFlip_Right': [(4, 'swish'), (4, 'small dust'), (29, 'dust'), (29, 'step')], 'GroundPound_Drop': [(13, 'swish')],
    'GroundPound_Impact': [(4, 'dust'), (8, 'big dust'), (8, 'big crack ground'), (8, 'big shake'), (17, 'grit')],
    'Water_Spout': [(13, 'small splash hands'), (26, 'big splash hands')],
    'Earth_Slab_Shot_Charged': [(9, 'dust'), (17, 'grit'), (46, 'dust')],
    'Earth_Finisher': [(14, 'dust'), (14, 'crack ground'), (18, 'grit'), (78, 'big dust'), (78, 'big crack ground'), (78, 'big shake')],
    'Water_Whip_1': [(9, 'small splash right hand')], 'Water_Whip_2': [(9, 'small splash right hand')], 'Water_Whip_3': [(9, 'splash right hand')],
    'Water_Whip_4': [(20, 'big splash right hand')], 'Water_Ring_Shield': [(12, 'splash hands'), (24, 'small splash hands')],
    'Water_Healing_Stance': [(62, 'mist'), (92, 'small splash hands')], 'Water_Mist_Step': [(21, 'mist')],
    'Ice_Prison': [(18, 'frost hands'), (28, 'big frost hands'), (28, 'small shake')],
    'Fire_Jab_Left': [(10, 'flame left hand'), (9, 'swish')], 'Fire_Jab_Right': [(11, 'flame right hand'), (10, 'swish')],
    'Fire_Spin_Kick': [(13, 'small dust'), (20, 'swish'), (22, 'big flame right foot'), (32, 'dust')],
    'Fire_Arc_Sweep': [(16, 'flame right foot'), (20, 'big flame right foot'), (24, 'flame right foot')],
    'Fire_Arc_Rising': [(13, 'flame right hand'), (16, 'big flame right hand'), (19, 'flame right hand')],
    'Fire_Jet_Dash': [(8, 'big flame hands'), (12, 'flame hands'), (23, 'dust'), (26, 'flame right hand')],
    'Fire_Fireball': [(11, 'small flame right hand'), (19, 'flame hands'), (26, 'big flame right hand')],
    'Fire_Lightning_Draw': [(8, 'small spark hands'), (24, 'spark hands'), (38, 'spark hands'), (51, 'big spark right hand')],
    'Fire_Finisher': [(9, 'flame left hand'), (15, 'flame right hand'), (34, 'big flame right foot'), (43, 'dust'), (52, 'flame left hand'),
                      (70, 'big flame hands'), (76, 'big flame hands'), (70, 'shake')],
    'Fire_Roundhouse_Kick': [(12, 'small dust'), (15, 'swish'), (15, 'flame right foot'), (17, 'big flame right foot'), (20, 'small flame right foot')],
    'Fire_Spinning_Heel_Kick': [(12, 'small dust'), (17, 'swish'), (18, 'flame right foot'), (20, 'big flame right foot'), (23, 'flame right foot'), (33, 'dust')],
    'Fire_Axe_Kick': [(16, 'flame right foot'), (22, 'swish'), (23, 'big flame right foot'), (26, 'big dust'), (26, 'crack ground'), (26, 'small shake')],
    'Fire_Tornado_Kick': [(19, 'dust'), (25, 'swish'), (26, 'flame right foot'), (29, 'big flame right foot'), (32, 'flame right foot'), (37, 'dust')],
    'Fire_Low_Sweep_Kick': [(12, 'dust'), (14, 'flame right foot'), (18, 'big flame right foot'), (22, 'flame right foot'), (18, 'swish')],
    'Fire_Wall': [(12, 'small flame hands'), (20, 'dust'), (23, 'big flame hands'), (23, 'small shake'), (38, 'big flame hands')],
    'Fire_Whip_Lash': [(9, 'small flame right hand'), (17, 'swish'), (19, 'big flame right hand'), (32, 'swish'), (33, 'big flame right hand')],
    'Fire_Shield_Disperse': [(7, 'flame hands'), (17, 'flame hands'), (26, 'flame hands'), (35, 'big flame hands'), (35, 'dust')],
    'Fire_Combustion_Blast': [(14, 'small flame hands'), (29, 'shake'), (29, 'dust')],
    'Fire_Lightning_Charged': [(10, 'small spark hands'), (24, 'spark hands'), (38, 'spark hands'), (46, 'big spark hands'), (53, 'spark hands'), (60, 'spark right hand'),
                               (70, 'big spark right hand'), (70, 'dust'), (75, 'big spark right hand')],
    'Fire_Jet_Hover': [(13, 'big flame hands'), (13, 'dust'), (24, 'flame hands'), (34, 'flame hands'), (44, 'flame hands'), (54, 'flame hands'), (64, 'small flame hands'),
                       (77, 'small dust')],
    'Fire_Combo_Barrage': [(9, 'flame left hand'), (15, 'flame right hand'), (22, 'flame left hand'), (34, 'big flame right foot'), (41, 'small dust'), (50, 'flame right hand'),
                           (63, 'big flame hands'), (63, 'small shake')],
    'Air_Gale_Push': [(9, 'small gust hands'), (26, 'big gust hands'), (26, 'dust')],
    'Air_Cyclone_Spin': [(18, 'gust hands'), (34, 'big gust hands'), (34, 'leaves'), (34, 'dust')],
    'Air_Scooter': [(1, 'gust feet'), (25, 'gust feet')], 'Air_Wind_Leap': [(14, 'big gust feet'), (14, 'dust'), (40, 'small dust')],
    'Air_Dive_Slam': [(41, 'big gust hands'), (41, 'big dust'), (41, 'crack ground'), (41, 'shake')],
    'Air_Wind_Blade': [(15, 'swish'), (16, 'gust left hand')], 'Air_Vacuum_Pull': [(20, 'gust hands'), (20, 'leaves')],
    'Air_Deflect_Vortex': [(8, 'gust hands'), (31, 'gust right hand')], 'Air_Duel_Emote': [(72, 'small gust hands'), (72, 'leaves')],
    'Air_Crescent_Kick': [(21, 'swish'), (25, 'big gust right foot'), (37, 'small dust')],
    'Air_Butterfly_Kick': [(17, 'dust'), (22, 'swish'), (24, 'gust right foot'), (28, 'big gust left foot'), (34, 'small dust')],
    'Air_Tornado_Sweep_Kick': [(12, 'small dust'), (16, 'gust right foot'), (20, 'dust'), (34, 'big gust hands'), (40, 'leaves')],
    'Air_Flying_Double_Kick': [(16, 'gust feet'), (16, 'dust'), (20, 'gust left foot'), (27, 'big gust right foot'), (37, 'small dust')],
    'Air_Back_Snap_Kick': [(5, 'small gust left hand'), (17, 'swish'), (19, 'big gust right foot')],
    'Air_Blade_Volley': [(10, 'swish'), (11, 'gust right hand'), (21, 'gust left hand'), (34, 'big gust hands')],
    'Air_Wind_Tunnel': [(9, 'small gust hands'), (23, 'big gust hands'), (23, 'dust'), (32, 'gust hands'), (40, 'gust hands')],
    'Air_Cyclone_Shield': [(12, 'gust hands'), (20, 'leaves'), (28, 'gust hands'), (42, 'big gust hands'), (42, 'small dust')],
    'Air_Updraft_Launch': [(15, 'small dust'), (23, 'big gust hands'), (23, 'dust'), (23, 'leaves')],
    'Air_Glider_Hover': [(1, 'gust hands'), (37, 'gust hands')],
    'Air_Spiral_Counter': [(8, 'small gust left hand'), (16, 'gust hands'), (27, 'big gust right hand')],
    'Air_Hurricane_Finisher': [(12, 'gust hands'), (32, 'big gust hands'), (32, 'leaves'), (45, 'gust hands'), (60, 'big gust feet'), (60, 'dust'),
                               (87, 'big gust hands'), (87, 'big dust'), (87, 'big shake')],
}
assert not set(CUES) - set(PACK_OF) - set(BESIDE_OF)

# Who the fighters are to the game: which bending each of them is shown for.
BENDS = dict(earth=['earth'], stone=['stone'], water=['water', 'ice'], fire=['fire'], air=['air'])
