"""The 100 clips: which pack each one is in, and the names the game already knows some of them by.

What a clip does and what the game needs to know about it (effects, blows, cancels, stamina) stands next to its motion in
moves/<pack>.py. This list only says what has to exist, so that a missing or doubled clip is noticed.
"""
PACKS = {
    'locomotion': ('Locomotion & footwork', [
        'Idle_Earth', 'Idle_Stone', 'Idle_Water', 'Idle_Fire', 'Idle_Air',
        'Walk_Forward', 'Walk_Back', 'Walk_Left', 'Walk_Right', 'Jog_Forward', 'Jog_Back', 'Jog_Left', 'Jog_Right',
        'Sprint_Loop', 'Sprint_Start', 'Sprint_Stop', 'Pivot_90', 'Pivot_180', 'Jump_Start', 'Jump_Apex', 'Land_Soft', 'Land_Roll']),
    'defence': ('Dodges, blocks & recoveries', [
        'Dodge_Torso_Spin', 'Evade_Forward', 'Evade_Back', 'Evade_Left', 'Evade_Right', 'Duck', 'Backflip',
        'Guard_Earth', 'Parry_Water', 'Guard_Fire', 'Parry_Air', 'Hit_Front', 'Hit_Back', 'Hit_Left', 'Hit_Right',
        'Knockback', 'Knockdown', 'Kip_Up', 'Break_Free', 'Stamina_Recover']),
    'earth_stone': ('Earth & stone bending', [
        'Earth_Splitstone', 'Earth_Stone_Wall', 'Earth_Slab_Shot_Quick', 'Earth_Slab_Shot_Charged',
        'Stone_Gauntlets_Equip', 'Stone_Gauntlets_Uppercut', 'Stone_Gauntlets_Hook', 'Stone_Gauntlets_Double_Hammer',
        'Earth_Block', 'Stone_Mountain_Spikes_Twin_Fist', 'Stone_Mountain_Spikes_Line',
        'Stone_Ride_Mount', 'Stone_Ride_Surf', 'Stone_Ride_Lean_Left', 'Stone_Ride_Lean_Right', 'Stone_Ride_Dismount',
        'Earth_Seismic_Stomp', 'Earth_Boulder_Hurl', 'Earth_Ground_Fissure', 'Earth_Pillar_Launch', 'Earth_Rock_Shield_Push',
        'Earth_Finisher']),
    'water_ice': ('Water & ice bending', [
        'Water_Jet_Burst', 'Water_Jet_Sweep', 'Ice_Wall', 'Ice_Spikes_Thrust', 'Ice_Spikes_Barrage', 'Water_Tidal_Rush',
        'Water_Whip_1', 'Water_Whip_2', 'Water_Whip_3', 'Water_Whip_4', 'Water_Rising_Column',
        'Ice_Frost_Nova', 'Water_Wave_Surf', 'Water_Ring_Shield', 'Water_Healing_Stance', 'Water_Mist_Step', 'Ice_Prison',
        'Water_Tsunami_Finisher']),
    'fire': ('Fire bending', [
        'Fire_Jab_Left', 'Fire_Jab_Right', 'Fire_Spin_Kick', 'Fire_Arc_Sweep', 'Fire_Arc_Rising', 'Fire_Jet_Dash', 'Fire_Fireball',
        'Fire_Lightning_Draw', 'Fire_Finisher']),
    'air': ('Air bending', [
        'Air_Gale_Push', 'Air_Cyclone_Spin', 'Air_Scooter', 'Air_Wind_Leap', 'Air_Dive_Slam', 'Air_Wind_Blade', 'Air_Vacuum_Pull',
        'Air_Deflect_Vortex', 'Air_Duel_Emote']),
}
# Clips that only exist under the names of the game's first version (elemental-bastions, codex/v68-combat). The other names of that
# version are second names of library clips, see the `aliases` of the clips.
GAME_ONLY = ['Bend_E04_RockGauntlets_v01', 'Bend_S03_StoneRide_v01', 'Bend_S04_Dodge_v01']

PACK_OF = {n: p for p, (_, names) in PACKS.items() for n in names}
assert len(PACK_OF) == 100 == sum(len(names) for _, names in PACKS.values()), 'the library has exactly 100 clips'
