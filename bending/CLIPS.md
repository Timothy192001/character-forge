# All clips

Made by `clips.py build` from the same data as `animation-manifest.json`. Frames count from 1, 30 a second.
A minus before the stamina means the move gives some back.

## Locomotion & footwork (22)

`packs/locomotion.glb`

| Clip | What it is | Seconds | Travel | Effects (frame) | Hits | Cancel | Next blow | Stamina | Cooldown |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `Idle_Earth` | Earth idle | 3.40 loop |  |  |  | 1–103 |  | 0 | 0 |
| `Idle_Stone` | Stone idle | 3.00 loop |  |  |  | 1–91 |  | 0 | 0 |
| `Idle_Water` | Water idle | 3.40 loop |  |  |  | 1–103 |  | 0 | 0 |
| `Idle_Fire` | Fire idle | 2.40 loop |  |  |  | 1–73 |  | 0 | 0 |
| `Idle_Air` | Air idle | 3.20 loop |  |  |  | 1–97 |  | 0 | 0 |
| `Walk_Forward` | Walk | 1.07 loop | 1.4 m/s | step 1, step 17 |  |  |  | 0 | 0 |
| `Walk_Back` | Walk backwards | 1.00 loop | 1.1 m/s | step 1, step 16 |  |  |  | 0 | 0 |
| `Walk_Left` | Walk to the left | 0.73 loop | 1.1 m/s | step 1, step 12 |  |  |  | 0 | 0 |
| `Walk_Right` | Walk to the right | 0.73 loop | 1.1 m/s | step 1, step 12 |  |  |  | 0 | 0 |
| `Jog_Forward` | Jog | 0.73 loop | 3.4 m/s | step 1, step 12 |  |  |  | 0 | 0 |
| `Jog_Back` | Jog backwards | 0.67 loop | 2.6 m/s | step 1, step 11 |  |  |  | 0 | 0 |
| `Jog_Left` | Side steps to the left | 0.73 loop | 2.8 m/s | step 1, step 6, step 12, step 17 |  |  |  | 0 | 0 |
| `Jog_Right` | Side steps to the right | 0.73 loop | 2.8 m/s | step 1, step 8, step 12, step 19 |  |  |  | 0 | 0 |
| `Sprint_Loop` | Sprint | 0.60 loop | 6.6 m/s | step 1, step 10 |  |  |  | 0 | 0 |
| `Sprint_Start` | From the guard into the sprint | 0.90 | 3.20 m forward | push 4, step 11, step 19, step 28 |  | 8–28 |  | 5 | 0 |
| `Sprint_Stop` | Hard stop from the sprint | 1.30 | 3.26 m forward | step 1, skid 8, skid 14, step 22, step 31 |  | 16–40 |  | 0 | 0 |
| `Pivot_90` | Quarter turn to the left | 0.83 | 90° left | step 9, step 15, step 21 |  | 16–26 |  | 0 | 0 |
| `Pivot_180` | Half turn to the left | 1.10 | 180° left | step 9, step 15, step 21, step 27 |  | 21–34 |  | 0 | 0 |
| `Jump_Start` | Take-off | 0.63 |  | leap 14 |  | 15–20 |  | 4 | 0.1 |
| `Jump_Apex` | In the air | 0.87 loop |  |  |  |  |  | 0 | 0 |
| `Land_Soft` | Weighted landing | 1.03 |  | land 1 |  | 11–32 |  | 0 | 0 |
| `Land_Roll` | Landing with a shoulder roll | 1.37 | 2.85 m forward | land 1, roll 11, step 25 |  | 26–42 |  | 0 | 0 |

## Dodges, blocks & recoveries (20)

`packs/defence.glb`

| Clip | What it is | Seconds | Travel | Effects (frame) | Hits | Cancel | Next blow | Stamina | Cooldown |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `Dodge_Torso_Spin` | Torso-spin dodge | 1.00 | 0.15 m back, 0.55 m left | slip 4, recover 21 |  | 22–31 |  | 12 | 1.6 |
| `Evade_Forward` | Forward roll | 0.77 | 2.30 m forward | evade 4, land 16 |  | 17–24 |  | 10 | 0.8 |
| `Evade_Back` | Backward roll | 0.77 | 2.10 m back | evade 4, land 16 |  | 17–24 |  | 10 | 0.8 |
| `Evade_Left` | Roll to the left | 0.77 | 2.20 m left | evade 4, land 16 |  | 17–24 |  | 10 | 0.8 |
| `Evade_Right` | Roll to the right | 0.77 | 2.20 m right | evade 4, land 16 |  | 17–24 |  | 10 | 0.8 |
| `Duck` | Duck and weave | 0.90 |  | duck 5 |  | 17–28 |  | 8 | 0.6 |
| `Backflip` | Backflip | 1.43 | 1.40 m back | leap 12, land 32 |  | 37–44 |  | 16 | 1.4 |
| `Guard_Earth` | Earth guard | 3.00 loop |  |  |  | 1–91 |  | 0 | 0 |
| `Guard_Water` | Water guard | 3.20 loop |  |  |  | 1–97 |  | 0 | 0 |
| `Guard_Fire` | Fire guard | 2.00 loop |  |  |  | 1–61 |  | 0 | 0 |
| `Guard_Air` | Air guard | 3.00 loop |  |  |  | 1–91 |  | 0 | 0 |
| `Hit_Front` | Hit from the front | 0.77 | 0.34 m back | hurt 1 |  | 17–24 |  | 0 | 0 |
| `Hit_Back` | Hit from behind | 0.80 | 0.42 m forward | hurt 1 |  | 18–25 |  | 0 | 0 |
| `Hit_Left` | Hit on the left | 0.77 | 0.26 m right | hurt 1 |  | 17–24 |  | 0 | 0 |
| `Hit_Right` | Hit on the right | 0.80 | 0.28 m left | hurt 1 |  | 18–25 |  | 0 | 0 |
| `Knockback` | Knocked back | 1.37 | 3.10 m back | hurt 1, slam 13, land 22, hand 23 |  | 30–42 |  | 0 | 0 |
| `Knockdown` | Knocked down | 2.03 | 1.50 m back | hurt 1, fall 17, slam 20 |  | 40–62 |  | 0 | 0 |
| `Kip_Up` | Kip-up | 1.37 |  | leap 13, land 25 |  | 32–42 |  | 10 | 0 |
| `Break_Free` | Breaks out of the ice | 1.77 |  | shell 1, crack 6, crack 16, burst 26 | 26–28 | 29–54 |  | 0 | 0 |
| `Stamina_Recover` | Catches breath | 3.23 |  | rest 14, breath 22, breath 40, breath 58 |  | 20–98 |  | -35 | 0 |

## Earth & stone bending (22)

`packs/earth_stone.glb`

| Clip | What it is | Seconds | Travel | Effects (frame) | Hits | Cancel | Next blow | Stamina | Cooldown |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `Earth_Splitstone` | Splitstone | 1.50 |  | dig 12, wedge 20, split 24 | 24–30 | 32–46 | 25–44 → `Earth_Ground_Fissure` | 18 | 2 |
| `Earth_Stone_Wall` | Stone wall | 1.60 |  | stomp 14, wall 22, release 38, launch 38 | 20–44 | 42–49 | 23–47 → `Earth_Rock_Shield_Push` | 22 | 4 |
| `Earth_Slab_Shot_Quick` | Slab shot | 1.20 |  | slab 6, launch 20 | 20–26 | 27–37 | 21–36 → `Earth_Boulder_Hurl` | 14 | 1.5 |
| `Earth_Slab_Shot_Charged` | Slab shot, charged | 2.03 | 0.42 m forward | stomp 9, slab 17, lift 33, launch 46 | 46–52 | 53–62 |  | 24 | 3.5 |
| `Stone_Gauntlets_Equip` | Stone gauntlets | 1.23 |  | rise 7, gloves 14, clash 14 |  | 28–38 | 26–38 → `Stone_Gauntlets_Uppercut` | 12 | 2 |
| `Stone_Gauntlets_Uppercut` | Gauntlet uppercut | 1.17 | 0.24 m forward | uppercut 14, launch 14 | 12–18 | 20–36 | 16–30 → `Stone_Gauntlets_Hook` | 10 | 0.4 |
| `Stone_Gauntlets_Hook` | Gauntlet hook | 1.10 |  | hook 11, launch 11 | 10–15 | 19–34 | 14–28 → `Stone_Gauntlets_Double_Hammer` | 10 | 0.4 |
| `Stone_Gauntlets_Double_Hammer` | Gauntlet double hammer | 1.57 | 0.40 m forward | hammer 26, off 36 | 24–28 | 34–48 |  | 18 | 1.2 |
| `Earth_Block` | Earth block | 1.40 |  | block 12, impact 22, push 30, kick 30, off 36 | 30–34 | 35–43 | 31–42 → `Earth_Pillar_Launch` | 12 | 2 |
| `Stone_Mountain_Spikes_Twin_Fist` | Mountain spikes, twin fist | 1.63 |  | spikes 18, spike 18, spike 21, spike 24, wave2 29, spike 29, spike 31, spike 33, off 40 | 18–33 | 41–50 | 30–48 → `Stone_Mountain_Spikes_Line` | 26 | 4 |
| `Stone_Mountain_Spikes_Line` | Mountain spikes, line | 1.57 |  | spikes 21 | 21–30 | 32–48 |  | 22 | 3 |
| `Stone_Ride_Mount` | Stone ride, mount | 1.07 | 0.60 m forward | stomp 9, ride 11, go 28 | 9–12 | 32–33 |  | 12 | 2 |
| `Stone_Ride_Surf` | Stone ride, surfing | 1.60 loop |  |  |  |  |  | 0 | 0 |
| `Stone_Ride_Lean_Left` | Stone ride, carving left | 1.60 loop |  |  |  |  |  | 0 | 0 |
| `Stone_Ride_Lean_Right` | Stone ride, carving right | 1.60 loop |  |  |  |  |  | 0 | 0 |
| `Stone_Ride_Dismount` | Stone ride, dismount | 1.50 | 0.95 m forward | leap 15, land 32 | 32–34 | 37–46 |  | 0 | 0.5 |
| `Earth_Seismic_Stomp` | Seismic stomp | 1.50 |  | stomp 18, aftershock 26 | 18–23 | 30–46 |  | 26 | 5 |
| `Earth_Boulder_Hurl` | Boulder hurl | 2.03 | 0.55 m forward | rise 12, swing 24, launch 46 | 26–52 | 52–62 |  | 26 | 5 |
| `Earth_Ground_Fissure` | Ground fissure | 1.63 |  | fissure 20 | 20–34 | 35–50 |  | 22 | 3.5 |
| `Earth_Pillar_Launch` | Pillar launch | 1.63 |  | stomp 10, pillar 20 | 19–25 | 33–50 |  | 24 | 4 |
| `Earth_Rock_Shield_Push` | Rock shield push | 1.50 | 0.90 m forward | shield 9, ram 18, push 27 | 10–31 | 33–46 |  | 20 | 3 |
| `Earth_Finisher` | Earth finisher | 3.17 | 1.00 m forward | stomp 14, rise 18, gather 40, leap 57, slam 78 | 14–84 | 88–96 |  | 40 | 12 |

## Water & ice bending (18)

`packs/water_ice.glb`

| Clip | What it is | Seconds | Travel | Effects (frame) | Hits | Cancel | Next blow | Stamina | Cooldown |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `Water_Jet_Burst` | Water jet burst | 1.40 |  | gather 8, jet 21, off 29 | 21–29 | 31–43 | 22–40 → `Water_Jet_Sweep` | 15 | 1.7 |
| `Water_Jet_Sweep` | Water jet sweep | 1.77 | 0.60 m forward, 0.50 m left | gather 8, jet 16, off 38 | 16–38 | 41–54 |  | 20 | 2.5 |
| `Ice_Wall` | Ice wall | 1.60 |  | gather 8, waterWall 18, freeze 23, off 37 |  | 38–49 | 24–46 → `Ice_Frost_Nova` | 22 | 4 |
| `Ice_Spikes_Thrust` | Ice spikes | 1.50 |  | gather 6, right 16, left 22, right 29 | 16–31 | 33–46 | 30–45 → `Ice_Spikes_Barrage` | 20 | 3 |
| `Ice_Spikes_Barrage` | Ice spike barrage | 2.10 | 0.12 m back, 0.40 m right | gather 6, spike 26, spike 31, spike 36, spike 41, burst 48 | 26–50 | 53–64 |  | 28 | 4 |
| `Water_Tidal_Rush_Sphere` | Tidal rush, the sphere | 0.93 |  | sphere 9 |  | 28–29 | 10–29 → `Water_Tidal_Rush_Surge` | 12 | 0.5 |
| `Water_Tidal_Rush_Surge` | Tidal rush, the surge | 1.60 |  | rush 15, off 28 | 15–26 | 32–49 | 17–42 → `Water_Tsunami_Finisher` | 20 | 6 |
| `Water_Whip_1` | Water whip: forehand | 0.90 | 0.30 m forward | whip 9 | 9–11 | 17–28 | 12–26 → `Water_Whip_2` | 8 | 0.3 |
| `Water_Whip_2` | Water whip: backhand | 0.90 | 0.62 m forward, 0.09 m right | whip 9 | 8–11 | 16–28 | 12–26 → `Water_Whip_3` | 8 | 0.3 |
| `Water_Whip_3` | Water whip: low sweep | 1.03 | 0.76 m forward | whip 9 | 9–12 | 18–32 | 13–30 → `Water_Whip_4` | 9 | 0.4 |
| `Water_Whip_4` | Water whip: spinning crack | 1.10 | 0.50 m forward | gather 5, crack 20 | 19–22 | 25–34 |  | 14 | 0.8 |
| `Ice_Frost_Nova` | Frost nova | 1.70 | 0.20 m forward, 0.22 m left, 360° left | gather 6, nova 36 | 36–40 | 43–52 |  | 26 | 5 |
| `Water_Wave_Surf` | Wave surf | 2.00 loop | 7.0 m/s | wave 1, spray 16, spray 46 |  |  |  | 0 | 0 |
| `Water_Ring_Shield` | Water ring shield | 1.70 |  | gather 8, ring 12, shield 24, off 38 |  | 39–52 |  | 18 | 3 |
| `Water_Healing_Stance` | Healing stance | 4.00 loop |  | gather 20, heal 62, pour 92 |  | 1–121 |  | -20 | 0 |
| `Water_Mist_Step` | Mist step | 1.03 | 1.10 m forward, 1.15 m left, 360° left | mist 4, reform 21 |  | 23–32 |  | 14 | 2 |
| `Ice_Prison` | Ice prison | 1.77 |  | ring 5, ring_closed 18, prison 28, off 39 | 28–32 | 42–54 |  | 24 | 7 |
| `Water_Tsunami_Finisher` | Tsunami | 3.43 | 0.22 m forward | gather 6, draw 27, rise 44, hold 51, surge 72, off 84 | 72–80 | 90–104 |  | 40 | 12 |

## Fire bending (21)

`packs/fire_bending.glb`

| Clip | What it is | Seconds | Travel | Effects (frame) | Hits | Cancel | Next blow | Stamina | Cooldown |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `Fire_Jab_Left` | Lead jab | 0.83 | 0.42 m forward | fire_jab 10 | 10–12 | 15–26 | 11–24 → `Fire_Jab_Right` | 6 | 0.25 |
| `Fire_Jab_Right` | Cross | 0.90 | 0.34 m forward | fire_jab 11 | 11–13 | 17–28 | 13–26 → `Fire_Jab_Left` | 6 | 0.25 |
| `Fire_Spin_Kick` | Jumping spin kick | 1.57 | 0.45 m forward | takeoff 13, fire_kick 22, land 32 | 21–25 | 39–48 |  | 22 | 2.5 |
| `Fire_Arc_Sweep` | Ground sweep | 1.50 |  | plant 13, fire_arc 16, fire_arc_end 25 | 17–24 | 34–46 |  | 18 | 2 |
| `Fire_Arc_Rising` | Rising arc | 1.43 | 0.78 m forward | fire_arc 13, fire_arc_end 19 | 13–19 | 35–44 |  | 18 | 2 |
| `Fire_Jet_Dash` | Jet dash | 1.17 | 2.60 m forward | jet 8, jet 8, land 23, fire_palm 26 |  | 29–36 |  | 16 | 1.8 |
| `Fire_Fireball` | Fireball | 1.63 | 0.60 m forward | gather 11, fireball 26 | 26–28 | 37–50 |  | 20 | 2 |
| `Fire_Lightning_Draw` | Lightning | 2.30 | 0.10 m forward | charge 8, charge 8, lightning 51 | 51–53 | 60–70 |  | 34 | 6 |
| `Fire_Finisher` | Dragon breath | 3.30 | 1.62 m forward | fire_jab 9, fire_jab 15, takeoff 27, fire_kick 34, land 43, gather 52, dragon_breath 70, off 82 | 9–80 | 88–100 |  | 40 | 12 |
| `Fire_Roundhouse_Kick` | Roundhouse kick | 1.50 | 0.26 m forward | pivot 11, fire_kick 17 | 15–19 | 33–46 | 20–36 → `Fire_Spinning_Heel_Kick` | 14 | 1.2 |
| `Fire_Spinning_Heel_Kick` | Spinning heel kick | 1.77 | 0.34 m forward | pivot 11, fire_kick 20, land 33 | 18–23 | 41–54 |  | 18 | 2 |
| `Fire_Axe_Kick` | Axe kick | 1.70 | 0.80 m forward | raise 18, fire_kick 23, fire_slam 26 | 21–26 | 37–52 |  | 18 | 2.2 |
| `Fire_Tornado_Kick` | Tornado kick | 2.10 | 1.05 m forward | takeoff 19, fire_kick 29, land 37 | 26–32 | 47–64 |  | 24 | 2.8 |
| `Fire_Low_Sweep_Kick` | Dragon sweep | 1.63 |  | fire_arc 11, fire_kick 19, fire_arc_end 28 | 13–24 | 36–50 |  | 16 | 1.8 |
| `Fire_Wall` | Wall of fire | 2.03 |  | stomp 20, fire_wall 23, push 38, off 48 | 23–44 | 47–62 |  | 24 | 4 |
| `Fire_Whip_Lash` | Fire whip | 1.90 | 0.52 m forward | whip 7, fire_whip 19, fire_whip 33 | 18–36 | 42–58 |  | 18 | 2 |
| `Fire_Shield_Disperse` | Shield and disperse | 1.97 | 0.28 m back | fire_shield 7, disperse 35 | 35–38 | 44–60 |  | 18 | 3 |
| `Fire_Combustion_Blast` | Combustion blast | 2.17 |  | charge 10, combustion 29 | 29–31 | 48–66 |  | 30 | 5 |
| `Fire_Lightning_Charged` | Charged lightning | 3.43 | 0.30 m forward | charge 10, charge 10, gather 46, charged 53, lightning 70, off 80 | 70–80 | 88–104 |  | 48 | 10 |
| `Fire_Jet_Hover` | Jet hover | 3.17 |  | jet 13, jet 13, jet 40, jet 40, off 68, land 77 | 13–18 | 83–96 |  | 28 | 5 |
| `Fire_Combo_Barrage` | Fire barrage | 3.03 | 1.30 m forward | fire_jab 9, fire_jab 15, fire_jab 22, fire_kick 34, fire_jab 50, fire_blast 63 | 9–66 | 74–92 |  | 36 | 7 |

## Air bending (21)

`packs/air_bending.glb`

| Clip | What it is | Seconds | Travel | Effects (frame) | Hits | Cancel | Next blow | Stamina | Cooldown |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `Air_Gale_Push` | Gale push | 1.50 | 0.45 m forward | gather 9, gale 26 | 26–30 | 34–46 |  | 16 | 2 |
| `Air_Cyclone_Spin` | Cyclone spin | 1.97 | 0.35 m forward | cyclone 34 | 34–50 | 52–60 |  | 26 | 4 |
| `Air_Scooter` | Air scooter | 1.60 loop |  | scooter 1 |  | 1–49 |  | 0 | 0 |
| `Air_Wind_Leap` | Wind leap | 1.70 | 3.00 m forward | leap 14, land 40 |  | 44–52 |  | 18 | 2.5 |
| `Air_Dive_Slam` | Dive slam | 1.97 | 1.10 m forward | slam 41 | 41–45 | 51–60 |  | 28 | 5 |
| `Air_Wind_Blade` | Wind blade | 1.30 | 0.55 m forward | wind_blade 16 | 15–18 | 25–40 |  | 12 | 1.2 |
| `Air_Vacuum_Pull` | Vacuum pull | 1.70 |  | pull 20 | 20–28 | 40–52 |  | 16 | 3 |
| `Air_Deflect_Vortex` | Vortex deflection | 1.57 |  | vortex 8, return 31 | 31–33 | 37–48 |  | 14 | 2 |
| `Air_Duel_Emote` | Duel salute | 3.17 |  | salute 34, flourish 72 |  | 1–96 |  | 0 | 0 |
| `Air_Crescent_Kick` | Crescent wind kick | 1.77 | 0.34 m forward | gather 11, wind_kick 25 | 23–29 | 40–54 | 28–48 → `Air_Back_Snap_Kick` | 14 | 1.4 |
| `Air_Butterfly_Kick` | Butterfly kick | 1.90 | 0.85 m forward | leap 17, wind_kick 24, wind_kick 28, land 34 | 21–30 | 46–58 |  | 22 | 2.8 |
| `Air_Tornado_Sweep_Kick` | Tornado sweep kick | 2.03 |  | plant 13, wind_kick 16, updraft 34, tornado 40 | 14–42 | 49–62 |  | 20 | 2.6 |
| `Air_Flying_Double_Kick` | Flying double kick | 1.90 | 1.60 m forward | leap 16, wind_kick 20, wind_kick 27, land 37 | 19–29 | 46–58 |  | 20 | 2.4 |
| `Air_Back_Snap_Kick` | Spinning back kick | 1.63 | 0.10 m forward | slip 5, wind_kick 19 | 18–21 | 34–50 | 24–44 → `Air_Tornado_Sweep_Kick` | 12 | 1.6 |
| `Air_Blade_Volley` | Wind blade volley | 2.03 | 0.62 m forward | wind_blade 11, wind_blade 21, wind_blade 34 | 10–37 | 44–62 | 36–54 → `Air_Wind_Tunnel` | 20 | 2.4 |
| `Air_Wind_Tunnel` | Wind tunnel | 2.50 | 0.40 m forward | gather 9, tunnel 23, off 49 | 24–49 | 56–76 |  | 26 | 5 |
| `Air_Cyclone_Shield` | Cyclone shield | 2.30 |  | gather 6, cyclone_wall 20, shield 42, off 57 |  | 56–70 |  | 20 | 4 |
| `Air_Updraft_Launch` | Updraft launch | 1.83 | 0.30 m forward | gather 15, updraft 23 | 22–29 | 41–56 | 28–48 → `Air_Butterfly_Kick` | 18 | 3 |
| `Air_Glider_Hover` | Glider hover | 2.40 loop |  | hover 1 |  | 1–73 |  | 0 | 0 |
| `Air_Spiral_Counter` | Spiral counter | 1.83 | 0.36 m forward | catch 8, spiral 16, return 27 | 26–31 | 36–56 | 29–48 → `Air_Crescent_Kick` | 14 | 2 |
| `Air_Hurricane_Finisher` | Hurricane | 4.10 | 0.60 m forward | gather 12, cyclone 30, leap 60, hold 72, hurricane 87, off 98 | 32–93 | 108–124 |  | 40 | 12 |

## Extras beside the 100 (13)

`packs/extras.glb`

| Clip | What it is | Seconds | Travel | Effects (frame) | Hits | Cancel | Next blow | Stamina | Cooldown |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `Parry_Earth` | Rooted parry | 1.23 |  | stamp 8, block 13, push 22 |  | 25–38 |  | 8 | 0.6 |
| `Parry_Water` | Flowing parry | 1.30 |  | catch 10, lead 20 |  | 24–40 |  | 8 | 0.6 |
| `Parry_Fire` | Splitting parry | 1.10 | 0.45 m forward | block 8, bump 17 | 17–19 | 20–34 |  | 8 | 0.6 |
| `Parry_Air` | Spiral parry | 1.10 |  | parry 9, spiral 14 |  | 20–34 |  | 8 | 0.6 |
| `Water_Rising_Column` | Rising Water Column | 3.03 |  | column 12, top 36, off 78 |  | 82–92 |  | 24 | 5 |
| `Water_Tidal_Rush` | Tidal rush | 2.00 |  | sphere 8, rush 27, off 40 | 27–38 | 44–61 |  | 32 | 6 |
| `Match_Intro` | Rises from one knee | 3.30 |  | look 30, rise 47, stamp 63 |  | 66–100 |  | 0 | 0 |
| `Break_Free_Dash` | Bursts out of the ice into a dash | 1.53 | 2.20 m left | shell 1, crack 6, crack 16, burst 26, evade 28, land 35 | 26–28 | 38–47 |  | 0 | 0 |
| `Stone_Aerial_Kick` | Aerial crescent kick | 1.90 | 0.55 m forward | leap 14, kick 29, land 38 | 26–32 | 47–58 |  | 20 | 2.5 |
| `Water_Spout` | Water spout | 1.77 |  | gather 7, swirl 13, spout 26, off 37 | 26–32 | 39–54 |  | 22 | 5 |
| `Bend_E04_RockGauntlets_v01` | Rock gauntlets | 1.90 |  | gloves 13, uppercut 25, hammer 41, off 49 | 24–43 | 46–58 |  | 22 | 3 |
| `Bend_S03_StoneRide_v01` | Stone ride | 2.40 |  | stomp 9, ride 11, land 63 |  | 66–73 |  | 24 | 5 |
| `Bend_S04_Dodge_v01` | Dodge | 1.00 |  | slip 4, recover 21 |  | 21–31 |  | 12 | 1.6 |

## Double-jump flips & ground pound (6)

`packs/acrobatics.glb`

| Clip | What it is | Seconds | Travel | Effects (frame) | Hits | Cancel | Next blow | Stamina | Cooldown |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `DoubleJump_FrontFlip` | Double jump: front flip | 1.57 | 1.55 m forward | leap 4, land 29 |  | 35–48 | 7–25 → `GroundPound_Drop` | 8 | 0.3 |
| `DoubleJump_BackFlip` | Double jump: back flip | 1.63 | 1.45 m back | leap 5, land 29 |  | 35–50 | 8–25 → `GroundPound_Drop` | 8 | 0.3 |
| `DoubleJump_SideFlip_Left` | Double jump: side flip to the left | 1.63 | 1.65 m left | leap 5, land 28 |  | 36–50 | 7–24 → `GroundPound_Drop` | 8 | 0.3 |
| `DoubleJump_SideFlip_Right` | Double jump: side flip to the right | 1.60 | 1.65 m right | leap 4, land 29 |  | 36–49 | 7–25 → `GroundPound_Drop` | 8 | 0.3 |
| `GroundPound_Drop` | Ground pound: dive | 0.70 |  | gather 9, plunge 13 |  |  |  | 14 | 1.5 |
| `GroundPound_Impact` | Ground pound: impact | 2.00 | 0.20 m forward | land 4, impact 8, rise 36 | 8–11 | 38–61 |  | 0 | 0 |
