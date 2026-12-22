# Bending QA report

**All 12 clips pass every check.**

Tested on `Armature` in Blender 4.3.2. The rig matches the verified V68 numbers. Nothing that was already in the file changed.

Measured on the skin of `Body`, dressed in `S1Fit_Outfit`. Even in the rest pose the clothes reach 2.1 mm below the floor (the boots?), so they will do that in every move. The ground checks are about the bare feet.

| Clip | Length | Result | What is wrong |
|---|---|---|---|
| Water Jet | 43 frames, 1.4 s | PASS ✅ |  |
| Tidal Rush | 61 frames, 2.0 s | PASS ✅ |  |
| Ice Wall | 49 frames, 1.6 s | PASS ✅ |  |
| Ice Spikes | 46 frames, 1.5 s | PASS ✅ |  |
| Rising Water Column | 92 frames, 3.1 s | PASS ✅ |  |
| Break-Free | 66 frames, 2.2 s | PASS ✅ |  |
| Stone Ride | 73 frames, 2.4 s | PASS ✅ |  |
| Dodge | 31 frames, 1.0 s | PASS ✅ |  |
| Dodge (spin) | 38 frames, 1.3 s | PASS ✅ |  |
| Dodge (mirror) | 31 frames, 1.0 s | PASS ✅ |  |
| Dodge (spin) (mirror) | 38 frames, 1.3 s | PASS ✅ |  |
| Combat idle | 81 frames, 2.7 s | PASS ✅ |  |

## Worst value of every check

The number in brackets is the frame where it happens. Empty = the check does not apply to that clip.

| Check | Limit | Water Jet | Tidal Rush | Ice Wall | Ice Spikes | Rising Water Column | Break-Free | Stone Ride | Dodge | Dodge (spin) | Dodge (mirror) | Dodge (spin) (mirror) | Combat idle |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Foot slide | at most 20 mm | 2.0 mm (5) | 2.2 mm (10) | 1.2 mm (27) | 1.9 mm (5) | 2.0 mm (25) | 3.1 mm (31) | 0.7 mm (18) | 3.7 mm (24) | 9.2 mm (24) | 3.7 mm (24) | 9.2 mm (24) | 0 mm (47) |
| Skid | at most 20 mm | 0 mm | 2.6 mm (48) | 1.7 mm (41) | 3.1 mm (38) | 0 mm | 2.9 mm (39) | 4.3 mm (66) | 4.2 mm (27) | 10.7 mm (16) | 4.2 mm (27) | 10.7 mm (16) | 0 mm |
| Below ground | at most 5 mm | 0 mm | 0.1 mm (39) | 0 mm | 0 mm | 0 mm | 0.2 mm (31) | 0 mm | 0 mm | 0 mm | 0 mm | 0 mm | 0 mm |
| Foot hover | at most 12 mm | 2.1 mm (17) | 2.1 mm (20) | 2.0 mm (26) | 2.1 mm (29) | 2.0 mm (47) | 2.1 mm (21) | 2.0 mm (25) | 2.0 mm (2) | 2.0 mm (14) | 2.0 mm (2) | 2.0 mm (14) | 2.0 mm (31) |
| Joint limits | at most 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| Sudden jerk | at most 25°/f² | 20.7°/f² (21) | 17.1°/f² (4) | 23.1°/f² (28) | 22.3°/f² (24) | 15.7°/f² (9) | 21.6°/f² (31) | 22.4°/f² (13) | 18.4°/f² (21) | 22.4°/f² (26) | 18.4°/f² (21) | 22.4°/f² (26) | 0.2°/f² (68) |
| Balance | at most 80 mm | 0 mm | 18.6 mm (16) | 27.6 mm (14) | 41.4 mm (12) | 0 mm | 10.1 mm (57) | 69.8 mm (10) | 45.8 mm (8) | 50.5 mm (32) | 45.8 mm (8) | 50.5 mm (32) | 0 mm |
| Weight shift | at least 50 mm | 128 mm (43) | 420 mm (40) | 163 mm (49) | 135 mm (20) | 133 mm (18) | 123 mm (66) | 356 mm (59) | 430 mm (20) | 457 mm (37) | 430 mm (20) | 457 mm (37) |  |
| Hip-chest twist | at least 8° | 44.7° (17) | 49.5° (21) | 24.3° (25) | 17.4° (22) | 17.1° (52) | 33.7° (42) | 26.7° (24) | 49.8° (8) | 39.5° (21) | 49.8° (8) | 39.5° (21) |  |
| Eyes off target | at most 35° | 20.6° (15) | 22.8° (17) | 8.5° (24) | 5.6° (9) | 5.5° (41) | 12.2° (28) | 23.0° (48) | 16.1° (13) | 26.9° (18) | 16.1° (13) | 26.9° (18) | 3.9° (55) |
| Face visible | at least 80 % | 94.7 % (14) | 95 % (16) | 98.5 % (24) | 96.4 % (28) | 99.1 % (60) | 95.3 % (8) | 94.8 % (48) | 97.4 % (24) | 94.7 % (25) | 98.0 % (13) | 94.1 % (25) | 99.4 % (1) |
| Arm outline | at least 25 % | 66 % (14) | 53.1 % (28) | 58.4 % (31) | 79.9 % (27) | 82.9 % (45) | 51.4 % (28) | 72.2 % (13) | 68.9 % (14) | 49.4 % (22) | 68.9 % (14) | 49.4 % (22) |  |
| Hood gap | at least 30 mm | 276 mm (15) | 157 mm (20) | 283 mm (49) | 241 mm (29) | 262 mm (7) | 260 mm (25) | 224 mm (9) | 235 mm (19) | 270 mm (23) | 235 mm (19) | 270 mm (23) | 268 mm (45) |
| Hands below eyes | at least 50 mm | 271 mm (15) | 173 mm (20) | 212 mm (25) | 162 mm (12) | 79.4 mm (40) | 88.5 mm (34) | 170 mm (10) | 268 mm (18) | 316 mm (9) | 268 mm (18) | 316 mm (9) | 339 mm (41) |
| Coat gap | at least 0 mm | 59.2 mm (10) | 93.3 mm (10) | 34.0 mm (12) | 53.9 mm (18) | 108 mm (84) | 58.5 mm (17) | 120 mm (70) | 81.4 mm (10) | 41.0 mm (21) | 81.4 mm (10) | 41.0 mm (21) | 121 mm (81) |
| Tunic gap | at least 0 mm | 72.3 mm (10) | 83.2 mm (12) | 100 mm (14) | 104 mm (45) | 104 mm (92) | 73.1 mm (15) | 103 mm (70) | 73.4 mm (8) | 46.1 mm (21) | 73.4 mm (8) | 46.1 mm (21) | 104 mm (1) |
| Arm-to-arm gap | at least 0 mm | 169 mm (18) | 169 mm (29) | 353 mm (15) | 437 mm (18) | 387 mm (7) | 34.7 mm (28) | 401 mm (8) | 208 mm (10) | 129 mm (22) | 209 mm (10) | 130 mm (22) | 464 mm (73) |
| Arm to body | at least 20 mm | 29.6 mm (10) | 32.0 mm (14) | 51.4 mm (14) | 78.3 mm (18) | 83.3 mm (1) | 28.9 mm (15) | 83.3 mm (73) | 54.9 mm (19) | 33.3 mm (21) | 54.9 mm (19) | 33.3 mm (21) | 83.3 mm (1) |
| Elbow to body | at least -3 mm | 17.0 mm (11) | 3.7 mm (18) | 37.1 mm (14) | 50.4 mm (18) | 71.0 mm (1) | 23.0 mm (12) | 70.6 mm (71) | 38.9 mm (19) | 6.9 mm (22) | 38.9 mm (19) | 6.9 mm (22) | 71.0 mm (1) |
| Hand to hand | at least 10 mm | 69.6 mm (18) | 20.2 mm (30) | 100 mm (1) | 100 mm (1) | 100 mm (1) | 45.5 mm (28) | 100 mm (1) | 100 mm (1) | 24.2 mm (22) | 100 mm (1) | 24.2 mm (22) | 100 mm (1) |
| Leg to leg | at least 5 mm | 33.1 mm (26) | 30.2 mm (36) | 51.7 mm (1) | 42.0 mm (27) | 51.3 mm (4) | 41.5 mm (33) | 46.8 mm (62) | 37.8 mm (6) | 6.5 mm (21) | 37.8 mm (6) | 6.5 mm (21) | 51.4 mm (46) |
| Hem spread | at most 950 mm | 428 mm (31) | 663 mm (24) | 451 mm (38) | 491 mm (34) | 411 mm (43) | 508 mm (40) | 618 mm (14) | 817 mm (11) | 750 mm (12) | 817 mm (11) | 750 mm (12) | 380 mm (78) |
| Knee bend | at most 100° | 73.1° (14) | 83.9° (13) | 76.6° (12) | 78.8° (12) | 65.9° (18) | 74.1° (28) | 83.8° (24) | 76.8° (14) | 92.5° (21) | 76.8° (14) | 92.5° (21) | 31.0° (23) |
| Timed effects | at least 1 | 1 | 2 | 2 | 2 | 4 | 2 | 3 | 3 | 4 | 3 | 4 |  |
| Effect timing | at most 1 frames | 0.5 frames (21) | 0.3 frames (27) | 0.4 frames (30) | 0.4 frames (26) | 0.4 frames (36) | 0.4 frames (39) | 0.8 frames (60) | 0.4 frames (3) | 0.4 frames (3) | 0.4 frames (3) | 0.4 frames (3) |  |
| Strikes | at least 1 | 1 | 1 | 1 | 2 |  | 1 |  |  |  |  |  |  |
| Whip order | at most 0 | 0 | 0 | 0 | 0 |  | 0 |  |  |  |  |  |  |
| Freeze | at most 3 frames | 0 frames | 0 frames | 0 frames | 0 frames | 0 frames | 0 frames | 0 frames | 0 frames | 0 frames | 0 frames | 0 frames |  |
| Torso turn | set per clip |  |  |  |  |  |  | 418° (71) | 181° (18) | 391° (38) | 181° (18) | 391° (38) |  |
| Low stance | set per clip |  |  |  |  |  |  | 80.0 % (39) | 76.7 % (16) | 84.5 % (17) | 76.7 % (16) | 84.5 % (17) |  |
| Back turned | set per clip | 0 frames | 0 frames | 0 frames | 0 frames | 0 frames | 0 frames | 13 frames (35) | 10 frames (14) | 6 frames (19) | 10 frames (14) | 6 frames (19) | 0 frames |
| Shot clearance | at least 0 mm |  |  |  |  |  |  |  | 60.0 mm (14) | 24.7 mm (21) | 60.0 mm (14) | 24.7 mm (21) |  |
| End pose | at most 5 mm | 0.4 mm (43) | 0.1 mm (61) | 0 mm (49) | 0.1 mm (46) | 0 mm (92) | 0.1 mm (66) | 0 mm (73) | 0 mm (31) | 0 mm (38) | 0 mm (31) | 0 mm (38) | 0 mm (81) |
| End pose angle | at most 1° | 0.1° (43) | 0.1° (61) | 0.1° (49) | 0.1° (46) | 0.1° (92) | 0.1° (66) | 0.1° (73) | 0.1° (31) | 0.1° (38) | 0.1° (31) | 0.1° (38) | 0.1° (81) |
| End speed | at most 4 mm/frame | 1.3 mm/frame (43) | 2.5 mm/frame (61) | 3.7 mm/frame (49) | 3.5 mm/frame (46) | 2.9 mm/frame (92) | 1.8 mm/frame (66) | 2 mm/frame (73) | 3.6 mm/frame (31) | 2.6 mm/frame (38) | 3.6 mm/frame (31) | 2.6 mm/frame (38) | 1.6 mm/frame (81) |
| Loop seam | at most 2 mm/frame |  |  |  |  |  |  |  |  |  |  |  | 0.4 mm/frame (81) |
| Skin showing (advice) | at most 0.5 % | 0.3 % (12) | 0.3 % (17) | 0.2 % (7) | 0.3 % (26) | 0.1 % (3) | 0.3 % (27) | 0.8 % (43) ⚠️ | 0.7 % (13) ⚠️ | 0.7 % (22) ⚠️ | 0.7 % (13) ⚠️ | 0.7 % (15) ⚠️ | 0.1 % (23) |

## Effect timing

The frame an effect is marked on, and the moment the body really does it.

| Clip | Effect | Marked | Measured | Off by |
|---|---|---|---|---|
| Water Jet | JET ON (reach) | 21 | 21.5 | 0.5 frames |
| Tidal Rush | LUNGE PLANT (plant) | 17 | 16.7 | 0.3 frames |
| Tidal Rush | TIDE ON (reach) | 27 | 26.7 | 0.3 frames |
| Ice Wall | STANCE SET (plant) | 15 | 14.7 | 0.3 frames |
| Ice Wall | WALL FREEZE (stop) | 30 | 30.4 | 0.4 frames |
| Ice Spikes | SPIKES ON (plant) | 16 | 15.8 | 0.2 frames |
| Ice Spikes | SPIKES PEAK (reach) | 26 | 25.6 | 0.4 frames |
| Rising Water Column | COLUMN ON (go) | 12 | 12.0 | 0.0 frames |
| Rising Water Column | COLUMN TOP (arrive) | 36 | 35.6 | 0.4 frames |
| Rising Water Column | COLUMN FALL (go) | 56 | 56.2 | 0.2 frames |
| Rising Water Column | COLUMN OFF (arrive) | 78 | 78.1 | 0.1 frames |
| Break-Free | ICE BURST (snap) | 32 | 32.3 | 0.3 frames |
| Break-Free | CATCH STEP (plant) | 39 | 38.6 | 0.4 frames |
| Stone Ride | STOMP (plant) | 13 | 12.9 | 0.1 frames |
| Stone Ride | SLAB GO (go) | 20 | 19.6 | 0.3 frames |
| Stone Ride | SLAB DOWN (arrive) | 60 | 59.2 | 0.8 frames |
| Dodge | DODGE START (lift) | 3 | 3.4 | 0.4 frames |
| Dodge | EVADE ON (clear) | 13 | 12.6 | 0.4 frames |
| Dodge | DODGE APEX (apex) | 18 | 17.8 | 0.2 frames |
| Dodge (spin) | DODGE START (lift) | 3 | 3.4 | 0.4 frames |
| Dodge (spin) | EVADE ON (clear) | 14 | 14.2 | 0.2 frames |
| Dodge (spin) | DODGE APEX (apex) | 25 | 24.9 | 0.1 frames |
| Dodge (spin) | SPIN LAND (plant) | 27 | 26.9 | 0.1 frames |
| Dodge (mirror) | DODGE START (lift) | 3 | 3.4 | 0.4 frames |
| Dodge (mirror) | EVADE ON (clear) | 13 | 12.6 | 0.4 frames |
| Dodge (mirror) | DODGE APEX (apex) | 18 | 17.8 | 0.2 frames |
| Dodge (spin) (mirror) | DODGE START (lift) | 3 | 3.4 | 0.4 frames |
| Dodge (spin) (mirror) | EVADE ON (clear) | 14 | 14.2 | 0.2 frames |
| Dodge (spin) (mirror) | DODGE APEX (apex) | 25 | 24.9 | 0.1 frames |
| Dodge (spin) (mirror) | SPIN LAND (plant) | 27 | 26.9 | 0.1 frames |

## Strikes

The frame at which each part is fastest. A good strike travels outwards, from left to right.

| Clip | Strike | Hips | Chest | Hand | Fingertips |
|---|---|---|---|---|---|
| Water Jet | JET ON | 16.3 | 19.2 | 20.4 | 20.7 |
| Tidal Rush | TIDE ON | 20.3 | 24.5 | 24.9 | 28.4 |
| Ice Wall | WALL FREEZE | 25.8 | 27.1 | 27.9 | 28.4 |
| Ice Spikes | SPIKES ON | 11.4 | 13.2 | 15.0 | 18.7 |
| Ice Spikes | SPIKES PEAK | 22.4 | 24.1 | 24.2 | 26.5 |
| Break-Free | ICE BURST | 29.7 | 30.7 | 31.1 | 32.9 |

## What each check means

- **Foot slide**: furthest a planted foot moves on its support (120 Hz)
- **Skid**: how far a foot slides close to the floor before it lands, after it lifts or in mid-step (skin under 6 mm, 120 Hz)
- **Below ground**: deepest any point of the body goes below the floor, or below the platform it stands on (whole mesh, 120 Hz)
- **Foot hover**: largest gap under a foot that should be planted
- **Joint limits**: how often a joint is outside human range (120 Hz)
- **Sudden jerk**: largest change of any joint speed from one frame to the next
- **Balance**: how far the dynamic balance point leaves the feet
- **Weight shift**: centre-of-mass travel over the support, all directions
- **Hip-chest twist**: largest chest twist against the hips
- **Eyes off target**: turn left to the eyes after the head has turned to the target
- **Face visible**: least of the face seen from the front (-20, 0 and +20 degrees, averaged)
- **Arm outline**: arm area readable outside the body at the key frames
- **Hood gap**: hands and forearms to the hood
- **Hands below eyes**: wrists stay this far below the eye line
- **Coat gap**: hands and forearms to the coat over hips and thighs
- **Tunic gap**: hands and forearms to the tunic
- **Arm-to-arm gap**: forearms and hands to each other
- **Arm to body**: smallest gap between forearms or hands and torso, head or legs, skin to skin every half frame; below 0 = inside, 100 = 100 or more
- **Elbow to body**: smallest gap between an elbow and the torso, skin to skin; a light touch is fine, going inside (below 0) is not
- **Hand to hand**: smallest gap between the left and the right forearm, hand and fingers, skin to skin; below 0 = inside
- **Leg to leg**: smallest gap between the legs below the top of the thighs, skin to skin; below 0 = inside
- **Hem spread**: ankle spread the coat hem has to open to
- **Knee bend**: deepest bend of either knee; more would push it through the cloth
- **Timed effects**: effect events that are tied to something the body does
- **Effect timing**: furthest an effect event is from the moment the body really does it
- **Strikes**: strikes that are declared, so that their whip order is tested
- **Whip order**: strikes that do not travel hips, chest, hand, fingertips within 1.5 to 10 frames
- **Freeze**: longest standstill of the whole body between the first and the last event
- **Torso turn**: how far the chest turns over the whole clip
- **Low stance**: lowest height of the centre of gravity, as a share of standing height
- **Back turned**: frames in a row with the chest facing more than 100 degrees away
- **Shot clearance**: smallest gap to a chest-high shot from EVADE_ON to EVADE_OFF
- **End pose**: furthest any joint ends from the shared guard
- **End pose angle**: largest rotation left between the last frame and the shared guard
- **End speed**: fastest joint on the last frame, so the clip really comes to rest
- **Loop seam**: change of speed where the idle loops
- **Skin showing**: covered skin that pokes through a real garment mesh
