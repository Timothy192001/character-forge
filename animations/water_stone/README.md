# Water & Stone bending moves

Twelve 30 fps clips for the Athlete V68 rig (65 bones, +Z up, -Y forward), made for Blender 4.3.2: the eight moves, a
dodge with a full spin, both dodges mirrored, and a combat idle to return to.

| Action | What happens | Frames | Main effect markers |
|---|---|---|---|
| `BendWS_W01_WaterJet_v02` | Scoop, coil around a ball of water, whip a jet from the lead hand | 43 | JET_ON 21, JET_OFF 29 |
| `BendWS_W04_TidalRush_v02` | Circle, long lunge, throw a wave (ends 0.34 m forward) | 61 | LUNGE_PLANT 17, TIDE_ON 27, TIDE_OFF 40 |
| `BendWS_W02_IceWall_v02` | Dig in low, heave water up, freeze it into a shield | 49 | WALL_RISE 20, WALL_FREEZE 30, WALL_RELEASE 38 |
| `BendWS_W03_IceSpikes_v02` | Rise, stamp, rip a line of spikes from the floor | 46 | SPIKES_ON 16, SPIKES_PEAK 26, SPIKES_OFF 36 |
| `BendWS_W05_RisingWaterColumn_v02` | Ride a column 1.1 m up, balance, brake, settle | 92 | COLUMN_ON 12, COLUMN_TOP 36, COLUMN_FALL 56, COLUMN_OFF 78 |
| `BendWS_S05_BreakFree_v02` | Two heaves against the ice, coil, burst out, catch the balance | 66 | ICE_LOCK 5, ICE_CRACK 19, ICE_BURST 32 |
| `BendWS_S03_StoneRide_v02` | Stamp a slab loose, surf it 2.1 m through a full turn, step down | 73 | STOMP 13, SLAB_GO 20, SLAB_DOWN 60 |
| `BendWS_S04_Dodge_v02` | Slip off the line with the torso coiled half a turn, unwind (ends 0.37 m to the side) | 31 | EVADE_ON 13, DODGE_APEX 18, EVADE_OFF 22 |
| `BendWS_S04_DodgeSpin_v02` | Slip side-on, then spin right round on one foot (ends 0.40 m to the side) | 38 | EVADE_ON 14, DODGE_APEX 25, SPIN_LAND 27 |
| `BendWS_S04_DodgeMirror_v02`, `BendWS_S04_DodgeSpinMirror_v02` | The same two dodges to the other side | 31, 38 | the same |
| `BendWS_I00_CombatIdle_v02` | Breathe and sway on guard; loops, last frame = first frame | 81 | IDLE_LOOP 1 |

All markers are in each action's pose markers and in `metadata/*.json`.

## Run it

On the Mac, `blender` is `/Applications/Blender.app/Contents/MacOS/Blender`. Run from the project folder.

Add the moves to a **copy** of the V68 file (the original is never changed):

```bash
blender -b Athlete_V68.blend -P animations/water_stone/build_water_stone.py -- --out Athlete_V68_WaterStone.blend
```

Try it without the V68 file, on a stand-in body with the same skeleton:

```bash
blender -b --factory-startup -P animations/water_stone/build_water_stone.py -- --standin --out WaterStone_standin.blend
```

The script stops, and saves nothing, if the rig differs from the verified V68 numbers or if any existing action,
NLA track, bind pose, weight or shape key changed. Testing and the demo video: `qa/bending_qa/README.md`.

## Tested

All twelve clips pass every check of `qa/bending_qa` in Blender 4.3.2 on two test bodies with the V68 skeleton: the built-in
one, and the look-dev kit's with its stand-in hooded robe (it borrows the names of the Fit robe but is not that robe). Its
report is in `qa/bending_qa/sample_report/`. The clips have not been played on the V68 file or in the Fit 1.4 robe yet. The
reference video was not available either, so the moves follow the written brief.

In the stand-in robe at most 0.75 % of the covered skin shows through on any frame, nearly all of it on the neck inside the
hood, in Stone Ride and the dodges. The boots reach at most 4 mm below the floor; 2 mm of that is already there at rest.

## Chaining the clips

- Every clip starts and ends at rest on the same guard (left foot forward), so any clip can follow any other, cut or
  cross-faded. That includes the clips with a full turn: a blend does not spin the body back.
- The exceptions are the two mirrored dodges. They use the mirrored guard (right foot forward), so the feet have to
  change over in a blend.
- Tidal Rush, the dodges and Stone Ride end away from where they started. Move the next clip by `root_travel` from the
  metadata.

## Using the metadata

Each JSON file holds events (frame, seconds, world position), planted-foot ranges, the gaze target per frame and how
far the eyes still have to turn (`eye_yaw_pitch_deg`), because the rig has no eye bones. On Stone Ride and Rising Water
Column the `root` bone is the slab or column (`platform_track`); attach the prop to it.

An event with a `cue` is tied to something the body does (`reach` = the hand gets there, `plant` = the foot lands, `go` /
`arrive` = the slab or column starts / stops), and the QA checks it to the frame. `strike` is the frame where the hips
start the whip that ends on that event.

## Files

- `moves_water.py`, `moves_stone.py`: the moves as readable timed keys. **Edit poses and timing here.** `ws_moves.py` lists them.
- `ws_channels.py`: keys, steps, pivots, finger shapes (`GRIPS`) and the flowing motion (`flow()`: wrists trail the arms,
  fingers follow one by one, `stop()` marks a hard stop). `ws_solver.py`: balance, reach and all 65 bone rotations.
- `ws_rig.py`: rig check and action writing. `standin.py`: the test body and preview robe (not the Fit robe).
