# Water & Stone bending moves

Eight 30 fps moves for the Athlete V68 rig (65 bones, +Z up, -Y forward), made for Blender 4.3.2.

| Action | Move | Frames | Main effect markers |
|---|---|---|---|
| `BendWS_W01_WaterJet_v02` | Scoop, coil, stream from the lead hand | 43 | JET_ON 21, JET_OFF 29 |
| `BendWS_W04_TidalRush_v02` | Circle, lunge, throw a wave (ends 0.24 m forward) | 61 | TIDE_ON 27, TIDE_OFF 40 |
| `BendWS_W02_IceWall_v02` | Draw water up and freeze it into a shield | 49 | WALL_RISE 20, WALL_FREEZE 30 |
| `BendWS_W03_IceSpikes_v02` | Drop the weight, drive a line of spikes | 46 | SPIKES_ON 16, SPIKES_PEAK 26 |
| `BendWS_W05_RisingWaterColumn_v02` | Ride a column up 1.1 m, hold, settle | 84 | COLUMN_ON 12, COLUMN_TOP 36, COLUMN_FALL 52 |
| `BendWS_S05_BreakFree_v02` | Strain in ice, burst out, catch the balance | 58 | ICE_LOCK 5, ICE_BURST 26 |
| `BendWS_S03_StoneRide_v02` | Stamp a slab loose, surf it 2.1 m, step down | 73 | STOMP 13, SLAB_GO 20, SLAB_DOWN 60 |
| `BendWS_S04_Dodge_v02` | Turn side-on, slip off the line, recover (ends 0.34 m to the side) | 31 | EVADE_ON 15, DODGE_APEX 17, EVADE_OFF 19 |

The eight clips start and end on the same guard (left foot forward), so they chain in any order.
`BendWS_S04_DodgeMirror_v02` is the dodge to the other side, for a right-foot-forward guard: blend into it from the
others. All markers are in the action's pose markers and in `metadata/*.json`.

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

## Using the metadata

Each JSON file holds events (frame, seconds, world position), planted-foot ranges, the gaze target per frame and how
far the eyes still have to turn (`eye_yaw_pitch_deg`), because the rig has no eye bones. On Stone Ride and Rising Water
Column the `root` bone is the slab or column (`platform_track`); attach the prop to it. Tidal Rush, Dodge and Stone
Ride end away from where they started; `root_travel` gives the offset.

## Files

- `moves_water.py`, `moves_stone.py`: the moves as readable timed keys. **Edit poses and timing here.** `ws_moves.py` lists them.
- `ws_channels.py`: keys, steps, pivots, hand shapes. `ws_solver.py`: turns them into 65 bone rotations.
- `ws_rig.py`: rig check and action writing. `standin.py`: the test body and preview robe (not the Fit robe).
