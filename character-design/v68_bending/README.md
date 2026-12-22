# V68 Athlete: bending moves, look-dev and QA kit

Three things that drop onto your V68 Blender file:

1. **Bending moves**: 12 moves, delivered as 20 new `Bend_..._v01` actions.
2. **Look-dev kit**: skin, eyes, hair, cloth and leather materials, plus a studio and a daylight light rig.
3. **Checks and demo reel**: one command that builds the moves, tests them and renders a labelled video.

Your file is never overwritten. Existing actions, NLA, bind pose, weights, shape keys and UVs are compared before and after,
and the scripts stop or report a failure if any of them changed. The kit does not touch any Fit 1.4 file.

`V68_bending_reel.mp4`, `qa_report.md` and the per-move JSON in `results/` are from the last full run on the built-in test body.

## Run it

Use Terminal, inside this folder. On a Mac, `blender` is usually `/Applications/Blender.app/Contents/MacOS/Blender`.
Replace `V68.blend` with the path to your file. Keep the lone `--`: everything after it is for the script.

**1. Try it without your file.** Uses a built-in body with the V68 skeleton; takes under a minute.

```bash
blender -b -P run_all.py -- --stand-in --no-reel
```

It should end with `QA PASSED`.

**2. Add the moves to a copy of your file.**

```bash
blender -b V68.blend -P build_bending.py -- --save V68_bending.blend
```

Open `V68_bending.blend`, select the armature and pick a `Bend_` action in the Action Editor.

**3. Run all checks on your file.**

```bash
blender -b V68.blend -P run_all.py -- --no-reel
```

Read `output/qa_report.md`.

**4. Render the reel with your character.** `--jobs 2` or more helps on a computer without a graphics card.
If it stops, run the same command again and it carries on.

```bash
blender -b V68.blend -P run_all.py -- --engine eevee --quality preview --res 1280x720
```

The video is `output/V68_bending_reel.mp4`. For a quick look, add `--step 10`.

**5. Apply the materials and lights, and render stills.** The names before `=` are the garment objects in your file.

```bash
blender -b V68.blend -P apply_lookdev.py -- --rig studio --map Robe=robe Belt=strap Wraps=wrap Boots=boot --hem Robe --stills --save V68_look.blend
```

| Option | Meaning |
|---|---|
| `--rig studio` / `daylight` | dramatic key, fill and two rims / late-morning sun and sky |
| `--engine cycles` / `eevee` | render engine |
| `--quality draft` / `preview` / `final` | speed against quality |
| `--map Object=key` | keys: `robe`, `under`, `strap` (stitched belt), `belt`, `wrap`, `boot`, `hem` |
| `--hem Object` | adds stitched hem bands on the garment's open edges, as new objects |
| `--export-materials` | glTF-safe versions of the materials, for a GLB export |
| `--keep-body-materials`, `--no-hair` | leave the body, or the hair, as it is |

**6. Test the kit itself.** This also breaks a move on purpose in four ways and confirms the checks catch each one.

```bash
blender -b -P tests/test_kit.py
```

## The moves

| Action | Frames | Notes |
|---|---|---|
| `E01_Splitstone` | 46 | hero 1 |
| `E02_StoneWall`, `E04_RockGauntlets` (hook), `_Uppercut`, `_Hammer`, `E02E04_WallGauntlets_Chain` | 49, 58, 58, 58, 98 | hero 2 |
| `W01_WaterJet`, `W04_TidalRush`, `W01W04_JetTide_Chain` | 43, 61, 96 | hero 3 |
| `E03_SlabShot`, `S01_EarthBlock`, `S02_MountainSpikes` | 37, 43, 50 | |
| `S03_StoneRide` | 73 | feet locked to the moving platform |
| `S04_Dodge`, `S04_Dodge_Mirror` | 31 | |
| `W02_IceWall`, `W03_IceSpikes` | 49, 46 | |
| `W05_RisingColumn`, `W05_RisingColumnLift` | 56, 64 | second one lifts the character |
| `R01_BreakFree` | 54 | |

All start and end in the same guard, 30 fps. Each has a JSON file (`output/metadata/`) with foot contacts, effect events, hand and
effect positions, and gaze target. Eye direction is given as data only, because the gaze controls must not be changed.

## What the checks cover

Foot slide (20 mm), ground penetration (5 mm), knee, elbow and wrist ranges and backward bends, sudden rotation jumps, smooth arcs at
120 Hz, quaternion sign flips, balance, guard match at both ends, brief timing, outline clarity, hood and torso clearance, mirror
accuracy, and the untouched-data comparison. The exit code is 0 only when everything passes.

## Good to know

- **Tested with Blender's official Python module, version 5.1.2, not yet with 4.3.2 itself.** The code is written for both. Run step 1
  first on 4.3.2.
- The V68 file was not available here. The test body is this repo's CC0 body, whose joints match the V68 joint list. Robe clearance is
  measured with simple capsule shapes, not the Fit 1.4 robe, so look at the arms and skirt again once they are merged.
- The dodge shows a balance warning on purpose: it is a fast hop, so the weight leaves the feet for a moment.
- The clothes in the reel are simple placeholders for testing. The kit does not include a robe.
- glTF cannot store skin subsurface scattering or the tiled pores, so a GLB looks plainer than the Blender render.
- Effects are simple preview shapes for timing and scale. They are not saved with the actions.
- For a GLB, export from the look-dev or bending copy with animation mode "Actions".

## Files

`v68kit/`: `contract` (rig facts), `solver` (body mechanics), `moves` (the choreography), `bake`, `qa`, `textures`, `lookdev`,
`lighting`, `fx`, `reel`, `refrig` (test body). `kitcli.py` holds the shared start-up code.
