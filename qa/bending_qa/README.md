# Bending QA and showcase

Plays each Water & Stone action in headless Blender 4.3.2 and measures the evaluated rig and mesh, then renders a
three-angle MP4 with the results on screen.

```bash
blender -b Athlete_V68_WaterStone.blend -P qa/bending_qa/run_bending_qa.py -- --out qa_out --video
```

Leave out `--video` for the report only. Without the V68 file:

```bash
blender -b --factory-startup -P qa/bending_qa/run_bending_qa.py -- --standin --out qa_out --video
```

Output: `report.md`, `report.json` (with per-frame values) and `water_stone_showcase.mp4`.
Exit code 0 = all pass, 1 = a check failed, 2 = could not run. The open `.blend` is never saved.

| Option | What it does |
|---|---|
| `--only W01 S04` | just these moves |
| `--engine BLENDER_EEVEE_NEXT` | render with EEVEE; needs a graphics card or display (not tested yet) |
| `--stills` | key-frame pictures instead of the whole reel |
| `--no-fx` | motion only, no preview water, ice or stone |
| `--garments Robe Hood` | names of the real robe meshes, if they are not found by name |
| `--gate-garment` | also fail when skin pokes through the real robe |

**Robe checks.** Hood, coat and tunic gaps are measured against simple shapes placed on the bones, so they work before
the fitted robe exists. When a robe mesh is in the file, the share of covered skin that pokes through it is reported
too. That is advisory unless `--gate-garment` is given, because the fit itself belongs to the Robe Fit work.

**Limits** are in `LIMITS` at the top of `qa_metrics.py`. Foot slide (20 mm) and ground penetration (5 mm) are the
project's requirements; the others are working values chosen for this package.

**Self-test.** Breaks the motion on purpose in 12 ways and checks that each one is caught:

```bash
blender -b --factory-startup -P qa/bending_qa/tests/test_checks.py
```

`sample_report/` holds the last run on the stand-in body.
