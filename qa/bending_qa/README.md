# Bending QA and showcase

Plays bending animations in Blender 4.3.2, measures the body and the robe on every frame, writes a report in plain
English and films the clips from several sides with the results on screen. It only reads your `.blend` file.

## The easy way (Mac)

Double-click `Run Bending QA.command`, drag the Athlete V68 `.blend` into the window and press Return. At the end the
report and the video open. Everything is in `qa/bending_qa/results/`.

## By hand

On the Mac, `blender` is `/Applications/Blender.app/Contents/MacOS/Blender`. Run from the project folder.

Test and film the Water & Stone clips (clips that are missing in the file are built in memory first):

```bash
blender -b Athlete_V68.blend -P qa/bending_qa/run_bending_qa.py -- --out qa_out --video
```

The same without the V68 file, on the test body:

```bash
blender -b --factory-startup -P qa/bending_qa/run_bending_qa.py -- --standin --out qa_out --video
```

Test any other animation on the rig, such as the Earth moves (without `--video` it takes seconds):

```bash
blender -b Athlete_V68.blend -P qa/bending_qa/run_bending_qa.py -- --match "Bend_E0*" --out qa_earth
```

It finds the planted feet from the motion itself. Checks that need notes from the animator, such as effect timing, are
left out.

**What you get** in the `--out` folder: `report.md` to read, `report.json` and `per_frame.csv` for other programs
(described in `REPORT_FORMAT.md`), and `water_stone_showcase.mp4`. Exit code 0 = everything passed, 1 = a check failed,
2 = it could not run.

`sample_report/` holds such a report: all twelve clips on the look-dev kit's test body in its stand-in hooded robe.

| Option | What it does |
|---|---|
| `--only W01 Dodge` | just these moves |
| `--layout quad` | which views share the screen: `reel` (front 3/4, side, back), `quad`, `six`, `detail` (with a hands close-up), `single` |
| `--views hero hands` | your own choice of `hero`, `front`, `side`, `back`, `top`, `hands` |
| `--slow` | every clip again at half speed |
| `--stills` | the key frames as pictures |
| `--save-rig Showcase.blend` | a copy with cameras, lights and markers: open it and press the space bar |
| `--no-fx` | without the preview water, ice and stone |
| `--samples 32 --denoise` | nicer pictures, slower |
| `--body Body --garments Robe Hood` | which meshes are the skin and the clothes; normally they are found by themselves |
| `--gate-garment` | also fail when skin pokes through the real robe |

## Two versions side by side

Left before, right now, in step, with both sets of numbers and what got better or worse. It writes `comparison.md`,
`comparison.json` and `comparison.mp4`. `--with` takes an older `.blend`, the name of other actions in the same file, or a
video:

```bash
blender -b New.blend -P qa/bending_qa/compare_bending.py -- --with Old.blend --out compare --video
```

```bash
blender -b New.blend -P qa/bending_qa/compare_bending.py -- --with "*_v01" --only W01 --sync JET_ON --video
```

```bash
blender -b New.blend -P qa/bending_qa/compare_bending.py -- --with recording.mp4 --start W01=3.2 S04=1:05.5 --video
```

`--sync` keeps an event in step instead of the first frame. `--start` says when each move begins in the video; `--turn 90`
turns a video that lies on its side.

## What is checked

Every limit is in `qa_limits.py`, with its meaning. Foot slide (20 mm) and ground penetration (5 mm) are the project's
requirements; the others are working values.

- **Robe.** Hood, coat and tunic gaps are measured to simple shapes on the bones, so they work before the fitted robe
  exists. When a real robe is in the file, the share of skin that pokes through it is reported too.
- **Arms and legs** must also stay clear of the real skin. Where the skin under the clothes was deleted, the report
  says "not measured".

## Several Blenders at once

Four Blenders can share the filming. With 4 cores that saves only about 15 %, so it is meant for bigger computers. Start
these four together, then the last one:

```bash
blender -b Athlete_V68.blend -P qa/bending_qa/run_bending_qa.py -- --frames-dir frames --share 1/4 &
blender -b Athlete_V68.blend -P qa/bending_qa/run_bending_qa.py -- --frames-dir frames --share 2/4 &
blender -b Athlete_V68.blend -P qa/bending_qa/run_bending_qa.py -- --frames-dir frames --share 3/4 &
blender -b Athlete_V68.blend -P qa/bending_qa/run_bending_qa.py -- --frames-dir frames --share 4/4 & wait
```

```bash
blender -b Athlete_V68.blend -P qa/bending_qa/run_bending_qa.py -- --frames-dir frames --compose-only --out qa_out
```

Options that change the picture (`--layout`, `--views`, `--samples`, `--no-fx`) must be the same in all of them. Frames that
are already in the folder and still up to date are not made again.

## Tests of the tests

One command checks the scripts, breaks good motion on purpose to see that every check notices, and makes small videos:

```bash
python3 qa/bending_qa/run_tests.py
```

It finds Blender by itself (or use `--blender PATH`). Without Blender it does what it can and says what it left out.

## Files

- `run_bending_qa.py`, `compare_bending.py`: the two programs. `run_tests.py`, `tests/`: their tests.
- `qa_limits.py`: the checks and limits. `qa_metrics.py`, `motion_quality.py`, `qa_skin.py`: the measuring.
  `qa_capture.py` plays the clip, `qa_report.py` writes the report, `qa_diff.py` compares two.
- `showcase.py`: the video. `qa_cameras.py` views, `qa_stage.py` studio and effects, `qa_hud.py` text and graphs,
  `qa_rigfile.py` the playable copy.
