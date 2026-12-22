# Athlete V68 look-dev kit (Blender 4.3.2)

Gives the V68 character realistic skin, eyes, brows, lashes and hair, a weathered near-black robe with leather strap and
forearm wraps, film-style lighting, and one command that renders turnaround and portrait videos.

Previews of the kit on its **test body** (not V68 itself); more in `previews/`:

| Studio portrait | Close-up | Low sun | Cloth and leather |
|---|---|---|---|
| ![Studio portrait](previews/portrait_studio_cycles.jpg) | ![Close-up of the eyes](previews/eyes_studio_cycles.jpg) | ![Full figure outdoors](previews/turnaround_outdoor_cycles_front.jpg) | ![Weave, hem, strap and wraps](previews/robe_details.jpg) |

## Quick start

**In Blender**

1. Open the V68 file and use *File > Save As* to make a copy.
2. In the Text Editor open `lookdev/apply_all.py` and press **Run**. That puts the whole look on (about half a minute).
3. Open `lookdev/lighting_turntable.py` and press **Run**. That adds the lights and camera. Press **F12** to render.

**From the Mac Terminal** (makes the videos; your V68 file is only read, never saved over)

First let the kit check itself on V68. It says `ok` or `FAIL` for every point and ends with a total:

```bash
/Applications/Blender.app/Contents/MacOS/Blender -b -P lookdev/validate.py -- --file ~/path/to/V68.blend
```

Then a fast look at the pictures:

```bash
/Applications/Blender.app/Contents/MacOS/Blender -b ~/path/to/V68.blend -P lookdev/lighting_turntable.py -- --stills --quality draft --light studio,outdoor --out renders
```

Then the videos:

```bash
/Applications/Blender.app/Contents/MacOS/Blender -b ~/path/to/V68.blend -P lookdev/lighting_turntable.py -- --out renders
```

## What you get

- **Skin**: real-size pores, fine lines and creases, uneven colour, beard shadow. Light glows softly through ears, nose and lips.
- **Eyes**: a clear cornea over a deep iris, fine veins, wet lid rims and a tear line. The lids get a real rounded edge, close
  over the eye in a blink, and the lashes swing down with them.
- **Hair**: lashes, brows, stubble and cheek down are single hairs that follow every expression.
- **Robe**: cloth woven from separate yarns, rolled hems with hand stitches, frayed ends, lint, dust that builds up toward the
  ground, a saddle-stitched strap with a brass buckle, and gauze wraps on the forearms.
- **Light**: a dark studio with soft key light and two rims, or a low sun on a dusty plain. The camera frames face and figure
  by itself, in four picture shapes.

## Options (after the `--`)

**Look** (for `apply_all.py` and `lighting_turntable.py`)

| Option | Choices | What it does |
|---|---|---|
| `--tone` | `fair light tan olive brown deep` | skin tone |
| `--stubble` | 0 to 1 | beard; 0 is a clean shave |
| `--albedo`, `--skin-normal` | a picture file | painted skin textures on V68's own UVs |
| `--iris` | `brown hazel amber green blue grey` | eye colour |
| `--hair` | `strands cards none` | real strands, or flat strips (`cards`) that are lighter and can be exported |
| `--hair-colour`, `--hair-length` | `black dark_brown brown auburn blond grey`; metres | |
| `--fuzz` | 0 to 1 | pale down on the cheeks |
| `--dust`, `--wear` | 0 to 2 | how travelled the robe looks |
| `--no-strap`, `--no-wraps`, `--no-edges`, `--belt` | | leave out added gear, or hems and frayed threads |

**Pictures and videos** (for `lighting_turntable.py`)

| Option | Choices | What it does |
|---|---|---|
| `--light` | `studio`, `outdoor`, or both with a comma | which set |
| `--engine` | `cycles`, `eevee` | best quality, or fast |
| `--quality` | `draft`, `good`, `final` | picture size, samples and video length |
| `--format` | `4x5`, `16x9`, `9x16`, `1x1` | picture shape |
| `--shots` | `turnaround`, `portrait`, `eyes` | which clips |
| `--stills`, `--views` | e.g. `--views front,back` or degrees | single pictures instead of video |
| `--action`, `--frame`, `--play` | an action name | which pose to hold; `--play` lets it move |
| `--exposure` | e.g. `0.5` or `-0.5` | brighter or darker |
| `--no-grade` | | leave out the film finish (glow, vignette, grain) |
| `--resume` | | carry on after an interrupted render |
| `--size`, `--samples`, `--seconds`, `--device` | | fine control |

## Files

| File | Job |
|---|---|
| `skin_shader.py` | skin material |
| `eyes_hair.py` | eyes, eyelids, tear line, lashes, brows, stubble, hair |
| `robe_materials.py` | robe cloth, leather, hems, strap, belt, wraps |
| `lighting_turntable.py` | both light sets, cameras, stills and MP4 |
| `apply_all.py` | the whole look at once; `--save NEW.blend`, `--revert` |
| `validate.py` | all automatic checks |
| `common.py`, `face_geometry.py` | helpers; keep them in the folder, there is nothing to run in them |
| `standin.py`, `test_lookdev.py` | test body, and the character part of the checks |

Each of the first three also runs alone, to try one part.

## What is protected

- The shape, UVs, weights, shape keys, bones and actions are fingerprinted before and after. If anything changed, the script
  stops and does not save.
- Original materials stay on the mesh; the kit only covers them. `apply_all.py -- --revert` takes everything off again.
- If the eyeballs are part of the Body mesh, those faces get their own (invisible) material slot. Revert undoes that too.
- The robe mesh gets extra data layers, all called `LDK_...`. Revert removes them.
- Your own camera, world, render settings and compositor come back with revert.
- Everything new is named `LDK_...` and sits in the collection `LDK_LookDev`. Hidden parts (Crop, Jersey, Shorts, LODs) are left alone.

## How it finds things on V68

- **Rig**: the armature with the V68 bone names. **Body**: the mesh called `Body` (or `--body NAME`).
- **Eyes**: any round piece of mesh at the eye landmarks, inside Body or separate. If there is none, eyes are sized from the lids.
- **Robe**: recognised by `S1Fit...` material names and the `S1Part` numbers. Other names work if they contain words such as
  robe, coat, tunic, boot, belt or leather.
- **Expressions**: new parts copy the Body's shape keys through drivers, so blink, brow, gaze and jaw keep working.

## Limits

- Everything here was checked on the test body, which is not V68. Run `validate.py --file` on V68 before a long render.
- These are Blender materials. They do not carry over to a `.glb` for the game; that needs a texture bake first.
- The look adds about half a million triangles and 42,000 hairs. It is made for renders, not for the game.
  `--hair cards --no-edges --stubble 0 --fuzz 0` brings that down to about 300,000 triangles, still too heavy for a game character.
- The kit does not change how the robe fits. If skin pokes through the cloth, it will still poke through.

## Checks

```bash
blender -b -P lookdev/validate.py
```

Runs about 400 checks on the test body: every shader link and value, no outdated Blender names, expressions, undo, light,
framing, pictures from both engines and finished MP4s. It takes 10 to 25 minutes on a small computer without a graphics card.
Add `--jobs 3` to run three groups at a time, `--list` to see the groups, or a group name to run only that one.
`SKIPPED` means this computer cannot run that check; it is never counted as passed.
