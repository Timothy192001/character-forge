# Athlete V68 look-dev kit (Blender 4.3.2)

Gives the V68 character realistic skin, eyes, brows, lashes and hair, a weathered near-black robe with leather strap and
forearm wraps, film-style lighting, and one command that renders turnaround and portrait videos.

Previews of the kit on its **test body** (not V68 itself): `previews/`.

## Quick start

**In Blender**

1. Open the V68 file and use *File > Save As* to make a copy.
2. In the Text Editor open `lookdev/apply_all.py` and press **Run**. That puts the whole look on.
3. Open `lookdev/lighting_turntable.py` and press **Run**. That adds the lights and camera. Press **F12** to render.

**From the Mac Terminal** (makes the videos; your V68 file is only read, never saved over)

```bash
/Applications/Blender.app/Contents/MacOS/Blender -b ~/path/to/V68.blend -P lookdev/lighting_turntable.py -- --out renders
```

Start with a fast check of the pictures before a long video render:

```bash
/Applications/Blender.app/Contents/MacOS/Blender -b ~/path/to/V68.blend -P lookdev/lighting_turntable.py -- --stills --quality draft --light studio,outdoor --out renders
```

## Options (after the `--`)

| Option | Choices | What it does |
|---|---|---|
| `--light` | `studio`, `outdoor`, or both with a comma | key + fill + double rim studio, or low sun on a dusty plain |
| `--engine` | `cycles`, `eevee` | best quality, or fast |
| `--quality` | `draft`, `good`, `final` | picture size, samples and video length |
| `--shots` | `turnaround`, `portrait`, `eyes` | which clips |
| `--stills` | | single pictures instead of video |
| `--action`, `--frame`, `--play` | an action name | which pose to hold; `--play` lets it move |
| `--resume` | | carry on after an interrupted render |
| `--tone` | `fair light tan olive brown deep` | skin tone |
| `--stubble` | 0 to 1 | beard shadow |
| `--albedo`, `--skin-normal` | a picture file | painted skin textures on V68's own UVs |
| `--iris` | `brown hazel amber green blue grey` | eye colour |
| `--hair`, `--hair-colour` | `strands cards none`; `black dark_brown brown auburn blond grey` | real strands for renders, cards for games |
| `--dust`, `--wear` | 0 to 2 | how travelled the robe looks |
| `--no-strap`, `--no-wraps`, `--belt` | | leave out added gear |

## Files

| File | Job |
|---|---|
| `skin_shader.py` | skin material |
| `eyes_hair.py` | eyes, tear line, lashes, brows, hair |
| `robe_materials.py` | robe cloth, leather, strap, belt, wraps |
| `lighting_turntable.py` | both light rigs, cameras, stills and MP4 |
| `apply_all.py` | everything at once; `--save NEW.blend`, `--revert` |
| `common.py` | finds the rig, body, robe and face landmarks; undo; safety check |
| `standin.py`, `test_lookdev.py` | test body and automatic tests |

Each of the first three also runs alone, to try one part.

## What is protected

- The shape, UVs, weights, shape keys, bones and actions are fingerprinted before and after. If anything changed, the script
  stops and does not save.
- Original materials stay on the mesh; the kit only covers them. `apply_all.py -- --revert` takes everything off again.
- If the eyeballs are part of the Body mesh, those faces get their own (invisible) material slot. Revert undoes that too.
- The robe mesh gets two extra data layers, `LDK_weave` and `LDK_wear`. Revert removes them.
- Everything new is named `LDK_...` and sits in the collection `LDK_LookDev`. Hidden parts (Crop, Jersey, Shorts, LODs) are left alone.

## How it finds things on V68

- **Rig**: the armature with the V68 bone names. **Body**: the mesh called `Body` (or `--body NAME`).
- **Eyes**: any round piece of mesh at the eye landmarks, inside Body or separate. If there is none, eyes are sized from the lids.
- **Robe**: recognised by `S1Fit...` material names and the `S1Part` numbers. Other names work if they contain words such as
  robe, coat, tunic, boot, belt or leather.
- **Blink, brow and gaze**: new parts copy the Body's shape keys through drivers, so expressions keep working.

## Limits

- These are Blender materials. They do not carry over to a `.glb` for the game; that needs a texture bake first.
- The kit does not change how the robe fits. If skin pokes through the cloth, it will still poke through.
- Hair strands are for renders. Use `--hair cards` for anything that will be exported.

## Tests

```bash
blender -b -P lookdev/test_lookdev.py -- merged separate noeyes nohood
```
