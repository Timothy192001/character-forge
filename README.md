# Character Forge

Make realistic, fully animated game characters from a simple recipe, and drop them into any
three.js browser game with movement and sword combat already working.

Built from everything learned making the Fire Samurai in Elemental Bastions: the same skeleton,
body, hands, face, hair, armour, muscle work, animations and movement feel.

## Make a character in the editor

Double-click **Open Editor.command** (keep its window open while you work; close it to stop).
Your browser opens the editor:

- **Left:** pick a character, or press *New character from this one*. Change armour colours,
  emblem, muscle (arms, shoulders, chest, legs, neck), waist, height, hair, beard, skin, neck
  guard and fighting style.
- **Right:** the character in 3D. Drag to turn, scroll to zoom, or use Front / Side / Back / Face.
  Pick an animation (stance, walk, run, sprint, sword combos, block, kicks, flight, roll…) and
  switch on Turntable to spin it.
- **Auto preview:** settings that need a real build (style, face, hair, MakeHuman sliders...) are
  built in the background into a temporary preview, about 1 to 2 seconds for realistic bodies and
  about 6 for samurai. Nothing is saved until you press Save or Build. Untick *Auto preview* to turn it off.
- **Colours, muscle, waist and height change straight away.** Settings marked *build* (emblem,
  hair style, beard, skin, neck guard, fighting style) show after you press **Build character**
  (about 5 to 10 seconds), which saves the recipe and makes the real model.
- The bar at the bottom tells you if there are unsaved changes or things that need a build.
  Cmd+S saves.

Everything the editor makes is a normal recipe in `recipes/` and a model in `characters/`.

## Make a character by hand

1. Copy a recipe in `recipes/` (for example `fire_samurai.json`) and rename it.
2. Change what you want (see below). Give it a new `id`.
3. Double-click **Build Characters.command**. Your character appears in `characters/`:
   `<id>.glb` (the model), `<id>.json` (its settings) and `<id>.png` (a preview picture).

A build takes about 6 seconds per character.

### Recipe settings

| Setting | What it does |
| --- | --- |
| `name`, `id` | Display name, and the file name (lowercase, no spaces) |
| `outfit` | `samurai` (the armour builders) or `makehuman` (a realistic MakeHuman body in everyday clothes, see below) |
| `head` | Samurai only: `ubc` (the original face and topknot) or `makehuman` (a MakeHuman face and hair from the `makehuman` settings; see `recipes/ronin_hiro.json`) |
| `palette.lacquer` | Main armour plate colour |
| `palette.trim` | Metal edges, rivets and engraved emblems |
| `palette.cloth` | Belt, cloth panels, hair cord |
| `palette.fabric` | Sleeves and leggings under the armour |
| `palette.leather` | Straps, laces, boots |
| `emblem` | Engraving on the chest, back and shoulders: `flame`, `wave`, `mountain`, `wind` or `none` |
| `build.arms / shoulders / chest / legs / neck` | Muscle: 1.0 = the current Fire Samurai, 1.2 = bigger, 0.8 = leaner, 0 = no extra muscle |
| `build.waist` | 1.0 = slim athletic waist, 1.1 = thicker, 0.9 = slimmer |
| `hair.style` | `topknot`, `long`, `buns`, `parted` or `buzzed` |
| `hair.color`, `hair.beard` | Hair colour (hex) and a beard (true / false) |
| `body` | `male` or `female` (face, eyes, brows, skin). For a female build, lower `build` (e.g. arms 0.45, shoulders 0.35, waist 0.9) and `height` (about 1.72); see `recipes/crimson_onna_musha.json` |
| `skin` | `light` or `dark` |
| `collar` | Standing neck guard (true / false) |
| `helmet` | `none` or `kabuto` (helmet shaped from the character's own head; face stays open; hair is removed under it) |
| `crest` | Kabuto crest: `crescent` (gold horns), `emblem` (clan disc) or `none` |
| `mask` | `none` or `menpo` (half mask over nose, cheeks and chin, cast from the face; eyes stay visible) |
| `springs` | `true` (default): long hair and ponytails swing with motion |
| `height` | Metres (the model is scaled in the game) |
| `quality` | `full` (default) or `phone` (smaller textures, smaller download) |
| `compress` | `true` (default: WebP textures, packed normals, coordinates and bone data) or `false` |
| `fighting_style` | `fire`, `water`, `earth` or `air`: the sword combo, its animations and how the character flies |

Colours are hex codes like `#700e12`. Any setting you leave out uses the Fire Samurai's value.

### Realistic people (`"outfit": "makehuman"`)

Built from MakeHuman's free (CC0) body: real anatomy, any age, build or ethnicity, with clothes,
shoes, hair, eyes and eyebrows. Settings live under `makehuman` (sliders 0 to 1, 0.5 = average):
`gender` (0 female, 1 male), `age`, `muscle`, `weight`, `height`, `proportions`, `cupsize`; `skin`
(e.g. `young_asian_male`, `middleage_african_female`; empty = automatic), `hair` (short01-04, bob01-02,
long01, ponytail01, braid01, afro01, none), `hair_color` (optional), `top` (male_casualsuit01-06,
male_worksuit01, male_elegantsuit01, female_casualsuit01-02, female_sportsuit01,
female_elegantsuit01, none), `shoes` (shoes01-06, none), `eye_color`, `eyebrows` (eyebrow001-012).
See `recipes/kenji_civilian.json` and `recipes/maya_runner.json`. These characters keep their own
proportions; the movement code plays the animations' rotations on them automatically. About 2 MB each.

## Try them out

Double-click **Play Demo.command**. The first time it installs its parts (about a minute), then
opens the playground in your browser: pick a character, run around the hills, and fight the others.

Controls: W A S D move, Shift sprint, Space jump (twice = flip, hold in the air = fly), C dodge,
left click / J attack (tap 4 times for the full combo), right click / K block (press just before
a hit lands to parry). Phones get a touch stick and buttons.

## Use them in a new game

Copy two things into the new game (a Vite + TypeScript + three.js project):

- `runtime/src/` (the movement code) → for example `src/forge/`
- the character files you want from `characters/` (`<id>.glb`, `<id>.json` and `animations.glb`)
  → the game's `public/characters/`

Then:

```ts
import { loadCharacter, CharacterController, PlayerInput, ThirdPersonCamera } from './forge/index.ts'

const hero = await loadCharacter('./characters/fire_samurai.json')
scene.add(hero.root)
const ctl = new CharacterController(hero, { groundAt: (x, z) => 0 })   // your terrain height here
const input = new PlayerInput(renderer.domElement)
const cam = new ThirdPersonCamera(camera)

// every frame:
cam.look(input.takeLook())
ctl.update(dt, input.read(), cam.yaw)
cam.follow(dt, ctl.x, ctl.y, ctl.z, ctl.move.y)
if (ctl.events.swingConnected >= 0) { /* deal damage with ctl.events.hit */ }
```

**Distant characters:** `loadCharacter(url, { lod: true })` also loads the light version
(about a quarter of the triangles); call `updateDetail(character, camera)` each frame and it swaps
automatically past about 22 m. **Downloads are small:** models are compressed (meshopt + WebP),
about 2 MB per samurai, 1 MB per realistic body, 0.2 to 0.7 MB for the far versions, and the shared
animations.glb is 3 MB. The loader handles the decompression.

**Motion that flows:** characters lean into speeding up and into turns, breathe while standing,
and long hair swings with spring physics. This is all automatic; no setup needed.

**A squad from one character:** `new Customizer(soldier).apply(randomVariant(soldier.meta.recipe, seed))`
gives each soldier a slightly different build, height, hair and armour shade, with no extra download.
`apply({ palette: { lacquer: '#16305e' } })` recolours (e.g. team colours); soldiers in the same
colours share textures.

Bots use the same controller: build a `ControlInput` from your AI instead of `PlayerInput`.
`ctl.takeHit(dirX, dirZ, knockback)` handles block, parry and the hit reaction;
`ctl.strike('Kata_Punch')` plays a karate strike (for magic / bending moves).
`demo/main.ts` is a complete small example.

## The bending library: five fighters, 100 moves

`bending/` holds five realistic fighters (Stone in the hooded robe, Earth, Water, Fire, Air) that share one skeleton, 100 moves
and 43 more beside them that work on all of them, and the list a game needs to use them (`animation-manifest.json`).

- **Three outfits each:** the robe, battlegear without a robe, and samurai armour; plus gauntlets, mask, headband, pauldrons and cape to put on over any of them.
- **Look at it:** double-click **Open Bending Library.command**.
- **Put it into Elemental Bastions:** double-click **Copy Bending Library to the Game.command**.
- **Read more:** [bending/README.md](bending/README.md), and the list of all moves in [bending/CLIPS.md](bending/CLIPS.md).

## What's inside

| Folder | Contents |
| --- | --- |
| `bending/` | The bending library: fighters, moves, manifest, viewer, the programs that make them, checks |
| `recipes/` | One file per character |
| `characters/` | Built characters (made by Build Characters) |
| `builder/` | The Python build steps: `forge.py` runs them in order (hands, arms, torso, head, face, legs, physique, merge, paint, compact) |
| `runtime/src/` | The game-side TypeScript: loader, animator, controller, rules (move / guard / combo), input, camera |
| `runtime/test/` | Automated test of the movement and combat (`npm test`) |
| `demo/` | The playground |
| `editor/` | The visual editor: page, live preview maths (`shape.ts` muscle, `paint.ts` colours), tests |
| `assets/` | Skeleton base, the 100+ motion-captured animations, the base face and hair pack |

Builders need Python 3 with numpy, pillow (and matplotlib for previews); Build Characters
installs them if missing. The game code needs Node (already on this Mac).

## Credits / licences

All third-party assets are CC0, including MakeHuman's body, targets, skins, hair and clothes (`assets/makehuman`, from the MakeHuman project and the MPFB add-on) (free for any use, no credit required): Quaternius Universal
Animation Library 1 + 2 and Universal Base Characters (`assets/UAL-License.txt`,
`assets/ubc/License_Standard.txt`). The bending library's own list is in `bending/CREDITS.md`. Everything else was written for this project.

## Limits (version 1)

- One clothing style: Japanese samurai armour (any colours, emblem, build, hair). Other styles
  (modern soldiers, fantasy) need new clothing builders.
- One male and one female face (from the base pack), not a face sculptor; same armour design for both.
- Muscle changes the armour's shape with it, but there is no separate shirtless body yet.
- The live preview is close to, not identical with, the real build (within a few mm); Build for the real thing.
