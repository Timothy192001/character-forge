# The bending library

Five realistic fighters and more than a hundred moves for them, ready for a three.js game.

![The five fighters: Stone, Earth, Water, Fire and Air](pictures/fighters.jpg)

- **Five fighters:** Stone and Earth (hooded, beige), Water (a hooded dark-blue robe), Fire and Air. Real cloth and leather surfaces, painted skin,
  eyes that catch the light.
- **Eight outfits each:** the robe, [battlegear](#battlegear-the-outfits-without-robes), [samurai armour](#samurai-armour), and [five more](#shirtless-and-four-more-outfits):
  shirtless warrior, monk gi, desert wanderer, soldier and royal robes. Every move plays on all of them.
- **[Skin tones, hairstyles, hair colours](#skin-tones-and-hair):** six tones, eight styles, eight colours, on any fighter in any outfit.
- **Gear to swap:** three kinds of gauntlets and four [accessories](#gauntlets-and-accessories), over any outfit.
- **Living faces:** they blink, breathe and look about, and show [focus, a shout, pain or a smirk](#faces) by name.
- **One skeleton:** all of them have the same 65 bones, and 13 more that only carry cloth (skirt, hem, sleeves, hood), so every fighter can play every move. A new fighter gets all the moves
  for free, a new move works on all fighters.
- **100 moves** in six files, 30 frames a second, twelve more each for Fire and Air (21 moves each in all), six for the double jump and thirteen extras. The full list with lengths and frames: [CLIPS.md](CLIPS.md).
- **One list for the game:** `animation-manifest.json` says for each move how long it is, on which frame the rock or the
  water starts, when it hits, when the next move may cut in, what it costs.

## Look at it

Double-click **Open Bending Library.command** in the main folder. Your browser opens a page with the fighters on top, the
moves on the left and a timeline below. Drag to turn, scroll to zoom, use the arrow keys to go frame by frame.

![Some of the moves](pictures/moves.jpg)

The twelve newer fire moves, five of them kicks:

![Twelve fire moves, six moments of each](pictures/fire_moves.jpg)

The twelve further moves of Air, four frames of each:

![Air: kicks, blades, wind tunnel, shield, updraft, glider, counter, hurricane](pictures/air_moves.jpg)

Walking, running, jumping, landing, the two basic punches and the parries were reworked for weight on 23 December 2026:

![Walk, sprint, take-off, landing, cross and air parry, before and after](pictures/locomotion.jpg)

## Battlegear: the outfits without robes

![Battlegear for Earth and Stone, Water, Fire and Air](pictures/battlegear.jpg)

Close-fitting fighting clothes: a knitted shirt with panels, plates on shoulders and forearms, reinforced trousers with a cargo pocket over laced
mid-calf boots, a wound sash with a belt.

| | Colours |
| --- | --- |
| Earth and Stone (one outfit, fitted to both) | sandstone and slate, weathered stone plates |
| Water | deep navy and sea-steel |
| Fire | charcoal and crimson, ember-coloured edges |
| Air | storm-grey and ivory, gold edges |

![A move in each](pictures/battlegear_moves.jpg)

The files are `fighters/stone_battlegear.glb`, `earth_battlegear.glb` and so on, beside the robed ones. In the viewer, the buttons **Robe**,
**Battlegear** and **Samurai** switch. In your own game: `library.spawn('water', 'battlegear')`.

## Samurai armour

![Samurai armour for Earth and Stone, Water, Fire and Air](pictures/samurai.jpg)

A chest armour of laced plates with a solid upper breast plate, layered guards on the shoulders, plated forearms, plates hanging over the hips and
thighs, shin greaves over the boots, and a wound sash with a belt.

| | Colours |
| --- | --- |
| Earth and Stone (one design, fitted to both) | dark forged iron and earth-brown lacing |
| Water | blue steel and sea-blue lacing |
| Fire | black lacquer, crimson lacing, gold edges |
| Air | pale steel and ivory, golden cloth |

![A move in each](pictures/samurai_moves.jpg)

The files are `fighters/stone_samurai.glb` and so on. In your own game: `library.spawn('fire', 'samurai')`.

## Shirtless, and four more outfits

![The warrior outfit on all five, from in front and behind](pictures/shirtless.jpg)

**Shirtless warrior** (`warrior`): a bare, trained torso with its own skin picture (muscles, veins, pores), wide trousers with a sash and belt, and wrapped
forearms and shins. The two women wear a chest wrap.

![A move in each](pictures/shirtless_moves.jpg)

![Warrior, monk, wanderer, soldier and royal, each on all five fighters](pictures/outfits.jpg)

| | In the code | |
| --- | --- | --- |
| Shirtless warrior | `warrior` | bare torso, sash, wide trousers, forearm and shin wraps, an armband |
| Monk gi | `monk` | sleeveless crossed shirt, a long wrap skirt, layered belt, prayer beads |
| Desert wanderer | `wanderer` | weathered tunic, a scarf-like mantle around the shoulders, wrapped forearms, pouches |
| Soldier bender | `soldier` | armoured vest with pockets, short-sleeved combat shirt, cargo trousers with knee pads, boots |
| Royal robes | `royal` | patterned silk with ornate borders, structured shoulders, a wide sash and a pendant |

The colours are those of the element. The files are `fighters/fire_warrior.glb` and so on; in your own game: `library.spawn('fire', 'warrior')`. All gear below goes over them too.

## Skin tones and hair

![Six skin tones on one and the same file](pictures/skin_tones.jpg)

![The same faces from close up](pictures/skin_faces.jpg)

![Eight hairstyles from in front and behind](pictures/hairstyles.jpg)

![Hair in a hood and below a headband](pictures/hair_and_hoods.jpg)

```ts
await fighter.look({ skin: 'olive', hair: 'locs', hairColour: 'auburn' })   // what is left out stays the fighter's own
await fighter.look()                                                          // back to how the fighter was made
```

| | |
| --- | --- |
| `skin` | `fair`, `beige`, `olive`, `golden`, `brown`, `ebony` |
| `hair` | `shaved`, `buzz`, `crop`, `topknot`, `swept`, `braids`, `locs`, `ponytail` |
| `hairColour` | `black`, `espresso`, `chestnut`, `auburn`, `copper`, `blond`, `ash`, `white` |

It works at any time and in every outfit. A colour of your own is fine too: `hairColour: [90, 20, 120]`.

- **No extra fighter files.** A tone is worked out while drawing, from the fighter's one skin picture and two small ones in `skins/` (130 to 200 kB together for a fighter). Lips,
  palms and nails get their own shade; brows and stubble take the colour of the hair.
- **Hair is one file for each fighter**, `hair/fire_hair.glb` and so on (1.6 MB), fitted to that head and loaded when it is first needed. It hangs on the head bone. Long hair also follows the
  neck and shoulders, but does not swing by itself.
- **Hoods and headbands:** under a raised hood hair lies flat and what hangs free is hidden. Under a headband it is pressed down. `look()` and `wear()` see to that.
- **For a character designer:** `library.manifest.skins.tones`, `library.manifest.hair.styles` and `library.manifest.hair.colours` have the names to show and the colours for buttons.
  `library.manifest.outfits` lists the outfits.

In the viewer the outfit is called **Shirtless**, and the rows **Skin**, **Hair** and **Colour** are below the outfits.

## Gauntlets and accessories

![Gauntlets, masks, headbands, pauldrons and capes over the three outfits](pictures/gear.jpg)

| | Place | |
| --- | --- | --- |
| `forged` | arms | heavy forged gauntlets with plates on the hands and fingers |
| `kote` | arms | samurai kote: mail and splints, a plate on the back of the hand |
| `wraps` | arms | cloth wound around forearm and hand |
| `menpo` | face | war mask over the lower half of the face |
| `headband` | head | battle headband with a small plate, tied behind |
| `pauldrons` | shoulders | heavy shoulder plates |
| `cape` | back | shoulder cape; it swings with the bones of the robe |

One item for each place, in any mix, over any outfit, in the colours of the element. In the viewer they are the small buttons under the outfits; the address of
the page remembers the choice.

![The buttons for outfits, skin, hair, gauntlets and accessories in the viewer](pictures/viewer_gear.jpg)

In your own game:

```ts
await fighter.wear('forged', 'menpo', 'cape')     // exactly these; what was on before comes off
await fighter.wear()                              // nothing
```

It works at any time, in the middle of a move too. Gauntlets take the place of the outfit's own bracers, pauldrons of its shoulder guards; both come back when the gear
comes off. Each fighter has two files: `gear/fire_gear.glb` for robe, battlegear and samurai armour, `gear/fire_gear_more.glb` for the other
outfits. Only the one that is needed is loaded, once. Gear costs triangles on
top of the outfit: up to 6,500 an item, so a fighter in full gear can come to about 60,000.

## The realistic look

![Before on top, with the realistic look below](pictures/realistic_look.jpg)

The viewer, the editor and the playground draw every character with real surfaces and studio light:

- **Skin:** fine pores, uneven shine, and a soft, warm edge between light and shade. The skin tone stays as it is in the file.
- **Eyes:** wet and clear, with the lamps mirrored in them.
- **Cloth, leather, metal:** threads with a soft glow along the edges, waxed grain, brushed and hammered highlights.
- **Light:** a key light, a fill and two rim lights, which go around with the camera so that the outline can be seen from every side.
- **Loose cloth** (robes, sash ends, hoods, capes) ripples while the fighter moves, on top of the swing that is part of each move, and calms down when he stops.

All of it happens while drawing: the `.glb` files and the moves are unchanged. **The game does not show it yet.** For that, copy `runtime/src/realism.ts` and
`runtime/src/studio.ts` to it as well:

```ts
const look = new RealisticLook(fighter.root)                          // once, after spawn
await fighter.wear('cape'); look.refresh()                            // after a change of gear, skin or hair
fighter.update(dt); look.update(dt)                                   // every frame

const lights = new CharacterLights(renderer, scene, { place: 'outdoor' })   // or 'studio'; optional
lights.follow(fighter.root.position, camera)                          // every frame
```

## Faces

![Neutral, focus, shout, pain and smirk on all five fighters](pictures/faces.jpg)

Every fighter in every outfit can show five faces: **neutral**, **focus** (knitted brows, narrowed eyes, set jaw), **effort** (a shout with the jaw wide open),
**pain** (eyes pressed shut, teeth bared) and **smirk** (one corner of the mouth and one brow up). They are made for each person's own skull, so nobody turns
into someone else. Beside them the fighters blink at uneven times, breathe through nose and lips (faster after hard work) and move their eyes a little. Knuckles
stand out in a fist, tendons in a spread hand.

**To see them:** open the page above, press **Face** at the top right, then the buttons **Auto, Neutral, Focus, Shout, Pain, Smirk** on the left. The slider sets how
strong. On **Auto** the move chooses: set before a blow, a shout while it lands (a heavy one louder), pain after a hit.

**In a game** with `game/bending-library.ts`:

```ts
fighter.setExpression('effort', 0.8)                // a name and a strength from 0 to 1; it stays until the next one
fighter.setExpression('pain', 1, { hold: 0.4 })     // for 0.4 seconds, then what was there before
fighter.setExpression('auto')                       // the moves choose again, as they do from the start
fighter.face.blinking = false                       // also: breathing, gazing, hands; face.look(side, up), face.blink()
```

A game with a loader of its own (Elemental Bastions) copies the one file `game/expressions.ts`, which needs nothing else:

```ts
const face = new Expressions(model)                 // the loaded fighter
face.setExpression('effort', 0.8)
face.update(dt)                                     // every frame, after the animation
```

With the closed war mask (menpo) on, lips and jaw stay shut so that nothing comes through it: the library does that by itself, alone it is `face.masked = true`.

**In other engines** (Unity, Unreal, Godot, Blender) the faces are ordinary morph targets (blend shapes), on the meshes `Skin`, `Eyes`, `Mouth`, `Brows` and `Lashes`. Set
the same weight wherever a name appears. Each face has two halves: `effort` moves brows and lids, `effort_mouth` lips and jaw; the same for `focus`, `pain` and
`smirk`. Then there are `blink`, `breath`, `look_side`, `look_up` (these two from −1 to 1), `fist_l`, `fist_r`, `open_l` and `open_r`.

## Put it into Elemental Bastions

Double-click **Copy Bending Library to the Game.command** in the main folder. It finds the game's folder next to this one or
in Downloads (or asks you to drag it in), copies the files to `public/models/forge/` and lets the game check them. What lay
there before is kept in `_to_delete/`.

**The other outfits, gear, hairstyles and skin tones are not copied.** The game takes every fighter file in that folder for one more fighter of its element, and cannot choose
clothes yet; it could show armour in place of a robe by chance. First the game needs a way to choose (its Character Designer); everything it needs for that is in the manifest and in
`game/bending-library.ts` with `game/looks.ts`.

**The game has to be able to read that folder.** Its `main` can since December 2026. Nothing else has to be changed: each of the 100 moves carries the name of the
job it does in the game (`role`), and all 100 jobs are filled.

There is also `game/V68.glb`, for the version of the game that loads one file with everything in it: Stone with all moves, also
under the older names (`Bend_E02_StoneWall_v01` ...). It goes to `public/models/V68.glb`. Don't put it into the `forge`
folder as well, or the game would load every move twice.

## Use it in another three.js game

Copy `fighters/`, `gear/`, `hair/`, `skins/`, `packs/`, `animation-manifest.json`, and from `game/` the files `bending-library.ts`, `looks.ts` and `expressions.ts`:

```ts
import { BendingLibrary } from './bending-library.ts'

const library = await BendingLibrary.load('bending/')       // the folder with the manifest, fighters/ and packs/
const water = await library.spawn('water')
scene.add(water.root)
water.on.fx = (fx) => startEffect(fx.name, water.place(fx))  // your effects, on the right frame at the right place
water.on.hit = (box, first) => first && strike(water.place(box), box.radius, box.damage)
await water.cast('Water_Jet_Burst')                          // or by its job in the game: 'water.jet'

// every frame:
water.update(dt)
```

It takes care of the travel of a move, blends, stamina, cooldowns, cancel windows and combos. `tests/test_game.ts` shows all of it
in use.

## What is in the folder

| | |
| --- | --- |
| `fighters/` | `stone.glb`, `earth.glb`, `water.glb`, `fire.glb`, `air.glb`, the same names with `_battlegear`, `_samurai`, `_warrior`, `_monk`, `_wanderer`, `_soldier` and `_royal`, and `fighters.json` with their sizes and parts |
| `hair/` | the hairstyles, one file for each fighter, and `hair.json` |
| `skins/` | two small pictures for each fighter that say where skin, lips, nails and painted hair are, and `skins.json` with the tones |
| `gear/` | gauntlets and accessories, two files for each fighter, and `gear.json` with their sizes |
| `packs/` | the moves without a body: `locomotion`, `defence`, `earth_stone`, `water_ice`, `fire_bending`, `air_bending`, `extras`, `acrobatics` |
| `animation-manifest.json` | the list for the game |
| `CLIPS.md` | the same list, to read |
| `game/` | `bending-library.ts` (the loader above), `looks.ts` (skin tones and hair), `expressions.ts` (the faces) and `V68.glb` (all in one file) |
| `viewer/` | the page that shows it all |
| `source/` | the programs that make everything |
| `tests/` | the checks |
| `CREDITS.md` | what comes from others (all of it free for any use, CC0) |

## The manifest

Frames count from 1, so time in seconds = (frame − 1) / 30. Windows are `[first frame, last frame]`. Places are `[left, up,
forward]` in metres, seen from the fighter.

| Field | Meaning |
| --- | --- |
| `file`, `pack` | where the move is |
| `role` | its job in Elemental Bastions, for example `earth.wall` |
| `title` | its name to show |
| `frames`, `fps`, `duration` | length in frames, frames a second, seconds |
| `loop` | whether it goes round and round |
| `root_motion` | how far the move carries the fighter: `left`, `up`, `forward`, `yaw_deg` |
| `speed` | walks and runs stay on the spot in the file; this is how fast to move them, in metres a second |
| `fx` | effects: `name`, `frame`, `time`, the `bone` they come from and the `position`. Entries with `cue: true` use the words the game knows for small effects (`dust`, `flame left hand`, `shake` ...) |
| `hit`, `hitboxes` | when it can hit, and where: the bone or place, how large, how much damage and push |
| `cancel` | from here on another move may cut in |
| `combo`, `combo_clip` | when a second press counts, and the move it leads to |
| `windows` | others, for example `immune` in a dodge |
| `stamina`, `cooldown` | price (of 100) and seconds until it can be used again |
| `start_pose`, `end_pose`, `blend_in` | what it starts from and ends in, and how long to blend |
| `contacts` | the frames in which each foot stands |
| `rides` | the fighter stands on something that moves along (a slab, a wave) |
| `aliases` | names the older version of the game uses |

`extra_clips` holds the moves beside the 100. Twelve belong to Air and lie in `packs/air_bending.glb`: five kicks (`Air_Crescent_Kick`,
`Air_Butterfly_Kick`, `Air_Tornado_Sweep_Kick`, `Air_Flying_Double_Kick`, `Air_Back_Snap_Kick`), `Air_Blade_Volley`, `Air_Wind_Tunnel`,
`Air_Cyclone_Shield`, `Air_Updraft_Launch`, `Air_Glider_Hover` (a loop), `Air_Spiral_Counter` and `Air_Hurricane_Finisher`.
Twelve more are Fire's and lie in `packs/fire_bending.glb`: `Fire_Roundhouse_Kick`, `Fire_Spinning_Heel_Kick`,
`Fire_Axe_Kick`, `Fire_Tornado_Kick`, `Fire_Low_Sweep_Kick`, `Fire_Wall`, `Fire_Whip_Lash`, `Fire_Shield_Disperse`, `Fire_Combustion_Blast`,
`Fire_Lightning_Charged`, `Fire_Jet_Hover` and `Fire_Combo_Barrage`. Thirteen lie in
`packs/extras.glb`: four parries, a rising water column, both halves of Tidal Rush in one, the
pose before a match (`Match_Intro`), the way out of the ice straight into a dash (`Break_Free_Dash`), a flying kick
(`Stone_Aerial_Kick`), a water spout (`Water_Spout`), and the first versions of three moves that the older game asks for.
They have no `role`: the game plays them only when its code asks for them by name.
The six moves of the double jump below are in `extra_clips` too, in a pack of their own.

## Double jump and ground pound

![The four flips without robes, moment by moment](pictures/flips.jpg)

The hips lead, the back bends into the turn and out of it again, the knees stay soft (never locked, one leg ahead of the other), and the eyes find the
floor before the feet do.

![Front flip, back flip, side flips to the left and right, and the ground pound](pictures/acrobatics.jpg)

`packs/acrobatics.glb`, for every fighter. What the game does with them:

1. **Jump pressed again in the air:** play `DoubleJump_FrontFlip` (no direction, or forward), `DoubleJump_BackFlip`,
   `DoubleJump_SideFlip_Left` or `DoubleJump_SideFlip_Right`. They begin in the pose of `Jump_Apex`. The feet touch on the frame of `land`, and the move
   ends in the guard. A flip is made for a fighter whose feet are 1.2 m up; from another height, stretch or shorten the time up to `land`.
2. **Attack pressed during the flip** (inside `combo`): play `GroundPound_Drop`. He finishes the turn, hangs for a moment (`gather`, where the
   element collects at the right fist) and dives (`plunge`). If the ground is further away, keep its last frame until it comes.
3. **About 0.3 m before the ground:** play `GroundPound_Impact`. The feet touch on frame 4, the fist hits on **frame 8** (`impact`): that is the
   moment for the shockwave, at the fist (`bone: hand_r`).

The height is part of the files, on the bone `root` (`root_motion.up` says how much). A game that moves the fighter up and down by itself has to leave
that out, or the height counts twice.

## What is checked

`python3 bending/tests/run_all.py` runs everything (about an hour on four cores; `--quick` leaves out the slow part). It measures every frame of
every move on every fighter in every outfit, and every piece of gear over every outfit, on the finished files (for cloth, every 3rd frame, with gear every 6th):

| | Limit |
| --- | --- |
| A standing foot slides | at most 20 mm |
| A foot goes under the floor | at most 5 mm |
| The hem of a robe in the deepest stances | at most 60 mm into the floor (a cloth would lie on the ground there) |
| An arm goes into the body | not at all (3 mm of measuring blur) |
| Inner clothes or skin showing through the robe | goal 10 mm, never more than 25 mm (battlegear keeps the goal in all 715 runs, robes in 712, worst 12.5 mm; samurai armour in 683 of 715, worst 14.7 mm, where trousers show between the thigh plates in deep kicks; the shirtless warrior keeps the goal everywhere, the other new outfits stay at 16 mm or less, mostly at a raised armhole; gauntlets and accessories: worst 22.6 mm, a sleeve under a shoulder guard). Cloth of nearly the same colour is not counted: Earth's, Stone's and Water's trousers can still cross their coats in wide steps and kicks (up to 73 mm). With every colour counted, battlegear stays at 14 mm or less and the armour under 42 mm |
| The face | never covered by hood, collar, hair, headband or cape; shoulder guards count from the front only |
| Hairstyles | eyes and brows always free, no hair in the face, at most 3 mm out of a hood or headband, long hair at most 15 mm into neck or shoulders (worst 13 mm, for a moment, when Water ducks) |
| Faces | shut lids leave no gap, closed lips show no teeth, nothing comes through a cheek, in every file |
| Loops | end where they begin, no snap |
| Files | no error in the official glTF check, open in three.js and in Blender |

The last results are in [source/qa/report.md](source/qa/report.md).

## Change something

Ask Claude; these are the ways in:

- **A move:** `source/moves/*.py`, one short function each. `source/moves/GUIDE.md` explains how they are written.
  `python3 bending/source/clips.py show Fire_Fireball` draws it, `... check` measures it, `... build` writes the packs and the manifest.
- **A fighter:** `source/fighters/recipes.json` (body, face, skin, hair, clothes, colours), then
  `python3 bending/source/fighters/build_fighters.py water` and `python3 bending/source/fighters/settle.py water`. The second one plays
  every move and sets trousers and sleeves back where they would come out through the coat; what lies deep under it gets the coat's cloth.
- **A face:** the table `SHAPES` in `source/fighters/faces.py`, then `build_fighters.py` for everyone. When a move shows which face: `FACES` in `game/bending-library.ts`.
- **Battlegear:** `source/fighters/battlegear.json`, then `python3 bending/source/fighters/build_fighters.py battlegear`. It needs no `settle.py`.
- **Shirtless, monk, wanderer, soldier, royal:** `source/fighters/warrior.json` and so on, then `build_fighters.py warrior`. Monk, wanderer and royal have a skirt and need
  `settle.py fire_monk ...` after it.
- **Hairstyles:** `source/fighters/hair_styles.py`, then `python3 bending/source/fighters/build_hair.py`.
- **Skin tones:** `source/fighters/looks.py` has the colours; run it afterwards.
- **Samurai armour:** `source/fighters/samurai.json`, then the same with `samurai`.
- **Gauntlets and accessories:** `source/fighters/garments_armour.py`, then `python3 bending/source/fighters/build_gear.py fire`. It fits them over the
  outfits that were built last, so run it after changing an outfit.
- **The all-in-one file:** `python3 bending/source/game_file.py`, after either of them.

Needs Python 3 with numpy and Pillow, a C compiler for the cloth, and Node (`npm install` once) for the page and the checks.

## Good to know

- V68's own file and the video of 16 December were not at hand when this was made. Stone is a new body on V68's exact
  skeleton, dressed after the descriptions of V68 in this project. The moves follow the written list, the earlier moves in
  `animations/` and the game's own timing table, not the video frame by frame.
- **Robes, sleeves and hoods swing** a moment behind the body and settle after it stops. That swing is worked out beforehand and is
  part of each move, so it costs the game nothing. A program that plays the files as they are shows it (the page above,
  `bending-library.ts`, `V68.glb`). The folder reader on the game's branch copies only the 23 body bones it knows: there the
  moves have their new weight, but the cloth goes stiffly with the body as before.
- **How lively a move is** can be measured: `python3 bending/source/qa/lifelike.py` prints wind-up, twist between hips and
  shoulders, travel of the weight and stillness; with `--old <folder>` it compares two versions.
- **How the body carries itself** can be measured as well: `python3 bending/source/qa/bodywork.py` prints lean, turn of hips and shoulders, arm swing and
  steadiness of the head for the walks and runs, breath and shift of weight for the stances, and dip, knees and trunk for the jump and the landing.
- **How hard a move lands** can be measured too: `python3 bending/source/qa/blows.py` prints for every Earth, Stone, Water and Ice blow whether
  the power runs from the hips to the hand, how long the hand stands in the target, and how much the standing foot slips.
- In Blender (File > Import > glTF) a fighter stands upright on Z and looks along −Y, like V68. Each move arrives as an action
  with its name (Blender adds `_Armature` behind it). Set the scene to 30 frames a second first.
- Rocks, water, fire and wind are the game's part. The moves say where and when.
