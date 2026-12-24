# Character Forge — notes for Claude

Tim's reusable character kit, split out of Elemental Bastions (`~/Downloads/elemental-bastions`)
on 2026-12-06. Tim is not a coder: explain in plain English, work in testable steps, ask before big
design choices. Read `README.md` for the user-facing picture.

## How it fits together

- `builder/forge.py <recipe.json> [--preview]` sets `FORGE_RECIPE` and runs the steps (each a
  standalone script taking `<toolsdir> <in.glb> <out.glb>`): hands, arms, torso, head (UBC face,
  eyes, brows, base hair from `assets/ubc`), face (expression, skin, topknot hair cards; skips the
  topknot unless `hair.style == topknot`), legs, physique (muscle by bone + collar), merge, paint,
  compact. Every step reads options from `builder/recipe.py` (`R`); defaults = the Fire Samurai.
- `forge.py` without a recipe (also with an option it does not know, like `--help`) rebuilds EVERY recipe into `characters/`.
- `paint.py` recolours by material name (lacquer / gold+emblem -> trim / cloth / fabric / leather /
  hair) keeping each texture's shading. With the default palette it changes nothing, so
  `recipes/fire_samurai.json` reproduces Elemental Bastions' `public/models/rigged/Fire.glb` byte
  for byte. Keep it that way (check with `cmp`) when changing builders.
- Emblems: `arms.flame_path` dispatches on `R['emblem']` (flame / wave / mountain / wind / none);
  torso.py imports it.
- Material names keep the `fire_` prefix (internal; the runtime and paint rely on substrings).
- Runtime (`runtime/src`): `character.ts` loads `<id>.json` -> model + shared `animations.glb`,
  scales to `height`; `animator.ts` is Elemental Bastions' `captain.ts` (CaptainAnimator), with
  element -> `FightingStyle`; `move.ts`, `guard.ts` are copied unchanged; `combo.ts` keyed by style;
  `controller.ts` is the glue (from game.ts's player update); `input.ts`, `camera.ts`.
- `npm test` runs `runtime/test/controller.test.ts` (node --experimental-transform-types; the code
  uses parameter properties, so plain strip-types won't do). `npm run check` = tsc.
- The Linux shell can't run Vite (esbuild in node_modules is darwin). To type-check there, copy
  runtime + demo + tsconfig to a scratch dir and symlink elemental-bastions/node_modules.
- The playground (`Play Demo.command` -> vite on port 47400) runs on Tim's Mac only.

## Editor (phase 2, 2026-12-06)

- `Open Editor.command` -> `npm run editor` (vite, 127.0.0.1:47400, /editor/). vite root is the
  project; `characters/` is the public dir (served at /), pages are /editor/ and /demo/ and fetch
  characters with `../<id>.json`.
- Server side is a vite plugin in `vite.config.ts`: GET /api/defaults (recipe.DEFAULT via python),
  GET /api/recipes, POST /api/recipe {recipe}, POST /api/build {id} (runs forge.py).
- Each built `<id>.json` carries the full `recipe` it was built from; the editor treats that as the
  baseline and previews edits relative to it: `editor/shape.ts` = physique.py (+ torso waist) as a
  ratio new/built per bone; `editor/paint.ts` = paint.py relative to the built colours (chroma
  match, so it works from any colour). The page gives each loaded model private geometry and
  CanvasTextures so shared GLTF data is never edited.
- Tests: `editor/test/editor.test.ts <dir>` compares the shape preview to a real build (needs
  fire_samurai.glb + test.glb/json built with very different settings in <dir>); the API was tested
  in node with a stub `vite` module (vite / rollup native parts are darwin-only here).
- Not verified in a real browser by Claude (the built-in browser can't reach a server Claude starts).

## Female body and MakeHuman (2026-12-06)

- Recipe `body: female` makes head.py use the UBC Superhero_Female head / skin / Hair_2 brows
  (topknot scalp = Hair_BuzzedFemale). Armour is the same builders; recipes/crimson_onna_musha.json
  shows the slimmer build values. Fire still byte-identical.
- Phase 3 (in progress): realistic MakeHuman bodies (CC0 assets). Tim is downloading
  `makehuman_system_assets_cc0.zip` and the MPFB 2.0.17 zip into this folder. `builder/makehuman.py`
  finds / unpacks them (assets/makehuman/), reads base.obj and .target(.gz) files and computes
  MakeHuman's macro blend (gender, age, muscle, weight, height, proportions; naming
  macrodetails/universal-<g>-<age>-<muscle>-<weight>, height/..., proportions/...). Verify the naming
  and units (MakeHuman is in decimetres) against the real files first.
- Next: fit the blended MakeHuman body onto our UAL skeleton (scale, re-pose arms to our bind,
  transfer skin weights from the UBC body that is already on this skeleton), use it as the body
  under the armour (and bare skin parts), then body / face sliders in the editor.

## Size and runtime variety (2026-12-06)

- `builder/optimize.py` (last step): drops unused textures, caps texture size (sword atlas 512, others
  1024, or 512 with recipe `quality: phone`), stores skin weights as normalized bytes. Fire 7.1 -> 5.6 MB,
  positions / joints identical, weights within 0.003, renders match. So Forge's Fire is no longer
  byte-identical to Elemental Bastions' Fire.glb: `optimize.py` applied to the game's file reproduces it
  exactly (that's the check now). Geometry (~3.6 MB) needs meshopt (gltfpack) to shrink further.
- `runtime/src/customize.ts`: Customizer(character, builtRecipe?, live?) applies a Look (palette, hair
  colour, build, height) using `shape.ts` / `paint.ts` (moved from editor/ into runtime/; editor files
  re-export). randomVariant(recipe, seed) for squads. The editor uses Customizer in live mode.

## MakeHuman bodies (2026-12-06, working)

- `assets/makehuman/system` = makehuman_system_assets_cc0 (skins, hair, clothes, eyes, brows, lashes);
  `assets/makehuman/mpfb` = MPFB 2.0.18 add-on unzipped (data/3dobjs/base.obj, data/targets/*.target.gz,
  data/rigs/standard/rig|weights.game_engine.json). The zip itself is in `_to_delete/`.
- `builder/mh_body.py` (recipe `outfit: makehuman`, settings in `makehuman`): base mesh + MPFB's exact macro
  target stack (ported from services/targetservice.py, using macro.json) -> joint centres from the joint-*
  helper groups -> our skeleton's BIND is moved to fit the body (joints on MakeHuman joints, its A-pose;
  rotations = minimal turn of each bone axis; unmapped/leaf bones carried with their parent; node TRS and
  IBMs rewritten) -> game_engine weights map 1:1 to our bone names (head->Head, Root dropped) -> proxies
  (.mhclo: 3 refs + weights + scaled offset; delete_verts hides body skin under clothes). Units: MH is
  decimetres, feet at joint-ground. Material names: mh_skin, mh_outfit, fire_hair, fire_eyes, fire_brows,
  fire_lashes. forge: mh_body -> paint -> optimize.
- Animations carry bone lengths (translation tracks on every bone), so MakeHuman rigs need rotation-only
  playback: meta `rig: makehuman`, `hipScale`, `builtHeight` (model shown at its own height).
  runtime/src/character.ts fitClips() drops non-root/pelvis position tracks and scales those two;
  arms_test.py does the same from the GLB's asset.extras (forge_rig, hipScale). Checked on Walk_Loop.
- First attempt (re-posing the mesh into our hanging-arm bind) crumpled the shoulders; don't go back.
- Next: MakeHuman heads / bodies under the samurai armour (armour builders assume the standard bind),
  live preview for MakeHuman sliders, meshopt compression, distant LODs.

## Compression, auto preview, MakeHuman faces (2026-12-06)

- optimize.py now also: drops unreferenced accessors AND buffer views (earlier steps left ~2 MB of replaced
  copies), normals -> int8 (byteStride 4, KHR_mesh_quantization), UVs in 0..1 -> uint16 normalized, JOINTS
  u16 -> u8, textures -> WebP (EXT_texture_webp, method 4; skipped with FORGE_FAST / forge --fast).
  Fire 7.1 -> 3.1 MB, MakeHuman ~1 MB; renders match. arms_test reads WebP textures via the extension.
- forge.py `--out DIR` (no index) and `--fast`. vite plugin POST /api/preview builds an unsaved recipe into
  characters/_preview (shares the build lock; 409 'busy'). Editor: build-only changes -> schedulePreview
  (700 ms debounce) -> loadModel('../_preview/<id>.json'); Build waits for a running preview.
- mh_body.py split: make(skel, mh, with_clothes) returns the fitted body (bind_mh, bind_std, parts...);
  build() writes it. mh_head.py (recipe head: makehuman, samurai only): make() without clothes, keeps the
  head/neck skin (Head+neck_01 weight > 0.45) + eyes, brows, lashes, hair, carries each point by
  sum_b w_b * bind_std_b * inv(bind_mh_b) into the standard pose; removes the helmet like head.py; crops
  the skin atlas to the head UVs; hands take the face tone. Replaces head.py + face.py in forge.

## Compression, LOD, helmets, materials, motion (2026-12-06)

- builder/pack.mjs (node + meshoptimizer 0.18, found in this folder's node_modules or ../elemental-bastions):
  `compress` = EXT_meshopt_compression (ATTRIBUTES / TRIANGLES; animation tracks merged into a few views,
  rotations with the QUATERNION filter at 16 bits = 0.005 deg); `lod` = MeshoptSimplifier per primitive
  (hair/brows/lashes/eyes kept at >= 60%). forge: optimize -> final (kept for previews) -> compress ->
  <id>.glb; optimize with FORGE_TEXLIMIT=256 -> lod -> compress -> <id>.lod.glb (meta.lod). --fast / no
  node: plain copy, no LOD. assets/animations.packed.glb is the packed animation file (rebuilt if older).
  Verified by decoding every accessor back (see verify scripts in the session; triangles may come back
  with their corners rotated, which is allowed). Python tools can't read packed files: use the final copy.
- runtime: GLTFLoader.setMeshoptDecoder everywhere; loadCharacter(url, { lod }) binds the far meshes to the
  same skeleton; setDetail / updateDetail.
- builder/helmet.py (after physique): kabuto shell from the measured skull radius field (72x24 directions)
  + 1.6 cm, rim / visor / shikoro (4 lames) / fukigaeshi / crest (crescent or emblem); menpo = lower-face
  skin smoothed and offset 5.5-9 mm. face_way() orients each surface (single-sided materials). Removes
  hair prims under the helmet.
- Materials: MakeHuman skin gets a generated detail normal map (high-pass of the skin + pores, scale 0.6)
  and KHR_materials_sheen; clothes and hair use their own _normal.png. Editor / demo: RoomEnvironment
  environment light.
- Motion: builder/springs.py adds spring_hair_1..3 (+ _end) under Head for hanging hair and reweights it;
  runtime/src/springs.ts (verlet + stiffness + gravity + head/neck/shoulder colliders) runs in
  CharacterAnimator after IK. Animator breathing (spine_02/03, clavicles; restored each frame via
  procBones). Controller leans the model into acceleration / turns (model.rotation x/z). arms_test.py
  poses bones the animations don't know by following their parent. Tests: runtime/test/motion.test.ts.

## Round 6: one finish for the whole set (2026-12-07)

- `builder/finish.py` runs after paint, before compact (samurai flow). Colours stay exact; only the surface changes: lacquer clear coat 0.72 / 0.12 everywhere, pigment roughness raised to 0.55 under the coat, relief normals made from each plate's own texture (scratches and chips sunk, gold raised, orange peel), gold relief, leather grain (colour, roughness, normal; tiling with factor / mean), finer weave on fabric, hand skin texture + sheen, nails light gloss, face pore normal x0.6.
- Unnamed material = the old sculpt's two sheathed swords: rebound 100% to pelvis (thigh weights bent them through the belly).
- Recipe `accent` (default None): enamel colour in the engraved emblems (arms.py `enamel()`, torso plates and medallion, gauntlets). Fire uses `#cf5a1e`.
- `arms_test.py` now multiplies texture by baseColorFactor (it showed tinted leather and skin as white).
- The Elemental Bastions game now uses `characters/fire_samurai.glb` as its `Fire.glb` (with a meshopt decoder in captain.ts). Checked in the running game: loads, no missing textures, moves, attacks, same render cost.

## Bending library (2026-12-22)

- `bending/` is self-contained: 5 fighters (`fighters/*.glb`), 100 clips + 12 more each for Fire and Air + 13 extras + 6 double-jump clips (`packs/*.glb`), `animation-manifest.json`,
  `CLIPS.md`, loader `game/bending-library.ts`, viewer (`npm run bending`), sources, tests. Plain guide: `bending/README.md`.
- **Rig:** the 65-bone UBC skeleton (`source/skeleton65.json`, `source/rig.py`: `BODY`) + 13 cloth bones (`DRAPE`: skirt, hem, sleeve, cuff, hood; `BONES` = both), files at size 1 (1.80 m), the `Armature` node scales each
  fighter. Files are glTF axes (+Y up, facing +Z); authoring is (own left, forward, up). Frame 1 = time 0.
- **Moves:** `source/moves/*.py` write key poses with `source/motion/clip.py` (read `source/moves/GUIDE.md` first); `source/motion/solver.py`
  turns them into motion (balance over the feet, flight, planted feet, arm clearance). numpy only, no Blender.
  `python3 bending/source/clips.py show|check|build`. `source/catalog.py` has names, packs, the game's roles and effect words.
- **More moves than the game's 100 roles:** `catalog.MORE` puts them in the pack of their element; the manifest lists them under `extra_clips` without a
  role (Fire and Air have 12 each, 2026-12-23). `moves/fire.py`: `fire()` = clip with leans and `life` .9, `leg()` aims a free leg in the world from turned, leaned hips.
- **Blows (2026-12-23):** Fire, Air and the flips are `Striker` clips (`source/motion/strike.py`): legs straight at the blow but never locked, shoulder over the chin.
  `source/qa/strikes.py --old <folder>` measures form (knee, hip lead, speed, landing) against an older build.
- **Life and cloth:** `source/motion/alive.py` adds wind-up, overshoot, breath and sway to every clip (`m.life`, `m.quiet`);
  `source/motion/drape.py` works out the swing of the cloth bones from the finished motion; `source/fighters/drape.py` hangs the garments
  on them when a fighter is built. The game's folder reader ignores unknown bones, so cloth only swings where the file's tracks are played.
  `source/qa/lifelike.py --old <folder>` compares two versions in numbers.
- **Weight and impact (2026-12-23):** `source/motion/impact.py` (`Grounded`: `impact`, `heave`) is used by `earth()`, `water()`, `Parry_Earth` and `Parry_Water` only, so that Fire, Air
  and the shared clips do not change when it is edited. `source/qa/blows.py --old <folder>` measures order, load, hold and slip of every blow. Builds are deterministic:
  after a change to one element, `cmp` the other packs with the old ones. `extras.glb` holds clips of all elements: on a merge conflict rebuild it, do not pick a side.
- **Carriage (2026-12-23):** idles and held guards breathe through `source/motion/breathing.py` (`breathe`, `settle`); walk, jog and sprint keep the head on its target with `steady()`
  in `moves/locomotion.py`. `source/qa/bodywork.py --old <folder>` measures lean, counter-swing, gaze, breath, take-off and landing; `test_motion.py` (`Carriage`) holds the limits.
  Do not change `Jump_Apex` or the height of `Jump_Start` in passing: the flips start from there (`cmp` `acrobatics.glb`).
- **Fighters:** `source/fighters/recipes.json` + `build_fighters.py [names]`: MakeHuman body carried onto the rig, own skin / hair / eyes,
  garments cut and draped by a small cloth solver (`garments_cloth.c`, compiled on first use). Limits: 45,000 triangles, 10 materials, 8 MB.
  It sews anew only when the recipe or the body changed: after editing `garments*.py` run `garments_sew.py [names]` first.
  Air alone has `collar_turns` (recipe: the undershirt's collar turns with the raised hood) and an entry in `settle.MORE` (room at thighs and armholes).
- **Double jump (2026-12-23):** `source/moves/acrobatics.py` -> `packs/acrobatics.glb` (`catalog.ACROBATICS`; packs beside the 100 are in `catalog.BESIDE`). Flips start from
  `Jump_Apex@1`; `whirling()` solves a flip several times and spreads the turn so that angular momentum stays the same (key only the body's shape and
  the first `tumble` and the one 5 frames after `land`; Tim wants the flips wide and fluid, no tight ball, with leaning backs and slightly bent knees that never lock: `test_motion.py` checks all of it; `soft_knees` / `billows` are set in `aloft()` only, so other clips stay byte-identical). `GroundPound_Drop` starts at `DoubleJump_FrontFlip@14`, `GroundPound_Impact` at the end of the drop (`LOW` = its root height there).
- **After changing bodies or clothes, in this order:** `source/envelope.py bending/fighters/*.glb` (outer shape the arms keep clear of),
  `source/clips.py build`, `source/fighters/settle.py` (gives covered trousers a `...Lining` of the
  coat's cloth, plays all clips, sets inner cloth back where it comes out; start it from freshly built fighters), `source/game_file.py`,
  `source/preview/pictures.py` (the guide's pictures), `tests/run_all.py`. `FORGE_BENDING=<folder>` points checks at another folder.
- **What `check_garments.py` leaves out:** patches of 10 mm or less (they print as 0.0) and layers of nearly the same colour. For Earth, Stone and
  Water no contrasting patch over 4 mm was found on any frame (2026-12-22). With colour ignored trousers do cross the coat (its "plain" number: up to 47 mm on Stone before the cloth bones, 60 mm since;
  moves over 40 mm: 8 before, 7 since, every 5th frame; 70 mm in `Air_Tornado_Sweep_Kick`). `drape.room` keeps it there: a raised thigh takes the swing away. Watch "plain" when changing the swing.
- **Clips that change length or landing frame** need their `CUES` in `catalog.py` moved too; no test compares them with the foot contacts.
- **The game's side** (elemental-bastions): the folder reader `public/models/forge/` with `npm run forge:check` lives on its branch
  `claude/sharp-hopper-3cft6f`; the older loader reads one `public/models/V68.glb` (`bending/game/V68.glb`). `game_ready/check_in_game.mjs`
  checks the latter. Keep every `Bend_` clip ending where it started (that loader drops root motion).
- **Battlegear (2026-12-23):** `source/fighters/battlegear.json` (`of`: whose body; Earth and Stone share the design) -> `<name>_battlegear.glb`; read through
  `recipes.py`. Listed under `outfits` in `fighters.json` and the manifest; `characters` stays at five, and the copy command leaves the files out, because the
  game takes every GLB in its folder for a fighter. `manifest.list_fighters('bending')` updates only these lists. No `settle.py`, no new envelope or clips.
  The cloth cache does not notice edited `garments*.py`: run `garments_sew.py stone_battlegear ...` first, or you measure the old clothes. No pouch on Water: running
  hands touch it, and at the back it is rolled over. Closed shirts hide the skin below them (`snug` in `garments_tailor.hidden_skin`).
- **Samurai armour and gear (2026-12-23):** `samurai.json` -> `<name>_samurai.glb`, built like the battlegear (same `outfits` list, same rule about `garments_sew.py`).
  `garments_armour.py` holds the armour and the gear (`GEAR`: item -> slot, title, what it hides, function); `build_gear.py [who]` fits every item over each outfit
  from the sewn cache and writes `bending/gear/<who>_gear.glb` + `gear.json`: run it after changing an outfit, and `manifest.list_fighters('bending')` after new items.
  Meshes are `<Outfit>_<Item>_<Part>` with `item` / `outfit` in their extras; `Bender.wear(...)` puts them on the fighter's own skeleton and hides parts by the start of their name.
  Checks know geared fighters as `fire_samurai+forged+cape` (`delivered.SETS`: every item in at least one set; only the gear is measured there).
  Tight spots: the elbow end of forged gauntlets presses on the ribs when arms cross (starts late, narrow above); pauldrons over robes stop behind the ridge of the shoulder
  (`Land_Roll` rolls over it) and need four plates to follow a raised arm; the cape needs room over a robe's skirt. The game's folder reader gets none of this yet.
- **Five more outfits, skin tones, hair (2026-12-23):** `warrior|monk|wanderer|soldier|royal.json` -> `<name>_<outfit>.glb` (`recipes.OUTFITS`); `bare` in a recipe adds the skin of trunk and
  arms (`skin_body.py`, mesh `SkinBody`), `light` makes smaller pictures. Women wear `ChestWrap` in the warrior outfit; keep it. Order after a change to clothes: `garments_sew.py`, `build_fighters.py`,
  `settle.py` (monk, wanderer, royal: the ones with a skirt), `build_gear.py --gear_more`, `manifest.list_fighters`. Gear for them is a second file (`gear_more`), so that the first stays under 5 MB.
  `hair_styles.py` + `build_hair.py` -> `hair/<who>_hair.glb` (`Hair` on the head bone with shapes `hood` and `band`; `HairLoose` hidden in a hood). `looks.py` -> `skins/` (masks for one shader in
  `game/looks.ts`): run it after a change to `skin.py`. `qa/check_looks.py` measures hair. `Bender.look({skin, hair, hairColour})`; the viewer keeps them in the address.
  Royal trousers have the coat's colour on purpose (deep crouches show them). A single hidden eye fails the checks: Stone's wanderer passes by a few millimetres (`armhole`, height of the cape over a lowered hood).
- **Realistic look (2026-12-23):** `runtime/src/realism.ts` (materials by name through `surfaceOf`, own shader parts in `onBeforeCompile`) and `runtime/src/studio.ts`
  (`CharacterLights`: key, fill, two rims, soft-box surroundings) work while drawing; no GLB changes. `loadCharacter` applies the materials itself (`{ plain: true }` leaves them
  out); the bending viewer uses `RealisticLook` (`refresh()` after `wear()` and `look()`, `update(dt)` for the ripple). The viewer therefore needs `runtime/`. A new material name must fit
  `surfaceOf` or it stays plain. `Material.clone()` drops the shader parts: clone first, then `realisticMaterial` (it keeps the shader parts of the material it copies: skin tones). The ripple only moves cloth outward (at most 14 mm, cloth
  bones only), so nothing below can come through. Compare with `shoot.mjs --look`; tests: `runtime/test/realism.test.ts`.
- **Faces (2026-12-23):** `source/fighters/faces.py` (`SHAPES`: MakeHuman's expression units, each face in two halves, `effort` / `effort_mouth`; lids fitted to the ball, `hand()` for
  knuckles) gives the morph targets of Skin, Eyes, Brows, Lashes and the new `Mouth` (`mouth.py`: teeth, tongue, cheeks; shares the picture and material of the eyes, because the
  outfits already have 10 materials). Targets are sparse and always have POSITION and NORMAL (three.js adds the normals twice otherwise). The strip that closed the lips hangs on
  the lower lip (`faces.lips`). `rims()` is the hidden edge on the ball, `lids()` the visible one.
  `NARROW` keeps narrow eyes from shutting on focus / effort; `still` in `skin.build` holds the neck where a collar touches it. Runtime: `game/expressions.ts` (stands alone, no `runtime/`), `Bender.setExpression`,
  `FACES` / `faceOf` in the loader choose by move. Tests: `test_faces.py`, `test_expressions.ts`; pictures: `shoot.mjs --face "effort/blink=.5"`. Robes stay just below 8 MB: the trim sheet is
  1536 px there and 1024 px in outfits with armour. **If a GLB conflicts in a merge, merge the sources and rebuild (all of `build_fighters.py`, `settle.py`, `game_file.py`); do not pick a side.**
- **Never commit** V68's own file (private, both repositories are public). Fighters here are made only from CC0 parts (`bending/CREDITS.md`).

## Roadmap

1. More clothing styles (bare / gi, modern soldier, fantasy) as new builder steps.
2. Optionally switch Elemental Bastions' Earth / Water / Air to Forge characters (Tim said not yet).
