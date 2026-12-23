// Will the game take this character?   node game_ready/check_in_game.mjs V68.glb [more.glb ...]
//
// Opens a GLB the way elemental-bastions does (three.js, plain GLTFLoader, no browser needed) and checks what the game's
// V68 loader relies on: the moves and their lengths, the skeleton, the size and the way the character faces.
// Exit code 0 = ready for the game, 1 = not ready (it says why), 2 = not checked, because three is not installed
// (run `npm install` in this project once).
import { existsSync, readFileSync } from 'node:fs'
import { basename, dirname, join, resolve } from 'node:path'
import { fileURLToPath, pathToFileURL } from 'node:url'

const FPS = 30
const GUARD = 'Bend_E01_Splitstone_v01' // the game holds the first frame of this move between the moves
const MOVES = { // name: length in frames. Without these twelve the game falls back to its old fighter.
  Bend_E01_Splitstone_v01: 46,
  Bend_E02_StoneWall_v01: 49,
  Bend_E03_SlabShot_v01: 37,
  Bend_E04_RockGauntlets_v01: 58,
  Bend_S01_EarthBlock_v01: 43,
  Bend_S02_MountainSpikes_v01: 50,
  Bend_S03_StoneRide_v01: 73,
  Bend_S04_Dodge_v01: 31,
  Bend_W01_WaterJet_v01: 43,
  Bend_W02_IceWall_v01: 49,
  Bend_W03_IceSpikes_v01: 46,
  Bend_W04_TidalRush_v01: 61,
}
const EXTRAS = { // played too when they are in the file
  Bend_E04_RockGauntlets_Uppercut_v01: 58,
  Bend_E04_RockGauntlets_Hammer_v01: 58,
  Bend_R01_BreakFree_v01: 54,
}
const UPPERCUT = 'Bend_E04_RockGauntlets_Uppercut_v01', HAMMER = 'Bend_E04_RockGauntlets_Hammer_v01'
const READS = new RegExp('^(KHR_materials_(anisotropy|clearcoat|dispersion|emissive_strength|ior|iridescence|sheen|specular|transmission|unlit|volume)' +
  '|KHR_lights_punctual|KHR_mesh_quantization|KHR_texture_transform|EXT_materials_bump|EXT_mesh_gpu_instancing|EXT_texture_(avif|webp))$') // what a plain GLTFLoader of three 0.170 knows
const LIMIT = { axis: 0.5, floor: 0.02, height: [1.6, 2.2], cut: 0.05 } // degrees, metres
const BODY = 'assets/ubc/Base Characters/Godot - UE/Superhero_Male_FullBody.gltf' // the original body: joint names and axes

const ROOT = resolve(dirname(fileURLToPath(import.meta.url)), '..')
const home = [ROOT, resolve(ROOT, '..', 'elemental-bastions')].find((d) => existsSync(join(d, 'node_modules', 'three')))
if (!home) {
  console.error('Not checked: three is not installed. Run `npm install` in the character-forge folder first.')
  process.exit(2)
}
const load = (file) => import(pathToFileURL(join(home, 'node_modules', 'three', file)))
const T = await load('build/three.module.js')
const { GLTFLoader } = await load('examples/jsm/loaders/GLTFLoader.js')

function readGlb(path) {
  const b = readFileSync(path)
  if (b.length < 20 || b.toString('latin1', 0, 4) !== 'glTF' || b.readUInt32LE(4) !== 2) throw Error('this is not a GLB file (glTF 2, binary)')
  if (b.readUInt32LE(8) !== b.length) throw Error('the file is cut off or damaged: its length does not match')
  const n = b.readUInt32LE(12)
  return { json: JSON.parse(b.toString('utf8', 20, 20 + n)), bin: b.subarray(28 + n) }
}

// The same file without its pictures (Node cannot decode them), as bytes for the loader.
function withoutPictures({ json, bin }) {
  const j = { ...json, meshes: json.meshes?.map((m) => ({ ...m, primitives: m.primitives.map((p) => ({ ...p, material: undefined })) })) }
  for (const k of ['images', 'textures', 'materials', 'samplers']) delete j[k]
  const text = Buffer.from(JSON.stringify(j))
  const js = Buffer.concat([text, Buffer.alloc(-text.length & 3, ' ')])
  const out = Buffer.alloc(28 + js.length + bin.length)
  out.write('glTF', 'latin1')
  for (const [at, v] of [[4, 2], [8, out.length], [12, js.length], [16, 0x4e4f534a], [20 + js.length, bin.length], [24 + js.length, 0x004e4942]]) out.writeUInt32LE(v, at)
  js.copy(out, 20)
  bin.copy(out, 28 + js.length)
  return out.buffer.slice(out.byteOffset, out.byteOffset + out.length)
}

// Rest pose of the joints from the skin itself: { name: { parent, turn in the parent's axes, place } }
function restPose({ json, bin }) {
  const world = {}, parent = {}, out = {}
  json.nodes.forEach((n, i) => n.children?.forEach((c) => (parent[c] = i)))
  for (const skin of json.skins ?? []) {
    const a = json.accessors[skin.inverseBindMatrices], v = json.bufferViews[a.bufferView]
    const at = (v.byteOffset ?? 0) + (a.byteOffset ?? 0)
    skin.joints.forEach((n, i) => (world[n] = new T.Matrix4().fromArray(Array.from({ length: 16 }, (_, k) => bin.readFloatLE(at + 64 * i + 4 * k))).invert()))
  }
  for (const n in world) {
    const local = world[parent[n]] ? world[parent[n]].clone().invert().multiply(world[n]) : world[n].clone()
    const turn = new T.Quaternion()
    local.decompose(new T.Vector3(), turn, new T.Vector3())
    out[json.nodes[n].name] = { parent: world[parent[n]] ? json.nodes[parent[n]].name : null, turn, at: new T.Vector3().setFromMatrixPosition(world[n]) }
  }
  return out
}

async function check(path) {
  const good = [], bad = [], notes = []
  const say = (ok, yes, no) => (ok ? good : bad).push(ok ? yes : no)
  const file = readGlb(path), { json } = file

  // ---- the file itself
  const outside = [...(json.buffers ?? []), ...(json.images ?? [])].filter((x) => x.uri && !x.uri.startsWith('data:')).map((x) => x.uri)
  say(!outside.length, 'everything is inside the one file', 'needs files the game does not have: ' + outside.join(', '))
  const required = json.extensionsRequired ?? [], draco = 'KHR_draco_mesh_compression'
  const closed = [...new Set([...required.filter((e) => !READS.test(e)), ...(json.extensionsUsed ?? []).filter((e) => e === draco)])]
  const known = required.filter((e) => READS.test(e))
  say(!closed.length, 'nothing packed in a way the game cannot open', 'uses ' + closed.join(', ') + ', which the game cannot open')
  if (known.length) notes.push('needs the glTF extension ' + known.join(', ') + ' (the game can read it, but plain glTF is safer)')
  const five = (json.meshes ?? []).filter((m) => m.primitives.some((p) => p.attributes.JOINTS_1 !== undefined)).map((m) => m.name)
  say(!five.length, 'at most 4 joints move each point', 'more than 4 joints move one point in ' + five.join(', ') + '; the game drops the rest')
  if (outside.length || closed.length) return { good, bad, notes }

  // ---- the moves, exactly as the loader sees them
  const glb = await new GLTFLoader().parseAsync(withoutPictures(file), '')
  const wrong = []
  for (const [name, frames] of [...Object.entries(MOVES), ...Object.entries(EXTRAS)]) {
    const found = glb.animations.filter((c) => c.name === name)
    if (!found.length && name in EXTRAS) continue
    if (found.length !== 1) wrong.push(`${name} is ${found.length ? 'there ' + found.length + ' times' : 'missing'}`)
    else {
      const got = found[0].duration * FPS + 1, first = Math.min(...found[0].tracks.map((t) => t.times[0]))
      if (Math.abs(got - frames) > 0.01) wrong.push(`${name} has ${+got.toFixed(2)} frames at ${FPS} fps instead of ${frames}`)
      else if (first > 0.001) wrong.push(`${name} starts at ${first.toFixed(3)} s instead of 0`)
    }
  }
  const extra = Object.keys(EXTRAS).filter((n) => glb.animations.some((c) => c.name === n))
  say(!wrong.length, `all ${Object.keys(MOVES).length} moves with the right names and lengths, ${extra.length} of ${Object.keys(EXTRAS).length} extras`, wrong.join('; '))

  // ---- the skeleton: same joints, same axes as the original body (while walking the game turns the legs with its own numbers)
  const body = readFileSync(join(ROOT, BODY), 'utf8'), ref = JSON.parse(body)
  const want = restPose({ json: ref, bin: readFileSync(join(ROOT, dirname(BODY), decodeURIComponent(ref.buffers[0].uri))) })
  const have = restPose(file), names = Object.keys(want)
  const missing = names.filter((n) => !have[n])
  const moved = names.filter((n) => have[n] && have[n].parent !== want[n].parent)
  const turned = names.filter((n) => have[n] && (have[n].turn.angleTo(want[n].turn) * 180) / Math.PI > LIMIT.axis)
  const few = (l) => l.slice(0, 4).join(', ') + (l.length > 4 ? ` and ${l.length - 4} more` : '')
  say(!missing.length && !moved.length && !turned.length, `${names.length} joints with the right names and axes`, [
    missing.length && 'joints missing: ' + few(missing), moved.length && 'joints on the wrong parent: ' + few(moved),
    turned.length && 'joint axes differ from the original body: ' + few(turned)].filter(Boolean).join('; '))
  const others = Object.keys(have).filter((n) => !want[n])
  if (others.length) notes.push('extra joints, not used by the game: ' + few(others))

  // ---- standing on guard: the first frame of the first move, without the travel that the game throws away
  const skins = [], loose = []
  glb.scene.traverse((o) => o.isMesh && (o.skeleton ? skins : loose).push(o))
  say(skins.length, `${skins.length} parts that move with the skeleton`, 'nothing in the file is attached to a skeleton')
  if (loose.length) bad.push('not attached to the skeleton, would stay stiff: ' + few(loose.map((o) => o.name)))
  const guard = glb.animations.find((c) => c.name === GUARD)
  if (!guard || missing.length || !skins.length) return { good, bad, notes }
  const mixer = new T.AnimationMixer(glb.scene), at = (n) => glb.scene.getObjectByName(n).getWorldPosition(new T.Vector3())
  const pose = (clip, time) => {
    mixer.stopAllAction()
    clip.tracks = clip.tracks.filter((t) => t.name !== 'root.position')
    const a = mixer.clipAction(clip).play()
    a.time = time
    mixer.update(0)
    glb.scene.updateMatrixWorld(true)
    return Object.fromEntries(names.map((n) => [n, at(n)]))
  }
  const stand = pose(guard, 0)
  let low = Infinity, high = -Infinity
  const p = new T.Vector3()
  for (const m of skins) for (let i = 0; i < m.geometry.attributes.position.count; i++) {
    m.getVertexPosition(i, p).applyMatrix4(m.matrixWorld)
    low = Math.min(low, p.y)
    high = Math.max(high, p.y)
  }
  const tall = high - low, ahead = stand.ball_l.z - stand.foot_l.z + stand.ball_r.z - stand.foot_r.z
  say(stand.Head.y > stand.pelvis.y && stand.pelvis.y > stand.foot_l.y && tall > LIMIT.height[0] && tall < LIMIT.height[1],
    `stands upright, ${tall.toFixed(2)} m tall`, `does not stand upright at human size (${tall.toFixed(2)} m from lowest to highest point)`)
  say(Math.abs(low) <= LIMIT.floor, 'feet on the floor', `feet ${Math.abs(low * 100).toFixed(1)} cm ${low < 0 ? 'below' : 'above'} the floor on guard`)
  say(ahead > 0.1 && stand.hand_l.x > stand.hand_r.x && have.hand_l.at.x > 0, 'faces forward (+Z), left hand on its left', 'faces the wrong way: forward must be +Z and the left hand on +X')

  // ---- the game cuts from pose to pose without a blend: guard to move, move to guard, and in Rock Gauntlets from one extra to the other
  const clips = Object.fromEntries(glb.animations.map((c) => [c.name, c]))
  const cuts = [...Object.keys(MOVES), ...Object.keys(EXTRAS)].filter((n) => clips[n]).flatMap((n) => [
    ['start of ' + n, n, 0, GUARD, 0], ['end of ' + n, n, clips[n].duration, GUARD, 0]])
  if (clips[UPPERCUT] && clips[HAMMER]) cuts.push( // frames 1-30 of the one, then frames 15-42 of the other
    ['frame 31 of Rock Gauntlets, from the first extra to the second (without the two extras the game plays the whole move)', UPPERCUT, 30 / FPS, HAMMER, 14 / FPS],
    ['end of Rock Gauntlets with the two extras', HAMMER, 41 / FPS, GUARD, 0])
  const jumps = []
  for (const [where, a, ta, b, tb] of cuts) {
    const p = pose(clips[a], ta), q = pose(clips[b], tb)
    const [far, joint] = names.map((n) => [p[n].distanceTo(q[n]), n]).sort((x, y) => y[0] - x[0])[0]
    if (far > LIMIT.cut) jumps.push(`${where}: ${joint} jumps ${(far * 100).toFixed(0)} cm`)
  }
  if (jumps.length) notes.push(...jumps)
  else good.push('every move starts and ends on guard')
  return { good, bad, notes }
}

const paths = process.argv.slice(2)
if (!paths.length) console.log('usage: node game_ready/check_in_game.mjs FILE.glb [more.glb ...]')
let failed = !paths.length
for (const path of paths) {
  let r
  try {
    r = await check(path)
  } catch (err) {
    r = { good: [], bad: ['cannot be opened: ' + err.message], notes: [] }
  }
  console.log(`\n${basename(path)}`)
  for (const [mark, list] of [['  ok      ', r.good], ['  note    ', r.notes], ['  PROBLEM ', r.bad]]) for (const line of list) console.log(mark + line)
  console.log(r.bad.length ? 'NOT READY for the game.' : 'READY for the game.')
  failed ||= r.bad.length > 0
}
process.exit(failed ? 1 : 0)
