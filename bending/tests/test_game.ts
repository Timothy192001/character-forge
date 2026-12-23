// The library as a game uses it: three.js, the plain GLTFLoader, bending/game/bending-library.ts, no browser.
//
//   node --experimental-transform-types --disable-warning=ExperimentalWarning bending/tests/test_game.ts
import assert from 'node:assert/strict'
import { existsSync, readFileSync } from 'node:fs'
import { dirname, join, resolve } from 'node:path'
import { fileURLToPath } from 'node:url'
import * as T from 'three'
import { GLTFLoader } from 'three/examples/jsm/loaders/GLTFLoader.js'
import { Bender, BendingLibrary, type FighterName, type Fx, type HairColour, type HairStyle, type Hitbox, type Manifest, type Outfit, type SkinTone } from '../game/bending-library.ts'

const HOME = process.env.FORGE_BENDING ?? resolve(dirname(fileURLToPath(import.meta.url)), '..')
const g = globalThis as any
g.self ??= globalThis
g.ProgressEvent ??= class {}
g.createImageBitmap ??= async () => ({ width: 1, height: 1, close() {} }) // Node has no pictures
const parse = async (path: string) => {
  const b = readFileSync(path)
  const { scene, animations } = await new GLTFLoader().parseAsync(b.buffer.slice(b.byteOffset, b.byteOffset + b.length) as ArrayBuffer, '')
  return { scene, animations }
}
const manifest = JSON.parse(readFileSync(join(HOME, 'animation-manifest.json'), 'utf8')) as Manifest
const lib = new BendingLibrary(manifest, (file) => parse(join(HOME, file)))
const names = [...Object.keys(manifest.clips), ...Object.keys(manifest.extra_clips)]
assert(Object.keys(manifest.clips).length === 100 || process.env.FORGE_BENDING, 'the library is not complete')
const near = (a: number, b: number, by: number, what: string) => assert(Math.abs(a - b) <= by, `${what}: ${a.toFixed(4)} instead of ${b.toFixed(4)}`)
let checked = 0
const test = async (what: string, run: () => Promise<void> | void) => {
  await run()
  console.log('ok  ' + what)
  checked++
}
const JOINTS = ['pelvis', 'Head', 'hand_l', 'hand_r', 'foot_l', 'foot_r', 'ball_l', 'ball_r']
const at = (b: Bender, bone: string) => b.root.getObjectByName(bone)!.getWorldPosition(new T.Vector3())

await test('every clip plays: effects on their frame, blows in their window, travel as promised', async () => {
  const fighter = await lib.spawn('fire')
  for (const name of names) {
    const info = lib.info(name)
    if (info.loop) continue
    for (const hz of [60, 24]) {
      fighter.root.position.set(1, 0, 2)
      fighter.root.rotation.y = 0.7
      const fx: [string, number][] = [], hits = new Map<Hitbox, { first: number; from: number; to: number }>()
      let clock = 0, ended = 0
      fighter.on = {
        fx: (e: Fx) => fx.push([e.name, clock]),
        hit: (box, first) => {
          const h = hits.get(box) ?? { first: 0, from: clock, to: clock }
          h.first += first ? 1 : 0
          h.to = clock
          hits.set(box, h)
        },
        end: () => ended++,
      }
      await fighter.play(name, { fade: 0 })
      for (; clock < info.duration + 0.2; ) {
        clock += 1 / hz
        fighter.update(1 / hz)
      }
      const due = [...info.fx].sort((a, b) => a.time - b.time)
      assert.deepEqual(fx.map((e) => e[0]), due.map((e) => e.name), name + ': effects')
      due.forEach((e, i) => assert(e.time <= fx[i][1] + 1e-6 && fx[i][1] - e.time < 1 / hz + 1e-3, `${name}: ${e.name} comes at ${fx[i][1]} instead of ${e.time}`))
      assert.equal(hits.size, info.hitboxes.length, name + ': blows')
      for (const [box, h] of hits) {
        assert.equal(h.first, 1, `${name}: ${box.label} says "first" ${h.first} times`)
        assert(h.from >= box.time[0] - 1e-6 && h.from < box.time[0] + 1 / hz + 1e-3 && h.to < box.time[1] + 1 / 30 + 1 / hz + 1e-3, `${name}: ${box.label} at the wrong time`)
      }
      assert.equal(ended, 1, name + ': end')
      const m = info.root_motion, k = fighter.size
      const x = fighter.root.position.x - 1, z = fighter.root.position.z - 2
      near(x * Math.cos(0.7) - z * Math.sin(0.7), m.left * k, 0.003, name + ' travels left')
      near(z * Math.cos(0.7) + x * Math.sin(0.7), m.forward * k, 0.003, name + ' travels forward')
      near(((fighter.root.rotation.y - 0.7) * 180) / Math.PI, m.yaw_deg, 0.3, name + ' turns')
    }
  }
})

await test('taking the travel out of the clip changes nothing on the screen', async () => {
  // the same clip once through the library and once as it is in the file
  for (const name of names.filter((n, i) => !lib.info(n).loop && (i % 4 === 1 || Math.abs(lib.info(n).root_motion.yaw_deg) > 30))) {
    const info = lib.info(name)
    const a = await lib.spawn('stone')
    await a.play(name, { fade: 0 })
    const b = await parse(join(HOME, 'fighters/stone.glb'))
    const pack = await parse(join(HOME, manifest.packs[info.pack].file))
    const mixer = new T.AnimationMixer(b.scene)
    const action = mixer.clipAction(pack.animations.find((c) => c.name === name)!).setLoop(T.LoopOnce, 1)
    action.clampWhenFinished = true
    action.play()
    const step = info.duration / 7
    for (let i = 0; i < 7; i++) {
      a.update(step)
      action.time = Math.min(step * (i + 1), info.duration)
      mixer.update(0)
      a.root.updateMatrixWorld(true)
      b.scene.updateMatrixWorld(true)
      for (const bone of JOINTS) {
        const far = at(a, bone).distanceTo(b.scene.getObjectByName(bone)!.getWorldPosition(new T.Vector3()))
        assert(far < 0.004, `${name}, ${bone} at ${(step * (i + 1)).toFixed(2)} s: ${(far * 1000).toFixed(1)} mm apart`)
      }
    }
  }
})

await test('the rules: stamina, cooldown, cancel windows', async () => {
  const f = await lib.spawn('stone')
  const name = names.find((n) => !lib.info(n).loop && lib.info(n).stamina >= 10 && lib.info(n).cooldown > 1 && lib.info(n).end_pose === 'guard' && !lib.info(n).combo)!
  const info = lib.info(name)
  assert(await f.cast(name))
  assert.equal(f.stamina, 100 - info.stamina)
  assert(!(await f.cast(name)), 'still cooling down')
  const other = names.find((n) => n !== name && !lib.info(n).loop && lib.info(n).stamina < 10)!
  const [start] = info.cancel!
  f.update(((start - 1) / 30) * 0.5)
  assert(!f.free, 'busy before the cancel window')
  assert(!(await f.cast(other)))
  f.update(((start - 1) / 30) * 0.5 + 0.002)
  assert(f.free, 'free inside the cancel window')
  assert(await f.cast(other))
  for (let i = 0; i < 60 * 20; i++) f.update(1 / 60)
  assert.equal(f.stamina, 100)
  f.stamina = info.stamina - 1
  assert(!(await f.cast(name)), 'not enough stamina')
  f.stamina = 100
  assert(await f.cast(name), 'cooled down')
})

await test('combos lead on, immunity has its frames, roles and old names work', async () => {
  for (const chain of names.filter((n) => lib.info(n).combo)) {
    const f = await lib.spawn('air')
    const { combo, combo_clip } = lib.info(chain)
    await f.play(chain, { fade: 0 })
    if (combo![0] > 1) {
      f.update((combo![0] - 1.5) / 30)
      assert.equal(f.next, undefined, chain + ': too early')
    }
    f.update(f.current!.time ? 0.5 / 30 + 0.001 : (combo![0] - 1) / 30 + 0.001)
    assert.equal(f.next, combo_clip, chain)
    assert(await f.cast(combo_clip!), chain + ': the next blow may start inside the combo window')
    assert.equal(f.current!.name, combo_clip)
  }
  const f = await lib.spawn('air')
  const dodge = names.find((n) => lib.info(n).windows?.immune)
  if (dodge) {
    const [a, b] = lib.info(dodge).windows!.immune![0]
    await f.play(dodge, { fade: 0 })
    f.update((a - 1) / 30 + 0.001)
    assert(f.within('immune'))
    f.update((b - a + 1) / 30)
    assert(!f.within('immune'))
  }
  for (const n of names) for (const other of [lib.info(n).role ?? n, ...(lib.info(n).aliases ?? [])]) assert.equal(lib.info(other), lib.info(n))
  assert.equal(lib.info('earth.wall').title, lib.info('Bend_E02_StoneWall_v01').title)
  assert.throws(() => lib.info('No_Such_Clip'))
})

await test('walking keeps up with the ground: the standing foot stays where it is', async () => {
  for (const name of names.filter((n) => lib.info(n).speed && !lib.info(n).rides)) { // on a slab or a wave the feet go along
    const info = lib.info(name)
    for (const who of ['stone', 'water'] as FighterName[]) {
      const f = await lib.spawn(who)
      await f.play(name, { fade: 0 })
      const metres = Math.hypot(info.speed!.left, info.speed!.forward) * f.size
      f.stride(metres)
      near(f.current!.rate, 1, 1e-6, name + ' at its own speed')
      let worst = 0, last: Record<string, T.Vector3 | undefined> = {}
      const dir = new T.Vector3(info.speed!.left, 0, info.speed!.forward).multiplyScalar(f.size)
      for (let i = 0; i < Math.round(info.duration * 60); i++) {
        f.update(1 / 60)
        f.root.position.addScaledVector(dir, 1 / 60)
        f.root.updateMatrixWorld(true)
        for (const s of ['l', 'r'] as const) {
          const here = at(f, 'ball_' + s)
          const on = info.contacts[s].some(([a, b]) => f.frame > a + 1 && f.frame < b - 1)
          if (on && last[s]) worst = Math.max(worst, Math.hypot(here.x - last[s]!.x, here.z - last[s]!.z))
          last[s] = on ? here : undefined
        }
      }
      assert(worst < 0.006, `${who}, ${name}: the ball of a standing foot moves ${(worst * 1000).toFixed(1)} mm in a frame`)
    }
  }
})

await test('fighters are copies that do not disturb each other', async () => {
  const a = await lib.spawn('earth'), b = await lib.spawn('earth')
  await a.play(names.find((n) => !lib.info(n).loop)!, { fade: 0 })
  a.update(0.3)
  a.root.updateMatrixWorld(true)
  b.root.updateMatrixWorld(true)
  assert(at(a, 'hand_l').distanceTo(at(b, 'hand_l')) > 0.05)
  const mesh = (x: Bender) => x.root.getObjectByProperty('isSkinnedMesh', true) as T.SkinnedMesh
  assert.equal(mesh(a).geometry, mesh(b).geometry, 'the numbers of the mesh are shared')
  assert.notEqual(mesh(a).skeleton, mesh(b).skeleton)
})

const one = join(HOME, 'game/V68.glb')
if (existsSync(one)) await test('the one-file version has every clip and the old names, each exactly once', async () => {
  const { animations } = await parse(one)
  const have = animations.map((c) => c.name)
  assert.equal(new Set(have).size, have.length)
  for (const n of names) for (const k of [n, ...(lib.info(n).aliases ?? [])]) {
    const c = animations.find((a) => a.name === k)
    assert(c, k + ' is missing')
    near(c.duration, lib.info(n).duration, 1e-3, k)
  }
})
await test('a file that did not come is asked for again, and nothing is paid for it', async () => {
  let down = true
  const asked: string[] = []
  const shaky = new BendingLibrary(manifest, async (file) => {
    asked.push(file)
    if (down) throw Error('no connection')
    return parse(join(HOME, file))
  })
  await assert.rejects(shaky.spawn('water'), /no connection/)
  down = false
  const fighter = await shaky.spawn('water')
  await shaky.spawn('water')
  assert.equal(asked.filter((f) => f === 'fighters/water.glb').length, 2, 'once in vain, once for good')
  down = true
  await assert.rejects(fighter.cast('Water_Jet_Burst'), /no connection/)
  assert.equal(fighter.stamina, 100, 'stamina after a move that never began')
  down = false
  assert.equal(await fighter.cast('Water_Jet_Burst'), true, 'the same move a moment later')
  assert(fighter.stamina < 100 && fighter.current?.name === 'Water_Jet_Burst')
  // two moves pressed while their files are still on the way: the later one plays, only that one is paid for
  const other = await shaky.spawn('water')
  const both = [other.cast('Fire_Fireball'), other.cast('Air_Gale_Push')]
  assert.deepEqual(await Promise.all(both), [false, true])
  assert.equal(other.current?.name, 'Air_Gale_Push')
  assert.equal(other.stamina, 100 - manifest.clips.Air_Gale_Push.stamina, 'stamina after two moves of which one played')
})

const CLOTHES: Outfit[] = ['battlegear', 'samurai', 'warrior', 'monk', 'wanderer', 'soldier', 'royal']
const PEOPLE: FighterName[] = ['stone', 'earth', 'water', 'fire', 'air']
await test('all outfits: the same person on the same bones, so every move puts them in the same place', async () => {
  for (const outfit of CLOTHES) for (const who of PEOPLE) {
    const robe = await lib.spawn(who), gear = await lib.spawn(who, outfit)
    const bones = (b: Bender) => {
      const out: T.Bone[] = []
      b.root.traverse((o) => { if ((o as T.Bone).isBone) out.push(o as T.Bone) })
      return out
    }
    const a = bones(robe), b = bones(gear)
    assert.equal(b.length, 78)
    assert.deepEqual(b.map((x) => x.name), a.map((x) => x.name))
    for (const name of names) {
      for (const f of [robe, gear]) {
        f.root.position.set(0, 0, 0)
        f.root.rotation.y = 0
        await f.play(name, { fade: 0 })
        f.update(lib.info(name).duration * 0.45)
        f.root.updateMatrixWorld(true)
      }
      a.forEach((x, i) => x.matrixWorld.elements.forEach((v, k) => near(b[i].matrixWorld.elements[k], v, 1e-4, `${who}, ${name}: ${x.name}`)))
    }
  }
})

await test('gear: goes on over every outfit, takes the place of what it replaces, moves with the fighter and comes off again', async () => {
  const meshes = (b: Bender) => {
    const out: T.SkinnedMesh[] = []
    b.root.traverse((o) => { if ((o as T.SkinnedMesh).isSkinnedMesh) out.push(o as T.SkinnedMesh) })
    return out
  }
  for (const who of PEOPLE) for (const outfit of ['robe', ...CLOTHES] as Outfit[]) {
    const f = await lib.spawn(who, outfit), other = await lib.spawn(who, outfit)
    const before = meshes(f)
    await f.play('Fire_Jab_Left', { fade: 0 })
    assert(await f.wear('kote', 'menpo', 'pauldrons', 'cape', 'forged'))
    assert.deepEqual(f.worn, ['menpo', 'pauldrons', 'cape', 'forged'], 'one pair of gauntlets at a time')
    const on = meshes(f).filter((o) => !before.includes(o))
    assert.deepEqual(new Set(on.map((o) => o.userData.item)), new Set(f.worn))
    assert(on.every((o) => o.userData.outfit === outfit && o.skeleton === before[0].skeleton))
    for (const o of before) assert.equal(o.visible, !/^(Bracers|Plates|HandWraps|Wraps|ShoulderGuard)/.test(o.name), `${who} ${outfit}: ${o.name}`)
    assert.equal(meshes(other).length, before.length, 'the copies have their own gear')
    const plate = on.find((o) => o.userData.item === 'forged' && o.name.includes('Plates'))!, tip = new T.Vector3()
    const place = () => (f.root.updateMatrixWorld(true), plate.skeleton.update(), plate.getVertexPosition(0, tip), plate.localToWorld(tip.clone()))
    f.update(0.01)
    const far = place().distanceTo(at(f, 'hand_l'))
    f.update(0.25)
    if (plate.geometry.getAttribute('position').getX(0) > 0) near(place().distanceTo(at(f, 'hand_l')), far, 0.12, `${who} ${outfit}: the gauntlet stays on the arm`)
    assert(await f.wear())
    assert.equal(meshes(f).length, before.length)
    assert(before.every((o) => o.visible), 'the outfit is whole again')
  }
  await assert.rejects(async () => (await lib.spawn('fire')).wear('helmet' as any))
  const f = await lib.spawn('air')
  const [first, second] = await Promise.all([f.wear('cape'), f.wear('menpo')])
  assert.deepEqual([first, second, f.worn], [false, true, ['menpo']], 'the later wish counts')
})

await test('looks: skin tones, hairstyles and hair colours change one fighter only, go with every outfit, hood and headband, and come off again', async () => {
  const pictures: string[] = []
  const own = new BendingLibrary(manifest, (file) => parse(join(HOME, file)), async (file) => (assert(existsSync(join(HOME, file)), file), pictures.push(file), new T.Texture()))
  const meshes = (b: Bender) => {
    const out: T.SkinnedMesh[] = []
    b.root.traverse((o) => { if ((o as T.SkinnedMesh).isSkinnedMesh) out.push(o as T.SkinnedMesh) })
    return out
  }
  const styles = Object.keys(manifest.hair!.styles) as HairStyle[], tones = Object.keys(manifest.skins!.tones) as SkinTone[], colours = Object.keys(manifest.hair!.colours) as HairColour[]
  assert(styles.length >= 6 && tones.length >= 6 && colours.length >= 6)
  for (const who of PEOPLE) for (const outfit of ['robe', ...CLOTHES] as Outfit[]) {
    const f = await own.spawn(who, outfit), other = await own.spawn(who, outfit)
    const before = meshes(f), materials = before.map((o) => o.material), hood = before.some((o) => o.name === 'Hood') && f.hooded
    for (const [i, hair] of styles.entries()) {
      const skin = tones[i % tones.length], hairColour = colours[i % colours.length]
      assert(await f.look({ skin, hair, hairColour }))
      assert.deepEqual(f.looks, { skin, hair, hairColour })
      const on = meshes(f).filter((o) => !before.includes(o))
      assert.equal(on.length > 0, hair !== 'shaved')
      assert(on.every((o) => o.userData.style === hair && o.skeleton === before[0].skeleton), 'only this style, on the same bones')
      for (const o of on) {
        if (o.userData.loose) assert.equal(o.visible, !hood, `${who} ${outfit}: hanging hair and the hood`)
        else assert.equal(o.morphTargetInfluences![o.morphTargetDictionary!.hood], hood ? 1 : 0)
      }
      for (const [k, o] of before.entries()) {
        assert.equal(o.visible, o.name !== 'Hair', 'the own hair makes room')
        if ((materials[k] as T.Material).name.startsWith('skin')) assert.notEqual(o.material, materials[k])
      }
      assert(meshes(other).every((o, k) => o.visible && o.material === materials[k]), 'another fighter keeps what it has')
    }
    await f.look({ hair: 'locs' })
    await f.wear('headband')
    const lying = meshes(f).find((o) => o.userData.style === 'locs' && !o.userData.loose)!
    assert.equal(lying.morphTargetInfluences![lying.morphTargetDictionary!.band], hood ? 0 : 1, 'the headband presses the hair down')
    await f.wear()
    assert.equal(lying.morphTargetInfluences![lying.morphTargetDictionary!.band], 0)
    assert(await f.look())
    assert.equal(meshes(f).length, before.length)
    before.forEach((o, k) => assert(o.visible && o.material === materials[k], 'everything is as it was'))
  }
  assert.equal(pictures.length, 2 * PEOPLE.length, 'two small pictures per person, loaded once')
  const f = await own.spawn('water'), [first, second] = await Promise.all([f.look({ hair: 'crop' }), f.look({ hair: 'braids' })])
  assert.deepEqual([first, second, f.looks.hair], [false, true, 'braids'], 'the later wish counts')
  await assert.rejects(() => f.look({ skin: 'green' as any }))
  await assert.rejects(() => f.look({ hair: 'wig' as any }))
  assert(await f.look({ skin: { tone: [120, 90, 70], palm: [150, 110, 90], lips: [120, 70, 60], nails: [150, 110, 95] }, hairColour: [90, 20, 120] }), 'own colours')
})

console.log(`${checked} groups of tests passed`)
