// Faces as a game uses them: bending/game/expressions.ts alone on a plain file, and through the library.
//
//   node --experimental-transform-types --disable-warning=ExperimentalWarning bending/tests/test_expressions.ts
import assert from 'node:assert/strict'
import { readFileSync } from 'node:fs'
import { dirname, join, resolve } from 'node:path'
import { fileURLToPath } from 'node:url'
import * as T from 'three'
import { GLTFLoader } from 'three/examples/jsm/loaders/GLTFLoader.js'
import { BendingLibrary, type Manifest, faceOf } from '../game/bending-library.ts'
import { EXPRESSIONS, Expressions } from '../game/expressions.ts'

const HOME = process.env.FORGE_BENDING ?? resolve(dirname(fileURLToPath(import.meta.url)), '..')
const g = globalThis as any
g.self ??= globalThis
g.ProgressEvent ??= class {}
g.createImageBitmap ??= async () => ({ width: 1, height: 1, close() {} })
const parse = async (path: string) => {
  const b = readFileSync(path)
  const { scene, animations } = await new GLTFLoader().parseAsync(b.buffer.slice(b.byteOffset, b.byteOffset + b.length) as ArrayBuffer, '')
  return { scene, animations }
}
const manifest = JSON.parse(readFileSync(join(HOME, 'animation-manifest.json'), 'utf8')) as Manifest
const lib = new BendingLibrary(manifest, (file) => parse(join(HOME, file)))
let checked = 0
const test = async (what: string, run: () => Promise<void> | void) => {
  await run()
  console.log('ok  ' + what)
  checked++
}
/** What a mesh of the model shows of a shape. */
const shown = (root: T.Object3D, name: string, part = 'Skin') => {
  const m = root.getObjectByName(part) as T.Mesh
  assert(m && name in m.morphTargetDictionary!, `${part} has no ${name}`)
  return m.morphTargetInfluences![m.morphTargetDictionary![name]]
}
const near = (a: number, b: number, by: number, what: string) => assert(Math.abs(a - b) <= by, `${what}: ${a.toFixed(3)} instead of ${b.toFixed(3)}`)
const dice = (seed = 1) => () => ((seed = (seed * 16807) % 2147483647) - 1) / 2147483646
const run = (what: { update(dt: number): void }, seconds: number, each?: () => void) => {
  for (let t = 0; t < seconds; t += 1 / 60) what.update(1 / 60), each?.()
}

await test('any loader: names on the meshes, one call moves skin, brows, lashes and mouth together', async () => {
  for (const file of ['stone', 'air_battlegear', 'fire_samurai']) {
    const { scene } = await parse(join(HOME, 'fighters', file + '.glb'))
    const face = new Expressions(scene, dice())
    assert(face.available)
    for (const name of EXPRESSIONS) {
      face.setExpression(name, 0.8)
      run(face, 1.5)
      if (name === 'neutral') continue
      for (const part of ['Skin', 'Brows', 'Lashes']) near(shown(scene, name, part), 0.8, 0.02, `${file} ${part} ${name}`)
      for (const part of ['Skin', 'Mouth']) near(shown(scene, name + '_mouth', part), 0.8, 0.02, `${file} ${part} ${name}`)
      for (const other of EXPRESSIONS) if (other !== name && other !== 'neutral') assert(shown(scene, other) < 0.02, `${other} stays behind ${name}`)
    }
    face.setExpression('neutral')
    run(face, 2)
    for (const name of EXPRESSIONS.slice(1)) assert(shown(scene, name) < 0.01 && shown(scene, name + '_mouth') < 0.01)
  }
})

await test('other words, limits and wrong names', async () => {
  const { scene } = await parse(join(HOME, 'fighters/fire.glb'))
  const face = new Expressions(scene, dice())
  face.setExpression('shout', 7)
  face.update(0)
  assert.equal(face.expression, 'effort')
  assert.equal(shown(scene, 'effort'), 1)
  assert.throws(() => face.setExpression('grin' as any), /no expression called grin/i)
  face.setExpression('focus', 0.6)
  face.setExpression('pain', 1, { hold: 0.4 })
  run(face, 0.3)
  assert(shown(scene, 'pain') > 0.9)
  run(face, 1)
  assert.equal(face.expression, 'focus')
  near(shown(scene, 'focus'), 0.6, 0.02, 'the face before comes back')
  assert.equal(new Expressions(new T.Group()).available, false)
  new Expressions(new T.Group()).update(0.1) // a model without a face does no harm
})

await test('blinking, breath and eyes: alive, irregular, and never past shut', async () => {
  const { scene } = await parse(join(HOME, 'fighters/water.glb'))
  const face = new Expressions(scene, dice(5))
  const starts: number[] = []
  let t = 0, last = 0, top = 0, deep = 0, eyes = new Set<string>()
  run(face, 120, () => {
    t += 1 / 60
    const b = shown(scene, 'blink')
    if (b > 0.5 && last <= 0.5) starts.push(t)
    last = b
    top = Math.max(top, b)
    deep = Math.max(deep, shown(scene, 'breath'))
    eyes.add(shown(scene, 'look_side', 'Eyes').toFixed(1))
    assert(b >= 0 && b <= 1 && shown(scene, 'breath') <= 1)
  })
  assert(starts.length > 20 && starts.length < 50, `${starts.length} blinks in two minutes`)
  const gaps = starts.slice(1).map((s, i) => s - starts[i])
  assert(Math.max(...gaps) - Math.min(...gaps) > 1.5, 'blinks like a clock')
  assert(top > 0.95, 'the lids do not shut')
  assert(deep > 0.3 && deep < 0.7, 'a calm breath is a small one')
  assert(eyes.size > 3, 'the eyes stand still')
  // an expression has the lids partly shut: the blink only adds what is left
  const closed = (scene.getObjectByName('Skin') as T.Mesh).userData.closed
  face.setExpression('pain')
  run(face, 1)
  run(face, 20, () => assert(shown(scene, 'blink') + closed.pain * shown(scene, 'pain') <= 1.02, 'lids cross each other'))
  face.setExpression('effort')
  run(face, 6)
  assert(face.exertion > 0.9, 'shouting is hard work')
  face.setExpression('neutral')
  run(face, 25)
  assert(face.exertion < 0.05)
  face.look(1, -0.5)
  run(face, 0.5)
  near(shown(scene, 'look_side', 'Eyes'), 1, 0.01, 'eyes to the left')
  assert(shown(scene, 'blink') > 0.05, 'the lids follow the eyes down')
})

await test('the moves choose the face, a face by hand wins, and copies have their own', async () => {
  const a = await lib.spawn('fire'), b = await lib.spawn('fire')
  await a.play('Fire_Finisher', { fade: 0 })
  let loud = 0
  run(a, a.current!.info.duration, () => (loud = Math.max(loud, shown(a.root, 'effort_mouth'))))
  assert(loud > 0.7, `the finisher is shouted: ${loud}`)
  assert.equal(shown(b.root, 'effort_mouth'), 0)
  await a.play('Hit_Front', { fade: 0 })
  run(a, 0.15)
  assert(shown(a.root, 'pain') > 0.7, 'a hit hurts')
  await a.play('Idle_Fire', { fade: 0 })
  run(a, 2)
  assert.equal(a.face.expression, 'neutral')
  a.setExpression('smirk', 0.8, { hold: 1 })
  run(a, 0.9)
  assert(shown(a.root, 'smirk_mouth') > 0.7)
  run(a, 2)
  assert.equal(a.face.expression, 'neutral', 'the hold is over')
  a.setExpression('effort', 0.8)
  await a.play('Hit_Front', { fade: 0 })
  run(a, 0.5)
  near(shown(a.root, 'effort'), 0.8, 0.02, 'set by hand')
  a.setExpression('auto')
  run(a, 0.1)
  assert.notEqual(a.face.expression, 'effort')
  for (const [name, info] of Object.entries({ ...manifest.clips, ...manifest.extra_clips }))
    for (let t = 0; t <= info.duration; t += 0.1) {
      const [face, strength] = faceOf(name, info, t)
      assert(EXPRESSIONS.includes(face) && strength >= 0 && strength <= 1, name)
    }
})

await test('a mask keeps the mouth shut; the knuckles follow the fingers', async () => {
  const f = await lib.spawn('fire', 'samurai')
  await f.wear('menpo')
  f.setExpression('effort')
  run(f, 1)
  assert(shown(f.root, 'effort') > 0.95 && shown(f.root, 'effort_mouth') === 0)
  await f.wear()
  run(f, 1)
  assert(shown(f.root, 'effort_mouth') > 0.95)
  await f.play('Stone_Gauntlets_Hook', { fade: 0 })
  f.seek(4 / 30)
  f.express(0)
  assert(shown(f.root, 'fist_l') > 0.9 && shown(f.root, 'open_l') < 0.05, 'a clenched hand')
  await f.play('Stone_Ride_Lean_Right', { fade: 0 })
  f.seek(0)
  f.express(0)
  assert(shown(f.root, 'fist_l') < 0.05 && shown(f.root, 'open_l') > 0.6, 'an open one')
})

console.log(`${checked} groups of tests passed`)
