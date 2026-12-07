// Swinging hair (springs.ts) and leaning (controller.ts), tested without a browser:
//   node --experimental-transform-types runtime/test/motion.test.ts
import assert from 'node:assert/strict'
import * as THREE from 'three'
import { SpringChains } from '../src/springs.ts'
import { CharacterController, emptyInput } from '../src/controller.ts'
import { CharacterAnimator } from '../src/animator.ts'

// a head with a three-bone ponytail hanging behind it
const root = new THREE.Group()
const head = new THREE.Bone(); head.name = 'Head'; head.position.set(0, 1.6, 0); root.add(head)
let parent: THREE.Object3D = head
const bones: THREE.Bone[] = []
for (const [i, p] of [[1, [0, 0.03, -0.1]], [2, [0, -0.1, -0.01]], [3, [0, -0.1, 0]], [4, [0, -0.1, 0]]] as const) {
  const b = new THREE.Bone(); b.name = i < 4 ? `spring_hair_${i}` : 'spring_hair_end'; b.position.set(...(p as [number, number, number]))
  parent.add(b); parent = b; bones.push(b)
}
root.updateMatrixWorld(true)
const sp = new SpringChains(root)
assert.equal(sp.joints.length, 3, 'three spring bones found')
const tipW = () => bones[3].getWorldPosition(new THREE.Vector3())
const restTip = tipW()
const dt = 1 / 60
for (let i = 0; i < 30; i++) sp.update(dt)
assert.ok(tipW().distanceTo(restTip) < 0.02, 'at rest the hair hangs where it was built')
// the head darts sideways: the tip must lag behind, then catch up and settle
for (let i = 0; i < 6; i++) { head.position.x += 0.05; root.updateMatrixWorld(true); sp.update(dt) }
const lag = (head.position.x) - tipW().x
assert.ok(lag > 0.03, `hair lags behind a quick move (${lag.toFixed(3)} m)`)
for (let i = 0; i < 180; i++) sp.update(dt)
const settled = Math.abs(head.position.x - tipW().x)
assert.ok(settled < 0.02, `and settles back under the head (${settled.toFixed(3)} m)`)
// lengths stay the same
for (let k = 0; k < 3; k++) {
  const a = bones[k].getWorldPosition(new THREE.Vector3()), b = bones[k + 1].getWorldPosition(new THREE.Vector3())
  assert.ok(Math.abs(a.distanceTo(b) - bones[k + 1].position.length()) < 1e-3, 'bone lengths kept')
}
// a hard turn of the head forward must not push hair into the skull
head.rotation.x = -1.2; root.updateMatrixWorld(true)
for (let i = 0; i < 60; i++) sp.update(dt)
const c = head.getWorldPosition(new THREE.Vector3()); c.y += 0.09
for (const b of bones.slice(1)) assert.ok(b.getWorldPosition(new THREE.Vector3()).distanceTo(c) >= 0.104, 'hair stays outside the head')

// leaning: speeding up tips the body forward, a steady run is upright, a turn banks into it
function fake() {
  const model = new THREE.Group(); const r = new THREE.Group(); r.add(model)
  return { root: r, model, animator: new CharacterAnimator(model, [], 'fire'), material: null, sword: null, detail: { high: [], low: [], level: 'high' as const },
    meta: { name: 't', id: 't', model: '', animations: '', height: 1.85, fightingStyle: 'fire' as const } }
}
const ch = fake(); const ctl = new CharacterController(ch as any)
let maxLean = 0
for (let i = 0; i < 12; i++) { ctl.update(dt, { ...emptyInput(), forward: 1 }, 0); maxLean = Math.max(maxLean, ch.model.rotation.x) }
assert.ok(maxLean > 0.03, `leans forward while speeding up (${maxLean.toFixed(3)} rad)`)
for (let i = 0; i < 120; i++) ctl.update(dt, { ...emptyInput(), forward: 1 }, 0)
assert.ok(Math.abs(ch.model.rotation.x) < 0.01, 'upright at a steady run')
let bank = 0
for (let i = 0; i < 40; i++) { ctl.update(dt, { ...emptyInput(), forward: 1 }, i * 0.04); bank = Math.max(bank, Math.abs(ch.model.rotation.z)) }
assert.ok(bank > 0.02, `banks into a turn (${bank.toFixed(3)} rad)`)
console.log('motion tests: all passed')
