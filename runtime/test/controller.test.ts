// Plain-node test of the movement / combat feel (no browser needed):
//   node --experimental-strip-types runtime/test/controller.test.ts
import assert from 'node:assert/strict'
import * as THREE from 'three'
import { CharacterController, emptyInput } from '../src/controller.ts'
import { CharacterAnimator } from '../src/animator.ts'
import type { Character } from '../src/character.ts'

function fake(style: 'fire' | 'water' | 'earth' | 'air' = 'fire'): Character {
  const model = new THREE.Group()
  const root = new THREE.Group()
  root.add(model)
  return { root, model, animator: new CharacterAnimator(model, [], style), material: null, sword: null,
    meta: { name: 't', id: 't', model: '', animations: '', height: 1.85, fightingStyle: style } }
}
const DT = 1 / 60
function run(c: CharacterController, secs: number, f: (t: number) => Partial<ReturnType<typeof emptyInput>>, yaw = 0) {
  const ev = { jumps: 0, swings: 0, hits: 0, dodges: 0, maxY: 0 }
  for (let t = 0; t < secs; t += DT) {
    c.update(DT, { ...emptyInput(), ...f(t) }, yaw)
    ev.jumps += +c.events.jumped + +c.events.doubleJumped
    ev.swings += +(c.events.swingStarted >= 0)
    ev.hits += +(c.events.swingConnected >= 0)
    ev.dodges += +c.events.dodged
    ev.maxY = Math.max(ev.maxY, c.move.y)
  }
  return ev
}

// runs forward (away from the camera) with momentum, faces where it runs
{
  const c = new CharacterController(fake())
  run(c, 1, () => ({ forward: 1 }))
  assert.ok(c.z > 4 && c.z < 5.2, `ran ${c.z.toFixed(2)} m in 1 s`)
  assert.ok(Math.abs(c.x) < 0.01)
  const c2 = new CharacterController(fake())
  run(c2, 1, () => ({ strafe: 1 }))
  assert.ok(c2.x < -4, 'strafe right with camera yaw 0 goes to -x (screen right)')
  assert.ok(Math.abs(Math.sin(c2.yaw) + 1) < 0.05, 'turned to face where it runs')
  const c3 = new CharacterController(fake())
  run(c3, 1, () => ({ forward: 1, sprint: true }))
  assert.ok(c3.z > c.z + 1, 'sprint is faster')
}
// jump and double jump
{
  const c = new CharacterController(fake())
  const e = run(c, 0.25, (t) => ({ jump: t < DT }))
  assert.ok(e.maxY > 0.9 && e.jumps === 1, `jump height ${e.maxY.toFixed(2)}`)
  const e2 = run(c, 1.5, (t) => ({ jump: t < DT }))
  assert.equal(e2.jumps, 1, 'double jump in the air')
  assert.ok(c.move.grounded, 'landed')
}
// flight: hold jump in the air
{
  const c = new CharacterController(fake('fire'))
  run(c, 1.2, () => ({ jump: true, jumpHeld: true }))
  assert.ok(c.move.y > 3, `fire jets climb (${c.move.y.toFixed(1)} m)`)
  const n = new CharacterController(fake('fire'), { canFly: false })
  run(n, 1.2, () => ({ jump: true, jumpHeld: true }))
  assert.ok(n.move.y < 2.6, 'no flight when canFly is false')
}
// 4-hit combo by tapping
for (const style of ['fire', 'water', 'earth', 'air'] as const) {
  const c = new CharacterController(fake(style))
  const e = run(c, 4, (t) => ({ attack: Math.round(t / DT) % 12 === 0 }))
  assert.ok(e.swings >= 4 && e.hits >= 4, `${style}: ${e.swings} swings, ${e.hits} hits`)
}
// dodge roll covers ~4 m
{
  const c = new CharacterController(fake())
  const e = run(c, 0.6, (t) => ({ dodge: t < DT, forward: 1 }))
  assert.equal(e.dodges, 1)
  assert.ok(c.z > 4, `roll distance ${c.z.toFixed(2)}`)
}
// block from the front, parry when pressed just before, hit from behind
{
  const c = new CharacterController(fake())
  run(c, 0.05, () => ({ block: true }))
  assert.equal(c.takeHit(0, 1), 'parried')
  run(c, 0.5, () => ({ block: true }))
  assert.equal(c.takeHit(0, 1), 'blocked')
  assert.equal(c.takeHit(0, -1), 'hit')
  c.stagger(0.5)
  const before = c.z
  run(c, 0.3, () => ({ forward: 1, attack: true }))
  assert.ok(Math.abs(c.z - before) < 0.6 && c.combo.step < 0, 'staggered: no moving or attacking')
}
console.log('controller tests: all passed')
