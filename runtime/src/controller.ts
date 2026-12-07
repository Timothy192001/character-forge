// CharacterController: the full movement and sword-combat feel from Elemental Bastions, for any game.
//
//   const hero = await loadCharacter('./characters/fire_samurai.json')
//   const ctl = new CharacterController(hero, { groundAt: (x, z) => myTerrainHeight(x, z) })
//   scene.add(hero.root)
//   // every frame:
//   ctl.update(dt, input.read(), camera.yaw)
//
// What it does each frame:
//   - moves with human-like momentum (about a quarter second to reach a run, quicker to stop or cut)
//   - jump, double jump (front flip), coyote time and jump buffering, heavier fall, landing recovery
//   - dodge roll on the ground (brief invulnerability), air dash in the air
//   - block (hold) and timed parry (press just before a hit lands)
//   - 4-hit sword combo per fighting style, with lunges, a launching finisher for air
//   - optional flight (hold jump in the air), different per fighting style
//   - faces where it runs; faces where the camera looks while fighting
//   - feeds the animator: blended stance / walk / jog / sprint, actions, head look, feet on slopes
// The rules live in pure files (move.ts, guard.ts, combo.ts) you can tune or unit-test.
import type { Character } from './character.ts'
import { FLIGHT, MOVE, isDodging, isInvulnerable, launchUp, makeMoveState, stepMove, stopFlight, type MoveIntent, type MoveState } from './move.ts'
import { GUARD, dropGuard, makeGuard, resolveGuard, stepGuard, type GuardResult, type GuardState } from './guard.ts'
import { COMBOS, cancelCombo, comboActive, makeCombo, stepCombo, type ComboHit, type ComboState } from './combo.ts'
import { makeAnimState, type AnimState } from './animator.ts'

/** One frame of player (or AI) input. Edges (jump, dodge, attack) are true only on the frame pressed. */
export interface ControlInput {
  /** -1..1 stick / keys: forward is away from the camera, strafe is to the right. */
  forward: number
  strafe: number
  sprint: boolean
  jump: boolean
  jumpHeld: boolean
  dodge: boolean
  block: boolean
  attack: boolean
}

export function emptyInput(): ControlInput {
  return { forward: 0, strafe: 0, sprint: false, jump: false, jumpHeld: false, dodge: false, block: false, attack: false }
}

export interface ControllerOptions {
  /** Run speed in m/s (default 5.2). Sprint multiplies it. */
  speed?: number
  sprintMultiplier?: number
  /** Allow flight (hold jump in the air). Default true. */
  canFly?: boolean
  /** Ground height under a point, for hills. Default: flat ground at y = 0. */
  groundAt?: (x: number, z: number) => number
  /** Where to start. */
  x?: number
  z?: number
  yaw?: number
}

/** Things that happened this frame, for your sounds, effects and damage. */
export interface ControllerEvents {
  jumped: boolean
  doubleJumped: boolean
  landed: boolean
  heavyLanding: boolean
  dodged: boolean
  flightStarted: boolean
  flightEnded: boolean
  /** A combo hit began (index 0..3), or -1. */
  swingStarted: number
  /** A combo hit's blade connected this frame (index 0..3), or -1: deal damage now. */
  swingConnected: number
  /** The hit that connected (damage / reach / arc multipliers), or null. */
  hit: ComboHit | null
  parried: boolean
  blocked: boolean
}

// Turn toward an angle with an eased finish: k = how quickly it closes the gap (1/s), maxRate = rad/s.
function turnToward(cur: number, target: number, dt: number, k: number, maxRate: number): number {
  const d = Math.atan2(Math.sin(target - cur), Math.cos(target - cur))
  const step = d * (1 - Math.exp(-k * dt))
  const lim = maxRate * dt
  return cur + Math.max(-lim, Math.min(lim, step))
}

const ATTACK_BUFFER = 0.3

export class CharacterController {
  x: number
  z: number
  yaw: number
  readonly move: MoveState = makeMoveState()
  readonly guard: GuardState = makeGuard()
  readonly combo: ComboState = makeCombo()
  readonly events: ControllerEvents = {
    jumped: false, doubleJumped: false, landed: false, heavyLanding: false, dodged: false, flightStarted: false,
    flightEnded: false, swingStarted: -1, swingConnected: -1, hit: null, parried: false, blocked: false,
  }
  alive = true
  /** Seconds of stagger left (can't move or attack), e.g. after your attack was parried. */
  staggerT = 0
  speed: number
  sprintMultiplier: number
  canFly: boolean
  groundAt: (x: number, z: number) => number
  private anim: AnimState = makeAnimState()
  private intent: MoveIntent = { wantX: 0, wantZ: 0, jump: false, dodge: false, faceX: 0, faceZ: 1 }
  private attackBuf = 0
  private hurtT = 0
  // Leaning: into speeding up, back when stopping, into turns (radians, smoothed).
  private leanX = 0
  private leanZ = 0
  private pvx = 0
  private pvz = 0
  // Lunge / knockback velocity on top of the character's own movement (decays quickly).
  private kx = 0
  private kz = 0

  constructor(readonly character: Character, opts: ControllerOptions = {}) {
    this.speed = opts.speed ?? 5.2
    this.sprintMultiplier = opts.sprintMultiplier ?? 1.32
    this.canFly = opts.canFly ?? true
    this.groundAt = opts.groundAt ?? (() => 0)
    this.x = opts.x ?? 0
    this.z = opts.z ?? 0
    this.yaw = opts.yaw ?? 0
    this.place()
  }

  get style() {
    return this.character.meta.fightingStyle
  }

  /** Is the character in a dodge's invulnerable moment right now (hits should miss)? */
  get invulnerable(): boolean {
    return isInvulnerable(this.move)
  }

  /**
   * Run one frame. camYaw: the camera's heading (radians; 0 looks along +z), so "forward" on the
   * stick means away from the camera. Pass the character's own yaw for an AI with no camera.
   */
  update(dt: number, input: ControlInput, camYaw: number): void {
    const ev = this.events
    ev.swingStarted = -1
    ev.swingConnected = -1
    ev.hit = null
    ev.parried = false
    ev.blocked = false
    if (dt <= 0) return
    dt = Math.min(dt, 0.1)
    this.staggerT = Math.max(0, this.staggerT - dt)
    this.hurtT = Math.max(0, this.hurtT - dt)
    const hits = COMBOS[this.style]
    const stunned = this.staggerT > 0 || !this.alive

    // ---- speed this frame ----
    let speed = this.speed
    if (comboActive(this.combo)) speed *= hits[this.combo.step].move
    if (stunned) speed = 0
    const wantBlock = input.block && !isDodging(this.move) && !comboActive(this.combo) && !stunned
    stepGuard(this.guard, wantBlock, dt)
    if (this.guard.holding) speed *= GUARD.blockMoveSlow
    const mag = Math.min(1, Math.hypot(input.forward, input.strafe))
    if (input.sprint && mag > 0.2 && !this.guard.holding) speed *= this.sprintMultiplier

    // ---- movement (move.ts) ----
    const fx = Math.sin(camYaw), fz = Math.cos(camYaw)
    const rx = -Math.cos(camYaw), rz = Math.sin(camYaw)
    let f = input.forward, s = input.strafe
    const raw = Math.hypot(f, s)
    if (raw > 1) { f /= raw; s /= raw }
    const it = this.intent
    it.wantX = (fx * f + rx * s) * speed
    it.wantZ = (fz * f + rz * s) * speed
    it.jump = input.jump && !stunned
    it.dodge = input.dodge && !stunned
    it.jumpHeld = input.jumpHeld && !stunned
    it.flight = this.canFly ? FLIGHT[this.style] : null
    it.faceX = Math.sin(this.yaw)
    it.faceZ = Math.cos(this.yaw)
    if (stunned) stopFlight(this.move)
    stepMove(this.move, it, dt)
    const mv = this.move
    if (mv.dodged) {
      dropGuard(this.guard)
      cancelCombo(this.combo)
    }

    // ---- sword combo (combo.ts): a tap is buffered briefly so an early tap still chains ----
    if (input.attack) this.attackBuf = ATTACK_BUFFER
    else this.attackBuf = Math.max(0, this.attackBuf - dt)
    const canAttack = !isDodging(mv) && !this.guard.holding && !stunned
    stepCombo(this.combo, hits, canAttack && this.attackBuf > 0, dt)
    if (this.combo.started >= 0) {
      this.attackBuf = 0
      ev.swingStarted = this.combo.started
      // Snap to the aim and lunge forward.
      this.yaw = turnToward(this.yaw, camYaw, 1, 30, 30)
      const l = hits[this.combo.started].lunge / 0.15
      this.kx += Math.sin(this.yaw) * l
      this.kz += Math.cos(this.yaw) * l
    }
    if (this.combo.connected >= 0) {
      const h = hits[this.combo.connected]
      ev.swingConnected = this.combo.connected
      ev.hit = h
      if (h.launch > 0) launchUp(mv, h.launch)
    }

    // ---- position: own velocity + decaying lunge / knockback ----
    const decay = Math.exp(-dt / 0.12)
    this.x += (mv.vx + this.kx) * dt
    this.z += (mv.vz + this.kz) * dt
    this.kx *= decay
    this.kz *= decay

    // ---- facing: where you run; where the camera looks while fighting ----
    const fighting = comboActive(this.combo) || this.guard.holding || stunned
    const sp = Math.hypot(mv.vx, mv.vz)
    if (fighting && this.alive) this.yaw = turnToward(this.yaw, camYaw, dt, 16, 14)
    else if (sp > 0.5) this.yaw = turnToward(this.yaw, Math.atan2(mv.vx, mv.vz), dt, mv.flying ? 5 : 11, mv.grounded ? 11 : 7)

    // ---- lean into acceleration and turns, like a runner ----
    const ax = (mv.vx - this.pvx) / dt, az = (mv.vz - this.pvz) / dt
    this.pvx = mv.vx; this.pvz = mv.vz
    const fwdA = ax * Math.sin(this.yaw) + az * Math.cos(this.yaw)     // along the facing
    const leftA = ax * Math.cos(this.yaw) - az * Math.sin(this.yaw)    // toward the character's left
    const grounded = mv.grounded && !isDodging(mv) && this.alive
    const k = grounded ? 1 : mv.flying ? 1.6 : 0.3
    const wantX = Math.max(-0.08, Math.min(0.11, fwdA * 0.006 * k))
    const wantZ = Math.max(-0.14, Math.min(0.14, -leftA * 0.008 * k))
    const ease = 1 - Math.exp(-6 * dt)
    this.leanX += (wantX - this.leanX) * ease
    this.leanZ += (wantZ - this.leanZ) * ease
    this.character.model.rotation.set(this.leanX, 0, this.leanZ)

    // ---- events ----
    ev.jumped = mv.jumped
    ev.doubleJumped = mv.doubleJumped
    ev.landed = mv.landed
    ev.heavyLanding = mv.landed && mv.landImpact >= 1
    ev.dodged = mv.dodged
    ev.flightStarted = mv.flightStarted
    ev.flightEnded = mv.flightEnded

    // ---- animation ----
    const a = this.anim
    a.alive = this.alive
    a.speed = sp
    a.grounded = mv.grounded
    a.vy = mv.vy
    a.dodging = isDodging(mv)
    a.dodgeAir = mv.dodgeAir
    a.dodgeDur = MOVE.dodgeTime
    a.blocking = this.guard.holding
    a.stunned = this.staggerT > 0
    a.hurt = this.hurtT > 0
    a.comboStep = this.combo.step
    a.comboT = this.combo.t
    a.comboDur = this.combo.step >= 0 ? hits[this.combo.step].dur : 0.5
    a.jumped = mv.jumped
    a.doubleJumped = mv.doubleJumped
    a.landed = mv.landed
    a.heavyLanding = mv.landImpact >= 1
    a.dodged = mv.dodged
    a.charging = false
    a.cast = ''
    a.flying = mv.flying ? FLIGHT[this.style].kind : ''
    a.lookYaw = Math.atan2(Math.sin(camYaw - this.yaw), Math.cos(camYaw - this.yaw))
    a.groundAt = this.groundAt
    a.baseY = this.groundAt(this.x, this.z)
    this.place()
    this.character.animator.update(dt, a)
  }

  /**
   * Play a karate strike (Kata_Punch, Kata_Palm, Kata_FrontKick, Kata_SpinKick, Kata_FlyKick,
   * Kata_StompPunch) timed so the blow lands `leadSeconds` from now. Call it, then update() as usual.
   */
  strike(kata: string, leadSeconds = 0.1): void {
    this.anim.cast = kata
    this.anim.castLead = leadSeconds
    this.character.animator.update(1e-4, this.anim)
    this.anim.cast = ''
  }

  /**
   * Something hits this character from direction (fromX, fromZ) (world, pointing from the character
   * toward the attacker). Returns 'hit', 'blocked' or 'parried' (or 'hit' with no effect while
   * invulnerable: check `invulnerable` first if you want misses). Plays the reaction; on a hit or
   * block, optional knockback (m/s) pushes the character away.
   */
  takeHit(fromX: number, fromZ: number, knockback = 0): GuardResult {
    const r = resolveGuard(this.guard, Math.sin(this.yaw), Math.cos(this.yaw), fromX, fromZ)
    this.events.parried = r === 'parried'
    this.events.blocked = r === 'blocked'
    if (r === 'parried') return r
    const len = Math.hypot(fromX, fromZ) || 1
    const k = knockback * (r === 'blocked' ? GUARD.blockKnock : 1)
    this.kx -= (fromX / len) * k
    this.kz -= (fromZ / len) * k
    if (r === 'hit') {
      this.hurtT = 0.3
      cancelCombo(this.combo)
    }
    return r
  }

  /** Stagger for a while (e.g. your swing was parried): no moving or attacking. */
  stagger(seconds = GUARD.parryStagger): void {
    this.staggerT = Math.max(this.staggerT, seconds)
    cancelCombo(this.combo)
    dropGuard(this.guard)
  }

  kill(): void {
    this.alive = false
    cancelCombo(this.combo)
    dropGuard(this.guard)
    stopFlight(this.move)
  }

  revive(x = this.x, z = this.z): void {
    this.character.animator.springs.reset()
    this.alive = true
    this.x = x
    this.z = z
    this.staggerT = 0
    this.place()
  }

  /** Height of the character's feet in the world. */
  get y(): number {
    return this.groundAt(this.x, this.z) + this.move.y
  }

  private place(): void {
    const r = this.character.root
    r.position.set(this.x, this.groundAt(this.x, this.z) + this.move.y, this.z)
    r.rotation.y = this.yaw
  }
}
