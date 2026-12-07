// Character movement rules: jump, double jump, dodge roll and air dash.
//
// Pure, like sim.ts and posts.ts: no DOM, no three.js, no randomness, so it runs in plain node.
// game.ts owns one MoveState per fighter, fills a MoveIntent from input (or the bot brain) each
// sim tick, calls stepMove, then uses s.vx / s.vz as the fighter's own horizontal velocity (adding
// knockback and sliding against obstacles as it does today) and s.y as height above the ground.
//
// World units are metres (a captain is about 1.9 tall). The ground is flat at y = 0.

export const MOVE = {
  // Gravity on the way up, and a heavier pull on the way down so jumps land with weight.
  gravity: 26,
  fallGravity: 40,
  maxFall: 24,
  // Launch speeds. 8.2 up at gravity 26 gives about a 1.3 m jump; the second jump adds about 0.95 m.
  jumpSpeed: 8.2,
  doubleJumpSpeed: 7.0,
  // Extra jumps allowed in the air (1 = double jump).
  airJumps: 1,
  // Grace windows: jump still counts as a ground jump just after running off an edge, and a press
  // just before landing is remembered and fires on touchdown.
  coyote: 0.1,
  buffer: 0.12,
  // How fast the fighter's own horizontal velocity moves toward what the stick asks for (m/s²).
  // A person needs about a quarter second to reach a run and stops (or cuts) a little quicker than
  // that: groundAccel when speeding up, groundDecel when slowing down or changing direction.
  groundAccel: 30,
  groundDecel: 44,
  airAccel: 16,
  // Landing: any landing slows you briefly; falling faster than hardLandSpeed is a heavy landing.
  landTime: 0.1,
  heavyLandTime: 0.26,
  landSlow: 0.6,
  heavyLandSlow: 0.3,
  hardLandSpeed: 12,
  // Ground dodge roll.
  dodgeTime: 0.38,
  dodgeDistance: 4.2,
  // Invulnerable from..to seconds into a roll.
  dodgeIFrom: 0,
  dodgeITo: 0.26,
  // A roll can be cancelled into a jump after this long.
  dodgeJumpCancel: 0.26,
  // Air dash: one per time in the air, gravity paused while it runs.
  airDashTime: 0.24,
  airDashDistance: 3.4,
  // Time after a dodge or air dash ends before the next one.
  dodgeCooldown: 0.45,
  // Bend-flight: hold Jump this long while in the air to start flying; the meter must have at
  // least flightMin left to start; it refills at flightRegen per second while on the ground.
  flightHold: 0.2,
  flightMin: 0.2,
  flightRegen: 0.55,
} as const

// ---- Bend-flight (Avatar style): each element "flies" its own way ----
//
// Hold Jump in the air (or press it with no double jump left) to fly while the meter lasts.
// Let go, run dry, dodge or land, and you fall normally. Vertical control is one rule for all:
// vy moves toward min(climb, max(sink, (ceiling - y) * 3)), so a high ceiling climbs, a ceiling of 0
// glides down at `sink`, and a low ceiling skims the ground.
export type FlightKind = 'jet' | 'glide' | 'spout' | 'surf'

export interface FlightProfile {
  kind: FlightKind
  // Seconds of flight on a full meter.
  duration: number
  // Horizontal top speed (m/s) and how fast you reach it (m/s²).
  speed: number
  accel: number
  // Upward kick when flight starts (vy is raised to at least this).
  lift: number
  // Highest climb speed, lowest sink speed (negative), target height above the ground, and how
  // fast vy follows its target (m/s²).
  climb: number
  sink: number
  ceiling: number
  vyAccel: number
}

export const FLIGHT: Record<'fire' | 'water' | 'earth' | 'air', FlightProfile> = {
  // Fire: jets from hands and feet. Climbs hard and fast, short fuel.
  fire: { kind: 'jet', duration: 2.2, speed: 12, accel: 28, lift: 6, climb: 6.5, sink: -3, ceiling: 7, vyAccel: 30 },
  // Air: glider. An updraft throws you up as it opens, then it barely sinks; fastest and longest.
  air: { kind: 'glide', duration: 5, speed: 13, accel: 18, lift: 9, climb: 0, sink: -1.2, ceiling: 0, vyAccel: 14 },
  // Water: a water spout rises under you and carries you at hover height.
  water: { kind: 'spout', duration: 3.2, speed: 8.5, accel: 20, lift: 5, climb: 5, sink: -3, ceiling: 4.5, vyAccel: 16 },
  // Earth: rides a floating slab of rock, skimming the ground; the start throws you up off a pillar.
  earth: { kind: 'surf', duration: 3, speed: 10.5, accel: 22, lift: 9, climb: 3, sink: -5, ceiling: 1.1, vyAccel: 12 },
}

export interface MoveState {
  // Height above the ground and vertical speed (positive is up).
  y: number
  vy: number
  grounded: boolean
  // The fighter's own horizontal velocity (no knockback), m/s.
  vx: number
  vz: number
  airJumpsUsed: number
  coyoteT: number
  bufferT: number
  // Seconds of landing recovery left, and how heavy that landing was (0 light .. 1 heavy).
  landT: number
  landImpact: number
  // Seconds into the current dodge, or -1 when not dodging.
  dodgeT: number
  dodgeAir: boolean
  dodgeDirX: number
  dodgeDirZ: number
  dodgeCd: number
  airDashUsed: boolean
  // Bend-flight: flying now, the meter (0..1), seconds flying, seconds Jump has been held in the air.
  flying: boolean
  flightMeter: number
  flightT: number
  jumpHoldT: number
  // One-tick events for sound, effects and animation. Cleared at the start of every stepMove.
  jumped: boolean
  doubleJumped: boolean
  landed: boolean
  dodged: boolean
  flightStarted: boolean
  flightEnded: boolean
}

export interface MoveIntent {
  // Horizontal velocity the stick asks for, m/s, already scaled by speed, sprint and swing slow.
  wantX: number
  wantZ: number
  // True only on the tick the button went down.
  jump: boolean
  dodge: boolean
  // Facing direction, used for a backstep when dodging with the stick centred.
  faceX: number
  faceZ: number
  // Jump is held down right now (for bend-flight), and this fighter's flight (none = cannot fly).
  jumpHeld?: boolean
  flight?: FlightProfile | null
}

export function makeMoveState(): MoveState {
  return {
    y: 0,
    vy: 0,
    grounded: true,
    vx: 0,
    vz: 0,
    airJumpsUsed: 0,
    coyoteT: 0,
    bufferT: 0,
    landT: 0,
    landImpact: 0,
    dodgeT: -1,
    dodgeAir: false,
    dodgeDirX: 0,
    dodgeDirZ: 1,
    dodgeCd: 0,
    airDashUsed: false,
    flying: false,
    flightMeter: 1,
    flightT: 0,
    jumpHoldT: 0,
    jumped: false,
    doubleJumped: false,
    landed: false,
    dodged: false,
    flightStarted: false,
    flightEnded: false,
  }
}

/** Back to standing still on the ground (respawn, match start). */
export function resetMove(s: MoveState): void {
  Object.assign(s, makeMoveState())
}

// Fraction of the dodge distance covered by fraction u of its time. Fast out, slow finish.
function dodgeEase(u: number): number {
  const t = u < 0 ? 0 : u > 1 ? 1 : u
  return t * (1.6 - 0.6 * t)
}

// Move (vx, vz) toward (wx, wz) as one vector: speeding up uses `up`, slowing or turning uses `down`.
function approachVel(s: MoveState, wx: number, wz: number, up: number, down: number, dt: number): void {
  const dx = wx - s.vx
  const dz = wz - s.vz
  const d = Math.hypot(dx, dz)
  if (d < 1e-9) return
  const speeding = wx * wx + wz * wz > s.vx * s.vx + s.vz * s.vz + 1e-6 && dx * s.vx + dz * s.vz >= 0
  const step = (speeding ? up : down) * dt
  if (d <= step) {
    s.vx = wx
    s.vz = wz
  } else {
    s.vx += (dx / d) * step
    s.vz += (dz / d) * step
  }
}

function approach(cur: number, want: number, maxStep: number): number {
  if (cur < want) return Math.min(want, cur + maxStep)
  return Math.max(want, cur - maxStep)
}

function launch(s: MoveState, speed: number): void {
  s.vy = speed
  s.grounded = false
  s.coyoteT = 0
  s.bufferT = 0
  s.landT = 0
}

/** Is the fighter in a roll's invulnerable window right now? */
export function isInvulnerable(s: MoveState): boolean {
  if (s.dodgeT < 0) return false
  if (s.dodgeAir) return s.dodgeT < MOVE.airDashTime * 0.6
  return s.dodgeT >= MOVE.dodgeIFrom && s.dodgeT <= MOVE.dodgeITo
}

/** Is a dodge or air dash running (the game should not start a swing during one)? */
export function isDodging(s: MoveState): boolean {
  return s.dodgeT >= 0
}

/** Speed multiplier from landing recovery, for the game's own use (e.g. bots). */
export function landingSlow(s: MoveState): number {
  if (s.landT <= 0) return 1
  return MOVE.landSlow + (MOVE.heavyLandSlow - MOVE.landSlow) * s.landImpact
}

function startDodge(s: MoveState, it: MoveIntent): void {
  let dx = it.wantX
  let dz = it.wantZ
  let len = Math.hypot(dx, dz)
  if (len < 0.5) {
    // Stick centred: step back away from where you face.
    dx = -it.faceX
    dz = -it.faceZ
    len = Math.hypot(dx, dz)
  }
  if (len < 1e-6) {
    dx = 0
    dz = -1
    len = 1
  }
  s.dodgeDirX = dx / len
  s.dodgeDirZ = dz / len
  s.dodgeT = 0
  s.dodgeAir = !s.grounded
  s.dodged = true
  s.landT = 0
  if (s.flying) endFlight(s)
  if (s.dodgeAir) {
    s.airDashUsed = true
    s.vy = 0
  }
}

function endDodge(s: MoveState): void {
  const dur = s.dodgeAir ? MOVE.airDashTime : MOVE.dodgeTime
  const dist = s.dodgeAir ? MOVE.airDashDistance : MOVE.dodgeDistance
  // Carry a little of the exit speed so it does not stop dead.
  const exit = (dist / dur) * 0.4
  s.vx = s.dodgeDirX * exit
  s.vz = s.dodgeDirZ * exit
  s.dodgeT = -1
  s.dodgeCd = MOVE.dodgeCooldown
}

function endFlight(s: MoveState): void {
  s.flying = false
  s.flightEnded = true
  s.jumpHoldT = 0
}

/** Stop flying now (an air slam dives out of flight, a stagger knocks you out of it). */
export function stopFlight(s: MoveState): void {
  if (s.flying) endFlight(s)
}

/** Seconds of flight left on the meter (0 if this fighter cannot fly). */
export function flightLeft(s: MoveState, f: FlightProfile | null | undefined): number {
  return f ? s.flightMeter * f.duration : 0
}

export function stepMove(s: MoveState, it: MoveIntent, dt: number): void {
  s.jumped = false
  s.doubleJumped = false
  s.landed = false
  s.dodged = false
  s.flightStarted = false
  s.flightEnded = false
  if (dt <= 0) return
  const fl = it.flight ?? null

  s.dodgeCd = Math.max(0, s.dodgeCd - dt)
  s.coyoteT = Math.max(0, s.coyoteT - dt)
  s.bufferT = Math.max(0, s.bufferT - dt)
  s.landT = Math.max(0, s.landT - dt)
  if (it.jump) s.bufferT = MOVE.buffer

  // Start a dodge.
  if (it.dodge && s.dodgeT < 0 && s.dodgeCd <= 0 && (s.grounded || !s.airDashUsed)) startDodge(s, it)

  // Jumps. During a ground roll, only after the cancel point (which ends the roll).
  const rolling = s.dodgeT >= 0
  const canCancel = rolling && !s.dodgeAir && s.dodgeT >= MOVE.dodgeJumpCancel
  if (s.bufferT > 0 && (!rolling || canCancel)) {
    if (s.grounded || s.coyoteT > 0) {
      if (canCancel) endDodge(s)
      launch(s, MOVE.jumpSpeed)
      s.jumped = true
    } else if (!rolling && s.airJumpsUsed < MOVE.airJumps) {
      s.airJumpsUsed++
      launch(s, MOVE.doubleJumpSpeed)
      s.doubleJumped = true
    }
  }

  // Bend-flight: start on a long hold in the air, or a press with no double jump left.
  const held = !!it.jumpHeld
  if (fl && !s.grounded && held) s.jumpHoldT += dt
  else s.jumpHoldT = 0
  if (s.flying) {
    s.flightT += dt
    s.flightMeter = Math.max(0, s.flightMeter - dt / fl!.duration)
    if (!fl || !held || s.flightMeter <= 0 || s.grounded) endFlight(s)
  } else if (fl && !s.grounded && s.dodgeT < 0 && s.flightMeter >= MOVE.flightMin) {
    const pressedSpent = it.jump && !s.jumped && !s.doubleJumped && s.airJumpsUsed >= MOVE.airJumps
    if (s.jumpHoldT >= MOVE.flightHold || pressedSpent) {
      s.flying = true
      s.flightStarted = true
      s.flightT = 0
      s.bufferT = 0
      s.vy = Math.max(s.vy, fl.lift)
    }
  }
  if (s.grounded && !s.flying) s.flightMeter = Math.min(1, s.flightMeter + MOVE.flightRegen * dt)

  // Horizontal motion.
  if (s.flying && fl) {
    const len = Math.hypot(it.wantX, it.wantZ)
    const k = len > 0.1 ? (fl.speed * Math.min(1, len / 3)) / len : 0
    const a = fl.accel * dt
    s.vx = approach(s.vx, it.wantX * k, a)
    s.vz = approach(s.vz, it.wantZ * k, a)
  } else if (s.dodgeT >= 0) {
    const dur = s.dodgeAir ? MOVE.airDashTime : MOVE.dodgeTime
    const dist = s.dodgeAir ? MOVE.airDashDistance : MOVE.dodgeDistance
    const t0 = s.dodgeT
    const t1 = Math.min(dur, t0 + dt)
    // Exact distance this tick, whatever the frame rate.
    const speed = (dist * (dodgeEase(t1 / dur) - dodgeEase(t0 / dur))) / dt
    s.vx = s.dodgeDirX * speed
    s.vz = s.dodgeDirZ * speed
    s.dodgeT = t1
    if (s.dodgeAir) s.vy = 0
    if (t1 >= dur) endDodge(s)
  } else {
    const slow = landingSlow(s)
    if (s.grounded) approachVel(s, it.wantX * slow, it.wantZ * slow, MOVE.groundAccel, MOVE.groundDecel, dt)
    else approachVel(s, it.wantX * slow, it.wantZ * slow, MOVE.airAccel, MOVE.airAccel, dt)
  }

  // Vertical motion.
  const airDashing = s.dodgeT >= 0 && s.dodgeAir
  if (!s.grounded && !airDashing) {
    if (s.flying && fl) {
      const target = Math.min(fl.climb, Math.max(fl.sink, (fl.ceiling - s.y) * 3))
      s.vy = approach(s.vy, target, fl.vyAccel * dt)
    } else {
      const g = s.vy > 0 ? MOVE.gravity : MOVE.fallGravity
      s.vy = Math.max(-MOVE.maxFall, s.vy - g * dt)
    }
    s.y += s.vy * dt
    if (s.y <= 0) {
      const fall = -s.vy
      s.y = 0
      s.vy = 0
      s.grounded = true
      s.airJumpsUsed = 0
      s.airDashUsed = false
      s.landed = true
      if (s.flying) endFlight(s)
      const impact = Math.min(1, Math.max(0, fall / MOVE.hardLandSpeed))
      s.landImpact = impact
      s.landT = impact >= 1 ? MOVE.heavyLandTime : MOVE.landTime * impact
      // A jump pressed just before touchdown fires now.
      if (s.bufferT > 0 && s.dodgeT < 0) {
        launch(s, MOVE.jumpSpeed)
        s.jumped = true
      }
    }
  }
}

/**
 * The ground dropped away under a grounded fighter (walked off a ledge). Starts the fall with the
 * coyote window open. Not needed on today's flat map; here for when the map gets height.
 */
export function leaveGround(s: MoveState, groundGap: number): void {
  if (!s.grounded || s.vy > 0) return
  s.grounded = false
  s.y = groundGap
  s.coyoteT = MOVE.coyote
}

/**
 * Throw the fighter upward (Air's rising finisher). Keeps the double jump and air dash available,
 * so the finisher can lead into them. Does nothing if already rising faster.
 */
export function launchUp(s: MoveState, speed: number): void {
  if (s.vy >= speed) return
  s.vy = speed
  s.grounded = false
  s.coyoteT = 0
  s.landT = 0
}
