// Block and timed parry rules.
//
// Pure, like move.ts: no DOM, no three.js, no randomness. game.ts keeps one GuardState per fighter,
// calls stepGuard every sim tick with whether block is held, and asks resolveGuard when a hit
// lands. Holding block soaks most of a hit from the front. Pressing block just before a hit lands
// is a parry: no damage, and a melee attacker is staggered. Mashing the button does not parry:
// a new press only opens the window again after a short rest.

export const GUARD = {
  // Seconds after the block press during which a hit is parried.
  parryWindow: 0.18,
  // A press only opens a new parry window this long after the last one opened.
  parryRetry: 0.45,
  // Blocks hits from within this angle of straight ahead (half-angle, radians). 65° each side.
  blockHalfAngle: (65 * Math.PI) / 180,
  // Share of damage and knockback that gets through a block.
  blockDamage: 0.2,
  blockKnock: 0.35,
  // Move speed while holding block.
  blockMoveSlow: 0.5,
  // How long a parried melee attacker is staggered (cannot move or swing).
  parryStagger: 0.75,
  // Bonus: a successful parry makes the next swing come out this much sooner (cooldown cut).
  parryRiposte: 0.5,
} as const

export interface GuardState {
  holding: boolean
  // Seconds left in the parry window (0 = closed).
  parryT: number
  // Seconds since the last parry window opened.
  sincePress: number
  // One-tick events for sound and effects. Cleared every stepGuard.
  blocked: boolean
  parried: boolean
}

export type GuardResult = 'hit' | 'blocked' | 'parried'

export function makeGuard(): GuardState {
  return { holding: false, parryT: 0, sincePress: 99, blocked: false, parried: false }
}

export function resetGuard(g: GuardState): void {
  Object.assign(g, makeGuard())
}

/** Call once per sim tick. held: is the block button down right now. */
export function stepGuard(g: GuardState, held: boolean, dt: number): void {
  g.blocked = false
  g.parried = false
  g.parryT = Math.max(0, g.parryT - dt)
  g.sincePress += dt
  if (held && !g.holding && g.sincePress >= GUARD.parryRetry) {
    g.parryT = GUARD.parryWindow
    g.sincePress = 0
  }
  g.holding = held
}

/** Drop the guard (stagger, dodge, swing): no blocking, and an open parry window closes. */
export function dropGuard(g: GuardState): void {
  g.holding = false
  g.parryT = 0
}

/**
 * A hit is about to land. face: the defender's facing (unit). from: direction from the defender to
 * where the hit came from (any length; zero means "no direction", e.g. standing in lava, which
 * cannot be blocked). Records the outcome in g.blocked / g.parried.
 */
export function resolveGuard(g: GuardState, faceX: number, faceZ: number, fromX: number, fromZ: number): GuardResult {
  if (!g.holding) return 'hit'
  const len = Math.hypot(fromX, fromZ)
  if (len < 1e-6) return 'hit'
  const cos = (faceX * fromX + faceZ * fromZ) / len
  if (cos < Math.cos(GUARD.blockHalfAngle)) return 'hit'
  if (g.parryT > 0) {
    g.parried = true
    return 'parried'
  }
  g.blocked = true
  return 'blocked'
}
