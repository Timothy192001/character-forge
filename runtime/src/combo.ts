// The 4-hit sword combo, different for each fighting style (fire, water, earth, air).
//
// Pure, like move.ts and guard.ts: no DOM, no three.js, no randomness. game.ts keeps one
// ComboState for the player, calls stepCombo each sim tick with whether attack is pressed (held
// counts), and acts on the one-tick events: `started` (begin the animation and lunge) and
// `connected` (deal the hit). Each hit's numbers are multipliers on the fighter's own damage and
// reach, so the existing element balance (elements.ts) still applies.
//
// Earth: slow, heavy, wide, ending in a ground slam that hits all around.
// Fire: quick and aggressive, ending in a full spin that hits all around and burns longer.
// Air: fastest and lightest, ending in a rising cut that carries you into the air.
// Water: curved, flowing cuts, ending in a low, very wide sweep that slows longer.

import type { FightingStyle, StrikeKind } from './types.ts'

export interface ComboHit {
  kind: StrikeKind
  // Seconds the hit takes, and when in it the blade connects.
  dur: number
  hitAt: number
  // Multipliers on the fighter's damage and knockback, and extra reach in metres.
  damage: number
  knock: number
  reach: number
  // Arc: the cosine the target must be inside (1 = dead ahead only, 0 = 180° front, -1 = all round).
  minDot: number
  // Forward push at the start of the hit, metres (roughly).
  lunge: number
  // Move speed while swinging (multiplier).
  move: number
  // Finisher extras: burn / slow multipliers, upward launch speed for the player (m/s), shake.
  burn: number
  slow: number
  launch: number
  shake: number
}

export const COMBO_TUNING = {
  // After a hit ends with no press queued, a press within this long still continues the combo.
  grace: 0.28,
  // Rest after the 4th hit before a new combo can start.
  finisherRecover: 0.32,
} as const

function hit(kind: StrikeKind, dur: number, hitAt: number, damage: number, extra: Partial<ComboHit> = {}): ComboHit {
  return {
    kind,
    dur,
    hitAt,
    damage,
    knock: 1,
    reach: 0,
    minDot: 0.32,
    lunge: 0.4,
    move: 0.74,
    burn: 1,
    slow: 1,
    launch: 0,
    shake: 0,
    ...extra,
  }
}

export const COMBOS: Record<FightingStyle, readonly ComboHit[]> = {
  earth: [
    hit('overhead', 0.62, 0.3, 1.0, { minDot: 0.1, reach: 0.2, lunge: 0.5, move: 0.5 }),
    hit('horizontal', 0.64, 0.32, 1.05, { minDot: -0.2, knock: 1.2, lunge: 0.3, move: 0.5 }),
    hit('rising', 0.6, 0.28, 1.1, { minDot: 0.1, lunge: 0.6, move: 0.5 }),
    hit('slam', 0.95, 0.5, 1.9, { minDot: -1.01, reach: 0.9, knock: 2.6, lunge: 0.4, move: 0.15, shake: 0.45 }),
  ],
  fire: [
    hit('diagonal', 0.42, 0.17, 0.85, { lunge: 0.7 }),
    hit('reverse', 0.4, 0.16, 0.85, { lunge: 0.7 }),
    hit('thrust', 0.46, 0.2, 1.0, { minDot: 0.6, reach: 0.6, lunge: 1.2 }),
    hit('spin', 0.7, 0.3, 1.6, { minDot: -1.01, reach: 0.4, knock: 1.5, lunge: 0.5, move: 0.6, burn: 1.5, shake: 0.3 }),
  ],
  air: [
    hit('diagonal', 0.34, 0.13, 0.7, { minDot: 0.35, lunge: 0.5, move: 0.85 }),
    hit('reverse', 0.34, 0.13, 0.7, { minDot: 0.35, lunge: 0.5, move: 0.85 }),
    hit('thrust', 0.4, 0.16, 0.85, { minDot: 0.55, reach: 0.5, lunge: 1.0, move: 0.85 }),
    hit('rising', 0.62, 0.22, 1.5, { minDot: 0.1, reach: 0.3, knock: 1.4, lunge: 0.6, move: 0.9, launch: 7.5, shake: 0.2 }),
  ],
  water: [
    hit('horizontal', 0.5, 0.2, 0.9, { minDot: 0.15, lunge: 0.5 }),
    hit('backhand', 0.5, 0.2, 0.9, { minDot: 0.15, lunge: 0.5 }),
    hit('overhead', 0.54, 0.24, 1.05, { minDot: 0.2, lunge: 0.6 }),
    hit('sweep', 0.78, 0.34, 1.5, { minDot: -0.4, reach: 0.6, lunge: 0.4, move: 0.4, slow: 1.6, shake: 0.25 }),
  ],
}

export interface ComboState {
  // Hit in progress (0..3), or -1 between hits.
  step: number
  // Seconds into the current hit.
  t: number
  // Attack pressed during this hit after it connected: go straight into the next one.
  queued: boolean
  // The hit that last finished, and how long a press can still continue from it.
  last: number
  graceT: number
  // Rest left after a finisher.
  recoverT: number
  // One-tick events (-1 = none): the hit that started, the hit whose blade connected.
  started: number
  connected: number
}

export function makeCombo(): ComboState {
  return { step: -1, t: 0, queued: false, last: -1, graceT: 0, recoverT: 0, started: -1, connected: -1 }
}

/** Stop the combo where it is (dodge, stagger, death). A hit that has not connected is lost. */
export function cancelCombo(c: ComboState): void {
  c.step = -1
  c.t = 0
  c.queued = false
  c.last = -1
  c.graceT = 0
}

export function resetCombo(c: ComboState): void {
  Object.assign(c, makeCombo())
}

/** Is a hit animating right now? */
export function comboActive(c: ComboState): boolean {
  return c.step >= 0
}

/** Has the current hit already dealt its damage? */
export function comboConnected(c: ComboState, hits: readonly ComboHit[]): boolean {
  return c.step >= 0 && c.t >= hits[c.step].hitAt
}

function start(c: ComboState, step: number): void {
  c.step = step
  c.t = 0
  c.queued = false
  c.graceT = 0
  c.started = step
}

export function stepCombo(c: ComboState, hits: readonly ComboHit[], pressed: boolean, dt: number): void {
  c.started = -1
  c.connected = -1
  c.recoverT = Math.max(0, c.recoverT - dt)

  if (c.step < 0) {
    c.graceT = Math.max(0, c.graceT - dt)
    if (pressed && c.recoverT <= 0) {
      const next = c.graceT > 0 && c.last >= 0 && c.last < hits.length - 1 ? c.last + 1 : 0
      start(c, next)
    }
    return
  }

  const h = hits[c.step]
  const prev = c.t
  c.t += dt
  if (prev < h.hitAt && c.t >= h.hitAt) c.connected = c.step
  // Presses only queue once the blade has landed, so a held button does not skip hits.
  if (pressed && c.t >= h.hitAt) c.queued = true
  if (c.t >= h.dur) {
    const done = c.step
    if (c.queued && done < hits.length - 1) {
      start(c, done + 1)
      return
    }
    c.step = -1
    c.t = 0
    c.queued = false
    c.last = done
    if (done === hits.length - 1) {
      c.graceT = 0
      c.recoverT = COMBO_TUNING.finisherRecover
    } else c.graceT = COMBO_TUNING.grace
  }
}
