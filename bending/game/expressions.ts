// Faces for the fighters: expressions by name, blinking, breath, eyes that wander, knuckles that show in a fist.
//
//   const face = new Expressions(model)                 // any fighter's file from bending/fighters/, loaded with the plain GLTFLoader
//   face.setExpression('effort', 0.8)                   // neutral, focus, effort, pain, smirk; strength 0 to 1
//   face.setExpression('pain', 1, { hold: 0.4 })        // goes back to what was there before after 0.4 s
//   face.update(dt)                                     // every frame, after the animation
//
// This file needs nothing but three.js and can be copied alone. Fighters from bending-library.ts have a face already: `fighter.face`, and
// `fighter.setExpression(...)`.
//
// In the files every expression is two morph targets, `effort` for brows, lids and cheeks and `effort_mouth` for lips and jaw. Engines
// without this file move both by the same weight.
import type * as T from 'three'

export type Expression = 'neutral' | 'focus' | 'effort' | 'pain' | 'smirk'
export const EXPRESSIONS: Expression[] = ['neutral', 'focus', 'effort', 'pain', 'smirk']
/** Other words for the same faces. */
const ALSO: Record<string, Expression> = { relaxed: 'neutral', combat: 'focus', intensity: 'focus', shout: 'effort', attack: 'effort', hit: 'pain', flinch: 'pain', victory: 'smirk', confident: 'smirk' }
export type ExpressionName = Expression | 'relaxed' | 'combat' | 'intensity' | 'shout' | 'attack' | 'hit' | 'flinch' | 'victory' | 'confident'
export type Change = {
  /** Seconds until the new face is there; without it a flinch is fast and a smirk slow. */
  fade?: number
  /** Seconds after which the face before comes back. */
  hold?: number
}

const FADE: Record<Expression, number> = { neutral: 0.35, focus: 0.25, effort: 0.09, pain: 0.07, smirk: 0.4 }
const FINGERS = ['index', 'middle', 'ring', 'pinky']
const BLINK = { shut: 0.07, rest: 0.04, open: 0.16 } // seconds
const clamp = (x: number) => Math.min(Math.max(x, 0), 1)
const smooth = (x: number) => ((x = clamp(x)), x * x * (3 - 2 * x))

type Mesh = T.Mesh & { skeleton?: T.Skeleton }
type Finger = { bone: T.Object3D; rest: [number, number, number, number] }

export class Expressions {
  /** Switch off what your game does itself. */
  blinking = true
  breathing = true
  gazing = true
  hands = true
  /** The lower face is behind a mask: lips and jaw stay shut. */
  masked = false
  /** 0 calm .. 1 out of breath. Shouting raises it, rest lowers it; set it after a sprint if you like. */
  exertion = 0

  private meshes: { mesh: Mesh; index: Record<string, number> }[] = []
  private closed: Record<string, number> = {}
  private now: Record<Expression, number> = { neutral: 0, focus: 0, effort: 0, pain: 0, smirk: 0 }
  private want: { name: Expression; strength: number; fade: number } = { name: 'neutral', strength: 1, fade: 0.3 }
  private back?: { name: Expression; strength: number; left: number }
  private fingers: Record<'l' | 'r', Finger[]> = { l: [], r: [] }
  private wait: number
  private lid = -1 // seconds since the blink began; below 0: none
  private twice = false
  private breath = 0
  private eyes = { side: 0, up: 0, toSide: 0, toUp: 0, wait: 0.8 }
  private aim?: { side: number; up: number }
  private random: () => number

  /** root: the loaded fighter. random: for tests that must come out the same every time. */
  constructor(root: T.Object3D, random: () => number = Math.random) {
    this.random = random
    this.wait = 1 + 3 * random()
    let bones: T.Skeleton | undefined
    root.traverse((o) => {
      const mesh = o as Mesh
      bones ??= mesh.skeleton
      if (!mesh.morphTargetDictionary || !mesh.morphTargetInfluences) return
      this.meshes.push({ mesh, index: mesh.morphTargetDictionary })
      Object.assign(this.closed, mesh.userData.closed)
    })
    if (bones) for (const side of ['l', 'r'] as const) for (const f of FINGERS) this.addFinger(bones, side, `${f}_02_${side}`)
  }

  /** How the middle joint of a finger stands in the rest pose, from the skeleton itself: the model may be in motion already. */
  private addFinger(s: T.Skeleton, side: 'l' | 'r', name: string) {
    const i = s.bones.findIndex((b) => b.name === name)
    const j = i < 0 ? -1 : s.bones.indexOf(s.bones[i].parent as T.Bone)
    if (j < 0) return
    const local = s.boneInverses[i].clone().invert().premultiply(s.boneInverses[j]) // rest place in its parent
    const q = s.bones[i].quaternion.clone().setFromRotationMatrix(local)
    this.fingers[side].push({ bone: s.bones[i], rest: [q.x, q.y, q.z, q.w] })
  }

  /** Does the file have faces at all? */
  get available() {
    return this.meshes.length > 0
  }

  /** The face that is asked for now. */
  get expression(): Expression {
    return this.want.name
  }

  get strength() {
    return this.want.strength
  }

  /** Show a face. It blends in from whatever is there. */
  setExpression(name: ExpressionName, strength = 1, { fade, hold }: Change = {}) {
    const real = (ALSO[name] ?? name) as Expression
    if (!EXPRESSIONS.includes(real)) throw Error(`No expression called ${name}; there are ${EXPRESSIONS.join(', ')}`)
    const before = this.back ?? { name: this.want.name, strength: this.want.strength }
    this.back = hold === undefined ? undefined : { ...before, left: hold }
    this.want = { name: real, strength: clamp(strength), fade: fade ?? FADE[real] }
  }

  /** Blink now. */
  blink() {
    if (this.lid < 0) this.lid = 0
  }

  /** Look aside and up (-1 to 1; + is the fighter's own left, and up). Without numbers the eyes wander by themselves again. */
  look(side?: number, up = 0) {
    this.aim = side === undefined ? undefined : { side: Math.min(Math.max(side, -1), 1), up: Math.min(Math.max(up, -1), 1) }
  }

  /** Every frame, after the animation has moved the bones. dt: seconds; 0 shows the new face at once. */
  update(dt: number) {
    if (!this.meshes.length) return
    if (this.back && (this.back.left -= dt) <= 0) {
      const { name, strength } = this.back
      this.back = undefined
      this.want = { name, strength, fade: 0.3 }
    }
    const near = dt ? 1 - Math.exp((-3 * dt) / Math.max(this.want.fade, 1e-3)) : 1
    for (const k of EXPRESSIONS) this.now[k] += ((k === this.want.name ? this.want.strength : 0) - this.now[k]) * near
    const { focus, effort, pain, smirk } = this.now

    // breath: about 13 a minute in peace, 34 after hard work; in faster than out
    this.exertion = clamp(this.exertion + dt * (effort * 0.35 + pain * 0.12 - 0.07))
    this.breath = (this.breath + dt * (0.22 + 0.35 * this.exertion)) % 1
    const chest = this.breath < 0.4 ? smooth(this.breath / 0.4) : 1 - smooth((this.breath - 0.4) / 0.6)
    const breath = this.breathing ? chest * (0.45 + 0.55 * this.exertion) * (1 - 0.8 * clamp(effort + pain)) : 0

    const eyes = this.wander(dt, focus)
    // lids: an expression has them partly shut already, and they follow the eyes downward
    const already = clamp(Object.entries(this.closed).reduce((sum, [k, v]) => sum + v * (this.now[k as Expression] ?? 0), 0))
    const blink = Math.max(this.blinks(dt), 0.22 * clamp(-eyes.up)) * (1 - already)

    const weights: Record<string, number> = { blink, breath, look_side: eyes.side, look_up: eyes.up }
    const mouth = this.masked ? 0 : 1
    for (const [k, v] of Object.entries({ focus, effort, pain, smirk })) (weights[k] = v), (weights[k + '_mouth'] = v * mouth)
    weights.breath *= this.masked ? 0.5 : 1
    if (this.hands)
      for (const s of ['l', 'r'] as const) {
        const bend = this.bend(s)
        weights['fist_' + s] = smooth((bend - 45) / 50)
        weights['open_' + s] = this.fingers[s].length ? 1 - smooth((bend - 6) / 26) : 0
      }
    for (const { mesh, index } of this.meshes) for (const k in weights) if (k in index) mesh.morphTargetInfluences![index[k]] = weights[k]
  }

  private blinks(dt: number) {
    if (this.lid < 0) {
      this.wait -= dt
      if (!this.blinking || this.wait > 0) return 0
      this.lid = 0
      this.twice = this.random() < 0.13
    }
    this.lid += dt
    const { shut, rest, open } = BLINK
    if (this.lid > shut + rest + open) {
      this.lid = -1
      // people blink every two to six seconds, less while they concentrate
      this.wait = this.twice ? 0.09 : (1.9 + 4.2 * this.random() ** 1.5) * (1 + 0.6 * this.now.focus)
      return 0
    }
    return this.lid < shut ? smooth(this.lid / shut) : 1 - smooth((this.lid - shut - rest) / open)
  }

  private wander(dt: number, focus: number) {
    const e = this.eyes
    if (this.aim) (e.toSide = this.aim.side), (e.toUp = this.aim.up)
    else if (!this.gazing) e.toSide = e.toUp = 0
    else if ((e.wait -= dt) <= 0) {
      const wide = 1 - 0.75 * focus // eyes on the enemy
      const home = this.random() < 0.45
      e.toSide = home ? 0 : (this.random() - 0.5) * 0.7 * wide
      e.toUp = home ? 0 : (this.random() - 0.6) * 0.4 * wide
      e.wait = 0.5 + 2.2 * this.random()
    }
    const near = dt ? 1 - Math.exp(-dt / 0.022) : 1 // eyes jump, they do not glide
    e.side += (e.toSide - e.side) * near
    e.up += (e.toUp - e.up) * near
    return e
  }

  /** Mean bend of the fingers' middle joints in degrees. */
  private bend(side: 'l' | 'r') {
    let sum = 0
    for (const { bone, rest } of this.fingers[side]) {
      const q = bone.quaternion
      sum += (2 * Math.acos(Math.min(1, Math.abs(q.x * rest[0] + q.y * rest[1] + q.z * rest[2] + q.w * rest[3]))) * 180) / Math.PI
    }
    return sum / Math.max(this.fingers[side].length, 1)
  }
}
