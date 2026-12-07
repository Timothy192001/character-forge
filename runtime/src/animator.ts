// The character animator: turns movement / combat state into motion-captured animation.
//
// Works with any character built by Character Forge (same 65-bone Quaternius UAL skeleton) and the
// shared animations.glb. A speed-blended stance / walk / jog / sprint base (one stride clock, so feet
// don't skate), and one full-body action on top (jump, double jump, roll, air dash, block, combo hit,
// karate strike, flight, hit reaction, death) that cross-fades in and out. After the animation it
// turns the head and upper body toward where the player looks and plants the feet on slopes (leg IK).
//
// You normally don't drive this yourself: CharacterController (controller.ts) fills the state.
import * as THREE from 'three'
import type { FightingStyle } from './types.ts'
import type { FlightKind } from './move.ts'
import { SpringChains } from './springs.ts'

// One combo hit's look: a clip, the part of it to play (seconds), all squeezed into the hit's time.
interface Cut {
  clip: string
  from: number
  to: number
}
export const CUTS: Record<FightingStyle, Cut[]> = {
  earth: [
    { clip: 'Sword_Regular_A', from: 0, to: 0.43 },
    { clip: 'Sword_Regular_B', from: 0, to: 0.53 },
    { clip: 'Sword_Attack', from: 0.1, to: 1.2 },
    { clip: 'Sword_Heavy_Combo', from: 2.2, to: 3.4 },
  ],
  fire: [
    { clip: 'Sword_Regular_A', from: 0, to: 0.43 },
    { clip: 'Sword_Regular_B', from: 0, to: 0.53 },
    { clip: 'Sword_Dash', from: 0.2, to: 1.0 },
    { clip: 'Sword_Regular_Combo', from: 0.9, to: 2.0 },
  ],
  air: [
    { clip: 'Sword_Regular_A', from: 0, to: 0.43 },
    { clip: 'Sword_Regular_B', from: 0, to: 0.53 },
    { clip: 'Melee_Hook', from: 0, to: 0.47 },
    { clip: 'Sword_Regular_C', from: 0, to: 1.4 },
  ],
  water: [
    { clip: 'Sword_Regular_B', from: 0, to: 0.53 },
    { clip: 'Sword_Regular_A', from: 0, to: 0.43 },
    { clip: 'Sword_Regular_Combo', from: 0, to: 0.9 },
    { clip: 'Sword_Heavy_Combo', from: 1.3, to: 2.3 },
  ],
}

// Speeds (m/s) at which each locomotion clip looks right at normal playback.
// Standing still is a karate fighting stance (Kata_Kamae_Loop), if the file has it.
// phase: where in each loop the left foot is furthest forward (measured from the clips), so walk,
// jog and sprint can share one stride clock and blend without the legs scissoring.
const LOCO: { clip: string; speed: number; phase: number }[] = [
  { clip: 'Kata_Kamae_Loop', speed: 0, phase: 0 },
  { clip: 'Walk_Loop', speed: 1.7, phase: 0 },
  { clip: 'Jog_Fwd_Loop', speed: 4.6, phase: 0 },
  { clip: 'Sprint_Loop', speed: 7.6, phase: 0.875 },
]

// Head and upper body turn toward where the player looks; shares of the turn per bone.
const LOOK_BONES: [string, number][] = [
  ['spine_02', 0.15],
  ['spine_03', 0.25],
  ['neck_01', 0.25],
  ['Head', 0.35],
]
const LOOK_MAX = 1.25 // radians either way
const UP = new THREE.Vector3(0, 1, 0)
const _q = new THREE.Quaternion()
const _q2 = new THREE.Quaternion()
const _v = new THREE.Vector3()
const _a = new THREE.Vector3()
const _b = new THREE.Vector3()
const _c = new THREE.Vector3()
const _d = new THREE.Vector3()
const _e = new THREE.Vector3()

// Karate kata (baked by tools/rigging/kata.py): seconds into each clip where the strike lands, so the
// clip can be sped up to land exactly when the bend fires. Arm strikes land a little after the hips
// turn (the kata have follow-through: arms trail the body).
const KATA_HIT: Record<string, number> = {
  Kata_Punch: 0.23,
  Kata_Palm: 0.27,
  Kata_FrontKick: 0.22,
  Kata_SpinKick: 0.3,
  Kata_FlyKick: 0.12,
  Kata_StompPunch: 0.55,
}
const FLY_CLIP: Record<FlightKind, string> = {
  jet: 'Kata_Fly_Jet_Loop',
  glide: 'Kata_Fly_Glide_Loop',
  spout: 'Kata_Fly_Spout_Loop',
  surf: 'Kata_Fly_Surf_Loop',
}
// How long the drawn katana stays in hand after the last sword move (then it is sheathed).
const SWORD_HOLD = 2.5

export interface AnimState {
  alive: boolean
  speed: number
  grounded: boolean
  vy: number
  dodging: boolean
  dodgeAir: boolean
  dodgeDur: number
  blocking: boolean
  stunned: boolean
  hurt: boolean
  comboStep: number
  comboT: number
  comboDur: number
  jumped: boolean
  doubleJumped: boolean
  landed: boolean
  heavyLanding: boolean
  dodged: boolean
  // Where the player looks relative to the body (radians, + = to the figure's left), and terrain
  // height under a world point for planting the feet (both optional: bots skip them).
  lookYaw: number
  groundAt: ((x: number, z: number) => number) | null
  baseY: number
  // Bending: holding a charge, a one-tick cast (a kata clip name, '' = none) and the seconds until
  // the bend fires (the kata's strike is timed to land then).
  charging: boolean
  cast: string
  castLead: number
  // Bend-flight: flying now, and how ('' = not flying).
  flying: FlightKind | ''
}

export function makeAnimState(): AnimState {
  return {
    alive: true,
    speed: 0,
    grounded: true,
    vy: 0,
    dodging: false,
    dodgeAir: false,
    dodgeDur: 0.38,
    blocking: false,
    stunned: false,
    hurt: false,
    comboStep: -1,
    comboT: 0,
    comboDur: 0.5,
    jumped: false,
    doubleJumped: false,
    landed: false,
    heavyLanding: false,
    dodged: false,
    charging: false,
    cast: '',
    castLead: 0.1,
    flying: '',
    lookYaw: 0,
    groundAt: null,
    baseY: 0,
  }
}

const FADE_IN = 12 // per second
const FADE_OUT = 6
// Seconds for one full-body action to cross-fade into the next.
const CROSS = 0.16

export class CharacterAnimator {
  readonly mixer: THREE.AnimationMixer
  private clips = new Map<string, THREE.AnimationClip>()
  private base: THREE.AnimationAction[] = []
  private cache = new Map<string, THREE.AnimationAction>()
  private over: THREE.AnimationAction | null = null
  private overKey = ''
  private overW = 0
  private overUntil = 0 // seconds of the current one-shot left (Infinity = until state changes)
  private landT = 0
  private hurtT = 0
  private lastStep = -1
  private swordT = 0
  private gait = 0
  private look = 0
  private plantW = 0
  private hipDrop = 0
  private lookBones: { bone: THREE.Object3D; share: number }[] = []
  // Bones we turn by hand after the animation (look, foot planting). three.js only rewrites a bone when
  // its animated value changes, so in a held pose (the standing stance) our turns would pile up frame
  // after frame and the torso would spin. Each frame we put these bones back to the animated pose first.
  private procBones: THREE.Object3D[] = []
  private procSaved: THREE.Quaternion[] = []
  private procDirty = false
  private legs: { thigh: THREE.Object3D; calf: THREE.Object3D; foot: THREE.Object3D }[] = []
  /** Hair (and other spring_ bones) that swings with motion; empty if the model has none. */
  readonly springs: SpringChains
  // breathing: a slow rise of the chest and shoulders while standing still
  private breath = 0
  private breathW = 0
  private breathBones: { bone: THREE.Object3D; axis: 'x' | 'z'; amount: number }[] = []
  /** The drawn katana (hidden when sheathed); set by loadCharacter. */
  sword: THREE.Object3D | null = null

  constructor(
    private root: THREE.Object3D,
    clips: THREE.AnimationClip[],
    private style: FightingStyle,
  ) {
    this.mixer = new THREE.AnimationMixer(root)
    for (const [name, share] of LOOK_BONES) {
      const bone = root.getObjectByName(name)
      if (bone) this.lookBones.push({ bone, share })
    }
    for (const side of ['l', 'r']) {
      const thigh = root.getObjectByName(`thigh_${side}`)
      const calf = root.getObjectByName(`calf_${side}`)
      const foot = root.getObjectByName(`foot_${side}`)
      if (thigh && calf && foot) this.legs.push({ thigh, calf, foot })
    }
    for (const [name, axis, amount] of [['spine_02', 'x', 0.006], ['spine_03', 'x', 0.012], ['clavicle_l', 'z', 0.018], ['clavicle_r', 'z', -0.018]] as const) {
      const bone = root.getObjectByName(name)
      if (bone) this.breathBones.push({ bone, axis, amount })
    }
    this.springs = new SpringChains(root)
    for (const bone of [...this.lookBones.map((l) => l.bone), ...this.legs.flatMap((l) => [l.thigh, l.calf, l.foot]), ...this.breathBones.map((b) => b.bone)]) {
      if (this.procBones.includes(bone)) continue
      this.procBones.push(bone)
      this.procSaved.push(bone.quaternion.clone())
    }
    for (const c of clips) this.clips.set(c.name, c)
    for (const l of LOCO) {
      // Older animation files have no kata: stand with the plain idle instead.
      const clip = this.clips.get(l.clip) ?? (l.speed === 0 ? this.clips.get('Idle_Loop') : undefined)
      if (!clip) continue
      const a = this.mixer.clipAction(clip)
      a.play()
      a.setEffectiveWeight(l.speed === 0 ? 1 : 0)
      this.base.push(a)
    }
  }

  // A one-shot or held action, cached by key (clips can be cut into parts).
  private action(key: string, clipName: string, from = 0, to = -1, loop = false): THREE.AnimationAction | null {
    const hit = this.cache.get(key)
    if (hit) return hit
    const src = this.clips.get(clipName)
    if (!src) return null
    const clip = to > 0 ? THREE.AnimationUtils.subclip(src, key, Math.round(from * 30), Math.round(to * 30), 30) : src
    const a = this.mixer.clipAction(clip)
    a.setLoop(loop ? THREE.LoopRepeat : THREE.LoopOnce, loop ? Infinity : 1)
    a.clampWhenFinished = !loop
    this.cache.set(key, a)
    return a
  }

  private start(key: string, a: THREE.AnimationAction | null, seconds: number, timeScale = 1): void {
    if (!a) return
    // Cross-fade: the old action fades out on its own while the new one takes its weight, so one
    // move flows into the next instead of snapping through the base pose.
    if (this.over && this.over !== a) this.over.fadeOut(CROSS)
    a.reset()
    a.timeScale = timeScale
    a.setEffectiveWeight(1)
    a.play()
    this.over = a
    this.overKey = key
    this.overUntil = seconds
  }

  update(dt: number, s: AnimState): void {
    if (dt <= 0) return
    this.landT = Math.max(0, this.landT - dt)
    this.hurtT = Math.max(0, this.hurtT - dt)
    if (this.overUntil !== Infinity) this.overUntil -= dt

    // ---- pick the full-body action ----
    if (!s.alive) {
      if (this.overKey !== 'death') this.start('death', this.action('death', 'Death01'), Infinity)
    } else if (s.dodged || (s.dodging && !this.overKey.startsWith('roll') && !this.overKey.startsWith('dash'))) {
      if (s.dodgeAir) this.start('dash', this.action('dash', 'Sword_Dash', 0.25, 0.95), 0.35, 0.7 / 0.3)
      else {
        const roll = this.action('roll', 'Roll')
        // The roll clip includes getting back up; squeeze the tumble into the dodge, let the rise run on.
        this.start('roll', roll, s.dodgeDur + 0.22, roll ? (roll.getClip().duration * 0.75) / (s.dodgeDur + 0.22) : 1)
      }
    } else if (s.cast) {
      // Release a bend as a karate strike: punch, palm, front kick, spinning kick, flying kick, stomp.
      // Sped up so the strike lands as the bend fires.
      const a = this.action(s.cast, s.cast) ?? this.action('shoot', 'Spell_Simple_Shoot')
      if (a) {
        const hit = KATA_HIT[s.cast] ?? 0.2
        const scale = Math.min(2.4, Math.max(1, hit / Math.max(0.05, s.castLead)))
        this.start(`cast-${s.cast}`, a, a.getClip().duration / scale - 0.05, scale)
      }
    } else if (s.charging && s.comboStep < 0) {
      // Gathering power: a low horse stance on the ground, a tucked circle of the hands in the air.
      const key = s.grounded ? 'Kata_Horse_Loop' : 'Kata_Charge_Air_Loop'
      if (this.overKey !== key) {
        const a = this.action(key, key, 0, -1, true) ?? this.action('charge', 'Spell_Simple_Idle_Loop', 0, -1, true)
        this.start(key, a, Infinity)
      }
    } else if (s.comboStep >= 0 && s.comboStep !== this.lastStep) {
      const cut = CUTS[this.style][s.comboStep]
      const key = `${this.style}-${s.comboStep}`
      const a = this.action(key, cut.clip, cut.from, cut.to)
      this.start(key, a, s.comboDur, (cut.to - cut.from) / Math.max(0.1, s.comboDur))
    } else if (s.comboStep < 0 && s.blocking) {
      if (this.overKey !== 'block') {
        const a = this.action('block', 'Sword_Block', 0, 0.5)
        this.start('block', a, Infinity, 1.6)
      }
    } else if (s.comboStep < 0 && s.flying && !s.dodging) {
      const key = FLY_CLIP[s.flying]
      if (this.overKey !== key && this.overUntil <= 0.05) this.start(key, this.action(key, key, 0, -1, true), Infinity)
    } else if (s.comboStep < 0 && !s.grounded && !s.dodging) {
      if (s.doubleJumped) this.start('flip', this.action('flip', 'NinjaJump_Start', 0.2, 0.97), 0.5, 1.4)
      else if (s.jumped) this.start('jump', this.action('jump', 'Jump_Start', 0.35, 1.0), 0.3, 1.6)
      else if (this.overUntil <= 0 && this.overKey !== 'air') this.start('air', this.action('air', 'Jump_Loop', 0, -1, true), Infinity)
    } else if (s.landed && s.comboStep < 0) {
      this.landT = s.heavyLanding ? 0.35 : 0.18
      this.start('land', this.action('land', 'Jump_Land', 0, 0.6), this.landT, s.heavyLanding ? 1.6 : 2.6)
    } else if ((s.hurt || s.stunned) && s.comboStep < 0 && !s.blocking && this.hurtT <= 0 && this.overUntil <= 0) {
      this.hurtT = 0.5
      this.start('hurt', this.action('hurt', s.stunned ? 'Hit_Knockback' : 'Hit_Chest'), s.stunned ? 0.6 : 0.3, 1.2)
    }
    this.lastStep = s.comboStep

    // Held actions end when their state ends.
    if (this.overKey === 'block' && (!s.blocking || s.comboStep >= 0)) this.overUntil = 0
    if ((this.overKey === 'charge' || this.overKey.startsWith('Kata_Horse') || this.overKey.startsWith('Kata_Charge')) && !s.charging)
      this.overUntil = 0
    if (this.overKey.startsWith('Kata_Fly') && (!s.flying || FLY_CLIP[s.flying] !== this.overKey)) this.overUntil = 0
    if (this.overKey === 'air' && s.grounded) this.overUntil = 0
    if (this.overKey === 'death' && s.alive) this.overUntil = 0
    const overActive = this.over !== null && this.overUntil > 0
    this.overW += ((overActive ? 1 : 0) - this.overW) * Math.min(1, dt * (overActive ? FADE_IN : FADE_OUT))
    if (!overActive && this.overW < 0.02 && this.over) {
      this.over.stop()
      this.over = null
      this.overKey = ''
    }
    if (this.over) this.over.setEffectiveWeight(this.overW)

    // Katana: drawn for sword moves and blocking, sheathed a little after (bending is bare-handed).
    if (s.comboStep >= 0 || s.blocking) this.swordT = SWORD_HOLD
    else this.swordT = Math.max(0, this.swordT - dt)
    if (this.sword) {
      const k = s.cast || s.charging || s.flying ? 0 : Math.min(1, this.swordT * 8)
      this.sword.visible = k > 0.01
      this.sword.scale.setScalar((this.sword.userData.baseScale ?? 1) * (0.6 + 0.4 * k))
      if (s.cast || s.charging || s.flying) this.swordT = 0
    }

    // ---- speed-blended locomotion underneath, on one shared stride clock ----
    const v = s.grounded ? s.speed : 0
    const w = [0, 0, 0, 0]
    let lo = 0
    let u = 0
    if (v > LOCO[1].speed * 0.15) {
      let i = 1
      while (i < LOCO.length - 1 && v > LOCO[i].speed) i++
      lo = i - 1
      u = Math.min(1, Math.max(0, (v - LOCO[lo].speed) / (LOCO[i].speed - LOCO[lo].speed)))
      w[lo] = 1 - u
      w[i] = u
    } else w[0] = 1
    // Stride length grows with speed, so the clock runs at speed / (blended clip speed) per (blended
    // clip length): feet stay planted instead of skating at in-between speeds.
    const a0 = this.base[Math.max(1, lo)]
    const a1 = this.base[Math.max(1, lo + 1)] ?? a0
    if (v > 0.05 && a0 && a1) {
      const m0 = Math.max(1, lo)
      const m1 = Math.min(LOCO.length - 1, Math.max(1, lo + 1))
      const uu = lo === 0 ? 1 : u
      const ref = LOCO[m0].speed * (1 - uu) + LOCO[m1].speed * uu
      const len = a0.getClip().duration * (1 - uu) + a1.getClip().duration * uu
      const rate = Math.min(1.6, Math.max(0.55, v / ref))
      this.gait = (this.gait + (dt * rate) / len) % 1
    }
    const baseW = 1 - this.overW
    this.base.forEach((a, i) => {
      a.setEffectiveWeight(w[i] * baseW)
      if (i === 0) a.timeScale = 1
      else {
        a.timeScale = 0
        a.time = ((this.gait + LOCO[i].phase) % 1) * a.getClip().duration
      }
    })
    if (this.procDirty) this.procBones.forEach((b, i) => b.quaternion.copy(this.procSaved[i]))
    this.mixer.update(dt)
    this.procBones.forEach((b, i) => this.procSaved[i].copy(b.quaternion))
    this.procDirty = true
    this.applyBreath(dt, s)
    this.applyLook(dt, s)
    this.plantFeet(dt, s)
    this.springs.update(dt)
  }

  // Standing still, the chest rises and falls about 13 times a minute and the shoulders follow.
  private applyBreath(dt: number, s: AnimState): void {
    const want = s.alive && s.grounded ? Math.max(0, 1 - s.speed / 1.2) * (1 - this.overW) : 0
    this.breathW += (want - this.breathW) * (1 - Math.exp(-3 * dt))
    this.breath = (this.breath + dt * 0.22) % 1
    if (this.breathW < 0.01 || !this.breathBones.length) return
    const k = Math.sin(this.breath * Math.PI * 2) * this.breathW
    this.root.updateMatrixWorld(true)
    this.root.getWorldQuaternion(_q)
    for (const b of this.breathBones) {
      if (!b.bone.parent) continue
      // turn about the body's own side (x) or forward (z) axis, expressed in the bone's parent space
      _v.set(b.axis === 'x' ? 1 : 0, 0, b.axis === 'z' ? 1 : 0).applyQuaternion(_q)
      b.bone.parent.getWorldQuaternion(_q2).invert()
      _v.applyQuaternion(_q2).normalize()
      b.bone.quaternion.premultiply(new THREE.Quaternion().setFromAxisAngle(_v, -b.amount * k))
    }
  }

  // Head and upper body turn toward where the player is looking (eased, limited), less during actions.
  private applyLook(dt: number, s: AnimState): void {
    const busy = !s.alive || s.dodging || !!s.flying || !!s.cast || this.overKey.startsWith('cast-')
    // A look target behind the body (running toward the camera) sits at +-180 degrees, where its sign
    // flips frame to frame and the upper body would whip left-right. Fade the look out well before
    // that: full look up to ~60 degrees, none past ~100.
    const ay = Math.abs(s.lookYaw)
    const behind = ay <= 1.05 ? 1 : ay >= 1.75 ? 0 : 1 - (ay - 1.05) / 0.7
    const want = busy ? 0 : Math.max(-LOOK_MAX, Math.min(LOOK_MAX, s.lookYaw)) * behind * (1 - 0.6 * this.overW)
    this.look += (want - this.look) * (1 - Math.exp(-7 * dt))
    if (Math.abs(this.look) < 0.002 || this.lookBones.length === 0) return
    this.root.updateMatrixWorld(true)
    // Turning about the world's up axis: in each bone's parent space that axis is parent^-1 * up.
    // Turning about up leaves up unchanged, so every parent's (pre-turn) rotation still gives it.
    for (const { bone, share } of this.lookBones) {
      if (!bone.parent) continue
      bone.parent.getWorldQuaternion(_q).invert()
      _v.copy(UP).applyQuaternion(_q).normalize()
      _q2.setFromAxisAngle(_v, this.look * share)
      bone.quaternion.premultiply(_q2)
    }
  }

  // Feet on uneven ground: drop the hips to let the downhill foot reach, bend the uphill leg so its
  // foot sits on the slope. Only while standing or running on the ground.
  private plantFeet(dt: number, s: AnimState): void {
    const want = s.groundAt && s.alive && s.grounded && !s.dodging && !s.flying ? 1 : 0
    this.plantW += (want - this.plantW) * (1 - Math.exp(-10 * dt))
    if (this.plantW < 0.01 || !s.groundAt || this.legs.length < 2) {
      this.hipDrop = 0
      this.root.position.y = 0
      return
    }
    this.root.position.y = 0
    this.root.updateMatrixWorld(true)
    const deltas = this.legs.map((l) => {
      l.foot.getWorldPosition(_a)
      return Math.max(-0.35, Math.min(0.35, s.groundAt!(_a.x, _a.z) - s.baseY))
    })
    const drop = Math.min(0, ...deltas) * this.plantW
    this.hipDrop += (drop - this.hipDrop) * (1 - Math.exp(-14 * dt))
    // The captain's root is in the figure's space (no scale between them along y for our use).
    this.root.position.y = this.hipDrop / (this.root.parent ? this.root.parent.getWorldScale(_e).y : 1)
    this.root.updateMatrixWorld(true)
    this.legs.forEach((l, i) => {
      const lift = (deltas[i] * this.plantW - this.hipDrop)
      if (Math.abs(lift) < 0.004) return
      l.foot.getWorldPosition(_a)
      _a.y += lift
      this.legIK(l, _a)
    })
  }

  // Two-bone leg IK: put the ankle at `target`, knee bending in the leg's current plane, foot kept flat.
  private legIK(l: { thigh: THREE.Object3D; calf: THREE.Object3D; foot: THREE.Object3D }, target: THREE.Vector3): void {
    const footQ = l.foot.getWorldQuaternion(new THREE.Quaternion())
    const H = l.thigh.getWorldPosition(_b)
    const K = l.calf.getWorldPosition(_c)
    const F = l.foot.getWorldPosition(_d)
    const a = H.distanceTo(K)
    const b = K.distanceTo(F)
    const toT = _e.copy(target).sub(H)
    const dist = Math.min(a + b - 1e-3, Math.max(Math.abs(a - b) + 1e-3, toT.length()))
    const dir = toT.normalize()
    // Pole: where the knee already points, away from the hip-ankle line.
    const pole = _v.copy(K).sub(H)
    pole.addScaledVector(dir, -pole.dot(dir))
    if (pole.lengthSq() < 1e-8) pole.set(0, 0, 1)
    pole.normalize()
    const x = (a * a - b * b + dist * dist) / (2 * dist)
    const h = Math.sqrt(Math.max(0, a * a - x * x))
    const knee = new THREE.Vector3().copy(H).addScaledVector(dir, x).addScaledVector(pole, h)
    this.aimBone(l.thigh, K.clone().sub(H), knee.clone().sub(H))
    const K2 = l.calf.getWorldPosition(new THREE.Vector3())
    const F2 = l.foot.getWorldPosition(new THREE.Vector3())
    const T2 = new THREE.Vector3().copy(H).addScaledVector(dir, dist)
    this.aimBone(l.calf, F2.sub(K2), T2.sub(K2))
    // Keep the foot's world rotation from before (flat).
    l.foot.parent!.getWorldQuaternion(_q).invert()
    l.foot.quaternion.copy(_q.multiply(footQ))
    l.foot.updateMatrixWorld(true)
  }

  // Turn a bone (in world terms) so the direction `from` becomes `to`.
  private aimBone(bone: THREE.Object3D, from: THREE.Vector3, to: THREE.Vector3): void {
    _q2.setFromUnitVectors(from.normalize(), to.normalize())
    const parentQ = bone.parent!.getWorldQuaternion(new THREE.Quaternion())
    const worldQ = bone.getWorldQuaternion(new THREE.Quaternion())
    bone.quaternion.copy(parentQ.invert().multiply(_q2.multiply(worldQ)))
    bone.updateMatrixWorld(true)
  }
}

// A drawn katana in the right hand: handle across the fist, blade out past the thumb side.
export function attachKatana(root: THREE.Object3D): THREE.Object3D | null {
  const hand = root.getObjectByName('hand_r')
  const index = root.getObjectByName('index_01_r')
  const pinky = root.getObjectByName('pinky_01_r')
  const middle = root.getObjectByName('middle_01_r')
  if (!hand || !index || !pinky || !middle) return null
  root.updateMatrixWorld(true)
  const inv = new THREE.Matrix4().copy(hand.matrixWorld).invert()
  const p = (o: THREE.Object3D) => new THREE.Vector3().setFromMatrixPosition(o.matrixWorld).applyMatrix4(inv)
  const across = p(index).sub(p(pinky)).normalize()
  const grip = p(index).add(p(pinky)).multiplyScalar(0.5).lerp(new THREE.Vector3(), 0.35)
  const handScale = new THREE.Vector3().setFromMatrixScale(hand.matrixWorld).x || 1
  const sword = new THREE.Group()
  const steel = new THREE.MeshStandardMaterial({ color: 0xd8dde3, metalness: 0.9, roughness: 0.22 })
  const wrap = new THREE.MeshStandardMaterial({ color: 0x1a1412, roughness: 0.8 })
  const gold = new THREE.MeshStandardMaterial({ color: 0xb08a3a, metalness: 0.8, roughness: 0.35 })
  const blade = new THREE.Mesh(new THREE.BoxGeometry(0.012, 0.74, 0.032), steel)
  blade.position.y = 0.46
  const tsuba = new THREE.Mesh(new THREE.CylinderGeometry(0.045, 0.045, 0.012, 14), gold)
  tsuba.position.y = 0.085
  const handle = new THREE.Mesh(new THREE.CylinderGeometry(0.016, 0.016, 0.24, 8), wrap)
  handle.position.y = -0.02
  for (const m of [blade, tsuba, handle]) {
    m.castShadow = true
    sword.add(m)
  }
  sword.position.copy(grip)
  sword.quaternion.setFromUnitVectors(new THREE.Vector3(0, 1, 0), across)
  sword.scale.setScalar(1 / handScale)
  sword.userData.baseScale = 1 / handScale
  hand.add(sword)
  return sword
}
