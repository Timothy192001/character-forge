// The bending library in a three.js game: five fighters, one skeleton, 100 clips in six packs and some more beside them.
//
//   const lib = await BendingLibrary.load('bending/')            // the folder with animation-manifest.json, fighters/ and packs/
//   const fighter = await lib.spawn('stone')                     // a fresh copy each time, all copies share their pictures
//   scene.add(fighter.root)
//   const other = await lib.spawn('stone', 'battlegear')         // the same fighter without the robe; every move plays on both
//   await other.wear('forged', 'menpo', 'cape')                  // gear over any outfit; wear() takes it all off again
//   await other.look({ skin: 'olive', hair: 'locs', hairColour: 'auburn' })      // in any outfit; look({}) is the fighter as made
//   await lib.pack('earth_stone')                                // packs load when a clip is first used, or ahead of time like this
//   fighter.on.fx = (fx) => spawnEffect(fx.name, fighter.place(fx))
//   fighter.on.hit = (box, first) => first && strike(fighter.place(box), box.radius, box.damage)
//   if (await fighter.cast('Earth_Splitstone')) sound.play()     // false: no stamina, still cooling down, or busy
//   fighter.setExpression('effort', 0.8)                        // a face by name; 'auto' (from the start) lets the moves choose it
//   fighter.update(dt)                                           // every frame: pose, travel, effects, blows, stamina
//
// Everything is timed by the manifest: frame 1 is time 0, 30 frames a second.
import * as T from 'three'
import { GLTFLoader } from 'three/examples/jsm/loaders/GLTFLoader.js'
import { clone } from 'three/examples/jsm/utils/SkeletonUtils.js'
import { hairMaterial, maskTexture, pressHair, skinMaterial, type HairColour, type HairTable, type Look, type Masks, type Rgb, type SkinTable } from './looks.ts'

export type { HairColour, HairStyle, Look, Rgb, SkinColours, SkinTone } from './looks.ts'
import { type Change, type Expression, type ExpressionName, Expressions } from './expressions.ts'

export { EXPRESSIONS, type Expression, type ExpressionName, Expressions } from './expressions.ts'

export type FighterName = 'earth' | 'stone' | 'water' | 'fire' | 'air'
/** What a fighter wears: the robe, close-fitting battlegear, laced samurai armour, bare chest and sash (the women wear a chest wrap), a
    sleeveless gi, a desert wanderer's scarf and tunic, a plate carrier with combat trousers, or ceremonial silk. Same bones, same moves. */
export type Outfit = 'robe' | 'battlegear' | 'samurai' | 'warrior' | 'monk' | 'wanderer' | 'soldier' | 'royal'
/** What goes on over an outfit. Of gear for the same place (arms, face, head, shoulders, back) only one can be on. */
export type Gear = 'forged' | 'kote' | 'wraps' | 'menpo' | 'headband' | 'pauldrons' | 'cape'
export type Place = [left: number, up: number, forward: number]
/** First and last frame. */
export type Frames = [number, number]
/** cue: a word for dust, flames, a gust and the like; the others are the marks of the move itself. */
export type Fx = { name: string; frame: number; time: number; bone?: string; position?: Place; cue?: boolean }
export type Hitbox = {
  label: string
  start: number
  end: number
  time: [number, number]
  radius: number
  bone?: string
  position?: Place
  reach?: number
  damage?: number
  push?: number
}
export type ClipInfo = {
  pack: string
  file: string
  /** Which of the game's 100 roles it plays; the moves beside them have none. */
  role?: string
  title: string
  frames: number
  fps: number
  duration: number
  loop: boolean
  root_motion: { left: number; up: number; forward: number; yaw_deg: number }
  speed?: { left: number; forward: number }
  fx: Fx[]
  /** From the first to the last frame in which a blow can land; `hitboxes` says where and how hard. */
  hit?: Frames
  hitboxes: Hitbox[]
  /** Here the player may go on to any other move. */
  cancel?: Frames
  /** Here the attack button goes on with `combo_clip`, also before `cancel` begins. */
  combo?: Frames
  combo_clip?: string
  windows?: Partial<Record<'immune' | 'block' | 'armor', Frames[]>>
  stamina: number
  cooldown: number
  start_pose: string
  end_pose: string
  blend_in: number
  contacts: { l: Frames[]; r: Frames[] }
  /** Frames in which a slab, a wave or the air carries the fighter. */
  rides?: Frames[]
  aliases?: string[]
}
export type Manifest = {
  version: number
  fps: number
  /** bones: those of the body. cloth_bones: more of them, which only carry robe, sleeves and hood; the clips move them. */
  rig: { bones: number; cloth_bones?: string[]; scale: number }
  characters: { id: string; name: string; file: string; bends: string[]; scale: number; height: number; hood?: boolean }[]
  /** The fighters again in other clothes; `of` says who it is. */
  outfits?: { id: string; name: string; of: string; file: string; scale: number; height: number; hood?: boolean }[]
  /** hides: parts of the outfit whose names begin like this make room for the item. files: by fighter, all items for robe, battlegear and
      samurai armour in one; more: the same items for the other outfits. */
  gear?: {
    items: Record<Gear, { name: string; slot: string; hides: string[] }>
    files: Record<FighterName, string>
    more?: { outfits: Outfit[]; files: Record<FighterName, string> }
  }
  /** Skin tones and hairstyles for `Bender.look`; see looks.ts. */
  skins?: SkinTable
  hair?: HairTable
  packs: Record<string, { title: string; file: string; clips: string[] }>
  clips: Record<string, ClipInfo>
  extra_clips: Record<string, ClipInfo>
}
/** Where the root goes in a clip: x, z in metres and yaw in radians for every frame, taken out of the pose. */
type Travel = { x: Float32Array; z: Float32Array; yaw: Float32Array }
/** fx: the effects in the order in which they come. */
type Ready = { clip: T.AnimationClip; travel: Travel; info: ClipInfo; fx: Fx[] }
type Open = (file: string) => Promise<{ scene: T.Group; animations: T.AnimationClip[] }>
type OpenPicture = (file: string) => Promise<T.Texture>

const up = new T.Vector3(0, 1, 0)

/** Split the root's track: travel over the floor and turns move the fighter, height and tilt stay in the pose.
    rest: how the root bone stands in the file; its turn is measured from there. */
function takeTravel(clip: T.AnimationClip, info: ClipInfo, rest: T.Quaternion): Travel {
  const n = info.frames
  const out = { x: new Float32Array(n), z: new Float32Array(n), yaw: new Float32Array(n) }
  const at = (kind: string) => clip.tracks.find((t) => t.name === 'root.' + kind)
  const place = at('position'),
    turn = at('quaternion')
  if (!place && !turn) return out
  const values = (t: T.KeyframeTrack | undefined, size: number, i: number) => {
    const k = t && t.times.length > 1 ? i : 0
    return t ? Array.from(t.values.slice(k * size, k * size + size)) : undefined
  }
  const q = new T.Quaternion(),
    away = new T.Quaternion(),
    back = new T.Quaternion(),
    still = rest.clone().invert()
  const height: number[] = [],
    tilt: number[] = []
  for (let i = 0; i < n; i++) {
    const p = values(place, 3, i) ?? [0, 0, 0]
    q.fromArray(values(turn, 4, i) ?? rest.toArray())
    away.copy(q).multiply(still)
    const yaw = 2 * Math.atan2(away.y, away.w)
    const last = i ? out.yaw[i - 1] : 0
    out.yaw[i] = yaw + Math.PI * 2 * Math.round((last - yaw) / (Math.PI * 2))
    out.x[i] = p[0]
    out.z[i] = p[2]
    height.push(0, p[1], 0)
    tilt.push(...q.premultiply(back.setFromAxisAngle(up, -yaw)).toArray())
  }
  const times = Array.from({ length: n }, (_, i) => i / info.fps)
  clip.tracks = clip.tracks.filter((t) => t !== place && t !== turn)
  clip.tracks.push(new T.VectorKeyframeTrack('root.position', times, height), new T.QuaternionKeyframeTrack('root.quaternion', times, tilt))
  return out
}

/** Moves that show on the face without a blow of their own. */
const FACES: [RegExp, Expression, number][] = [
  [/^(Hit_|Knock)/, 'pain', 1],
  [/^(Break_Free|Kip_Up)/, 'effort', 0.6],
  [/^(Guard_|Parry_|Duck|Match_Intro)/, 'focus', 0.85],
  [/Duel_Emote/, 'smirk', 0.9],
  [/^(Water_Healing_Stance|Stamina_|Idle_|Walk_|Land_Soft)/, 'neutral', 1],
  [/^(Jog_|Pivot_|Jump_|Land_|DoubleJump_)/, 'focus', 0.3],
  [/^(Sprint_|Evade_|Dodge_|Backflip)/, 'focus', 0.5],
]

/** The face that belongs to a moment of a move: set before the blow, a shout while it lands (the harder the blow, the louder), and pain
    that fades after a hit. */
export function faceOf(name: string, info: ClipInfo, time: number): [Expression, number] {
  const blow = info.hitboxes.find((h) => time >= h.time[0] - 0.14 && time <= h.time[1] + 0.1)
  if (blow) return ['effort', Math.min(1, 0.45 + (blow.damage ?? 10) / 55)]
  const [, face, strength] = FACES.find(([word]) => word.test(name)) ?? [0, 'focus' as Expression, 0.75]
  if (face !== 'pain') return [face, strength]
  const left = 1 - time / Math.min(info.duration, 1.1)
  return left > 0.35 ? ['pain', strength * Math.min(1, 0.4 + left)] : ['focus', 0.7]
}

export class BendingLibrary {
  private fighters = new Map<string, Promise<T.Group>>()
  private gears = new Map<string, Promise<T.SkinnedMesh[]>>()
  private packs = new Map<string, Promise<Map<string, Ready>>>()
  private names = new Map<string, string>()
  private all: Record<string, ClipInfo>
  private open: Open
  private openPicture: OpenPicture
  private hairs = new Map<string, Promise<T.SkinnedMesh[]>>()
  private masks = new Map<string, Promise<Masks>>()
  private made = new WeakMap<T.Material, Map<string, T.Material>>()
  readonly manifest: Manifest

  /** open, openPicture: how a file becomes a scene or a picture; tests give their own. */
  constructor(manifest: Manifest, open: Open, openPicture: OpenPicture = (file) => new T.TextureLoader().loadAsync(file)) {
    this.manifest = manifest
    this.open = open
    this.openPicture = openPicture
    this.all = { ...manifest.clips, ...manifest.extra_clips }
    for (const [name, info] of Object.entries(this.all)) for (const n of [name, info.role ?? name, ...(info.aliases ?? [])]) this.names.set(n, name)
  }

  static async load(base = 'bending/') {
    const answer = await fetch(base + 'animation-manifest.json')
    if (!answer.ok) throw Error('No animation-manifest.json in ' + base)
    const loader = new GLTFLoader()
    return new BendingLibrary(await answer.json(), (file) => loader.loadAsync(base + file), (file) => new T.TextureLoader().loadAsync(base + file))
  }

  /** What the manifest says about a clip. Its role ('earth.wall') and its name in the game's first version (Bend_...) work too. */
  info(name: string): ClipInfo {
    const info = this.all[this.names.get(name) ?? '']
    if (!info) throw Error('No clip called ' + name)
    return info
  }

  /** Load something once. What did not come (no connection) is forgotten, so that the next time asks for it again. */
  private once<V>(kept: Map<string, Promise<V>>, name: string, get: () => Promise<V>): Promise<V> {
    let got = kept.get(name)
    if (!got) {
      kept.set(name, (got = get()))
      got.catch(() => kept.delete(name))
    }
    return got
  }

  async spawn(name: FighterName, outfit: Outfit = 'robe') {
    const id = outfit === 'robe' ? name : `${name}_${outfit}`
    const model = await this.once(this.fighters, id, () => this.open(`fighters/${id}.glb`).then((g) => g.scene))
    return new Bender(this, clone(model) as T.Group, name, outfit)
  }

  /** The meshes of all gear of a fighter for an outfit (and for those that share its file); each says in `userData` which item it is and
      for which outfit it is made. */
  gear(name: FighterName, outfit: Outfit = 'robe'): Promise<T.SkinnedMesh[]> {
    const { files, more } = this.manifest.gear!
    const file = (more?.outfits.includes(outfit) ? more.files : files)[name]
    return this.once(this.gears, file, () => this.meshes(file))
  }

  /** The meshes of all hairstyles of a fighter; `userData` says of which style, and whether it is `loose` (not worn under a hood). */
  hair(name: FighterName): Promise<T.SkinnedMesh[]> {
    return this.once(this.hairs, name, () => this.meshes(this.manifest.hair!.files[name]))
  }

  private async meshes(file: string) {
    const out: T.SkinnedMesh[] = []
    const { scene } = await this.open(file)
    scene.traverse((o) => o instanceof T.SkinnedMesh && out.push(o))
    return out
  }

  /** Where hairs, lips, palms and nails are on the skin picture of a fighter. */
  skinMasks(name: FighterName): Promise<Masks> {
    return this.once(this.masks, name, async () => {
      const { ink, zones } = this.manifest.skins!.of[name].masks
      const [a, b] = await Promise.all([this.openPicture(ink), this.openPicture(zones)])
      return { ink: maskTexture(a), zones: maskTexture(b) }
    })
  }

  /** The same change of a material is made only once, however many fighters have it. */
  variant(from: T.Material, key: string, make: () => T.Material): T.Material {
    let all = this.made.get(from)
    if (!all) this.made.set(from, (all = new Map()))
    let m = all.get(key)
    if (!m) all.set(key, (m = make()))
    return m
  }

  pack(name: string): Promise<Map<string, Ready>> {
    return this.once(this.packs, name, async () => {
      const { scene, animations } = await this.open(this.manifest.packs[name].file)
      const rest = scene.getObjectByName('root')!.quaternion
      return new Map(
        animations.map((clip) => {
          const info = this.info(clip.name)
          return [clip.name, { clip, info, travel: takeTravel(clip, info, rest), fx: [...info.fx].sort((a, b) => a.time - b.time) }]
        }),
      )
    })
  }

  async ready(name: string): Promise<Ready> {
    const info = this.info(name)
    return (await this.pack(info.pack)).get(this.names.get(name)!)!
  }
}

/** One fighter in the world. */
export class Bender {
  root = new T.Group()
  stamina = 100
  /** Stamina that comes back in a second while no move runs. */
  recovery = 18
  /** Size against the 1.96 m that the manifest's places are given for. */
  size: number
  on: {
    fx?: (fx: Fx) => void
    /** Called on every update while a blow can land; `first` on the first one. */
    hit?: (box: Hitbox, first: boolean) => void
    end?: (clip: string) => void
  } = {}
  /** Moves the fighter by metres in the world and radians. Replace it to let walls stop the travel of a clip. */
  move = (x: number, z: number, yaw: number) => {
    this.root.position.x += x
    this.root.position.z += z
    this.root.rotation.y += yaw
  }
  /** The clip to go on with when a move has ended, for example 'Idle_Stone'. Without it the fighter holds the last frame. */
  idle?: string
  current?: Ready & { name: string; time: number; rate: number; action: T.AnimationAction }
  private mixer: T.AnimationMixer
  private cooling = new Map<ClipInfo, number>()
  private origin = new T.Matrix4()
  private ticket = 0
  private lib: BendingLibrary
  /** The gear that is on. */
  worn: Gear[] = []
  readonly name: FighterName
  readonly outfit: Outfit
  /** Blinking, breath and expressions: see expressions.ts. */
  readonly face: Expressions
  private auto = true
  private clothes: T.SkinnedMesh[] = []
  private extra: T.SkinnedMesh[] = []
  private dressing = 0
  /** Skin tone and hair as they are now; empty: as the fighter was made. */
  looks: Look = {}
  private styled: T.SkinnedMesh[] = []
  private original = new Map<T.SkinnedMesh, T.Material>()
  private gearHides: string[] = []
  private styling = 0

  constructor(lib: BendingLibrary, model: T.Group, name: FighterName, outfit: Outfit = 'robe') {
    this.lib = lib
    this.name = name
    this.outfit = outfit
    const armature = model.getObjectByName('Armature')
    if (!armature) throw Error('This is not one of the fighters')
    this.size = armature.scale.x / lib.manifest.rig.scale
    model.traverse((o) => {
      if (o instanceof T.SkinnedMesh) {
        o.frustumCulled = false // the box of the rest pose says nothing about a leap
        o.castShadow = o.receiveShadow = true
        this.clothes.push(o)
        this.original.set(o, o.material as T.Material)
      }
    })
    this.root.add(model)
    this.mixer = new T.AnimationMixer(model)
    this.face = new Expressions(model)
  }

  /** Show a face by name: neutral, focus, effort, pain or smirk, strength 0 to 1. It stays until another one is set. 'auto': the moves
      choose it again, as they do from the start. hold: only for so many seconds, over what the moves show. */
  setExpression(name: ExpressionName | 'auto', strength = 1, change: Change = {}) {
    if (name === 'auto') {
      this.auto = true
      this.held = 0
      return
    }
    this.face.setExpression(name, strength, this.auto ? { fade: change.fade } : change)
    if (this.auto && change.hold !== undefined) this.held = change.hold
    else if (change.hold === undefined) this.auto = false
  }
  /** Seconds that a face set by hand still stays while the moves choose. */
  private held = 0

  /** Move the face on by dt seconds. `update` does it; call it yourself only while the fighter stands still in a pause. */
  express(dt: number) {
    const c = this.current
    this.held = Math.max(0, this.held - dt)
    if (this.auto && !this.held) {
      const [name, strength] = c ? faceOf(c.name, c.info, c.time) : (['neutral', 1] as const)
      if (name !== this.face.expression || strength !== this.face.strength) this.face.setExpression(name, strength)
    }
    this.face.update(dt)
  }

  /** Put on exactly this gear, and take off whatever else was on. Of two items for the same place the later one stays. It moves with the
      fighter at once, in the middle of a clip too. False if other gear was asked for while the file was still loading. */
  async wear(...gear: Gear[]): Promise<boolean> {
    const mine = ++this.dressing
    const items = this.lib.manifest.gear?.items
    for (const g of gear) if (!items?.[g]) throw Error('No gear called ' + g)
    const on = gear.filter((g, i) => !gear.slice(i + 1).some((later) => items![later].slot === items![g].slot))
    const all = on.length ? await this.lib.gear(this.name, this.outfit) : []
    if (mine !== this.dressing) return false
    for (const o of this.extra) o.removeFromParent()
    this.extra = all.filter((o) => o.userData.outfit === this.outfit && on.includes(o.userData.item)).map((o) => this.join(o))
    this.gearHides = on.flatMap((g) => items![g].hides)
    this.worn = on
    this.face.masked = on.includes('menpo') // no shouting through a closed mask
    this.arrange()
    return true
  }

  /** A mesh from another file on this fighter's own skeleton. */
  private join(from: T.SkinnedMesh, material = from.material) {
    const beside = this.clothes[0]
    const o = new T.SkinnedMesh(from.geometry, material)
    o.name = from.name
    o.userData = from.userData
    if (from.morphTargetDictionary) {
      o.morphTargetDictionary = from.morphTargetDictionary
      o.morphTargetInfluences = from.morphTargetInfluences!.map(() => 0)
    }
    o.bind(beside.skeleton, from.bindMatrix)
    o.frustumCulled = false
    o.castShadow = o.receiveShadow = true
    beside.parent!.add(o)
    return o
  }

  /** What is hidden by gear or by another hairstyle, and how hair gives way to hood and headband. */
  private arrange() {
    const hides = this.gearHides
    for (const o of this.clothes) o.visible = !hides.some((h) => o.name.startsWith(h)) && !(this.looks.hair && o.name === 'Hair')
    for (const o of this.styled) pressHair(o, this.hooded, this.worn.includes('headband'))
  }

  /** Does this outfit have a raised hood? */
  get hooded() {
    const { characters, outfits } = this.lib.manifest
    const id = this.outfit === 'robe' ? this.name : `${this.name}_${this.outfit}`
    return !![...characters, ...(outfits ?? [])].find((c) => c.id === id)?.hood
  }

  /** Give the fighter exactly this look: skin tone, hairstyle, hair colour; what is left out is as the fighter was made. Works in every
      outfit and with all gear, at any moment. False if another look was asked for while a file was still loading. */
  async look(look: Look = {}): Promise<boolean> {
    const mine = ++this.styling
    const { skins, hair } = this.lib.manifest
    if (typeof look.skin === 'string' && !skins?.tones[look.skin]) throw Error('No skin tone called ' + look.skin)
    if (look.hair && !hair?.styles[look.hair]) throw Error('No hairstyle called ' + look.hair)
    if (typeof look.hairColour === 'string' && !hair?.colours[look.hairColour]) throw Error('No hair colour called ' + look.hairColour)
    const any = !!(look.skin || look.hair || look.hairColour)
    const [masks, styles] = await Promise.all([any ? this.lib.skinMasks(this.name) : null, look.hair || look.hairColour ? this.lib.hair(this.name) : []])
    if (mine !== this.styling) return false
    const colour = look.hairColour ?? skins?.of[this.name].hair
    const tinted = (m: T.Material) => this.lib.variant(m, 'hair ' + colour, () => hairMaterial(m, colour as HairColour | Rgb, hair!))
    const key = JSON.stringify([look.skin, look.hair, look.hairColour])
    for (const [o, own] of this.original) {
      if (any && own.name.startsWith('skin')) o.material = this.lib.variant(own, key, () => skinMaterial(own, this.name, look, skins!, hair!, own.name === 'skin' ? masks : null))
      else if (look.hairColour && own.name === 'hair') o.material = tinted(styles[0].material as T.Material)
      else o.material = own
    }
    for (const o of this.styled) o.removeFromParent()
    this.styled = look.hair ? styles.filter((o) => o.userData.style === look.hair).map((o) => this.join(o, tinted(o.material as T.Material))) : []
    this.looks = { ...look }
    this.arrange()
    return true
  }

  /** The frame that is on the screen, counted from 1. */
  get frame() {
    return this.current ? 1 + Math.floor(this.current.time * this.current.info.fps + 1e-6) : 0
  }

  /** Is this frame inside a span of that kind? */
  within(kind: 'immune' | 'block' | 'armor') {
    return !!this.current?.info.windows?.[kind]?.some((w) => this.inside(w))
  }

  private inside(span?: Frames) {
    return !!span && this.frame >= span[0] && this.frame <= span[1]
  }

  /** May the running clip be left now for any other move? */
  get free() {
    const c = this.current
    return !c || c.info.loop || c.time >= c.info.duration || this.inside(c.info.cancel)
  }

  /** The clip that goes on from the running one if attack is pressed now. */
  get next() {
    return this.inside(this.current?.info.combo) ? this.current!.info.combo_clip : undefined
  }

  /** Start a move if the rules allow it: pays stamina, starts the cooldown. False, and nothing paid, if it did not begin. */
  async cast(name: string) {
    const info = this.lib.info(name)
    if (this.stamina < info.stamina || (this.cooling.get(info) ?? 0) > 0) return false
    if (!this.free && (!this.next || this.lib.info(this.next) !== info)) return false
    const paid = this.stamina - Math.min(100, this.stamina - info.stamina)
    this.stamina -= paid
    this.cooling.set(info, info.cooldown)
    let began = false
    try {
      began = await this.play(name)
    } finally {
      if (!began) {
        this.stamina = Math.min(100, this.stamina + paid)
        this.cooling.delete(info)
      }
    }
    return began
  }

  /** Show a clip, faded in from whatever runs. rate: playback speed; for a gait use `stride`. False if something newer was asked for
      while its pack was still loading. */
  async play(name: string, { fade, rate = 1 }: { fade?: number; rate?: number } = {}): Promise<boolean> {
    const mine = ++this.ticket
    const ready = await this.lib.ready(name)
    if (mine !== this.ticket) return false
    const action = this.mixer.clipAction(ready.clip)
    const from = this.current?.action
    action.reset().setLoop(ready.info.loop ? T.LoopRepeat : T.LoopOnce, Infinity)
    action.clampWhenFinished = true
    action.play()
    if (from && from !== action) action.crossFadeFrom(from, fade ?? ready.info.blend_in, false)
    this.root.updateMatrixWorld()
    this.origin.copy(this.root.matrixWorld)
    this.current = { ...ready, name, time: 0, rate, action }
    this.emit(-1, 0)
    return true
  }

  /** Walk or run at `speed` metres a second: the feet keep up with the ground exactly. */
  stride(speed: number) {
    const c = this.current
    if (c?.info.speed) c.rate = speed / (Math.hypot(c.info.speed.left, c.info.speed.forward) * this.size)
  }

  /** Where an effect or a blow is in the world: at its bone now, or at its place in front of the spot where the clip began. */
  place(at: { bone?: string; position?: Place }, out = new T.Vector3()) {
    const bone = at.bone && this.root.getObjectByName(at.bone)
    if (bone) return bone.getWorldPosition(out)
    return out.fromArray(at.position ?? [0, 1, 0]).multiplyScalar(this.size).applyMatrix4(this.origin)
  }

  /** Jump to a moment of the running clip, travel included, without setting off effects or blows. */
  seek(time: number) {
    const c = this.current
    if (!c) return
    const to = Math.min(Math.max(time, 0), c.info.duration)
    if (!c.info.loop) this.travel(c, c.time, to)
    c.time = c.action.time = to
    this.mixer.update(0)
  }

  update(dt: number) {
    this.advance(dt)
    this.express(dt)
  }

  private advance(dt: number) {
    for (const [move, left] of this.cooling) this.cooling.set(move, Math.max(0, left - dt))
    const c = this.current
    if (!c || c.info.loop || c.time >= c.info.duration) this.stamina = Math.min(100, this.stamina + dt * this.recovery)
    if (!c) return
    const { duration, loop } = c.info
    const before = c.time
    const after = before + dt * c.rate
    c.time = loop ? after % duration : Math.min(after, duration)
    c.action.timeScale = c.rate
    this.mixer.update(dt)
    if (!loop) {
      c.action.time = c.time
      this.travel(c, before, c.time)
    }
    if (loop && after >= duration) {
      this.emit(before, duration)
      this.emit(-1, c.time)
    } else this.emit(before, c.time)
    for (const box of c.info.hitboxes) {
      const [a, b] = box.time
      if (before <= b + 1 / c.info.fps && c.time >= a && before < c.time) this.on.hit?.(box, before < a || (a === 0 && before === 0))
    }
    if (!loop && before < duration && c.time >= duration) {
      this.on.end?.(c.name)
      if (this.idle && this.current === c) void this.play(this.idle)
    }
  }

  private emit(after: number, until: number) {
    const c = this.current!
    for (const fx of c.fx) if (fx.time > after + 1e-6 && fx.time <= until + 1e-6) this.on.fx?.(fx)
  }

  private travel(c: Ready, from: number, to: number) {
    const at = (row: Float32Array, time: number) => {
      const i = Math.min(time * c.info.fps, row.length - 1)
      const k = Math.min(Math.floor(i), row.length - 2)
      return row[k] + (row[k + 1] - row[k]) * (i - k)
    }
    const { x, z, yaw } = c.travel
    const dx = (at(x, to) - at(x, from)) * this.scale
    const dz = (at(z, to) - at(z, from)) * this.scale
    const heading = this.root.rotation.y - at(yaw, from)
    if (dx || dz || at(yaw, to) !== at(yaw, from))
      this.move(dx * Math.cos(heading) + dz * Math.sin(heading), dz * Math.cos(heading) - dx * Math.sin(heading), at(yaw, to) - at(yaw, from))
  }

  /** The clips are stored for a skeleton of size 1; this is how much bigger the fighter is. */
  private get scale() {
    return this.size * this.lib.manifest.rig.scale
  }
}
