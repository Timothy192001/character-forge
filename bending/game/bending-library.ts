// The bending library in a three.js game: five fighters, one skeleton, 100 clips in six packs.
//
//   const lib = await BendingLibrary.load('bending/')            // the folder with animation-manifest.json, fighters/ and packs/
//   const fighter = await lib.spawn('stone')                     // a fresh copy each time, all copies share their pictures
//   scene.add(fighter.root)
//   await lib.pack('earth_stone')                                // packs load when a clip is first used, or ahead of time like this
//   fighter.on.fx = (fx) => spawnEffect(fx.name, fighter.place(fx))
//   fighter.on.hit = (box, first) => first && strike(fighter.place(box), box.radius, box.damage)
//   if (await fighter.cast('Earth_Splitstone')) sound.play()     // false: no stamina, still cooling down, or busy
//   fighter.update(dt)                                           // every frame: pose, travel, effects, blows, stamina
//
// Everything is timed by the manifest: frame 1 is time 0, 30 frames a second.
import * as T from 'three'
import { GLTFLoader } from 'three/examples/jsm/loaders/GLTFLoader.js'
import { clone } from 'three/examples/jsm/utils/SkeletonUtils.js'

export type FighterName = 'earth' | 'stone' | 'water' | 'fire' | 'air'
export type Place = [left: number, up: number, forward: number]
export type Span = { start: number; end: number; time: [number, number] }
export type Fx = { name: string; frame: number; time: number; bone?: string; position?: Place }
export type Hitbox = Span & {
  label: string
  radius: number
  bone?: string
  position?: Place
  reach?: number
  damage?: number
  push?: number
}
export type Into = 'any' | 'dodge' | 'move' | 'combo'
export type ClipInfo = {
  pack: string
  title: string
  frames: number
  fps: number
  duration: number
  loop: boolean
  root_motion: { left: number; up: number; forward: number; turn: number }
  speed?: { left: number; forward: number }
  fx: Fx[]
  hitboxes: Hitbox[]
  cancel: (Span & { into: Into })[]
  combo?: Span & { clip: string }
  windows?: Partial<Record<'immune' | 'block' | 'armor', [number, number][]>>
  stamina: number
  cooldown: number
  start_pose: string
  end_pose: string
  blend_in: number
  contacts: { l: [number, number][]; r: [number, number][] }
  aliases?: string[]
}
export type Manifest = {
  version: number
  fps: number
  rig: { bones: number; scale: number }
  packs: Record<string, { title: string; file: string; clips: string[] }>
  clips: Record<string, ClipInfo>
}
/** Where the root goes in a clip: x, z in metres and yaw in radians for every frame, taken out of the pose. */
type Travel = { x: Float32Array; z: Float32Array; yaw: Float32Array }
type Ready = { clip: T.AnimationClip; travel: Travel; info: ClipInfo }
type Open = (file: string) => Promise<{ scene: T.Group; animations: T.AnimationClip[] }>

const up = new T.Vector3(0, 1, 0)

/** Split the root's track: travel over the floor moves the fighter, height and tilt stay in the pose. */
function takeTravel(clip: T.AnimationClip, info: ClipInfo): Travel {
  const n = info.frames
  const out = { x: new Float32Array(n), z: new Float32Array(n), yaw: new Float32Array(n) }
  const at = (kind: string) => clip.tracks.find((t) => t.name === 'root.' + kind)
  const place = at('position'),
    turn = at('quaternion')
  if (!place && !turn) return out
  const q = new T.Quaternion(),
    rest = new T.Quaternion(),
    e = new T.Euler()
  const values = (t: T.KeyframeTrack | undefined, size: number, i: number) => {
    const k = t && t.times.length > 1 ? i : 0
    return t ? Array.from(t.values.slice(k * size, k * size + size)) : undefined
  }
  const height: number[] = [],
    tilt: number[] = []
  for (let i = 0; i < n; i++) {
    const p = values(place, 3, i) ?? [0, 0, 0]
    q.fromArray(values(turn, 4, i) ?? [0, 0, 0, 1])
    if (!i) rest.copy(q)
    e.setFromQuaternion(q, 'YXZ')
    const last = i ? out.yaw[i - 1] : 0
    out.yaw[i] = e.y + Math.PI * 2 * Math.round((last - e.y) / (Math.PI * 2))
    out.x[i] = p[0]
    out.z[i] = p[2]
    height.push(0, p[1], 0)
    tilt.push(...q.premultiply(rest.setFromAxisAngle(up, -e.y)).toArray())
  }
  const times = Array.from({ length: n }, (_, i) => i / info.fps)
  clip.tracks = clip.tracks.filter((t) => t !== place && t !== turn)
  clip.tracks.push(new T.VectorKeyframeTrack('root.position', times, height), new T.QuaternionKeyframeTrack('root.quaternion', times, tilt))
  return out
}

export class BendingLibrary {
  private fighters = new Map<string, Promise<T.Group>>()
  private packs = new Map<string, Promise<Map<string, Ready>>>()
  private names = new Map<string, string>()
  private open: Open
  readonly manifest: Manifest

  /** open: how a file becomes a scene; tests give their own. */
  constructor(manifest: Manifest, open: Open) {
    this.manifest = manifest
    this.open = open
    for (const [name, info] of Object.entries(manifest.clips)) for (const n of [name, ...(info.aliases ?? [])]) this.names.set(n, name)
  }

  static async load(base = 'bending/') {
    const answer = await fetch(base + 'animation-manifest.json')
    if (!answer.ok) throw Error('No animation-manifest.json in ' + base)
    const loader = new GLTFLoader()
    return new BendingLibrary(await answer.json(), (file) => loader.loadAsync(base + file))
  }

  /** What the manifest says about a clip; the names of the game's first version (Bend_...) work too. */
  info(name: string): ClipInfo {
    const info = this.manifest.clips[this.names.get(name) ?? '']
    if (!info) throw Error('No clip called ' + name)
    return info
  }

  async spawn(name: FighterName) {
    if (!this.fighters.has(name)) this.fighters.set(name, this.open(`fighters/${name}.glb`).then((g) => g.scene))
    return new Bender(this, clone(await this.fighters.get(name)!) as T.Group)
  }

  pack(name: string) {
    if (!this.packs.has(name)) {
      this.packs.set(
        name,
        this.open(this.manifest.packs[name].file).then(
          ({ animations }) =>
            new Map(
              animations.map((clip) => {
                const info = this.info(clip.name)
                return [clip.name, { clip, info, travel: takeTravel(clip, info) }]
              }),
            ),
        ),
      )
    }
    return this.packs.get(name)!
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
  private cooling = new Map<string, number>()
  private origin = new T.Matrix4()
  private ticket = 0
  private lib: BendingLibrary

  constructor(lib: BendingLibrary, model: T.Group) {
    this.lib = lib
    const armature = model.getObjectByName('Armature')
    if (!armature) throw Error('This is not one of the fighters')
    this.size = armature.scale.x / lib.manifest.rig.scale
    model.traverse((o) => {
      if (o instanceof T.SkinnedMesh) {
        o.frustumCulled = false // the box of the rest pose says nothing about a leap
        o.castShadow = o.receiveShadow = true
      }
    })
    this.root.add(model)
    this.mixer = new T.AnimationMixer(model)
  }

  /** The frame that is on the screen, counted from 1. */
  get frame() {
    return this.current ? 1 + Math.floor(this.current.time * this.current.info.fps + 1e-6) : 0
  }

  /** Is this frame inside a span of that kind? */
  within(kind: 'immune' | 'block' | 'armor') {
    return !!this.current?.info.windows?.[kind]?.some(([a, b]) => this.frame >= a && this.frame <= b)
  }

  /** May the running clip be left now for a move of this kind? */
  free(into: Into = 'any') {
    const c = this.current
    if (!c || c.info.loop || c.time >= c.info.duration) return true
    return c.info.cancel.some((w) => (w.into === 'any' || w.into === into) && this.frame >= w.start && this.frame <= w.end)
  }

  /** The clip that goes on from the running one if attack is pressed now. */
  get next() {
    const c = this.current?.info.combo
    return c && this.frame >= c.start && this.frame <= c.end ? c.clip : undefined
  }

  /** Start a move if the rules allow it: pays stamina, starts the cooldown. */
  async cast(name: string, into: Into = 'any') {
    const info = this.lib.info(name)
    if (this.stamina < info.stamina || (this.cooling.get(name) ?? 0) > 0) return false
    if (!this.free(into) && this.next !== name) return false
    this.stamina = Math.min(100, this.stamina - info.stamina)
    this.cooling.set(name, info.cooldown)
    await this.play(name)
    return true
  }

  /** Show a clip, faded in from whatever runs. rate: playback speed; for a gait use `stride`. */
  async play(name: string, { fade, rate = 1 }: { fade?: number; rate?: number } = {}) {
    const mine = ++this.ticket
    const ready = await this.lib.ready(name)
    if (mine !== this.ticket) return // something newer was asked for while the pack was loading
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
    for (const [name, left] of this.cooling) this.cooling.set(name, Math.max(0, left - dt))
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
    for (const fx of c.info.fx) if (fx.time > after + 1e-6 && fx.time <= until + 1e-6) this.on.fx?.(fx)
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
