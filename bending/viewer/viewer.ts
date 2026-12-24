// The bending library in a page: pick a fighter, pick a move, step through its frames. It uses the same file as a game does:
// ../game/bending-library.ts.
import * as T from 'three'
import { OrbitControls } from 'three/examples/jsm/controls/OrbitControls.js'
import { type Bender, BendingLibrary, EXPRESSIONS, type Expression, type ClipInfo, type FighterName, type Fx, type Gear, type HairColour, type HairStyle, type Hitbox, type Look, type Outfit, type Rgb, type SkinTone } from '../game/bending-library.ts'
import { RealisticLook } from '../../runtime/src/realism.ts'
import { CharacterLights } from '../../runtime/src/studio.ts'

const $ = <E extends HTMLElement>(id: string) => document.getElementById(id) as E
const FIGHTERS: [FighterName, string, number][] = [['stone', 'Stone', 0x9a8f80], ['earth', 'Earth', 0x7d9a4e], ['water', 'Water', 0x3f8fd0], ['fire', 'Fire', 0xe0592a], ['air', 'Air', 0xe8c777]]
const OUTFITS: [Outfit, string][] = [['robe', 'Robe'], ['battlegear', 'Battlegear'], ['samurai', 'Samurai'], ['warrior', 'Shirtless'], ['monk', 'Monk gi'], ['wanderer', 'Wanderer'], ['soldier', 'Soldier'], ['royal', 'Royal']]
const TINT: Record<string, number> = { earth_stone: 0xd09a5a, water_ice: 0x6ccbff, fire: 0xff8a3a, air: 0xe9f4ff, defence: 0xffe08a, locomotion: 0xffffff }
const HOME_CLIP: Record<FighterName, string> = { stone: 'Earth_Splitstone', earth: 'Earth_Boulder_Hurl', water: 'Water_Whip_1', fire: 'Fire_Spin_Kick', air: 'Air_Cyclone_Spin' }

const lib = await BendingLibrary.load((window as any).BENDING_FILES ?? '../')
const CLIPS: Record<string, ClipInfo> = { ...lib.manifest.clips, ...lib.manifest.extra_clips }
const view = $('view'), busy = $('busy'), card = $('card'), list = $('list'), lanes = $('lanes'), play = $('play')

// ---- the stage
const renderer = new T.WebGLRenderer({ antialias: true })
renderer.setPixelRatio(Math.min(devicePixelRatio, 2))
renderer.toneMapping = T.ACESFilmicToneMapping
renderer.toneMappingExposure = 1.05
renderer.shadowMap.enabled = true
renderer.shadowMap.type = T.PCFSoftShadowMap
view.prepend(renderer.domElement)
const scene = new T.Scene()
scene.background = new T.Color(0x6f757c)
scene.fog = new T.Fog(0x6f757c, 12, 34)
const lights = new CharacterLights(renderer, scene, { reach: 3.4 })
const floor = new T.Mesh(new T.CircleGeometry(40, 64).rotateX(-Math.PI / 2), new T.MeshStandardMaterial({ color: 0x6b6862, roughness: 0.95 }))
floor.receiveShadow = true
const grid = new T.GridHelper(80, 80, 0x3d3f42, 0x55575a)
grid.position.y = 0.002
scene.add(floor, grid)
const camera = new T.PerspectiveCamera(32, 1, 0.05, 80)
camera.position.set(2.7, 1.7, 3.9)
const orbit = new OrbitControls(camera, renderer.domElement)
orbit.target.set(0, 1, 0)
orbit.enableDamping = true
orbit.maxPolarAngle = Math.PI * 0.55
orbit.minDistance = 0.5
orbit.maxDistance = 16
const VIEWS: [string, [number, number, number], number, number][] = [['Game', [-0.35, 0.42, -1], 1.1, 6], ['Front', [0, 0.08, 1], 1, 4.6], ['Side', [1, 0.08, 0], 1, 4.6], ['Face', [0.25, 0.05, 1], 1.68, 1.05], ['Free', [0.55, 0.16, 0.8], 1, 4.8]]
for (const [name, dir, height, far] of VIEWS) {
  const b = document.createElement('button')
  b.textContent = name
  b.onclick = () => {
    if (!fighter) return
    const p = fighter.root.getObjectByName('pelvis')!.getWorldPosition(new T.Vector3())
    orbit.target.set(p.x, height * fighter.size, p.z)
    camera.position.set(...dir).normalize().multiplyScalar(far).applyAxisAngle(new T.Vector3(0, 1, 0), fighter.root.rotation.y).add(orbit.target)
  }
  $('views').append(b)
}

// ---- simple stand-ins for the effects, so that the exact frame and place can be seen
type Spark = { mesh: T.Mesh<T.BufferGeometry, T.MeshBasicMaterial>; age: number; life: number; grow: number }
const sparks: Spark[] = [], ball = new T.SphereGeometry(1, 20, 14)
const glow = (color: number, opacity: number) => new T.MeshBasicMaterial({ color, transparent: true, opacity, depthWrite: false, blending: T.AdditiveBlending, toneMapped: false })
function spark(at: T.Vector3, size: number, life: number, color: number) {
  const mesh = new T.Mesh(ball, glow(color, 0.75))
  mesh.position.copy(at)
  mesh.scale.setScalar(size * 0.3)
  scene.add(mesh)
  sparks.push({ mesh, age: 0, life, grow: size })
}
const blow = new T.Mesh(ball, glow(0xff5a36, 0.22))
blow.visible = false
scene.add(blow)

// ---- what is on
let fighter: Bender | undefined, surface: RealisticLook | undefined, who: FighterName = 'stone', outfit: Outfit = 'robe', clip = '', info: ClipInfo | undefined
const gear = new Set<Gear>()
const look: Look = {}
let running = true, rest = 0, ticket = 0, bones: T.SkeletonHelper | undefined
let face: Expression | 'auto' = 'auto'
const strength = () => +$<HTMLInputElement>('strength').value / 100
const checked = (id: string) => $<HTMLInputElement>(id).checked

async function pickFighter(name: FighterName, first = '') {
  const mine = ++ticket
  who = name
  document.querySelectorAll<HTMLButtonElement>('#fighters button').forEach((b) => b.setAttribute('aria-pressed', String(b.dataset.name === name)))
  document.querySelectorAll<HTMLButtonElement>('#outfits button').forEach((b) => b.setAttribute('aria-pressed', String(b.dataset.outfit === outfit)))
  busy.textContent = 'Loading ' + name
  const next = await lib.spawn(name, outfit)
  await Promise.all([next.wear(...gear), next.look(look)])
  next.setExpression(face, strength())
  if (mine !== ticket) return
  fighter?.root.removeFromParent()
  surface?.dispose()
  bones?.removeFromParent()
  fighter = next
  surface = new RealisticLook(next.root)
  fighter.on = {
    fx: (fx: Fx) => {
      if (!checked('marks')) return
      const p = fighter!.place(fx)
      spark(p, 0.32, 0.4, TINT[info!.pack] ?? 0xffffff)
    },
  }
  showLook()
  bones = new T.SkeletonHelper(fighter.root)
  bones.visible = checked('bones')
  scene.add(fighter.root, bones)
  await pickClip(first || clip || HOME_CLIP[name])
}

async function pickClip(name: string) {
  if (!fighter) return
  clip = CLIPS[name] ? name : Object.keys(CLIPS)[0]
  info = lib.info(clip)
  busy.textContent = 'Loading moves'
  await fighter.play(clip, { fade: 0 })
  busy.textContent = ''
  list.querySelectorAll('button').forEach((b) => b.classList.toggle('on', b.dataset.name === clip))
  restart()
  describe()
  note()
}

/** The address of the page says what is shown: #fire/Fire_Fireball/samurai/forged+cape/skin=olive+hair=locs+hairColour=auburn */
function note() {
  const on = [...gear].join('+'), own = Object.entries(look).map(([k, v]) => `${k}=${v}`).join('+')
  history.replaceState(null, '', '#' + [who, clip, outfit === 'robe' && !on && !own ? '' : outfit, on, own].join('/').replace(/\/+$/, ''))
}

/** Another skin tone, hairstyle or hair colour; undefined: the fighter's own. */
async function restyle(what: keyof Look, value?: string) {
  if (value) (look as Record<string, string>)[what] = value
  else delete look[what]
  showLook()
  note()
  const mine = ticket
  busy.textContent = 'Loading looks'
  await fighter?.look(look)
  surface?.refresh()
  if (mine === ticket) busy.textContent = ''
}
function showLook() {
  $('looks').querySelectorAll('button').forEach((b) => {
    b.setAttribute('aria-pressed', String((look as Record<string, string>)[b.dataset.what!] === (b.dataset.value || undefined)))
    if (b.classList.contains('own')) b.style.setProperty('--c', css(b.dataset.what === 'skin' ? lib.manifest.skins!.of[who].tone : lib.manifest.skins!.of[who].hair))
  })
}
const css = (c: Rgb) => `rgb(${c.join(' ')})`

/** Put a piece of gear on or take it off; another one for the same place makes room. */
async function toggle(item: Gear) {
  const items = lib.manifest.gear!.items
  if (!gear.delete(item)) {
    for (const g of gear) if (items[g].slot === items[item].slot) gear.delete(g)
    gear.add(item)
  }
  showGear()
  note()
  const mine = ticket
  busy.textContent = 'Loading gear'
  await fighter?.wear(...gear)
  surface?.refresh()
  if (mine === ticket) busy.textContent = ''
}
const showGear = () => $('gear').querySelectorAll('button').forEach((b) => b.setAttribute('aria-pressed', String(gear.has(b.dataset.gear as Gear))))

/** Show a face; 'auto' lets the moves choose. */
function pickFace(name: Expression | 'auto') {
  face = name
  fighter?.setExpression(face, strength())
  $('faces').querySelectorAll('button').forEach((b) => b.setAttribute('aria-pressed', String(b.dataset.face === face)))
  $<HTMLInputElement>('strength').disabled = face === 'auto' || face === 'neutral'
}

function restart() {
  if (!fighter) return
  rest = 0
  fighter.root.position.set(0, 0, 0)
  fighter.root.rotation.y = 0
  void fighter.play(clip, { fade: 0 })
}

// ---- the card and the timeline
const signed = (v: number, plus: string, minus: string, unit = ' m') => (Math.abs(v) < 0.005 ? '' : `${Math.abs(v).toFixed(unit === '°' ? 0 : 2)}${unit} ${v > 0 ? plus : minus}`)
function describe() {
  const c = info!, m = c.root_motion
  const way = [signed(m.forward, 'forward', 'back'), signed(m.left, 'to the left', 'to the right'), signed(m.up, 'up', 'down'), signed(m.yaw_deg, 'turn left', 'turn right', '°')].filter(Boolean).join(', ')
  const speed = c.speed ? `${Math.hypot(c.speed.left, c.speed.forward).toFixed(1)} metres a second` : ''
  const cost = c.stamina > 0 ? `costs ${c.stamina} stamina` : c.stamina < 0 ? `gives back ${-c.stamina} stamina` : 'costs nothing'
  card.innerHTML = '<b></b><br><code></code><p></p><p></p>'
  card.querySelector('b')!.textContent = c.title
  card.querySelector('code')!.textContent = clip
  const [a, b] = card.querySelectorAll('p')
  a.textContent = [`${c.duration.toFixed(2)} s, ${c.frames} frames`, c.loop ? 'loops' : '', speed, way || (c.loop ? '' : 'stays on the spot')].filter(Boolean).join(' · ')
  b.textContent = [cost, c.cooldown ? `ready again after ${c.cooldown} s` : ''].filter(Boolean).join(' · ')
  lanes.querySelectorAll('i, u').forEach((e) => e.remove())
  lanes.setAttribute('aria-valuemax', String(c.frames))
  const x = (frame: number) => ((frame - 1) / (c.frames - 1)) * 100
  const span = (from: number, to: number, top: number, color: string, text: string) => {
    const e = document.createElement('i')
    e.style.cssText = `left:${x(from)}%;width:max(4px,${x(to) - x(from)}%);top:${top}px;background:${color}`
    e.textContent = e.title = text
    lanes.append(e)
  }
  let last = -20
  for (const fx of c.fx) {
    const e = document.createElement('u')
    e.style.left = x(fx.frame) + '%'
    if (x(fx.frame) - last > 9) (e.textContent = `${fx.name} ${fx.frame}`), (last = x(fx.frame))
    e.title = `${fx.name}, frame ${fx.frame}`
    if (fx.cue) (e.style.color = '#b8b2a2'), (e.style.borderColor = '#7d7868')
    if (x(fx.frame) > 88) (e.style.transform = 'translateX(-100%)'), (e.style.borderLeft = '0'), (e.style.borderRight = '2px solid #ffcf5a')
    lanes.append(e)
  }
  for (const h of c.hitboxes) span(h.start, h.end, 19, '#ff7a59', `${h.label} ${h.start}–${h.end}`)
  for (const [kind, all] of Object.entries(c.windows ?? {})) for (const [from, to] of all!) span(from, to, 36, '#6fb7ff', `${kind} ${from}–${to}`)
  if (c.cancel) span(...c.cancel, 55, '#7fd1ae', `any move from ${c.cancel[0]}`)
  if (c.combo) span(...c.combo, 36, '#b79cf0', `${c.combo_clip} ${c.combo[0]}–${c.combo[1]}`)
}

function setRunning(on: boolean) {
  running = on
  $('run').textContent = on ? 'Pause' : 'Play'
}
function go(frame: number) {
  if (!fighter || !info) return
  setRunning(false)
  fighter.seek((Math.min(Math.max(frame, 1), info.frames) - 1) / info.fps)
}
const step = (by: number) => go((fighter?.frame ?? 1) + by)
const scrub = (e: PointerEvent) => {
  const r = lanes.getBoundingClientRect()
  go(1 + Math.round(((e.clientX - r.left) / r.width) * (info!.frames - 1)))
}
lanes.addEventListener('pointerdown', (e) => {
  lanes.setPointerCapture(e.pointerId)
  scrub(e)
})
lanes.addEventListener('pointermove', (e) => lanes.hasPointerCapture(e.pointerId) && scrub(e))
$('run').onclick = () => setRunning(!running)
$('back').onclick = () => step(-1)
$('next').onclick = () => step(1)
$('bones').onchange = () => bones && (bones.visible = checked('bones'))
window.addEventListener('keydown', (e) => {
  if (e.target instanceof HTMLInputElement && e.target.type === 'search') return
  if (e.code === 'Space' && !(e.target instanceof HTMLButtonElement)) setRunning(!running), e.preventDefault()
  if (e.code === 'ArrowRight') step(1), e.preventDefault()
  if (e.code === 'ArrowLeft') step(-1), e.preventDefault()
})

// ---- the lists
for (const [name, title, tint] of FIGHTERS) {
  const b = document.createElement('button')
  b.textContent = title
  b.dataset.name = name
  b.style.setProperty('--tint', '#' + tint.toString(16).padStart(6, '0'))
  b.onclick = () => pickFighter(name)
  $('fighters').append(b)
}
for (const [id, title] of OUTFITS) {
  const b = document.createElement('button')
  b.textContent = title
  b.dataset.outfit = id
  b.onclick = () => ((outfit = id), pickFighter(who, clip))
  $('outfits').append(b)
}
const { skins, hair } = lib.manifest
if (skins && hair)
  for (const [title, what, choices] of [
    ['Skin', 'skin', Object.entries(skins.tones).map(([id, t]) => [id, t.name, css(t.tone)])],
    ['Hair', 'hair', Object.entries(hair.styles).map(([id, h]) => [id, h.name.split(/,| with/)[0].replace('Shoulder length', 'Shoulder-length')])],
    ['Colour', 'hairColour', Object.entries(hair.colours).map(([id, c]) => [id, c.name, css(c.rgb)])],
  ] as [string, keyof Look, [string, string, string?][]][]) {
    const label = document.createElement('span'), row = document.createElement('div')
    label.textContent = title
    for (const [id, name, colour] of [['', 'Own', what === 'hair' ? undefined : '#888'] as [string, string, string?], ...choices]) {
      const b = document.createElement('button')
      if (colour) b.classList.add('swatch'), b.style.setProperty('--c', colour), id || b.classList.add('own')
      else b.textContent = name
      b.title = name
      b.setAttribute('aria-label', `${title}: ${name}`)
      b.dataset.what = what
      b.dataset.value = id
      b.onclick = () => restyle(what, id)
      row.append(b)
    }
    $('looks').append(label, row)
  }
for (const [title, slots] of [['Gauntlets', ['arms']], ['Accessories', ['face', 'head', 'shoulders', 'back']]] as [string, string[]][]) {
  const label = document.createElement('span'), row = document.createElement('div')
  label.textContent = title
  for (const [id, item] of Object.entries(lib.manifest.gear?.items ?? {})) {
    if (!slots.includes(item.slot)) continue
    const b = document.createElement('button')
    b.textContent = item.name
    b.dataset.gear = id
    b.onclick = () => toggle(id as Gear)
    row.append(b)
  }
  $('gear').append(label, row)
}
for (const name of ['auto', ...EXPRESSIONS] as const) {
  const b = document.createElement('button')
  b.textContent = { auto: 'Auto', neutral: 'Neutral', focus: 'Focus', effort: 'Shout', pain: 'Pain', smirk: 'Smirk' }[name]
  b.title = name === 'auto' ? 'The move chooses the face' : `fighter.setExpression('${name}', ${name === 'neutral' ? 1 : 'strength'})`
  b.dataset.face = name
  b.onclick = () => pickFace(name)
  $('faces').append(b)
}
$('strength').oninput = () => pickFace(face)
pickFace(face)
for (const [, pack] of Object.entries(lib.manifest.packs)) {
  const box = document.createElement('section'), h = document.createElement('h2')
  h.textContent = `${pack.title} (${pack.clips.length})`
  box.append(h)
  for (const name of pack.clips) {
    const c = lib.info(name), b = document.createElement('button'), t = document.createElement('span'), s = document.createElement('small')
    t.textContent = c.title
    s.textContent = (c.loop ? 'loop ' : '') + c.duration.toFixed(1) + ' s'
    b.dataset.name = name
    b.title = name
    b.append(t, s)
    b.onclick = () => (setRunning(true), pickClip(name))
    box.append(b)
  }
  list.append(box)
}
$<HTMLInputElement>('search').oninput = (e) => {
  const words = (e.target as HTMLInputElement).value.toLowerCase().split(/\s+/).filter(Boolean)
  for (const box of list.children as HTMLCollectionOf<HTMLElement>) {
    let any = false
    box.querySelectorAll('button').forEach((b) => {
      const text = (b.textContent + ' ' + b.dataset.name).toLowerCase()
      b.hidden = !words.every((w) => text.includes(w))
      b.style.display = b.hidden ? 'none' : ''
      any ||= !b.hidden
    })
    box.style.display = any ? '' : 'none'
  }
}

// ---- every frame
const clock = new T.Clock(), before = new T.Vector3(), now = new T.Vector3()
function size() {
  const { clientWidth: w, clientHeight: h } = view
  if (renderer.domElement.width !== Math.round(w * renderer.getPixelRatio()) || renderer.domElement.height !== Math.round(h * renderer.getPixelRatio())) {
    renderer.setSize(w, h, false)
    camera.aspect = w / Math.max(h, 1)
    camera.updateProjectionMatrix()
  }
}
function frame() {
  requestAnimationFrame(frame)
  size()
  const dt = Math.min(clock.getDelta(), 0.1) * +$<HTMLSelectElement>('speed').value
  if (fighter?.current && info) {
    fighter.root.getObjectByName('pelvis')!.getWorldPosition(before)
    if (running) {
      const c = fighter.current
      if (!info.loop && c.time >= info.duration) {
        rest += dt
        if (rest > 0.45) restart()
      } else fighter.update(dt)
      if (info.speed && !checked('stay')) {
        const k = fighter.size * dt
        fighter.root.position.x += info.speed.left * k
        fighter.root.position.z += info.speed.forward * k
      }
    }
    if (!running || (!info.loop && fighter.current.time >= info.duration)) fighter.express(dt) // the face lives on in a pause
    if (checked('stay')) fighter.root.position.set(0, 0, 0)
    if (fighter.root.position.length() > 25) restart()
    if (running) surface?.update(dt)
    // the camera goes along
    fighter.root.updateMatrixWorld(true)
    fighter.root.getObjectByName('pelvis')!.getWorldPosition(now)
    const by = now.sub(before).setY(0)
    if (by.length() < 1) camera.position.add(by), orbit.target.add(by)
    else orbit.target.add(by.clone()), camera.position.add(by)
    const box: Hitbox | undefined = info.hitboxes.find((h) => fighter!.frame >= h.start && fighter!.frame <= h.end)
    blow.visible = !!box && checked('marks')
    if (box) fighter.place(box, blow.position), blow.scale.setScalar(box.radius)
    play.style.left = (fighter.current.time / info.duration) * 100 + '%'
    $('time').textContent = `frame ${Math.min(fighter.frame, info.frames)} of ${info.frames}`
    lanes.setAttribute('aria-valuenow', String(fighter.frame))
  }
  for (let i = sparks.length - 1; i >= 0; i--) {
    const s = sparks[i]
    s.age += running ? dt : 0
    const u = s.age / s.life
    s.mesh.scale.setScalar(s.grow * (0.3 + 0.9 * Math.sqrt(Math.min(u, 1))))
    s.mesh.material.opacity = 0.75 * (1 - u)
    if (u >= 1) s.mesh.removeFromParent(), s.mesh.material.dispose(), sparks.splice(i, 1)
  }
  orbit.update()
  camera.updateMatrixWorld()
  lights.follow(orbit.target, camera)
  renderer.render(scene, camera)
}
const [start, first, worn, extra, own] = location.hash.slice(1).split('/')
if (OUTFITS.some(([o]) => o === worn)) outfit = worn as Outfit
for (const [k, v] of (own ?? '').split('+').map((x) => x.split('='))) {
  if (k === 'skin' && skins && v in skins.tones) look.skin = v as SkinTone
  if (k === 'hair' && hair && v in hair.styles) look.hair = v as HairStyle
  if (k === 'hairColour' && hair && v in hair.colours) look.hairColour = v as HairColour
}
for (const g of (extra ?? '').split('+')) if (lib.manifest.gear && g in lib.manifest.gear.items) gear.add(g as Gear)
showGear()
await pickFighter(FIGHTERS.some(([n]) => n === start) ? (start as FighterName) : 'stone', first)
frame()
;(window as any).viewer = { lib, go, pickClip, pickFighter, pickFace, restyle, get fighter() { return fighter } }
