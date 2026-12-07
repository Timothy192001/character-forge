// Character Forge editor: sliders and pickers on the left, a live 3D preview on the right.
//
// Colours, muscle, waist and height change the preview instantly (editor/paint.ts, editor/shape.ts
// apply the builder's own maths to the loaded model). Emblem, hair style, beard, skin and the
// collar need a real build: press Build and the model reloads when it's done.
import * as THREE from 'three'
import { GLTFLoader } from 'three/addons/loaders/GLTFLoader.js'
import { OrbitControls } from 'three/addons/controls/OrbitControls.js'
import { MeshoptDecoder } from 'three/addons/libs/meshopt_decoder.module.js'
import { RoomEnvironment } from 'three/addons/environments/RoomEnvironment.js'
import { loadCharacter, type Character } from '../runtime/src/index.ts'
import { Customizer } from '../runtime/src/customize.ts'

type Recipe = Record<string, any>
interface RecipeEntry { file: string; id: string; recipe: Recipe; built: boolean; builtAt: number; savedAt: number }

// ---------------- small helpers ----------------
const $ = <T extends HTMLElement>(id: string) => document.getElementById(id) as T
const clone = <T>(o: T): T => JSON.parse(JSON.stringify(o))
function merge(base: Recipe, over: Recipe): Recipe {
  const out: Recipe = { ...base }
  for (const [k, v] of Object.entries(over ?? {}))
    out[k] = v && typeof v === 'object' && !Array.isArray(v) && base[k] && typeof base[k] === 'object' ? merge(base[k], v) : v
  return out
}
const get = (o: Recipe, path: string) => path.split('.').reduce((a, k) => (a == null ? a : a[k]), o as any)
function set(o: Recipe, path: string, v: unknown) {
  const ks = path.split('.')
  let a = o
  for (const k of ks.slice(0, -1)) a = a[k] ??= {}
  a[ks[ks.length - 1]] = v
}
const slug = (s: string) => s.toLowerCase().trim().replace(/[^a-z0-9]+/g, '_').replace(/^_|_$/g, '').slice(0, 40)
async function api<T>(path: string, body?: unknown): Promise<T> {
  const r = await fetch('/api' + path, body === undefined ? {} : { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body) })
  const data = await r.json().catch(() => ({}))
  if (!r.ok) throw new Error(data.error || data.log || `HTTP ${r.status}`)
  return data as T
}

// Fields that only a real build can show.
const BUILD_ONLY = ['outfit', 'head', 'helmet', 'crest', 'mask', 'makehuman', 'body', 'emblem', 'hair.style', 'hair.beard', 'skin', 'collar', 'fighting_style']
const BUILD_LABEL: Record<string, string> = { outfit: 'style', head: 'face', helmet: 'helmet', crest: 'crest', mask: 'mask', makehuman: 'MakeHuman body / clothes', body: 'body', emblem: 'emblem', 'hair.style': 'hair style', 'hair.beard': 'beard', skin: 'skin', collar: 'collar', fighting_style: 'fighting style' }

// ---------------- 3D view ----------------
const view = $('view')
const renderer = new THREE.WebGLRenderer({ antialias: true })
renderer.setPixelRatio(Math.min(devicePixelRatio, 2))
renderer.shadowMap.enabled = true
renderer.shadowMap.type = THREE.PCFSoftShadowMap
renderer.toneMapping = THREE.ACESFilmicToneMapping
renderer.toneMappingExposure = 1.08
view.appendChild(renderer.domElement)
const scene = new THREE.Scene()
scene.background = new THREE.Color(0x2a2c31)
const camera = new THREE.PerspectiveCamera(32, 1, 0.05, 100)
camera.position.set(1.6, 1.55, 4.2)
const orbit = new OrbitControls(camera, renderer.domElement)
orbit.target.set(0, 1.0, 0)
orbit.enableDamping = true
orbit.minDistance = 0.6
orbit.maxDistance = 9
orbit.autoRotateSpeed = 1.6
orbit.update()
// soft studio reflections: armour lacquer, metal, skin sheen and eyes pick up a real environment
scene.environment = new THREE.PMREMGenerator(renderer).fromScene(new RoomEnvironment(), 0.04).texture
scene.environmentIntensity = 0.55
scene.add(new THREE.HemisphereLight(0xdfe8ff, 0x3a3328, 0.55))
const key = new THREE.DirectionalLight(0xfff0dc, 2.4)
key.position.set(2.5, 4.5, 3)
key.castShadow = true
key.shadow.mapSize.set(2048, 2048)
Object.assign(key.shadow.camera, { left: -2, right: 2, top: 2.6, bottom: -0.5, near: 0.5, far: 12 })
key.shadow.bias = -0.0005
scene.add(key)
const rim = new THREE.DirectionalLight(0xa8c4ff, 1.4)
rim.position.set(-3, 2.5, -3)
scene.add(rim)
const floor = new THREE.Mesh(new THREE.CircleGeometry(2.2, 64), new THREE.MeshStandardMaterial({ color: 0x3a3c42, roughness: 0.9 }))
floor.rotation.x = -Math.PI / 2
floor.receiveShadow = true
scene.add(floor)
function resize() {
  const w = view.clientWidth, h = view.clientHeight
  renderer.setSize(w, h)
  camera.aspect = w / Math.max(1, h)
  camera.updateProjectionMatrix()
}
addEventListener('resize', resize)
resize()

// ---------------- animations ----------------
const ANIMS: [string, string | ((r: Recipe) => string)][] = [
  ['Fighting stance', 'Kata_Kamae_Loop'],
  ['Relaxed', 'Idle_Loop'],
  ['Walk', 'Walk_Loop'],
  ['Run', 'Jog_Fwd_Loop'],
  ['Sprint', 'Sprint_Loop'],
  ['Sword combo', 'Sword_Regular_Combo'],
  ['Heavy sword combo', 'Sword_Heavy_Combo'],
  ['Block', 'Sword_Block'],
  ['Punch', 'Kata_Punch'],
  ['Front kick', 'Kata_FrontKick'],
  ['Spinning kick', 'Kata_SpinKick'],
  ['Flying kick', 'Kata_FlyKick'],
  ['Flight', (r) => ({ fire: 'Kata_Fly_Jet_Loop', air: 'Kata_Fly_Glide_Loop', water: 'Kata_Fly_Spout_Loop', earth: 'Kata_Fly_Surf_Loop' } as Record<string, string>)[r.fighting_style] ?? 'Kata_Fly_Jet_Loop'],
  ['Roll', 'Roll'],
  ['Flip', 'NinjaJump_Start'],
  ['Hit reaction', 'Hit_Chest'],
]
let clips: THREE.AnimationClip[] = []
const clipsReady = new GLTFLoader().setMeshoptDecoder(MeshoptDecoder).loadAsync('../animations.glb').then((g) => (clips = g.animations)).catch(() => [])
let mixer: THREE.AnimationMixer | null = null
let animName = 'Fighting stance'

// ---------------- the loaded model and its live preview ----------------
// Customizer (runtime/src/customize.ts) applies colours, muscle, waist and height to the loaded
// model with the builder's own maths; live mode redraws one private texture per map.
interface Loaded {
  char: Character
  built: Recipe // recipe the model was built from
  standIn: boolean // showing another character's model because this one isn't built yet
  preview: boolean // a temporary build of unsaved changes
  custom: Customizer
}
let L: Loaded | null = null

function lookOf(r: Recipe) {
  return { palette: r.palette, hairColor: r.hair?.color, build: r.build, height: r.height }
}
function applyColours(r: Recipe) { L?.custom.applyColours(lookOf(r)) }
function applyShape(r: Recipe) { L?.custom.applyBody(lookOf(r)) }

let colourTimer = 0
function applyPreview(r: Recipe, what: 'all' | 'colour' | 'shape') {
  if (what !== 'colour') applyShape(r)
  if (what !== 'shape') {
    clearTimeout(colourTimer)
    colourTimer = window.setTimeout(() => applyColours(r), what === 'all' ? 0 : 60)
  }
}

async function playAnim() {
  await clipsReady
  if (!L || !mixer) return
  const entry = ANIMS.find((a) => a[0] === animName) ?? ANIMS[0]
  const name = typeof entry[1] === 'function' ? entry[1](cur) : entry[1]
  const clip = clips.find((c) => c.name === name)
  mixer.stopAllAction()
  if (clip) mixer.clipAction(clip).reset().play()
  if (L.char.sword) L.char.sword.visible = name.startsWith('Sword')
}

async function showModel(entry: RecipeEntry | null, reload = false) {
  // the character's own model if built, otherwise a built one as a stand-in
  const built = entries.filter((e) => e.built)
  const src = entry?.built ? entry : built.find((e) => e.id === 'fire_samurai') ?? built[0]
  if (!src) {
    overlay(`No built characters yet: press Build.`)
    return
  }
  await loadModel(`../${src.id}.json`, reload, src !== entry, false, src.recipe)
  // a character that isn't built yet: preview it straight away
  if (src !== entry) schedulePreview(0)
}

async function loadModel(url: string, reload: boolean, standIn: boolean, preview: boolean, fallback?: Recipe) {
  if (!preview) setBusy(true, 'Loading model…')
  try {
    const char = await loadCharacter(url, { reload })
    if (L) scene.remove(L.char.root)
    const builtRecipe = merge(defaults, (char.meta.recipe as Recipe) ?? fallback ?? {})
    L = { char, built: builtRecipe, standIn, preview, custom: new Customizer(char, builtRecipe, true) }
    scene.add(char.root)
    mixer = new THREE.AnimationMixer(char.model)
    applyPreview(cur, 'all')
    await playAnim()
  } finally {
    if (!preview) setBusy(false)
  }
  refreshState()
}

// ---------------- auto preview: build-only changes are built into characters/_preview ----------------
let autoPreview = true
let previewTimer = 0
let previewBusy = false
let previewAgain = false
function needsBuild(): boolean {
  if (!L) return true
  return BUILD_ONLY.some((f) => JSON.stringify(get(cur, f)) !== JSON.stringify(get(L!.built, f)))
}
function schedulePreview(delay = 700) {
  if (!autoPreview) return
  clearTimeout(previewTimer)
  previewTimer = window.setTimeout(runPreview, delay)
}
async function runPreview() {
  if (!needsBuild() || !/^[a-z0-9_]{2,40}$/.test(cur.id ?? '')) return
  if (previewBusy) { previewAgain = true; return }
  previewBusy = true
  refreshState()
  try {
    const r = await api<{ ok: boolean; log: string; id: string }>('/preview', { recipe: clone(cur) })
    $('log').textContent = r.log
    await loadModel(`../_preview/${r.id}.json`, true, false, true)
  } catch (e) {
    const m = (e as Error).message
    if (m === 'busy') previewAgain = true
    else $('log').textContent = 'Preview failed:\n' + m
  } finally {
    previewBusy = false
    refreshState()
    if (previewAgain) { previewAgain = false; schedulePreview(300) }
  }
}

// ---------------- editing state ----------------
let defaults: Recipe = {}
let entries: RecipeEntry[] = []
let cur: Recipe = {}
let savedJson = ''
let isNew = false

function overlay(extra = '') {
  const o = $('overlay')
  o.innerHTML = `<b>${cur.name ?? ''}</b><br>${extra}`
}
function setBusy(on: boolean, text = 'Building…') {
  const b = $('busy')
  b.textContent = text
  b.classList.toggle('on', on)
}

function refreshState() {
  const st = $('state')
  const unsaved = JSON.stringify(cur) !== savedJson
  const needs: string[] = []
  if (L) for (const f of BUILD_ONLY) if (JSON.stringify(get(cur, f)) !== JSON.stringify(get(L.built, f))) needs.push(BUILD_LABEL[f])
  const lines: string[] = []
  if (unsaved) lines.push('Unsaved changes.')
  if (previewBusy) lines.push('Updating preview…')
  else if (L?.standIn) lines.push(`Not built yet: showing ${L.char.meta.name}'s model with your colours and build.`)
  else if (needs.length) lines.push(autoPreview ? `Preview coming for: ${needs.join(', ')}.` : `Build to see: ${needs.join(', ')}.`)
  else if (L?.preview) lines.push('Showing a preview. Press Build to make the real model.')
  st.textContent = lines.join(' ') || 'Saved and built. Everything you see is the real model.'
  st.classList.toggle('warn', lines.length > 0)
  overlay(L ? `${previewBusy ? 'updating preview…' : L.preview ? 'preview' : L.standIn ? 'preview (not built)' : 'built model'} · drag to turn, scroll to zoom` : '')
}

// ---------------- the form ----------------
type Show = { show?: (r: Recipe) => boolean }
type Field = Show & (
  | { kind: 'section'; title: string; hint?: string }
  | { kind: 'select'; path: string; label: string; options: [string, string][]; build?: boolean; live?: 'shape' | 'colour' | 'anim' }
  | { kind: 'color'; path: string; label: string; build?: boolean }
  | { kind: 'range'; path: string; label: string; min: number; max: number; step: number; fmt?: (v: number) => string }
  | { kind: 'check'; path: string; label: string; build?: boolean }
  | { kind: 'text'; path: string; label: string })

const pct = (v: number) => `${Math.round(v * 100)}%`
const SAM = (r: Recipe) => r.outfit !== 'makehuman'
const MH = (r: Recipe) => r.outfit === 'makehuman'
const MHF = (r: Recipe) => MH(r) || r.head === 'makehuman' // MakeHuman face settings
const UBC = (r: Recipe) => SAM(r) && r.head !== 'makehuman'
const opts = (s: string): [string, string][] => s.split(' ').map((v) => [v, v.replace(/_/g, ' ')])
const SKINS = 'young_caucasian_male young_caucasian_male2 young_african_male young_asian_male middleage_caucasian_male middleage_african_male middleage_asian_male old_caucasian_male old_african_male old_asian_male young_caucasian_female young_caucasian_female2 young_african_female young_asian_female middleage_caucasian_female middleage_african_female middleage_asian_female old_caucasian_female old_african_female old_asian_female'
const FIELDS: Field[] = [
  { kind: 'section', title: 'Style' },
  { kind: 'select', path: 'outfit', label: 'Clothing', build: true, options: [['samurai', 'Samurai armour'], ['makehuman', 'Realistic body, everyday clothes']] },
  { kind: 'section', title: 'MakeHuman', hint: 'Realistic body and face. The preview updates by itself after a change.', show: MHF },
  { kind: 'range', path: 'makehuman.gender', label: 'Female ↔ male', min: 0, max: 1, step: 0.01, fmt: pct, show: MHF },
  { kind: 'range', path: 'makehuman.age', label: 'Age', min: 0.3, max: 1, step: 0.01, fmt: (v) => `${Math.round(v < 0.5 ? 11 + (v - 0.1875) / 0.3125 * 14 : 25 + (v - 0.5) * 130)} yrs`, show: MHF },
  { kind: 'range', path: 'makehuman.muscle', label: 'Muscle', min: 0, max: 1, step: 0.01, fmt: pct, show: MH },
  { kind: 'range', path: 'makehuman.weight', label: 'Weight', min: 0, max: 1, step: 0.01, fmt: pct, show: MHF },
  { kind: 'range', path: 'makehuman.height', label: 'Height', min: 0, max: 1, step: 0.01, fmt: pct, show: MH },
  { kind: 'range', path: 'makehuman.proportions', label: 'Proportions', min: 0, max: 1, step: 0.01, fmt: pct, show: MH },
  { kind: 'range', path: 'makehuman.cupsize', label: 'Bust', min: 0, max: 1, step: 0.01, fmt: pct, show: (r) => MH(r) && (r.makehuman?.gender ?? 1) < 0.5 },
  { kind: 'select', path: 'makehuman.skin', label: 'Skin', options: [['', 'Automatic'], ...opts(SKINS)], show: MHF },
  { kind: 'select', path: 'makehuman.eye_color', label: 'Eyes', options: opts('brown brownlight blue bluegreen deepblue green grey ice lightblue'), show: MHF },
  { kind: 'select', path: 'makehuman.eyebrows', label: 'Eyebrows', options: opts('eyebrow001 eyebrow002 eyebrow003 eyebrow004 eyebrow005 eyebrow006 eyebrow007 eyebrow008 eyebrow009 eyebrow010 eyebrow011 eyebrow012'), show: MHF },
  { kind: 'select', path: 'makehuman.hair', label: 'Hair', options: [['none', 'none'], ...opts('short01 short02 short03 short04 bob01 bob02 long01 ponytail01 braid01 afro01')], show: MHF },
  { kind: 'color', path: 'makehuman.hair_color', label: 'Hair colour', show: MHF },
  { kind: 'select', path: 'makehuman.top', label: 'Clothes', options: [['none', 'none'], ...opts('male_casualsuit01 male_casualsuit02 male_casualsuit03 male_casualsuit04 male_casualsuit05 male_casualsuit06 male_worksuit01 male_elegantsuit01 female_casualsuit01 female_casualsuit02 female_sportsuit01 female_elegantsuit01')], show: MH },
  { kind: 'select', path: 'makehuman.shoes', label: 'Shoes', options: [['none', 'none'], ...opts('shoes01 shoes02 shoes03 shoes04 shoes05 shoes06')], show: MH },
  { kind: 'section', title: 'Armour colours', hint: 'Changes show straight away.', show: SAM },
  { kind: 'color', path: 'palette.lacquer', label: 'Plates', show: SAM },
  { kind: 'color', path: 'palette.trim', label: 'Trim / metal', show: SAM },
  { kind: 'color', path: 'palette.cloth', label: 'Cloth / belt', show: SAM },
  { kind: 'color', path: 'palette.fabric', label: 'Under-layer', show: SAM },
  { kind: 'color', path: 'palette.leather', label: 'Leather', show: SAM },
  { kind: 'select', path: 'emblem', label: 'Emblem', build: true, options: [['flame', 'Flame'], ['wave', 'Wave'], ['mountain', 'Mountain'], ['wind', 'Wind'], ['none', 'None']], show: SAM },
  { kind: 'section', title: 'Body', hint: '100% = the Fire Samurai. Changes show straight away.', show: SAM },
  { kind: 'range', path: 'build.arms', label: 'Arms', min: 0, max: 2, step: 0.05, fmt: pct, show: SAM },
  { kind: 'range', path: 'build.shoulders', label: 'Shoulders', min: 0, max: 2, step: 0.05, fmt: pct, show: SAM },
  { kind: 'range', path: 'build.chest', label: 'Chest', min: 0, max: 2, step: 0.05, fmt: pct, show: SAM },
  { kind: 'range', path: 'build.legs', label: 'Legs', min: 0, max: 2, step: 0.05, fmt: pct, show: SAM },
  { kind: 'range', path: 'build.neck', label: 'Neck', min: 0, max: 2, step: 0.05, fmt: pct, show: SAM },
  { kind: 'range', path: 'build.waist', label: 'Waist', min: 0.8, max: 1.3, step: 0.01, fmt: pct, show: SAM },
  { kind: 'range', path: 'height', label: 'Height', min: 1.5, max: 2.2, step: 0.01, fmt: (v) => `${v.toFixed(2)} m`, show: SAM },
  { kind: 'section', title: 'Head', show: SAM },
  { kind: 'select', path: 'head', label: 'Face', build: true, options: [['ubc', 'Samurai pack face'], ['makehuman', 'MakeHuman face (settings above)']], show: SAM },
  { kind: 'select', path: 'body', label: 'Body', build: true, options: [['male', 'Male'], ['female', 'Female']], show: UBC },
  { kind: 'select', path: 'hair.style', label: 'Hair', build: true, options: [['topknot', 'Topknot'], ['long', 'Long'], ['buns', 'Buns'], ['parted', 'Parted'], ['buzzed', 'Buzzed']], show: UBC },
  { kind: 'color', path: 'hair.color', label: 'Hair colour', show: UBC },
  { kind: 'check', path: 'hair.beard', label: 'Beard', build: true, show: UBC },
  { kind: 'select', path: 'skin', label: 'Skin', build: true, options: [['light', 'Light'], ['dark', 'Dark']], show: UBC },
  { kind: 'check', path: 'collar', label: 'Neck guard', build: true, show: SAM },
  { kind: 'select', path: 'helmet', label: 'Helmet', build: true, options: [['none', 'None'], ['kabuto', 'Kabuto (face open)']], show: SAM },
  { kind: 'select', path: 'crest', label: 'Crest', build: true, options: [['crescent', 'Gold crescent horns'], ['emblem', 'Clan emblem'], ['none', 'None']], show: (r) => SAM(r) && r.helmet === 'kabuto' },
  { kind: 'select', path: 'mask', label: 'Face mask', build: true, options: [['none', 'None'], ['menpo', 'Menpo half mask']], show: SAM },
  { kind: 'section', title: 'Fighting' },
  { kind: 'select', path: 'fighting_style', label: 'Style', build: true, live: 'anim', options: [['fire', 'Fire: quick, spin finisher, jets'], ['water', 'Water: flowing, sweep, water spout'], ['earth', 'Earth: heavy, ground slam, rock surf'], ['air', 'Air: fastest, rising cut, glider']] },
]

const inputs = new Map<string, { el: HTMLInputElement | HTMLSelectElement; val?: HTMLElement; field: Field }>()
const shown: { el: HTMLElement; show: (r: Recipe) => boolean }[] = []
function updateVisibility() { for (const s of shown) s.el.style.display = s.show(cur) ? '' : 'none' }

function buildForm() {
  const box = $('fields')
  box.innerHTML = ''
  // character picker
  const top = document.createElement('section')
  top.innerHTML = `<h2>Character</h2>
    <div class="row"><label>Edit</label><select id="pick"></select><span></span></div>
    <div class="row"><label>Name</label><input id="name" type="text"><span></span></div>
    <div class="row"><label>File id</label><input id="cid" type="text" disabled><span></span></div>
    <div class="btns"><button id="newchar">New character from this one</button></div>`
  box.appendChild(top)
  let sec: HTMLElement = top
  for (const f of FIELDS) {
    if (f.kind === 'section') {
      sec = document.createElement('section')
      sec.innerHTML = `<h2>${f.title}</h2>${f.hint ? `<div class="hint">${f.hint}</div>` : ''}`
      box.appendChild(sec)
      if (f.show) shown.push({ el: sec, show: f.show })
      continue
    }
    const row = document.createElement('div')
    row.className = 'row'
    const lab = document.createElement('label')
    lab.textContent = f.label
    let el: HTMLInputElement | HTMLSelectElement
    if (f.kind === 'select') {
      el = document.createElement('select')
      for (const [v, t] of f.options) el.add(new Option(t, v))
    } else {
      el = document.createElement('input')
      el.type = f.kind === 'range' ? 'range' : f.kind === 'color' ? 'color' : f.kind === 'check' ? 'checkbox' : 'text'
      if (f.kind === 'range') Object.assign(el, { min: f.min, max: f.max, step: f.step })
    }
    const side = document.createElement('span')
    side.className = 'val'
    if ('build' in f && f.build) side.innerHTML = '<span class="badge" title="Shows after Build">build</span>'
    row.append(lab, el, side)
    sec.appendChild(row)
    if (f.show) shown.push({ el: row, show: f.show })
    inputs.set(f.path, { el, val: f.kind === 'range' ? side : undefined, field: f })
    el.addEventListener('input', () => onField(f, el))
    el.addEventListener('change', () => onField(f, el))
  }
  // preview controls
  const pv = document.createElement('section')
  pv.innerHTML = `<h2>Preview</h2>
    <div class="row"><label>Animation</label><select id="anim"></select><span></span></div>
    <div class="row"><label>Turntable</label><input id="spin" type="checkbox"><span></span></div>
    <div class="row"><label>Auto preview</label><input id="autoprev" type="checkbox" checked><span></span></div>
    <div class="btns"><button id="front">Front</button><button id="side">Side</button><button id="back">Back</button><button id="face">Face</button></div>`
  box.appendChild(pv)
  const anim = $<HTMLSelectElement>('anim')
  for (const [n] of ANIMS) anim.add(new Option(n, n))
  anim.onchange = () => { animName = anim.value; playAnim() }
  $<HTMLInputElement>('spin').onchange = (e) => (orbit.autoRotate = (e.target as HTMLInputElement).checked)
  $<HTMLInputElement>('autoprev').onchange = (e) => { autoPreview = (e.target as HTMLInputElement).checked; if (autoPreview) schedulePreview(0); refreshState() }
  const viewAt = (x: number, y: number, z: number, ty: number, d = 1) => {
    camera.position.set(x * d, y, z * d)
    orbit.target.set(0, ty, 0)
    orbit.update()
  }
  $('front').onclick = () => viewAt(0, 1.4, 4.4, 1.0)
  $('side').onclick = () => viewAt(4.4, 1.4, 0, 1.0)
  $('back').onclick = () => viewAt(0, 1.4, -4.4, 1.0)
  $('face').onclick = () => viewAt(0.25, 1.68, 0.95, 1.62)
  $<HTMLSelectElement>('pick').onchange = (e) => pick((e.target as HTMLSelectElement).value)
  $<HTMLInputElement>('name').oninput = (e) => { cur.name = (e.target as HTMLInputElement).value; if (isNew) { cur.id = slug(cur.name); $<HTMLInputElement>('cid').value = cur.id } refreshState(); overlay() }
  $('newchar').onclick = newCharacter
}

function onField(f: Field, el: HTMLInputElement | HTMLSelectElement) {
  if (f.kind === 'section') return
  let v: unknown = el.value
  if (f.kind === 'range') v = parseFloat(el.value)
  if (f.kind === 'check') v = (el as HTMLInputElement).checked
  set(cur, f.path, v)
  const i = inputs.get(f.path)
  if (i?.val && f.kind === 'range') i.val.textContent = (f.fmt ?? String)(v as number)
  if (f.kind === 'range') applyPreview(cur, 'shape')
  else if (f.kind === 'color') applyPreview(cur, 'colour')
  else if (f.kind === 'select' && f.live === 'anim') playAnim()
  updateVisibility()
  if (('build' in f && f.build) || f.path.startsWith('makehuman.')) schedulePreview()
  refreshState()
}

function fillForm() {
  for (const [path, { el, val, field }] of inputs) {
    const v = get(cur, path)
    if (field.kind === 'check') (el as HTMLInputElement).checked = !!v
    else el.value = String(v)
    if (val && field.kind === 'range') val.textContent = (field.fmt ?? String)(v)
  }
  const pk = $<HTMLSelectElement>('pick')
  pk.innerHTML = ''
  for (const e of entries) pk.add(new Option(`${e.recipe.name ?? e.id}${e.built ? '' : '  (not built)'}`, e.id))
  if (isNew) pk.add(new Option(`${cur.name}  (new)`, cur.id))
  pk.value = cur.id
  $<HTMLInputElement>('name').value = cur.name
  $<HTMLInputElement>('cid').value = cur.id
  $<HTMLInputElement>('cid').disabled = true
  updateVisibility()
}

function confirmLeave(): boolean {
  return JSON.stringify(cur) === savedJson || confirm('You have unsaved changes. Leave them?')
}

async function pick(id: string) {
  if (!confirmLeave()) { fillForm(); return }
  const e = entries.find((x) => x.id === id)
  if (!e) return
  isNew = false
  cur = merge(defaults, clone(e.recipe))
  savedJson = JSON.stringify(cur)
  fillForm()
  await showModel(e)
}

function newCharacter() {
  const name = prompt('Name for the new character:', `${cur.name} 2`)
  if (!name) return
  let id = slug(name) || 'character'
  while (entries.some((e) => e.id === id)) id += '_2'
  cur = clone(cur)
  cur.name = name
  cur.id = id
  isNew = true
  savedJson = ''
  fillForm()
  if (L) L.standIn = true
  refreshState()
}

async function save(): Promise<boolean> {
  if (!/^[a-z0-9_]{2,40}$/.test(cur.id)) { alert('Give the character a name first.'); return false }
  try {
    await api('/recipe', { recipe: cur })
    savedJson = JSON.stringify(cur)
    isNew = false
    entries = await api<RecipeEntry[]>('/recipes')
    fillForm()
    refreshState()
    return true
  } catch (e) {
    alert('Could not save: ' + (e as Error).message)
    return false
  }
}

async function build() {
  clearTimeout(previewTimer)
  while (previewBusy) await new Promise((r) => setTimeout(r, 200))
  if (!(await save())) return
  const btn = $<HTMLButtonElement>('build')
  btn.disabled = true
  setBusy(true, `Building ${cur.name}… (about 10 seconds)`)
  const log = $('log')
  try {
    const r = await api<{ ok: boolean; log: string }>('/build', { id: cur.id })
    log.textContent = r.log
    entries = await api<RecipeEntry[]>('/recipes')
    fillForm()
    await showModel(entries.find((e) => e.id === cur.id) ?? null, true)
  } catch (e) {
    log.textContent = 'Build failed:\n' + (e as Error).message
    log.style.display = 'block'
  } finally {
    btn.disabled = false
    setBusy(false)
  }
}

// ---------------- start ----------------
$('save').onclick = () => save()
$('build').onclick = () => build()
$('showlog').onclick = () => { const l = $('log'); l.style.display = l.style.display === 'block' ? 'none' : 'block' }
addEventListener('keydown', (e) => {
  if ((e.metaKey || e.ctrlKey) && e.key === 's') { e.preventDefault(); save() }
})
addEventListener('beforeunload', (e) => { if (JSON.stringify(cur) !== savedJson) e.preventDefault() })

async function boot() {
  buildForm()
  try {
    defaults = await api<Recipe>('/defaults')
    entries = await api<RecipeEntry[]>('/recipes')
  } catch (e) {
    $('state').textContent = 'Could not reach the editor server. Open the editor with "Open Editor.command". ' + (e as Error).message
    return
  }
  const first = entries.find((e) => e.id === 'fire_samurai') ?? entries[0]
  if (!first) {
    cur = clone(defaults)
    isNew = true
    fillForm()
    return
  }
  cur = merge(defaults, clone(first.recipe))
  savedJson = JSON.stringify(cur)
  fillForm()
  await showModel(first)
}
boot()

const clock = new THREE.Clock()
renderer.setAnimationLoop(() => {
  const dt = Math.min(0.05, clock.getDelta())
  mixer?.update(dt)
  orbit.update()
  renderer.render(scene, camera)
})
