// Character Forge playground: run around with any built character, fight the others.
import * as THREE from 'three'
import { RoomEnvironment } from 'three/addons/environments/RoomEnvironment.js'
import { CharacterController, PlayerInput, ThirdPersonCamera, emptyInput, loadCharacter, updateDetail, FLIGHT, type CharacterMeta } from '../runtime/src/index.ts'

// ---- gentle hills, flat around the middle ----
function heightAt(x: number, z: number): number {
  const r = Math.hypot(x, z)
  const k = Math.min(1, Math.max(0, (r - 14) / 20))
  return k * (1.6 * Math.sin(x * 0.07) * Math.cos(z * 0.06) + 0.7 * Math.sin(x * 0.17 + z * 0.13) + 0.25 * Math.sin(z * 0.31 - x * 0.07))
}

const renderer = new THREE.WebGLRenderer({ antialias: true })
renderer.setPixelRatio(Math.min(devicePixelRatio, 2))
renderer.setSize(innerWidth, innerHeight)
renderer.shadowMap.enabled = true
renderer.shadowMap.type = THREE.PCFSoftShadowMap
renderer.toneMapping = THREE.ACESFilmicToneMapping
renderer.toneMappingExposure = 1.05
document.body.appendChild(renderer.domElement)

const scene = new THREE.Scene()
scene.background = new THREE.Color(0xa9c3d6)
scene.fog = new THREE.Fog(0xa9c3d6, 40, 140)
const camera = new THREE.PerspectiveCamera(55, innerWidth / innerHeight, 0.05, 400)
addEventListener('resize', () => {
  renderer.setSize(innerWidth, innerHeight)
  camera.aspect = innerWidth / innerHeight
  camera.updateProjectionMatrix()
})

// outdoor-ish reflections so lacquer, metal and skin don't look flat
scene.environment = new THREE.PMREMGenerator(renderer).fromScene(new RoomEnvironment(), 0.04).texture
scene.environmentIntensity = 0.45
scene.add(new THREE.HemisphereLight(0xdfeeff, 0x4a4030, 0.7))
const sun = new THREE.DirectionalLight(0xfff1dc, 2.6)
sun.castShadow = true
sun.shadow.mapSize.set(2048, 2048)
Object.assign(sun.shadow.camera, { left: -14, right: 14, top: 14, bottom: -14, near: 1, far: 80 })
sun.shadow.bias = -0.0004
scene.add(sun, sun.target)

// ground
{
  const size = 220, seg = 220
  const g = new THREE.PlaneGeometry(size, size, seg, seg)
  g.rotateX(-Math.PI / 2)
  const p = g.getAttribute('position') as THREE.BufferAttribute
  for (let i = 0; i < p.count; i++) p.setY(i, heightAt(p.getX(i), p.getZ(i)))
  g.computeVertexNormals()
  const c = document.createElement('canvas')
  c.width = c.height = 512
  const ctx = c.getContext('2d')!
  ctx.fillStyle = '#5f7344'
  ctx.fillRect(0, 0, 512, 512)
  for (let i = 0; i < 9000; i++) {
    const v = 70 + Math.random() * 60
    ctx.fillStyle = `rgba(${v * 0.75 | 0},${v | 0},${v * 0.5 | 0},0.35)`
    ctx.fillRect(Math.random() * 512, Math.random() * 512, 2, 6)
  }
  ctx.strokeStyle = 'rgba(40,40,30,.25)'
  for (let i = 0; i <= 512; i += 64) {
    ctx.beginPath(); ctx.moveTo(i, 0); ctx.lineTo(i, 512); ctx.moveTo(0, i); ctx.lineTo(512, i); ctx.stroke()
  }
  const tex = new THREE.CanvasTexture(c)
  tex.wrapS = tex.wrapT = THREE.RepeatWrapping
  tex.repeat.set(size / 8, size / 8)
  tex.colorSpace = THREE.SRGBColorSpace
  const ground = new THREE.Mesh(g, new THREE.MeshStandardMaterial({ map: tex, roughness: 0.95 }))
  ground.receiveShadow = true
  scene.add(ground)
  // stone pillars for a sense of scale and speed
  const stone = new THREE.MeshStandardMaterial({ color: 0x8a8378, roughness: 0.9 })
  for (let i = 0; i < 40; i++) {
    const a = (i / 40) * Math.PI * 2 + Math.random() * 0.1
    const r = 18 + Math.random() * 50
    const h = 1.5 + Math.random() * 4
    const m = new THREE.Mesh(new THREE.CylinderGeometry(0.5, 0.7, h, 7), stone)
    const x = Math.cos(a) * r, z = Math.sin(a) * r
    m.position.set(x, heightAt(x, z) + h / 2 - 0.1, z)
    m.castShadow = m.receiveShadow = true
    scene.add(m)
  }
}

// ---- HUD ----
const hud = document.getElementById('hud')!
const picker = document.getElementById('picker') as HTMLSelectElement
const status = document.getElementById('status')!

// ---- characters ----
const input = new PlayerInput(renderer.domElement)
const cam = new ThirdPersonCamera(camera)
cam.groundAt = heightAt
let hero: CharacterController | null = null
const partners: { ctl: CharacterController; blockT: number; flash: number }[] = []

async function start(heroId: string, list: CharacterMeta[]) {
  status.textContent = 'Loading…'
  for (const o of [hero, ...partners.map((p) => p.ctl)]) if (o) scene.remove(o.character.root)
  partners.length = 0
  const h = await loadCharacter(`../${heroId}.json`)
  hero = new CharacterController(h, { groundAt: heightAt, yaw: 0 })
  scene.add(h.root)
  cam.yaw = 0
  // the others stand in a ring as sparring partners
  const others = list.filter((m) => m.id !== heroId)
  for (let i = 0; i < others.length; i++) {
    const c = await loadCharacter(`../${others[i].id}.json`, { lod: true })
    const a = (i / Math.max(1, others.length)) * Math.PI * 1.2 - Math.PI * 0.6
    const ctl = new CharacterController(c, { groundAt: heightAt, x: Math.sin(a) * 5, z: Math.cos(a) * 5, yaw: a + Math.PI })
    scene.add(c.root)
    partners.push({ ctl, blockT: Math.random() * 4, flash: 0 })
  }
  status.textContent = `${h.meta.name} · style: ${h.meta.fightingStyle} · height ${h.meta.height} m`
}

fetch('../index.json')
  .then((r) => r.json() as Promise<CharacterMeta[]>)
  .then((list) => {
    for (const m of list) {
      const o = document.createElement('option')
      o.value = m.id
      o.textContent = m.name
      picker.appendChild(o)
    }
    picker.onchange = () => start(picker.value, list)
    picker.onkeydown = (e) => e.preventDefault()
    start(list[0].id, list)
  })
  .catch(() => (status.textContent = 'No characters found: run "Build Characters" first.'))

// ---- loop ----
const idle = emptyInput()
const clock = new THREE.Clock()
function frame() {
  const dt = Math.min(0.05, clock.getDelta())
  if (hero) {
    cam.look(input.takeLook())
    hero.update(dt, input.read(), cam.yaw)
    const ev = hero.events
    // sword hits on the sparring partners
    if (ev.swingConnected >= 0 && ev.hit) {
      const reach = 1.7 + ev.hit.reach
      for (const p of partners) {
        const dx = p.ctl.x - hero.x, dz = p.ctl.z - hero.z
        const d = Math.hypot(dx, dz)
        const dot = (dx * Math.sin(hero.yaw) + dz * Math.cos(hero.yaw)) / (d || 1)
        if (d > reach || dot < ev.hit.minDot || p.ctl.invulnerable) continue
        const r = p.ctl.takeHit(-dx, -dz, 5 * ev.hit.knock)
        if (r === 'parried') hero.stagger()
        if (r === 'hit') p.flash = 0.15
      }
    }
    // partners face you and raise their guard now and then (try timing a hit to get parried)
    for (const p of partners) {
      p.blockT = (p.blockT + dt) % 5
      idle.block = p.blockT > 3.2
      const face = Math.atan2(hero.x - p.ctl.x, hero.z - p.ctl.z)
      p.ctl.update(dt, idle, face)
      p.ctl.yaw += Math.atan2(Math.sin(face - p.ctl.yaw), Math.cos(face - p.ctl.yaw)) * (1 - Math.exp(-4 * dt))
      updateDetail(p.ctl.character, camera, 12) // simplified version when 12 m+ away (demo distance)
      p.flash = Math.max(0, p.flash - dt)
      const mat = p.ctl.character.material
      if (mat) mat.emissive.setRGB(p.flash * 4, p.flash * 1.2, p.flash)
    }
    cam.follow(dt, hero.x, hero.y, hero.z, hero.move.y)
    sun.position.set(hero.x + 12, hero.y + 20, hero.z + 8)
    sun.target.position.set(hero.x, hero.y, hero.z)
    const fl = FLIGHT[hero.style]
    hud.textContent = `Flight ${Math.round(hero.move.flightMeter * fl.duration * 10) / 10}s   ${hero.guard.holding ? 'BLOCKING' : ''}${hero.staggerT > 0 ? ' PARRIED!' : ''}`
  }
  renderer.render(scene, camera)
  requestAnimationFrame(frame)
}
frame()
