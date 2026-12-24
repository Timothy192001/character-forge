// The page behind shoot.mjs: loads a fighter and a clip and draws a sheet of pictures.
import * as T from 'three'
import { GLTFLoader } from 'three/addons/loaders/GLTFLoader.js'
import { RGBELoader } from 'three/addons/loaders/RGBELoader.js'
import { hairMaterial, maskTexture, pressHair, skinMaterial } from '/root/bending/game/looks.ts'
import { RoomEnvironment } from 'three/addons/environments/RoomEnvironment.js'
import { RealisticLook } from '/root/runtime/src/realism.ts'
import { CharacterLights } from '/root/runtime/src/studio.ts'

const FPS = 30
const VIEWS = { // direction from the target to the camera (x left of the character, y up, z in front), height of the target, distance
  front: [[0, .08, 1], 1, 4.3], quarter: [[.62, .12, .8], 1, 4.3], quarter2: [[-.62, .12, .8], 1, 4.3], side: [[1, .06, 0], 1, 4.3], side2: [[-1, .06, 0], 1, 4.3],
  back: [[0, .1, -1], 1, 4.3], back34: [[.6, .12, -.8], 1, 4.3], top: [[0, 1, .02], 1, 4.6], low: [[.5, -.12, .85], .9, 4], wide: [[.62, .16, .8], 1, 7],
  bust: [[.25, .05, 1], 'chest', 1.9], face: [[0, 0, 1], 'Head', 1.05], face34: [[.7, .02, .75], 'Head', 1.05], profile: [[1, 0, .02], 'Head', 1.05], nape: [[.45, .08, -1], 'Head', 1.05],
  portrait: [[.28, .03, 1], 'Head', .66, .035], eyes: [[0, 0, 1], 'Head', .38, .072], mouth: [[0, 0, 1], 'Head', .44, .005], mouth34: [[.75, -.05, .75], 'Head', .44, .005],
  hands: [[.4, .3, 1], 'hands', 1.6], feet: [[.5, .35, .9], 'feet', 1.6],
  hand_l: [[.35, .25, 1], 'middle_01_l', .62], hand_r: [[.35, .25, 1], 'middle_01_r', .62], palm_l: [[-1, .15, .2], 'middle_01_l', .62], palm_r: [[1, .15, .2], 'middle_01_r', .62],
}

window.shoot = async (c) => {
  const start = performance.now(), loader = new GLTFLoader()
  const gltf = await loader.loadAsync(c.fighter)
  const scene = new T.Scene(), model = gltf.scene
  scene.add(model)
  if (c.gear) {
    const mine = [], old = []
    ;(await loader.loadAsync(c.gear.file)).scene.traverse((o) => o.isSkinnedMesh && c.gear.items.includes(o.userData.item) && o.userData.outfit === c.gear.outfit && mine.push(o))
    model.traverse((o) => o.isSkinnedMesh && old.push(o))
    for (const o of mine) o.bind(old[0].skeleton, o.bindMatrix), model.add(o)
    for (const o of old) if (c.gear.hides.some((h) => o.name.startsWith(h))) o.removeFromParent()
  }
  if (c.style) await dress(model, c.style, loader, !!c.gear?.items.includes('headband'))
  const [w, h] = c.cell, q = c.quality
  const renderer = new T.WebGLRenderer({ antialias: true, preserveDrawingBuffer: true })
  renderer.setPixelRatio(1)
  renderer.setSize(w * q, h * q, false)
  renderer.toneMapping = T.ACESFilmicToneMapping
  renderer.toneMappingExposure = c.exposure
  renderer.shadowMap.enabled = true
  renderer.shadowMap.type = T.PCFSoftShadowMap
  const pm = new T.PMREMGenerator(renderer)
  if (c.hdr) {
    const t = await new RGBELoader().loadAsync(c.hdr)
    t.mapping = T.EquirectangularReflectionMapping
    scene.environment = pm.fromEquirectangular(t).texture
    scene.environmentIntensity = c.light === 'outdoor' ? .75 : .9
  } else {
    scene.environment = pm.fromScene(new RoomEnvironment(), .04).texture
    scene.environmentIntensity = .45
  }
  scene.background = new T.Color(c.light === 'outdoor' ? 0x9fb2c4 : 0x8a8d91)
  const sun = new T.DirectionalLight(0xfff1de, c.light === 'studio' ? 1.6 : 2.3)
  sun.castShadow = true
  sun.shadow.mapSize.set(2048, 2048)
  Object.assign(sun.shadow.camera, { left: -2.2, right: 2.2, top: 2.6, bottom: -2.2, near: .5, far: 12 })
  sun.shadow.bias = -.0004
  sun.shadow.normalBias = .012
  const lights = c.look ? new CharacterLights(renderer, scene) : null
  if (!lights) scene.add(sun, sun.target)
  const floor = new T.Mesh(new T.PlaneGeometry(60, 60), new T.MeshStandardMaterial({ color: 0x7d7f82, roughness: .95 }))
  floor.rotation.x = -Math.PI / 2
  floor.receiveShadow = true
  scene.add(floor)
  const grid = new T.GridHelper(60, 120, 0x55585c, 0x6c6f73)
  grid.position.y = .001
  if (c.plain) { // nothing but the fighter: the floor fades into the backdrop
    scene.background = new T.Color(0x8d8a84)
    scene.fog = new T.Fog(0x8d8a84, 6, 13)
  } else scene.add(grid)
  const clay = new T.MeshStandardMaterial({ color: 0xb9a48f, roughness: .8, side: T.DoubleSide })
  model.traverse((o) => {
    if (!o.isMesh) return
    o.castShadow = o.receiveShadow = true
    o.frustumCulled = false
    if (c.hide.includes(o.name) || (c.only.length && !c.only.includes(o.name))) o.visible = false
    if (c.clay) o.material = clay
    if (c.wire) o.material = Object.assign(o.material.clone(), { wireframe: true })
    if (!c.look) for (const m of [o.material].flat()) for (const k of ['map', 'normalMap', 'roughnessMap']) if (m[k]) m[k].anisotropy = 8
  })
  const look = c.look && !c.clay && !c.wire ? new RealisticLook(model) : null
  const bone = (n) => model.getObjectByName(n), at = (n) => bone(n).getWorldPosition(new T.Vector3())
  let clip = null, frames = [1], action = null, mixer = null, events = {}
  if (c.pack || c.clip) {
    const from = c.pack ? await loader.loadAsync(c.pack) : gltf
    clip = from.animations.find((a) => a.name === c.clip) ?? (c.clip ? null : from.animations[0])
    if (!clip) throw Error(`no clip ${c.clip} in the pack; it has ${from.animations.map((a) => a.name).join(', ')}`)
    const def = from.parser.json.animations.find((a) => a.name === clip.name)
    events = def?.extras?.events ?? {}
    const n = Math.round(clip.duration * FPS) + 1
    frames = c.frames ?? (c.every ? Array.from({ length: Math.ceil(n / c.every) }, (_, i) => 1 + i * c.every) : Array.from({ length: Math.min(c.count, n) }, (_, i) => Math.round(1 + i * (n - 1) / Math.max(1, Math.min(c.count, n) - 1))))
    mixer = new T.AnimationMixer(model)
    action = mixer.clipAction(clip)
    action.setLoop(T.LoopOnce)
    action.clampWhenFinished = true
    action.play()
  }
  const face = (text) => { // 'effort=1,blink=.3' -> on every mesh that has these shapes
    const want = Object.fromEntries((text ?? '').split(',').filter(Boolean).map((x) => x.split('=')).map(([k, v]) => [k, +(v ?? 1)]))
    model.traverse((o) => { for (const [k, i] of Object.entries(o.morphTargetDictionary ?? {})) o.morphTargetInfluences[i] = want[k] ?? want[k.replace('_mouth', '')] ?? 0 })
  }
  const pose = (f) => {
    if (action) { action.time = Math.min((f - 1) / FPS, clip.duration); mixer.update(0) }
    model.updateMatrixWorld(true)
  }
  if (c.face) frames = c.face.map((_, i) => frames[Math.min(i, frames.length - 1)]) // a picture for every face
  if (c.trail.length && clip) {
    const n = Math.round(clip.duration * FPS) + 1
    for (const [k, b] of c.trail.entries()) {
      const pts = [], col = []
      for (let i = 0; i <= (n - 1) * 3; i++) {
        pose(1 + i / 3)
        const p = at(b)
        pts.push(p.x, p.y, p.z)
        const e = new T.Color().setHSL(.02 + .75 * i / ((n - 1) * 3), 1, .5)
        col.push(e.r, e.g, e.b)
      }
      const g = new T.BufferGeometry()
      g.setAttribute('position', new T.Float32BufferAttribute(pts, 3)).setAttribute('color', new T.Float32BufferAttribute(col, 3))
      scene.add(new T.Points(g, new T.PointsMaterial({ size: 5 * q, sizeAttenuation: false, vertexColors: true, depthTest: k > 99 })))
    }
  }
  if (c.bones) scene.add(new T.SkeletonHelper(model))
  // where the fighter goes, for a camera that follows softly or sees everything
  const path = new Map()
  let lo = new T.Vector3(1e9, 1e9, 1e9), hi = new T.Vector3(-1e9, -1e9, -1e9)
  for (const f of frames) { pose(f); const p = at('pelvis'); path.set(f, p); for (const n of ['pelvis', 'Head', 'hand_l', 'hand_r', 'foot_l', 'foot_r']) { const v = at(n); lo.min(v); hi.max(v) } }
  const mid = lo.clone().add(hi).multiplyScalar(.5), span = Math.max(hi.x - lo.x, hi.z - lo.z, 1)
  const cols = c.columns ?? (c.views.length > 1 || frames.length <= 12 ? frames.length : 12)
  const rowsPer = Math.ceil(frames.length / cols), rows = rowsPer * c.views.length, bar = 18
  const sheet = document.createElement('canvas')
  sheet.width = cols * w * q
  sheet.height = rows * (h * q + bar)
  const g = sheet.getContext('2d')
  g.fillStyle = '#222'
  g.fillRect(0, 0, sheet.width, sheet.height)
  const cam = new T.PerspectiveCamera(30, w / h, .05, 60)
  const turn = new T.Matrix4().makeRotationY(T.MathUtils.degToRad(c.turn))
  c.views.forEach((name, v) => {
    const [dir, what, dist, up = .075] = VIEWS[name] ?? VIEWS.quarter
    frames.forEach((f, i) => {
      if (look && action && f > 1) for (const t of [.5, .4, .3, .2, .1, 0]) pose(Math.max(1, f - t * FPS)), look.update(.1) // the cloth remembers the last half second
      pose(f)
      if (c.face) face(c.face[i])
      const p = c.fixed ? mid.clone() : path.get(f).clone()
      const target = new T.Vector3(p.x, typeof what === 'number' ? (c.fixed ? Math.max(mid.y, what * .9) : Math.max(what, p.y)) : 1, p.z)
      let d = new T.Vector3(...dir).applyMatrix4(turn).normalize(), far = dist / c.zoom
      if (typeof what === 'number' && c.fixed) far = (dist + Math.max(0, span - 1) * 1.9 + Math.max(0, hi.y - 2) * 1.5) / c.zoom
      if (what === 'Head') { target.copy(at('Head')); target.y += up; const fwd = new T.Vector3(0, 0, 1).applyQuaternion(headTurn(bone('Head'))); const yaw = Math.atan2(fwd.x, fwd.z); d.applyAxisAngle(new T.Vector3(0, 1, 0), yaw) }
      if (what === 'chest') { target.copy(at('spine_03')); target.y += .16 }
      if (what === 'hands') target.copy(at('hand_l').add(at('hand_r')).multiplyScalar(.5))
      if (/^middle/.test(what)) target.copy(at(what))
      if (what === 'feet') { target.copy(at('foot_l').add(at('foot_r')).multiplyScalar(.5)); target.y += .1 }
      if (c.fit) { // the body in the middle of the picture, as large as fits
        const box = new T.Box3().setFromPoints(['Head', 'hand_l', 'hand_r', 'foot_l', 'foot_r', 'pelvis'].map(at))
        box.getCenter(target)
        far = Math.max(3, 1.15 + 2.05 * Math.max(box.max.y - box.min.y + .25, (box.max.x - box.min.x + box.max.z - box.min.z) * .75 + .2)) / c.zoom
      }
      cam.position.copy(target).addScaledVector(d, far)
      cam.up.set(0, name === 'top' ? 0 : 1, name === 'top' ? -1 : 0)
      cam.lookAt(target)
      sun.position.set(p.x + 2.2, 5, p.z + 3.2)
      sun.target.position.set(p.x, .9, p.z)
      cam.updateMatrixWorld()
      lights?.follow(new T.Vector3(p.x, 1, p.z), cam)
      renderer.render(scene, cam)
      const x = (i % cols) * w * q, y = (v * rowsPer + Math.floor(i / cols)) * (h * q + bar)
      g.drawImage(renderer.domElement, x, y + bar)
      const mark = Object.entries(events).filter(([k]) => +k === f).map(([, n]) => n).join(' ')
      g.fillStyle = mark ? '#ffcf5a' : '#ddd'
      g.font = '12px sans-serif'
      g.fillText(`${name}  ${clip ? 'f' + f : ''} ${mark}`, x + 4, y + 13)
    })
  })
  const tri = renderer.info.render.triangles
  return { data: sheet.toDataURL(/\.jpe?g$/.test(c.out ?? '') ? 'image/jpeg' : 'image/png'), info: `${sheet.width}x${sheet.height}, ${clip ? clip.name + ', ' : ''}${tri} triangles, ${((performance.now() - start) / 1000).toFixed(1)} s` }
}
/** Another skin tone or hairstyle, the way Bender.look() does it. */
async function dress(model, { who, look, skins, hair, hooded, files }, loader, band) {
  const picture = async (f) => maskTexture(await new T.TextureLoader().loadAsync(f))
  const masks = { ink: await picture(files.ink), zones: await picture(files.zones) }, own = [], styles = []
  model.traverse((o) => o.isSkinnedMesh && own.push(o))
  ;(await loader.loadAsync(files.hair)).scene.traverse((o) => o.isSkinnedMesh && styles.push(o))
  const colour = look.hairColour ?? skins.of[who].hair, tinted = hairMaterial(styles[0].material, colour, hair)
  for (const o of own) {
    if (o.material.name.startsWith('skin')) o.material = skinMaterial(o.material, who, look, skins, hair, o.material.name === 'skin' ? masks : null)
    else if (o.material.name === 'hair' && look.hairColour) o.material = tinted
    if (look.hair && o.name === 'Hair') o.removeFromParent()
  }
  for (const o of look.hair ? styles.filter((s) => s.userData.style === look.hair) : []) {
    o.material = tinted
    o.bind(own[0].skeleton, o.bindMatrix)
    model.add(o)
    pressHair(o, hooded, band)
  }
}
const REST_HEAD = new T.Quaternion()
let restDone = false
function headTurn(head) { // how far the head has turned away from its rest pose, in the world
  const q = head.getWorldQuaternion(new T.Quaternion())
  if (!restDone) {
    // rest orientation from the skeleton's own bind pose
    let sk = null
    head.parent && head.traverseAncestors((a) => a.traverse?.((o) => { if (o.isSkinnedMesh) sk ??= o.skeleton }))
    if (sk) { const i = sk.bones.indexOf(head); new T.Matrix4().copy(sk.boneInverses[i]).invert().decompose(new T.Vector3(), REST_HEAD, new T.Vector3()) }
    restDone = true
  }
  return q.multiply(REST_HEAD.clone().invert())
}
