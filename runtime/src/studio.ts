// Light for looking at characters: key, fill and two rim lights, with soft boxes that show up in eyes, metal and lacquer.
//
//   const lights = new CharacterLights(renderer, scene)                 // or { place: 'outdoor' }
//   lights.follow(target, camera)                                      // every frame, before drawing
//
// The key light keeps its place in the world, like a lamp on a stand. Fill and rims go around with the camera, so the outline
// of a character stands out from the background and the side in shade stays readable from everywhere, from behind too.
import * as THREE from 'three'

export interface LightOptions {
  /** studio: soft boxes in a dark room. outdoor: sun and sky. */
  place?: 'studio' | 'outdoor'
  /** Half the width of the area with shadows, metres. */
  reach?: number
  /** Everything brighter or darker. */
  strength?: number
}

const PLACES = {
  studio: { key: 0xfff0de, keyPower: 2.5, keyFrom: [3.3, 3.6, 2.9], fill: 0xdce6ff, fillPower: 1.1, rim: 0xe4edff, rimPower: 2.6, kick: 0xffe2c4, kickPower: 1.3, around: 0.6 },
  outdoor: { key: 0xfff1dc, keyPower: 2.6, keyFrom: [12, 20, 12], fill: 0xd2e4ff, fillPower: 0.2, rim: 0xdcebff, rimPower: 0.9, kick: 0xffe6c8, kickPower: 0.3, around: 0.4 },
} as const

/** What shiny surfaces mirror. Built from simple shapes, so there is no picture to download. */
function surroundings(place: 'studio' | 'outdoor'): THREE.Scene {
  const room = new THREE.Scene()
  const sky = place === 'outdoor'
  const [top, middle, low] = sky ? [[0.55, 0.85, 1.5], [1.0, 1.1, 1.2], [0.22, 0.2, 0.15]] : [[0.5, 0.52, 0.56], [0.3, 0.3, 0.32], [0.16, 0.145, 0.13]]
  const ball = new THREE.SphereGeometry(20, 32, 24), at = ball.getAttribute('position'), tint = new Float32Array(at.count * 3)
  for (let i = 0; i < at.count; i++) {
    const y = at.getY(i) / 20, to = y > 0 ? top : low, k = Math.sqrt(Math.min(1, Math.abs(y) * (y > 0 ? 1 : 3)))
    for (let c = 0; c < 3; c++) tint[i * 3 + c] = middle[c] + (to[c] - middle[c]) * k
  }
  ball.setAttribute('color', new THREE.BufferAttribute(tint, 3))
  room.add(new THREE.Mesh(ball, new THREE.MeshBasicMaterial({ vertexColors: true, side: THREE.BackSide })))
  const box = (x: number, y: number, z: number, w: number, h: number, power: number, color: number) => {
    const m = new THREE.Mesh(new THREE.PlaneGeometry(w, h), new THREE.MeshBasicMaterial({ color: new THREE.Color(color).multiplyScalar(power), side: THREE.DoubleSide }))
    m.position.set(x, y, z)
    m.lookAt(0, 0, 0)
    room.add(m)
  }
  if (sky) box(6, 10, 6, 2.4, 2.4, 30, 0xfff1dc)
  else {
    box(6.5, 5.5, 5.5, 3, 3, 10, 0xfff0de) // key, large and near the direction of the real light
    box(-7, 2.5, 5, 4, 5, 2.2, 0xdce6ff) // fill
    box(-6, 3, -7, 1.3, 8, 9, 0xe4edff) // tall strips behind: long clean highlights down the sides of armour
    box(7, 3, -6, 1.3, 8, 6, 0xffeeda)
    box(0, 9, -1, 6, 2.5, 3, 0xffffff)
  }
  return room
}

export class CharacterLights {
  readonly key: THREE.DirectionalLight
  readonly fill: THREE.DirectionalLight
  readonly rim: THREE.DirectionalLight
  readonly kick: THREE.DirectionalLight
  private from: THREE.Vector3
  private scene: THREE.Scene
  private fillPower: number
  private mirrored: THREE.WebGLRenderTarget

  constructor(renderer: THREE.WebGLRenderer, scene: THREE.Scene, { place = 'studio', reach = 2.6, strength = 1 }: LightOptions = {}) {
    const p = PLACES[place]
    this.scene = scene
    this.fillPower = p.fillPower * strength
    const pmrem = new THREE.PMREMGenerator(renderer), room = surroundings(place)
    this.mirrored = pmrem.fromScene(room, 0.015)
    pmrem.dispose()
    room.traverse((o) => { if (o instanceof THREE.Mesh) o.geometry.dispose(), o.material.dispose() })
    scene.environment = this.mirrored.texture
    scene.environmentIntensity = p.around * strength
    this.from = new THREE.Vector3(...p.keyFrom)
    this.key = new THREE.DirectionalLight(p.key, p.keyPower * strength)
    this.key.castShadow = true
    this.key.shadow.mapSize.set(2048, 2048)
    const far = this.from.length()
    Object.assign(this.key.shadow.camera, { left: -reach, right: reach, top: reach, bottom: -reach, near: Math.max(0.3, far - reach * 2), far: far + reach * 2.4 })
    this.key.shadow.bias = -0.0003
    this.key.shadow.normalBias = 0.006 * Math.max(2, reach)
    this.fill = new THREE.DirectionalLight(p.fill, p.fillPower * strength)
    this.rim = new THREE.DirectionalLight(p.rim, p.rimPower * strength)
    this.kick = new THREE.DirectionalLight(p.kick, p.kickPower * strength)
    // strong light from behind must not come through the head and shine on lips and collar
    if (place === 'studio') for (const l of [this.rim, this.kick]) {
      l.castShadow = true
      l.shadow.mapSize.set(1024, 1024)
      Object.assign(l.shadow.camera, { left: -reach, right: reach, top: reach, bottom: -reach, near: 0.3, far: 5 + reach * 2.4 })
      l.shadow.bias = -0.0005
      l.shadow.normalBias = 0.005
    }
    for (const l of [this.key, this.fill, this.rim, this.kick]) scene.add(l, l.target)
  }

  /** target: what the light is for, about the middle of the body. */
  follow(target: THREE.Vector3, camera: THREE.Camera): void {
    this.key.position.copy(target).add(this.from)
    const e = camera.matrixWorld.elements // where the camera is, seen from above
    const dx = e[12] - target.x, dz = e[14] - target.z, far = Math.hypot(dx, dz)
    // straight above the target there is no such direction: take the one the picture's lower edge points to
    const [x, z] = far > 0.05 ? [dx / far, dz / far] : [e[4] * -Math.sign(e[9] || 1), e[6] * -Math.sign(e[9] || 1)]
    // the fill stands on the side of the camera where the key is not
    const side = this.from.x * z - this.from.z * x > 0 ? -1 : 1
    // seen from the far side of the key, the fill has to do more, or a dark coat becomes a black shape
    const behind = Math.max(0, -(this.from.x * x + this.from.z * z) / Math.hypot(this.from.x, this.from.z))
    this.fill.intensity = this.fillPower * (1 + 1.1 * behind)
    const put = (l: THREE.DirectionalLight, right: number, up: number, front: number) =>
      l.position.set(target.x + z * right + x * front, target.y + up, target.z - x * right + z * front)
    put(this.fill, 1.8 * side, 0.35, 3) // low and near the camera: it looks in under a hood
    put(this.rim, 2.4 * side, 2.4, -3.2)
    put(this.kick, -3 * side, 1.4, -2.4)
    for (const l of [this.key, this.fill, this.rim, this.kick]) l.target.position.copy(target)
  }

  dispose(): void {
    for (const l of [this.key, this.fill, this.rim, this.kick]) l.removeFromParent(), l.target.removeFromParent(), l.dispose()
    if (this.scene.environment === this.mirrored.texture) this.scene.environment = null
    this.mirrored.dispose()
  }
}
