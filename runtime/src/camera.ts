// Over-the-shoulder third-person camera, as in Elemental Bastions.
//
//   const cam = new ThirdPersonCamera(camera)
//   // every frame, after the controller:
//   cam.look(input.takeLook())
//   cam.follow(dt, ctl.x, ctl.y, ctl.z, ctl.move.y)
// cam.yaw is what you pass to ctl.update() so the stick moves relative to the view.
import * as THREE from 'three'

export class ThirdPersonCamera {
  yaw = 0
  pitch = 0.35
  distance = 4.6
  /** Sideways shoulder offset (metres, + = camera to the character's right). */
  shoulder = 0.72
  minPitch = -0.2
  maxPitch = 1.05
  /** Ground height under a point, to keep the camera above hills. */
  groundAt: (x: number, z: number) => number = () => 0
  private pos = new THREE.Vector3()
  private target = new THREE.Vector3()
  private first = true

  constructor(readonly camera: THREE.PerspectiveCamera) {}

  /** Turn the view by a mouse / finger movement in pixels. */
  look(d: { dx: number; dy: number }): void {
    this.yaw -= d.dx * 0.0026
    this.pitch = Math.max(this.minPitch, Math.min(this.maxPitch, this.pitch + d.dy * 0.0022))
  }

  /** Follow a character whose feet are at (x, y, z); jumpHeight = its height above the ground. */
  follow(dt: number, x: number, y: number, z: number, jumpHeight = 0): void {
    // Follow about half of a jump (stays in frame without bouncing); fully above 1.5 m (flight).
    const ground = y - jumpHeight
    const py = ground + (jumpHeight < 1.5 ? jumpHeight * 0.5 : 0.75 + (jumpHeight - 1.5))
    const horiz = Math.cos(this.pitch) * this.distance
    const cx = x - Math.sin(this.yaw) * horiz + Math.cos(this.yaw) * this.shoulder
    const cz = z - Math.cos(this.yaw) * horiz - Math.sin(this.yaw) * this.shoulder
    const cy = Math.max(this.groundAt(cx, cz) + 0.5, py + 1.45 + Math.sin(this.pitch) * this.distance)
    const want = new THREE.Vector3(cx, cy, cz)
    const look = new THREE.Vector3(x + Math.sin(this.yaw) * 0.8, py + 1.35, z + Math.cos(this.yaw) * 0.8)
    if (this.first) {
      this.pos.copy(want)
      this.target.copy(look)
      this.first = false
    } else {
      const k = 1 - Math.exp(-14 * dt)
      this.pos.lerp(want, k)
      this.target.lerp(look, 1 - Math.exp(-20 * dt))
    }
    this.camera.position.copy(this.pos)
    this.camera.lookAt(this.target)
  }
}
