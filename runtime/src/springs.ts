// Spring bones: hair (and anything else built with bones named "spring_...") that swings, lags
// behind quick moves and settles, instead of being glued to the head.
//
// Each spring bone's tip is a small particle: it keeps its speed (minus some drag), is pulled back
// toward where the animation would put it (stiffness), falls a little (gravity), stays at the
// bone's length, and is pushed out of the head, neck and shoulders. The bone is then turned to point
// at it. CharacterAnimator runs this every frame after the animation; you don't call it yourself.
import * as THREE from 'three'

export interface SpringOptions {
  /** How strongly the hair returns to its animated shape (per second). */
  stiffness?: number
  /** Share of speed lost per frame (0 = keeps swinging, 1 = no swing). */
  drag?: number
  /** Downward pull, m/s². */
  gravity?: number
}

interface Joint {
  bone: THREE.Object3D
  child: THREE.Object3D
  rest: THREE.Quaternion
  len: number
  tip: THREE.Vector3
  prev: THREE.Vector3
  started: boolean
}
interface Collider {
  bone: THREE.Object3D
  up: number // centre this far above the bone (metres, along world up at rest)
  radius: number
}

const _h = new THREE.Vector3()
const _r = new THREE.Vector3()
const _n = new THREE.Vector3()
const _v = new THREE.Vector3()
const _c = new THREE.Vector3()
const _q = new THREE.Quaternion()
const _q2 = new THREE.Quaternion()
const _s = new THREE.Vector3()

export class SpringChains {
  readonly joints: Joint[] = []
  private colliders: Collider[] = []
  stiffness: number
  drag: number
  gravity: number

  constructor(root: THREE.Object3D, opts: SpringOptions = {}) {
    this.stiffness = opts.stiffness ?? 7
    this.drag = opts.drag ?? 0.12
    this.gravity = opts.gravity ?? 3
    const list: { j: Joint; depth: number }[] = []
    root.traverse((o) => {
      if (!o.name.startsWith('spring_') || o.name.endsWith('_end')) return
      const child = o.children.find((c) => c.name.startsWith('spring_'))
      if (!child) return
      let depth = 0
      for (let p = o.parent; p; p = p.parent) depth++
      list.push({ j: { bone: o, child, rest: o.quaternion.clone(), len: child.position.length() * worldScale(o), tip: new THREE.Vector3(), prev: new THREE.Vector3(), started: false }, depth })
    })
    list.sort((a, b) => a.depth - b.depth) // parents first
    this.joints.push(...list.map((l) => l.j))
    const col = (name: string, up: number, radius: number) => {
      const bone = root.getObjectByName(name)
      if (bone) this.colliders.push({ bone, up, radius })
    }
    col('Head', 0.09, 0.105)
    col('neck_01', 0.03, 0.065)
    col('spine_03', 0.12, 0.12)
    col('clavicle_l', 0.0, 0.07)
    col('clavicle_r', 0.0, 0.07)
  }

  get active(): boolean {
    return this.joints.length > 0
  }

  /** Forget the motion (after a teleport or respawn): the hair snaps to its animated shape. */
  reset(): void {
    for (const j of this.joints) j.started = false
  }

  update(dt: number): void {
    if (!this.joints.length || dt <= 0) return
    const steps = Math.min(4, Math.ceil(dt / (1 / 60)))
    const h = Math.min(dt, 0.1) / steps
    for (let s = 0; s < steps; s++) this.step(h)
  }

  private step(dt: number): void {
    for (const j of this.joints) {
      j.bone.quaternion.copy(j.rest)
      j.bone.updateMatrixWorld(true)
      j.bone.getWorldPosition(_h)
      j.child.getWorldPosition(_r) // where the animation alone would put the tip
      if (!j.started || j.tip.distanceTo(_r) > j.len * 3) {
        j.tip.copy(_r); j.prev.copy(_r); j.started = true
      }
      // verlet: keep moving, get pulled back to the animated shape, fall a little
      _v.subVectors(j.tip, j.prev).multiplyScalar(1 - this.drag)
      _n.copy(j.tip).add(_v)
      _n.addScaledVector(_c.subVectors(_r, j.tip), Math.min(1, this.stiffness * dt))
      _n.y -= this.gravity * dt * dt
      this.fixLength(j, _n)
      for (const c of this.colliders) {
        c.bone.getWorldPosition(_c)
        _c.y += c.up
        const d = _n.distanceTo(_c)
        if (d < c.radius) {
          _n.sub(_c).multiplyScalar(c.radius / Math.max(d, 1e-5)).add(_c)
          this.fixLength(j, _n)
        }
      }
      j.prev.copy(j.tip)
      j.tip.copy(_n)
      // turn the bone so it points at the tip
      _q.setFromUnitVectors(_c.subVectors(_r, _h).normalize(), _s.subVectors(_n, _h).normalize())
      j.bone.getWorldQuaternion(_q2)
      _q2.premultiply(_q)
      const parentQ = j.bone.parent!.getWorldQuaternion(new THREE.Quaternion()).invert()
      j.bone.quaternion.copy(parentQ.multiply(_q2))
      j.bone.updateMatrixWorld(true)
    }
  }

  private fixLength(j: Joint, p: THREE.Vector3): void {
    j.bone.getWorldPosition(_h)
    p.sub(_h)
    const l = p.length() || 1
    p.multiplyScalar(j.len / l).add(_h)
  }
}

function worldScale(o: THREE.Object3D): number {
  o.updateMatrixWorld(true)
  return o.parent ? o.parent.getWorldScale(new THREE.Vector3()).x : 1
}
