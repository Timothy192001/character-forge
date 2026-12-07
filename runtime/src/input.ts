// Keyboard, mouse and touch input for a third-person character.
//
//   const input = new PlayerInput(renderer.domElement)
//   // every frame:
//   const look = input.takeLook()          // mouse / finger drag since last frame (pixels)
//   ctl.update(dt, input.read(), cam.yaw)
//
// Desktop: W A S D move, Shift sprint, Space jump (hold in the air to fly), C or Ctrl dodge,
//          left click or J attack, right click or K block. Click the game to capture the mouse.
// Phone:   left half of the screen is a movement stick, drag the right half to look, and on-screen
//          buttons for jump, dodge, attack and block (created automatically on touch devices).
import { emptyInput, type ControlInput } from './controller.ts'

export class PlayerInput {
  private keys = new Set<string>()
  private edges = { jump: false, dodge: false, attack: false }
  private mouseBlock = false
  private lookX = 0
  private lookY = 0
  private touchStick: { id: number; x0: number; y0: number; x: number; y: number } | null = null
  private touchLook: { id: number; x: number; y: number } | null = null
  private touchHeld = { jump: false, block: false, sprint: false }
  private out: ControlInput = emptyInput()
  /** Mouse / drag look sensitivity multiplier. */
  sensitivity = 1

  constructor(private el: HTMLElement) {
    addEventListener('keydown', (e) => {
      if (e.repeat) return
      this.keys.add(e.code)
      if (e.code === 'Space') this.edges.jump = true
      if (e.code === 'KeyC' || e.code === 'ControlLeft') this.edges.dodge = true
      if (e.code === 'KeyJ') this.edges.attack = true
    })
    addEventListener('keyup', (e) => this.keys.delete(e.code))
    addEventListener('blur', () => this.keys.clear())
    el.addEventListener('contextmenu', (e) => e.preventDefault())
    el.addEventListener('mousedown', (e) => {
      if (document.pointerLockElement !== el) {
        el.requestPointerLock?.()
        return
      }
      if (e.button === 0) this.edges.attack = true
      if (e.button === 2) this.mouseBlock = true
    })
    addEventListener('mouseup', (e) => {
      if (e.button === 2) this.mouseBlock = false
    })
    addEventListener('mousemove', (e) => {
      if (document.pointerLockElement !== el) return
      this.lookX += e.movementX
      this.lookY += e.movementY
    })
    el.addEventListener('touchstart', (e) => this.touch(e, 'start'), { passive: false })
    el.addEventListener('touchmove', (e) => this.touch(e, 'move'), { passive: false })
    el.addEventListener('touchend', (e) => this.touch(e, 'end'), { passive: false })
    el.addEventListener('touchcancel', (e) => this.touch(e, 'end'), { passive: false })
    if ('ontouchstart' in window) this.makeButtons()
  }

  /** Mouse / finger look since the last call, in pixels (x right, y down), times sensitivity. */
  takeLook(): { dx: number; dy: number } {
    const r = { dx: this.lookX * this.sensitivity, dy: this.lookY * this.sensitivity }
    this.lookX = 0
    this.lookY = 0
    return r
  }

  /** This frame's input. Edges (jump, dodge, attack) are reported once, then cleared. */
  read(): ControlInput {
    const k = this.keys
    const o = this.out
    let f = (k.has('KeyW') || k.has('ArrowUp') ? 1 : 0) - (k.has('KeyS') || k.has('ArrowDown') ? 1 : 0)
    let s = (k.has('KeyD') || k.has('ArrowRight') ? 1 : 0) - (k.has('KeyA') || k.has('ArrowLeft') ? 1 : 0)
    if (this.touchStick) {
      const t = this.touchStick
      const R = 55
      s = Math.max(-1, Math.min(1, (t.x - t.x0) / R))
      f = Math.max(-1, Math.min(1, -(t.y - t.y0) / R))
    }
    o.forward = f
    o.strafe = s
    o.sprint = k.has('ShiftLeft') || k.has('ShiftRight') || this.touchHeld.sprint || (!!this.touchStick && Math.hypot(f, s) > 0.98)
    o.jump = this.edges.jump
    o.jumpHeld = k.has('Space') || this.touchHeld.jump
    o.dodge = this.edges.dodge
    o.attack = this.edges.attack
    o.block = k.has('KeyK') || this.mouseBlock || this.touchHeld.block
    this.edges.jump = this.edges.dodge = this.edges.attack = false
    return o
  }

  private touch(e: TouchEvent, kind: 'start' | 'move' | 'end'): void {
    e.preventDefault()
    const half = this.el.clientWidth / 2
    for (const t of Array.from(e.changedTouches)) {
      if (kind === 'start') {
        if (t.clientX < half && !this.touchStick) this.touchStick = { id: t.identifier, x0: t.clientX, y0: t.clientY, x: t.clientX, y: t.clientY }
        else if (!this.touchLook) this.touchLook = { id: t.identifier, x: t.clientX, y: t.clientY }
      } else if (kind === 'move') {
        if (this.touchStick?.id === t.identifier) {
          this.touchStick.x = t.clientX
          this.touchStick.y = t.clientY
        } else if (this.touchLook?.id === t.identifier) {
          this.lookX += (t.clientX - this.touchLook.x) * 1.6
          this.lookY += (t.clientY - this.touchLook.y) * 1.6
          this.touchLook.x = t.clientX
          this.touchLook.y = t.clientY
        }
      } else {
        if (this.touchStick?.id === t.identifier) this.touchStick = null
        if (this.touchLook?.id === t.identifier) this.touchLook = null
      }
    }
  }

  private makeButtons(): void {
    const box = document.createElement('div')
    box.style.cssText = 'position:fixed;right:18px;bottom:18px;display:grid;grid-template-columns:repeat(2,64px);gap:12px;z-index:10;user-select:none'
    const btn = (label: string, down: () => void, up?: () => void) => {
      const b = document.createElement('div')
      b.textContent = label
      b.style.cssText = 'width:64px;height:64px;border-radius:50%;background:rgba(255,255,255,.18);border:2px solid rgba(255,255,255,.5);color:#fff;font:600 12px system-ui;display:flex;align-items:center;justify-content:center;touch-action:none'
      b.addEventListener('touchstart', (e) => { e.preventDefault(); e.stopPropagation(); down() }, { passive: false })
      b.addEventListener('touchend', (e) => { e.preventDefault(); e.stopPropagation(); up?.() }, { passive: false })
      box.appendChild(b)
    }
    btn('BLOCK', () => (this.touchHeld.block = true), () => (this.touchHeld.block = false))
    btn('ATTACK', () => (this.edges.attack = true))
    btn('DODGE', () => (this.edges.dodge = true))
    btn('JUMP', () => { this.edges.jump = true; this.touchHeld.jump = true }, () => (this.touchHeld.jump = false))
    document.body.appendChild(box)
  }
}
