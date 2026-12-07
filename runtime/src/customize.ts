// Change a loaded character's colours and body without rebuilding it: the editor's live preview, and
// a game's way to make a squad of different-looking soldiers from one downloaded model.
//
//   const c = new Customizer(soldier)                 // once per loaded character
//   c.apply({ palette: { lacquer: '#16305e' }, build: { arms: 1.3 }, height: 1.9 })
//   c.apply(randomVariant(soldier.meta.recipe!, 7))   // or a random variation
//
// Colours: each texture moves from the colour the model was built with to the new one, keeping its
// shading (paint.ts). Same colours on several soldiers share the recoloured textures (cached).
// Body: muscle / waist sliders reshape the mesh with the builder's own maths (shape.ts).
// Needs a model built with a recent Character Forge (its .json carries the recipe).
import * as THREE from 'three'
import type { Character } from './character.ts'
import { BUILT_HEIGHT } from './character.ts'
import { reshape, SHAPE_SKIP, type Build, type ShapePart } from './shape.ts'
import { categoryOf, hexToRgb, recolour, recolourFlat, type PaintCategory, type RGB } from './paint.ts'

export interface Look {
  palette?: Partial<Record<'lacquer' | 'trim' | 'cloth' | 'fabric' | 'leather', string>>
  hairColor?: string
  build?: Partial<Build>
  height?: number
}

const DEFAULT_BUILD: Build = { arms: 1, shoulders: 1, chest: 1, legs: 1, neck: 1, waist: 1 }
// recoloured textures shared between characters: key = original texture + colours
const texCache = new Map<string, THREE.Texture>()
const srcCache = new Map<string, ImageData>()

function imageDataOf(tex: THREE.Texture): ImageData | null {
  const hit = srcCache.get(tex.uuid)
  if (hit) return hit
  const img = tex.image as (CanvasImageSource & { width: number; height: number }) | undefined
  if (!img || !img.width || typeof document === 'undefined') return null
  const c = document.createElement('canvas')
  c.width = img.width
  c.height = img.height
  const ctx = c.getContext('2d', { willReadFrequently: true })!
  ctx.drawImage(img, 0, 0)
  const d = ctx.getImageData(0, 0, c.width, c.height)
  srcCache.set(tex.uuid, d)
  return d
}

function cloneTextureSettings(dst: THREE.Texture, src: THREE.Texture) {
  for (const k of ['flipY', 'colorSpace', 'wrapS', 'wrapT', 'magFilter', 'minFilter', 'anisotropy', 'channel'] as const) (dst as any)[k] = (src as any)[k]
  dst.offset.copy(src.offset)
  dst.repeat.copy(src.repeat)
}

export class Customizer {
  /** The recipe the model was built with (the starting point for every change). */
  readonly built: Record<string, any>
  private parts: { attr: THREE.BufferAttribute; part: ShapePart }[] = []
  private bones: string[] = []
  private bind = new Float32Array(0)
  private maps: { mat: THREE.MeshStandardMaterial; orig: THREE.Texture; cat: PaintCategory }[] = []
  private flats: { mat: THREE.MeshStandardMaterial; cat: PaintCategory; orig: RGB }[] = []
  private own = new Map<THREE.Texture, { tex: THREE.CanvasTexture; ctx: CanvasRenderingContext2D }>()

  /**
   * live: for editors. Each texture gets one private canvas that is redrawn on every change, instead
   * of caching a texture per colour (which suits squads of soldiers, but would pile up while dragging
   * a colour picker).
   */
  constructor(readonly character: Character, built?: Record<string, any>, readonly live = false) {
    const r = built ?? character.meta.recipe
    if (!r) throw new Error('This character was built without its recipe: rebuild it with Character Forge')
    this.built = r
    character.model.traverse((o) => {
      const m = o as THREE.SkinnedMesh
      if (!m.isSkinnedMesh) return
      const mat = m.material as THREE.MeshStandardMaterial
      if (!this.bones.length) {
        this.bones = m.skeleton.bones.map((b) => b.name)
        this.bind = new Float32Array(this.bones.length * 3)
        const v = new THREE.Vector3(), inv = new THREE.Matrix4()
        m.skeleton.boneInverses.forEach((bi, i) => {
          v.setFromMatrixPosition(inv.copy(bi).invert())
          this.bind.set([v.x, v.y, v.z], i * 3)
        })
      }
      if (!SHAPE_SKIP.has(mat.name)) {
        // private geometry: copies of a character share it
        m.geometry = m.geometry.clone()
        const attr = m.geometry.getAttribute('position') as THREE.BufferAttribute
        const si = m.geometry.getAttribute('skinIndex'), sw = m.geometry.getAttribute('skinWeight')
        if (attr && si && sw)
          this.parts.push({ attr, part: { base: new Float32Array(attr.array as Float32Array), out: attr.array as Float32Array, joints: si.array, weights: sw.array } })
      }
      const cat = categoryOf(mat.name)
      if (!cat) return
      if (mat.map) this.maps.push({ mat, orig: mat.map, cat })
      else {
        const c = mat.color.clone().convertLinearToSRGB()
        this.flats.push({ mat, cat, orig: [c.r * 255, c.g * 255, c.b * 255] })
      }
    })
  }

  private colour(r: Record<string, any>, look: Look | null, cat: PaintCategory): RGB {
    if (cat === 'hair') return hexToRgb(look?.hairColor ?? r.hair?.color ?? '#100d0c')
    return hexToRgb((look?.palette as any)?.[cat] ?? r.palette?.[cat] ?? '#808080')
  }

  /** Apply a look (anything left out stays as built). Call again any time; it always starts from the built model. */
  apply(look: Look): void {
    this.applyColours(look)
    this.applyBody(look)
  }

  applyColours(look: Look): void {
    const b = this.built
    for (const m of this.maps) {
      const want = this.colour(b, look, m.cat), was = this.colour(b, null, m.cat)
      const wantT = this.colour(b, look, 'trim'), wasT = this.colour(b, null, 'trim')
      if (this.live) {
        const src = imageDataOf(m.orig)
        if (!src) continue
        let o = this.own.get(m.orig)
        if (!o) {
          const c = document.createElement('canvas')
          c.width = src.width
          c.height = src.height
          const tex = new THREE.CanvasTexture(c)
          cloneTextureSettings(tex, m.orig)
          o = { tex, ctx: c.getContext('2d')! }
          this.own.set(m.orig, o)
        }
        const res = recolour(src.data, m.cat, was, want, wasT, wantT)
        o.ctx.putImageData(res ? new ImageData(res as any, src.width, src.height) : src, 0, 0)
        o.tex.needsUpdate = true
        m.mat.map = o.tex
        continue
      }
      const key = `${m.orig.uuid}|${want}|${m.cat === 'lacquer' ? wantT : ''}`
      let tex = texCache.get(key)
      if (!tex) {
        const src = imageDataOf(m.orig)
        const res = src ? recolour(src.data, m.cat, was, want, wasT, wantT) : null
        if (!src || !res) tex = m.orig
        else {
          const c = document.createElement('canvas')
          c.width = src.width
          c.height = src.height
          c.getContext('2d')!.putImageData(new ImageData(res as any, src.width, src.height), 0, 0)
          tex = new THREE.CanvasTexture(c)
          cloneTextureSettings(tex, m.orig)
        }
        texCache.set(key, tex)
      }
      m.mat.map = tex
    }
    for (const f of this.flats) {
      const c = recolourFlat(f.orig, this.colour(b, null, f.cat), this.colour(b, look, f.cat))
      f.mat.color.setRGB(c[0] / 255, c[1] / 255, c[2] / 255, THREE.SRGBColorSpace)
    }
  }

  applyBody(look: Look): void {
    const from = { ...DEFAULT_BUILD, ...(this.built.build ?? {}) }
    const to = { ...from, ...(look.build ?? {}) }
    for (const p of this.parts) {
      reshape(p.part, this.bones, this.bind, from, to)
      p.attr.needsUpdate = true
    }
    this.character.model.scale.setScalar((look.height ?? this.built.height ?? BUILT_HEIGHT) / (this.character.meta.builtHeight ?? BUILT_HEIGHT))
  }
}

// ---- random variations (for squads of soldiers) ----
function rng(seed: number) {
  let s = (seed * 2654435761) >>> 0 || 1
  return () => ((s = (s * 1664525 + 1013904223) >>> 0) / 4294967296)
}
function shade(hex: string, k: number): string {
  const [r, g, b] = hexToRgb(hex)
  const f = (v: number) => Math.max(0, Math.min(255, Math.round(v * k))).toString(16).padStart(2, '0')
  return `#${f(r)}${f(g)}${f(b)}`
}

/**
 * A believable variation of a recipe: slightly different build and height, armour a touch lighter or
 * darker, different hair colour. Same seed = same soldier. spread 0..1 (default 0.5).
 */
export function randomVariant(recipe: Record<string, any>, seed: number, spread = 0.5): Look {
  const r = rng(seed)
  const j = (amount: number) => (r() * 2 - 1) * amount * spread
  const b = recipe.build ?? {}
  const build: Partial<Build> = {}
  for (const k of ['arms', 'shoulders', 'chest', 'legs', 'neck'] as const) build[k] = Math.max(0, (b[k] ?? 1) + j(0.5))
  build.waist = Math.max(0.85, (b.waist ?? 1) + j(0.08))
  const hair = ['#100d0c', '#1c1410', '#2a1c14', '#3a2616', '#151515']
  const tone = 1 + j(0.25)
  const p = recipe.palette ?? {}
  return {
    build,
    height: (recipe.height ?? BUILT_HEIGHT) * (1 + j(0.06)),
    hairColor: hair[Math.floor(r() * hair.length)],
    palette: { lacquer: p.lacquer && shade(p.lacquer, tone), cloth: p.cloth && shade(p.cloth, 1 + j(0.2)) },
  }
}
