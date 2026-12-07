// Colour changes (editor preview and runtime variety): the same idea as builder/paint.py, on the textures of a built model.
// Each material's texture moves from the colour it was built with to the new one, keeping every
// pixel's brightness relative to that colour (so wear, scratches and grain stay). Lacquer textures
// hold the plate colour, the engraved trim and dark chipped undercoat together: plate pixels and
// trim pixels are found by how close their hue is to the built colours, and moved separately.
// Pure maths (no three.js, no DOM), so it can be tested in node.

export type PaintCategory = 'lacquer' | 'trim' | 'cloth' | 'fabric' | 'leather' | 'hair'

export function categoryOf(materialName: string): PaintCategory | null {
  const n = materialName.toLowerCase()
  if (n.includes('lacquer')) return 'lacquer'
  if (n.includes('gold') || n.includes('emblem')) return 'trim'
  if (n.includes('cloth')) return 'cloth'
  if (n.includes('fabric')) return 'fabric'
  if (n.includes('leather') || n.includes('sole')) return 'leather'
  if (n.includes('hair') || n.includes('brows')) return 'hair'
  return null
}

export type RGB = [number, number, number]

export function hexToRgb(h: string): RGB {
  const s = h.replace('#', '')
  return [parseInt(s.slice(0, 2), 16), parseInt(s.slice(2, 4), 16), parseInt(s.slice(4, 6), 16)]
}
const lum = (r: number, g: number, b: number) => 0.299 * r + 0.587 * g + 0.114 * b
// colour with brightness divided out: compares hue / saturation, not lightness
function chroma(r: number, g: number, b: number): RGB {
  const l = lum(r, g, b) + 6
  return [r / l, g / l, b / l]
}
function near(c: RGB, ref: RGB, tol: number): number {
  const d = Math.hypot(c[0] - ref[0], c[1] - ref[1], c[2] - ref[2])
  return Math.min(1, Math.max(0, 1 - (d - tol * 0.5) / (tol * 0.5)))
}

/** Typical colour of the pixels selected by weight w (> 0.9), or of all opaque pixels. */
function typical(src: Uint8ClampedArray, w: Float32Array | null): RGB | null {
  let r = 0, g = 0, b = 0, n = 0
  for (let i = 0; i < src.length; i += 4) {
    if (src[i + 3] < 20) continue
    if (w && w[i >> 2] < 0.9) continue
    r += src[i]; g += src[i + 1]; b += src[i + 2]; n++
  }
  return n > 30 ? [r / n, g / n, b / n] : null
}

function move(dst: Uint8ClampedArray, src: Uint8ClampedArray, ref: RGB, tgt: RGB, w: Float32Array | null): void {
  const lr = Math.max(8, lum(...ref))
  for (let i = 0; i < src.length; i += 4) {
    const k = w ? w[i >> 2] : 1
    if (k <= 0) continue
    const ratio = lum(dst[i], dst[i + 1], dst[i + 2]) / lr
    for (let c = 0; c < 3; c++) dst[i + c] = dst[i + c] * (1 - k) + Math.min(255, tgt[c] * ratio) * k
  }
}

/**
 * Recolour one texture (RGBA bytes). built*: the colours the model was built with; want*: the new
 * ones. trim colours matter only for lacquer textures. Returns new bytes, or null if unchanged.
 */
export function recolour(src: Uint8ClampedArray, cat: PaintCategory, built: RGB, want: RGB, builtTrim?: RGB, wantTrim?: RGB): Uint8ClampedArray | null {
  const same = (a: RGB, b: RGB) => a[0] === b[0] && a[1] === b[1] && a[2] === b[2]
  if (cat !== 'lacquer') {
    if (same(built, want)) return null
    const ref = typical(src, null) ?? built
    const dst = new Uint8ClampedArray(src)
    move(dst, src, ref, want, null)
    return dst
  }
  const trimChange = builtTrim && wantTrim && !same(builtTrim, wantTrim)
  if (same(built, want) && !trimChange) return null
  const n = src.length >> 2
  const wPlate = new Float32Array(n), wTrim = new Float32Array(n)
  const cp = chroma(...built), ct = builtTrim ? chroma(...builtTrim) : null
  for (let i = 0; i < n; i++) {
    const r = src[i * 4], g = src[i * 4 + 1], b = src[i * 4 + 2]
    if (lum(r, g, b) < 14) continue // dark chipped undercoat stays
    const c = chroma(r, g, b)
    const p = near(c, cp, 0.55)
    const t = ct ? near(c, ct, 0.45) : 0
    if (p >= t) wPlate[i] = p
    else wTrim[i] = t
  }
  const dst = new Uint8ClampedArray(src)
  if (!same(built, want)) move(dst, src, typical(src, wPlate) ?? built, want, wPlate)
  if (trimChange) move(dst, src, typical(src, wTrim) ?? builtTrim!, wantTrim!, wTrim)
  return dst
}

/** Plain (untextured) colour: scale the built colour's brightness onto the new colour (0..255 sRGB). */
export function recolourFlat(cur: RGB, built: RGB, want: RGB): RGB {
  const ratio = lum(...cur) / Math.max(8, lum(...built))
  return [Math.min(255, want[0] * ratio), Math.min(255, want[1] * ratio), Math.min(255, want[2] * ratio)]
}
