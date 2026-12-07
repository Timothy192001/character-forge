// Tiny GLB reader for tests (node only).
import { readFileSync } from 'node:fs'

export interface Glb { json: any; bin: Uint8Array }
export function readGlb(path: string): Glb {
  const buf = readFileSync(path)
  const u8 = new Uint8Array(buf.buffer, buf.byteOffset, buf.byteLength)
  const dv = new DataView(u8.buffer, u8.byteOffset, u8.byteLength)
  const jlen = dv.getUint32(12, true)
  const json = JSON.parse(new TextDecoder().decode(u8.subarray(20, 20 + jlen)))
  const boff = 20 + jlen
  const blen = dv.getUint32(boff, true)
  return { json, bin: u8.slice(boff + 8, boff + 8 + blen) }
}
const SIZE: Record<string, number> = { SCALAR: 1, VEC2: 2, VEC3: 3, VEC4: 4, MAT4: 16 }
export function accessor(g: Glb, i: number): Float32Array | Uint8Array | Uint16Array | Uint32Array {
  const a = g.json.accessors[i]
  const v = g.json.bufferViews[a.bufferView]
  const off = (v.byteOffset ?? 0) + (a.byteOffset ?? 0)
  const n = a.count * SIZE[a.type]
  const src = g.bin.buffer.slice(g.bin.byteOffset + off, g.bin.byteOffset + off + n * ({ 5126: 4, 5125: 4, 5123: 2, 5121: 1 } as any)[a.componentType])
  if (a.componentType === 5126) return new Float32Array(src)
  if (a.componentType === 5123) return new Uint16Array(src)
  if (a.componentType === 5125) return new Uint32Array(src)
  return new Uint8Array(src)
}
