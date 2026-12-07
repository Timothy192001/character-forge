// Character Forge packer (node), using meshoptimizer (MIT, by Arseny Kapoulkine):
//
//   node builder/pack.mjs compress in.glb out.glb     mesh / animation data -> EXT_meshopt_compression
//   node builder/pack.mjs lod in.glb out.glb 0.18     simplified copy (about 18% of the triangles)
//
// compress: every geometry / animation buffer view is encoded with meshopt's glTF codec (three.js
// decodes it with MeshoptDecoder). Images are left as they are (already WebP / JPEG).
// lod: each part is simplified with meshopt's simplifier and its unused vertices dropped; the
// skeleton, skin weights and materials stay the same, so the game can swap it in for far characters.
import { readFileSync, writeFileSync, existsSync } from 'node:fs'
import { createRequire } from 'node:module'
import { dirname, join, resolve } from 'node:path'
import { fileURLToPath } from 'node:url'

const HERE = dirname(fileURLToPath(import.meta.url))
const ROOT = resolve(HERE, '..')
function loadMeshopt() {
  const require = createRequire(join(ROOT, 'package.json'))
  for (const base of [ROOT, resolve(ROOT, '..', 'elemental-bastions')]) {
    const p = join(base, 'node_modules', 'meshoptimizer', 'index.js')
    if (existsSync(p)) return require(p)
  }
  throw new Error('meshoptimizer not installed: run npm install in the character-forge folder')
}
const { MeshoptEncoder, MeshoptSimplifier } = loadMeshopt()

// ---------------- GLB read / write ----------------
function readGlb(path) {
  const b = readFileSync(path)
  const jlen = b.readUInt32LE(12)
  const json = JSON.parse(b.subarray(20, 20 + jlen).toString('utf8'))
  const o = 20 + jlen
  const blen = b.readUInt32LE(o)
  return { json, bin: new Uint8Array(b.buffer, b.byteOffset + o + 8, blen).slice() }
}
function writeGlb(path, json, bin) {
  let js = Buffer.from(JSON.stringify(json))
  const pad = (4 - (js.length % 4)) % 4
  js = Buffer.concat([js, Buffer.alloc(pad, 0x20)])
  const bpad = (4 - (bin.length % 4)) % 4
  const binb = Buffer.concat([Buffer.from(bin.buffer, bin.byteOffset, bin.byteLength), Buffer.alloc(bpad)])
  const head = Buffer.alloc(12)
  head.writeUInt32LE(0x46546c67, 0); head.writeUInt32LE(2, 4); head.writeUInt32LE(12 + 8 + js.length + 8 + binb.length, 8)
  const jh = Buffer.alloc(8); jh.writeUInt32LE(js.length, 0); jh.writeUInt32LE(0x4e4f534a, 4)
  const bh = Buffer.alloc(8); bh.writeUInt32LE(binb.length, 0); bh.writeUInt32LE(0x004e4942, 4)
  writeFileSync(path, Buffer.concat([head, jh, js, bh, binb]))
}
const NC = { SCALAR: 1, VEC2: 2, VEC3: 3, VEC4: 4, MAT4: 16 }
const CS = { 5120: 1, 5121: 1, 5122: 2, 5123: 2, 5125: 4, 5126: 4 }
const TA = { 5120: Int8Array, 5121: Uint8Array, 5122: Int16Array, 5123: Uint16Array, 5125: Uint32Array, 5126: Float32Array }
function viewBytes(g, vi) {
  const v = g.json.bufferViews[vi]
  return g.bin.subarray(v.byteOffset ?? 0, (v.byteOffset ?? 0) + v.byteLength)
}
function accessorArray(g, ai) {
  const a = g.json.accessors[ai], v = g.json.bufferViews[a.bufferView]
  const n = NC[a.type], cs = CS[a.componentType], stride = v.byteStride ?? n * cs
  const src = viewBytes(g, a.bufferView)
  const out = new TA[a.componentType](a.count * n)
  const dv = new DataView(src.buffer, src.byteOffset, src.byteLength)
  const get = { 5120: 'getInt8', 5121: 'getUint8', 5122: 'getInt16', 5123: 'getUint16', 5125: 'getUint32', 5126: 'getFloat32' }[a.componentType]
  for (let i = 0; i < a.count; i++) for (let c = 0; c < n; c++) out[i * n + c] = dv[get]((a.byteOffset ?? 0) + i * stride + c * cs, true)
  return out
}

// Animation data comes as thousands of tiny buffer views (one per track); put same-shaped ones together so
// the file carries a handful of big compressed blocks instead of thousands of small ones.
function mergeAnimationViews(g) {
  const j = g.json
  if (!j.animations?.length) return g
  const animAcc = new Set(), rotAcc = new Set(), other = new Set()
  for (const an of j.animations) for (const ch of an.channels) {
    const sp = an.samplers[ch.sampler]; animAcc.add(sp.input); animAcc.add(sp.output)
    if (ch.target.path === 'rotation') rotAcc.add(sp.output)
  }
  for (const m of j.meshes ?? []) for (const p of m.primitives) { Object.values(p.attributes).forEach((a) => other.add(a)); if (p.indices !== undefined) other.add(p.indices) }
  for (const sk of j.skins ?? []) if (sk.inverseBindMatrices !== undefined) other.add(sk.inverseBindMatrices)
  const groups = new Map()
  j.accessors.forEach((a, i) => {
    if (!animAcc.has(i) || other.has(i) || a.componentType !== 5126) return
    const key = `${a.type}|${rotAcc.has(i) ? 'rot' : ''}`
    ;(groups.get(key) ?? groups.set(key, []).get(key)).push(i)
  })
  const views = [], chunks = []; let size = 0
  const put = (u8) => { const pad = (4 - (size % 4)) % 4; if (pad) { chunks.push(new Uint8Array(pad)); size += pad } const off = size; chunks.push(u8); size += u8.length; return off }
  const moved = new Set()
  for (const list of groups.values()) {
    const parts = list.map((ai) => { const a = j.accessors[ai]; const el = NC[a.type] * 4; const src = viewBytes(g, a.bufferView); return src.subarray(a.byteOffset ?? 0, (a.byteOffset ?? 0) + a.count * el) })
    const total = parts.reduce((n, p) => n + p.length, 0)
    const buf = new Uint8Array(total); let o = 0
    list.forEach((ai, k) => { const a = j.accessors[ai]; a.byteOffset = o; buf.set(parts[k], o); o += parts[k].length; moved.add(ai) })
    const off = put(buf)
    views.push({ buffer: 0, byteOffset: off, byteLength: total })
    list.forEach((ai) => (j.accessors[ai].bufferView = views.length - 1))
  }
  // every other view is copied as is
  const remap = new Map()
  j.bufferViews.forEach((v, vi) => {
    const users = j.accessors.filter((a, i) => a.bufferView === vi && !moved.has(i))
    const imgs = (j.images ?? []).filter((im) => im.bufferView === vi)
    if (!users.length && !imgs.length) return
    remap.set(vi, views.length); views.push({ ...v, buffer: 0, byteOffset: put(viewBytes(g, vi)) })
  })
  j.accessors.forEach((a, i) => { if (!moved.has(i) && a.bufferView !== undefined) a.bufferView = remap.get(a.bufferView) })
  for (const im of j.images ?? []) im.bufferView = remap.get(im.bufferView)
  const bin = new Uint8Array(size); let o = 0
  for (const c of chunks) { bin.set(c, o); o += c.length }
  j.bufferViews = views; j.buffers = [{ byteLength: bin.length }]
  return { json: j, bin }
}

// ---------------- compress ----------------
async function compress(inp, out) {
  await MeshoptEncoder.ready
  const g = mergeAnimationViews(readGlb(inp)), j = g.json
  const indexAcc = new Set(), accOfView = new Map()
  for (const m of j.meshes ?? []) for (const p of m.primitives) if (p.indices !== undefined) indexAcc.add(p.indices)
  j.accessors.forEach((a, i) => { if (a.bufferView !== undefined) (accOfView.get(a.bufferView) ?? accOfView.set(a.bufferView, []).get(a.bufferView)).push(i) })
  const imageViews = new Set((j.images ?? []).map((im) => im.bufferView))
  // animation rotations: meshopt quaternion filter (16-bit), much smaller
  const quatAcc = new Set()
  for (const an of j.animations ?? []) for (const ch of an.channels) if (ch.target.path === 'rotation') quatAcc.add(an.samplers[ch.sampler].output)
  const chunks = []; let size = 0
  const put = (u8) => { const pad = (4 - (size % 4)) % 4; if (pad) { chunks.push(new Uint8Array(pad)); size += pad } const off = size; chunks.push(u8); size += u8.length; return off }
  let fallback = 0, before = 0, after = 0
  const views = j.bufferViews.map((v, vi) => {
    const data = viewBytes(g, vi)
    const accs = accOfView.get(vi) ?? []
    let mode = null, stride = 0, count = 0
    const sameShape = accs.length > 1 && accs.every((i) => !indexAcc.has(i) && j.accessors[i].type === j.accessors[accs[0]].type && j.accessors[i].componentType === j.accessors[accs[0]].componentType)
    if (!imageViews.has(vi) && sameShape) {
      const a = j.accessors[accs[0]], el = NC[a.type] * CS[a.componentType]
      if (el % 4 === 0 && el <= 256 && data.length % el === 0) { mode = 'ATTRIBUTES'; stride = el; count = data.length / el }
    } else if (!imageViews.has(vi) && accs.length === 1) {
      const a = j.accessors[accs[0]]
      const el = NC[a.type] * CS[a.componentType]
      if (indexAcc.has(accs[0])) {
        if ((a.componentType === 5123 || a.componentType === 5125) && a.count % 3 === 0 && !a.byteOffset) { mode = 'TRIANGLES'; stride = CS[a.componentType]; count = a.count }
      } else {
        stride = v.byteStride ?? el
        if (stride % 4 === 0 && stride <= 256 && !a.byteOffset && data.length % stride === 0) { mode = 'ATTRIBUTES'; count = data.length / stride }
      }
    }
    if (!mode) { const nv = { ...v, buffer: 0, byteOffset: put(data) }; return nv }
    let filter = null, raw = data, origLen = data.length
    const a0 = j.accessors[accs[0]]
    if (mode === 'ATTRIBUTES' && accs.every((i) => quatAcc.has(i)) && a0.componentType === 5126 && a0.type === 'VEC4' && stride === 16) {
      const f = new Float32Array(data.buffer.slice(data.byteOffset, data.byteOffset + data.length))
      raw = MeshoptEncoder.encodeFilterQuat(f, count, 8, 16)
      stride = 8; filter = 'QUATERNION'; origLen = raw.length
      for (const i of accs) { const a = j.accessors[i]; a.componentType = 5122; a.normalized = true; if (a.byteOffset) a.byteOffset /= 2 }
    }
    const enc = MeshoptEncoder.encodeGltfBuffer(raw, count, stride, mode)
    before += data.length; after += enc.length
    const off = put(enc)
    const fb = fallback; fallback += origLen; fallback += (4 - (fallback % 4)) % 4
    const ext = { buffer: 0, byteOffset: off, byteLength: enc.length, byteStride: stride, mode, count }
    if (filter) ext.filter = filter
    const nv = { buffer: 1, byteOffset: fb, byteLength: origLen, extensions: { EXT_meshopt_compression: ext } }
    if (v.byteStride && !filter) nv.byteStride = v.byteStride
    if (v.target) nv.target = v.target
    return nv
  })
  const bin = new Uint8Array(size); let o = 0
  for (const c of chunks) { bin.set(c, o); o += c.length }
  j.bufferViews = views
  j.buffers = [{ byteLength: bin.length }, { byteLength: fallback, extensions: { EXT_meshopt_compression: { fallback: true } } }]
  for (const k of ['extensionsUsed', 'extensionsRequired']) { j[k] = j[k] ?? []; if (!j[k].includes('EXT_meshopt_compression')) j[k].push('EXT_meshopt_compression') }
  writeGlb(out, j, bin)
  console.log(`pack: mesh / animation data ${(before / 1e6).toFixed(2)} -> ${(after / 1e6).toFixed(2)} MB; file ${(g.bin.length / 1e6).toFixed(2)} -> ${(bin.length / 1e6).toFixed(2)} MB`)
}

// ---------------- LOD ----------------
async function lod(inp, out, ratio) {
  await MeshoptSimplifier.ready
  const g = readGlb(inp), j = g.json
  const newAcc = [], newViews = [], chunks = []; let size = 0
  const put = (u8) => { const pad = (4 - (size % 4)) % 4; if (pad) { chunks.push(new Uint8Array(pad)); size += pad } const off = size; chunks.push(u8); size += u8.length; return off }
  const addAcc = (arr, src, target) => {
    const u8 = new Uint8Array(arr.buffer, arr.byteOffset, arr.byteLength).slice()
    const el = NC[src.type] * CS[src.componentType]
    const view = { buffer: 0, byteOffset: put(u8), byteLength: u8.length }
    if (target) view.target = target
    if (target === 34962 && el % 4 !== 0) { // keep 4-byte alignment for small vertex elements (int8 normals)
      const s = Math.ceil(el / 4) * 4, cnt = arr.length / NC[src.type], padded = new Uint8Array(cnt * s)
      for (let i = 0; i < cnt; i++) padded.set(u8.subarray(i * el, i * el + el), i * s)
      chunks.pop(); size = view.byteOffset; view.byteOffset = put(padded); view.byteLength = padded.length; view.byteStride = s
    }
    newViews.push(view)
    const a = { ...src, bufferView: newViews.length - 1, count: arr.length / NC[src.type] }
    delete a.byteOffset
    if (a.min && src.type === 'VEC3' && src.componentType === 5126) {
      const mn = [Infinity, Infinity, Infinity], mx = [-Infinity, -Infinity, -Infinity]
      for (let i = 0; i < arr.length; i += 3) for (let c = 0; c < 3; c++) { mn[c] = Math.min(mn[c], arr[i + c]); mx[c] = Math.max(mx[c], arr[i + c]) }
      a.min = mn; a.max = mx
    }
    newAcc.push(a); return newAcc.length - 1
  }
  let tBefore = 0, tAfter = 0
  for (const m of j.meshes) {
    for (const p of m.primitives) {
      const idx = Uint32Array.from(accessorArray(g, p.indices))
      const pos = accessorArray(g, p.attributes.POSITION)
      tBefore += idx.length / 3
      // hair strips, brows and lashes fall apart when thinned: keep most of them
      const mname = j.materials?.[p.material]?.name ?? ''
      const r = /hair|brows|lashes|eyes/.test(mname) ? Math.max(0.6, ratio * 3) : ratio
      const target = Math.max(3, Math.floor((idx.length * r) / 3) * 3)
      let [simp] = MeshoptSimplifier.simplify(idx, pos, 3, target, 0.02)
      if (simp.length < 3) simp = idx
      // keep only used vertices
      const map = new Int32Array(pos.length / 3).fill(-1); let n = 0
      for (const v of simp) if (map[v] < 0) map[v] = n++
      const ni = new (n > 65535 ? Uint32Array : Uint16Array)(simp.length)
      for (let i = 0; i < simp.length; i++) ni[i] = map[simp[i]]
      tAfter += simp.length / 3
      const attrs = {}
      for (const [k, ai] of Object.entries(p.attributes)) {
        const src = j.accessors[ai], arr = accessorArray(g, ai), nc = NC[src.type]
        const outArr = new arr.constructor(n * nc)
        for (let v = 0; v < map.length; v++) if (map[v] >= 0) for (let c = 0; c < nc; c++) outArr[map[v] * nc + c] = arr[v * nc + c]
        attrs[k] = addAcc(outArr, src, 34962)
      }
      const isrc = { ...j.accessors[p.indices], componentType: n > 65535 ? 5125 : 5123 }
      delete isrc.min; delete isrc.max
      p.indices = addAcc(ni, isrc, 34963)
      p.attributes = attrs
    }
  }
  // skins, images and anything else keep their data
  const keep = (ai) => { const a = j.accessors[ai]; return addAcc(accessorArray(g, ai), a) }
  for (const s of j.skins ?? []) if (s.inverseBindMatrices !== undefined) s.inverseBindMatrices = keep(s.inverseBindMatrices)
  for (const im of j.images ?? []) { newViews.push({ buffer: 0, byteOffset: put(viewBytes(g, im.bufferView)), byteLength: j.bufferViews[im.bufferView].byteLength }); im.bufferView = newViews.length - 1 }
  const bin = new Uint8Array(size); let o = 0
  for (const c of chunks) { bin.set(c, o); o += c.length }
  j.accessors = newAcc; j.bufferViews = newViews; j.buffers = [{ byteLength: bin.length }]
  writeGlb(out, j, bin)
  console.log(`lod: ${tBefore} -> ${tAfter} triangles (${((tAfter / tBefore) * 100).toFixed(0)}%), ${(bin.length / 1e6).toFixed(2)} MB before compression`)
}

const [cmd, a, b, c] = process.argv.slice(2)
if (cmd === 'compress') await compress(a, b)
else if (cmd === 'lod') await lod(a, b, parseFloat(c ?? '0.18'))
else { console.log('usage: pack.mjs compress|lod in.glb out.glb [ratio]'); process.exit(1) }
