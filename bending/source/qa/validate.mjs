// Do the finished files open?   node bending/source/qa/validate.mjs [FILE.glb ...]
//
// Two judges: the official glTF validator of the Khronos Group (npm: gltf-validator), and the very loader that the game uses
// (three.js, plain GLTFLoader, without any decoder plugged in). No files named: all fighters, their gear, packs and the one-file version.
// Exit code 0 = all fine, 1 = something is wrong, 2 = could not be checked (run `npm install` in this project once).
import { existsSync, readFileSync, readdirSync } from 'node:fs'
import { basename, dirname, join, relative, resolve } from 'node:path'
import { fileURLToPath } from 'node:url'

const ROOT = resolve(dirname(fileURLToPath(import.meta.url)), '../../..')
const HOME = process.env.FORGE_BENDING ?? join(ROOT, 'bending')
const glbs = (d) => (existsSync(d) ? readdirSync(d).filter((f) => f.endsWith('.glb')).sort().map((f) => join(d, f)) : [])
let paths = process.argv.slice(2)
if (!paths.length) paths = ['fighters', 'gear', 'packs', 'game'].flatMap((d) => glbs(join(HOME, d)))

let validator, GLTFLoader
try {
  validator = (await import('gltf-validator')).default
  ;({ GLTFLoader } = await import('three/examples/jsm/loaders/GLTFLoader.js'))
} catch (err) {
  console.error('Not checked: ' + err.message.split('\n')[0] + '. Run `npm install` in the character-forge folder first.')
  process.exit(2)
}
// Node has no pictures; the loader only has to find that they are there.
globalThis.self ??= globalThis
globalThis.ProgressEvent ??= class {}
globalThis.createImageBitmap ??= async (blob) => ({ width: 1, height: 1, size: blob.size, close() {} })

// Only a hint: files may leave the tangents of normal maps out to stay small. three.js, Blender and the others work them out themselves.
const FINE = new Set(['MESH_PRIMITIVE_GENERATED_TANGENT_SPACE'])
let failed = !paths.length
if (failed) console.error('No .glb files found in ' + HOME)
for (const path of paths) {
  const bytes = readFileSync(path)
  const report = await validator.validateBytes(new Uint8Array(bytes), { uri: basename(path), maxIssues: 500 })
  const { numErrors, numWarnings, messages } = report.issues
  const bad = [], kinds = new Map()
  for (const m of messages) if (m.severity < 2 && !FINE.has(m.code)) kinds.set(m.code, [...(kinds.get(m.code) ?? []), `${m.pointer ?? ''} ${m.message}`])
  for (const [code, all] of kinds) bad.push(`${code}${all.length > 1 ? ` (${all.length} times)` : ''}: ${all[0]}`)
  let loaded
  try {
    const glb = await new GLTFLoader().parseAsync(bytes.buffer.slice(bytes.byteOffset, bytes.byteOffset + bytes.length), '')
    let skins = 0
    glb.scene.traverse((o) => (skins += o.isSkinnedMesh ? 1 : 0))
    const names = glb.animations.map((c) => c.name)
    if (new Set(names).size !== names.length) bad.push('two clips have the same name')
    for (const c of glb.animations) if (!c.tracks.length || !c.tracks.every((t) => t.values.every(Number.isFinite))) bad.push(c.name + ' has empty or broken tracks')
    loaded = `three.js: ${skins} parts, ${names.length} clips`
  } catch (err) {
    bad.push('three.js cannot open it: ' + err.message)
  }
  const i = report.info
  console.log(`${bad.length ? 'WRONG' : 'ok   '} ${relative(HOME, path).padEnd(28)} ${(bytes.length / 1e6).toFixed(2).padStart(6)} MB  ` +
    `validator: ${numErrors} errors, ${numWarnings} warnings; ${loaded ?? 'not loaded'}; ${i.totalTriangleCount} triangles, ${i.materialCount} materials`)
  for (const line of bad) console.log('      ' + line)
  failed ||= bad.length > 0
}
process.exit(failed ? 1 : 0)
