// Checks the editor's live preview against real builds (node; needs characters built).
//   node --experimental-transform-types editor/test/editor.test.ts [dir with fire_samurai.glb + test.glb + test.json]
import assert from 'node:assert/strict'
import { readGlb, accessor } from './glb.ts'
import { reshape, SHAPE_SKIP, type Build } from '../shape.ts'
import { recolour, hexToRgb } from '../paint.ts'

const dir = process.argv[2] ?? 'characters'
const fire = readGlb(`${dir}/fire_samurai.glb`)
const test = readGlb(`${dir}/test.glb`)
const tRecipe = JSON.parse((await import('node:fs')).readFileSync(`${dir}/test.json`, 'utf8')).recipe
const one: Build = { arms: 1, shoulders: 1, chest: 1, legs: 1, neck: 1, waist: 1 }
const to: Build = { ...one, ...tRecipe.build }

const joints = fire.json.skins[0].joints as number[]
const names = joints.map((j) => fire.json.nodes[j].name as string)
const ibm = accessor(fire, fire.json.skins[0].inverseBindMatrices) as Float32Array
// bind position of each joint = translation of inverse(IBM): for a rigid matrix, -R^T t
const bind = new Float32Array(names.length * 3)
for (let j = 0; j < names.length; j++) {
  const m = ibm.subarray(j * 16, j * 16 + 16) // column-major
  const t = [m[12], m[13], m[14]]
  // inverse of [R|t] with uniform scale s: p = -R^-1 t ; R^-1 = R^T / s^2
  const s2 = m[0] * m[0] + m[1] * m[1] + m[2] * m[2]
  for (let r = 0; r < 3; r++) bind[j * 3 + r] = -(m[r * 4] * t[0] + m[r * 4 + 1] * t[1] + m[r * 4 + 2] * t[2]) / s2
}
assert.ok(Math.abs(bind[names.indexOf('pelvis') * 3 + 1] - 0.93) < 0.03, 'pelvis bind height')

// muscle / waist preview vs the real build, part by part
const mats = (g: any) => g.json.meshes[0].primitives.map((p: any) => g.json.materials[p.material]?.name ?? '')
const fm = mats(fire), tm = mats(test)
const report: string[] = []
let worst = 0
for (let i = 0; i < fm.length; i++) {
  const name = fm[i]
  if (SHAPE_SKIP.has(name)) continue
  const ti = tm.indexOf(name)
  const fp = fire.json.meshes[0].primitives[i], tp = test.json.meshes[0].primitives[ti]
  const A = accessor(fire, fp.attributes.POSITION) as Float32Array
  const B = accessor(test, tp.attributes.POSITION) as Float32Array
  if (A.length !== B.length) { report.push(`${name}: different vertex count (rebuilt shape), skipped`); continue }
  const out = new Float32Array(A.length)
  reshape({ base: A, out, joints: accessor(fire, fp.attributes.JOINTS_0), weights: accessor(fire, fp.attributes.WEIGHTS_0) }, names, bind, one, to)
  let errPrev = 0, errNone = 0, max = 0
  for (let v = 0; v < A.length; v += 3) {
    const e = Math.hypot(out[v] - B[v], out[v + 1] - B[v + 1], out[v + 2] - B[v + 2])
    errPrev += e; max = Math.max(max, e)
    errNone += Math.hypot(A[v] - B[v], A[v + 1] - B[v + 1], A[v + 2] - B[v + 2])
  }
  const n = A.length / 3
  report.push(`${name.padEnd(22)} preview off by ${(errPrev / n * 1000).toFixed(1)} mm avg (max ${(max * 1000).toFixed(0)}), unchanged model off by ${(errNone / n * 1000).toFixed(1)} mm`)
  if (!name.includes('torso') && !name.includes('face')) worst = Math.max(worst, errPrev / n / Math.max(1e-6, errNone / n))
}
console.log(report.join('\n'))
assert.ok(worst < 0.25, `limb preview should match the build closely (worst ratio ${worst.toFixed(2)})`)

// colour preview: plate pixels move toward the new colour, dark chips stay
{
  const px = new Uint8ClampedArray([112, 14, 18, 255, 168, 124, 60, 255, 10, 8, 8, 255, 90, 11, 15, 255])
  const out = recolour(px, 'lacquer', hexToRgb('#700e12'), hexToRgb('#16305e'), hexToRgb('#a87c3c'), hexToRgb('#a9b2bc'))!
  assert.ok(out[2] > out[0], 'red plate became blue')
  assert.ok(Math.abs(out[4] - out[6]) < 40, 'gold trim became silver')
  assert.deepEqual([out[8], out[9], out[10]], [10, 8, 8], 'dark chip unchanged')
  assert.ok(out[14] > out[12] && out[14] < out[2], 'darker plate pixel stays darker')
  assert.equal(recolour(px, 'cloth', [1, 2, 3], [1, 2, 3]), null, 'no change, no work')
}
console.log('editor preview tests: all passed')
