// Body-shape changes (editor preview and runtime variety): the same muscle maths as builder/physique.py (and the waist from
// builder/torso.py), applied to an already-built model so sliders respond instantly.
//
// A built model already carries its recipe's muscle. To show a new setting we scale each vertex's
// distance from its bone by (new factor / built factor), blended by the vertex's skin weights, the
// way physique.py did. Pure maths (no three.js), so it can be tested in node.

export interface Build {
  arms: number
  shoulders: number
  chest: number
  legs: number
  neck: number
  waist: number
}

type V3 = [number, number, number]

// builder/physique.py, at multiplier 1
const SPINE: Record<string, V3> = {
  pelvis: [0.97, 0.94, 1.0],
  spine_01: [0.95, 0.9, 0.98],
  spine_02: [1.06, 1.02, 1.08],
  spine_03: [1.15, 1.17, 1.15],
  neck_01: [1.32, 1.22, 1.32],
}
const SPINE_CHILD: Record<string, string> = { pelvis: 'spine_01', spine_01: 'spine_02', spine_02: 'spine_03', spine_03: 'neck_01', neck_01: 'Head' }
const LIMB: Record<string, [string, number, number, number, number]> = {
  clavicle: ['upperarm', 1.2, 1.24, 1.3, 0.4],
  upperarm: ['lowerarm', 1.42, 1.58, 1.2, 0.35],
  lowerarm: ['hand', 1.28, 1.36, 1.05, 0.45],
  thigh: ['calf', 1.22, 1.34, 1.1, 0.25],
  calf: ['foot', 1.14, 1.3, 1.0, 0.35],
}
/** Parts physique.py leaves alone. */
export const SHAPE_SKIP = new Set(['', 'fire_hand_skin', 'fire_hand_nail', 'fire_brows', 'fire_eyes', 'fire_hair', 'fire_hair_strands'])

const k = (f: number, m: number) => 1 + (f - 1) * m
function smooth(e0: number, e1: number, x: number): number {
  const t = Math.min(1, Math.max(0, (x - e0) / (e1 - e0)))
  return t * t * (3 - 2 * t)
}
function profile(t: number, e0: number, mid: number, e1: number): number {
  t = Math.min(1, Math.max(0, t))
  const s = Math.sin(Math.PI * t)
  return t < 0.5 ? e0 + (mid - e0) * s : e1 + (mid - e1) * s
}
function spineMul(bone: string, b: Build): number {
  return bone === 'neck_01' ? b.neck : bone === 'spine_02' || bone === 'spine_03' ? b.chest : 1
}
function limbMul(bone: string, b: Build): number {
  return bone === 'clavicle' ? b.shoulders : bone === 'upperarm' || bone === 'lowerarm' ? b.arms : b.legs
}

/** A skinned part: bind-pose positions plus 4 joints / weights per vertex. */
export interface ShapePart {
  base: Float32Array // positions as built (never changed)
  out: Float32Array // positions to show (written here)
  joints: ArrayLike<number>
  weights: ArrayLike<number>
}

/**
 * Write part.out = part.base reshaped from the build the model was made with (`from`) to `to`.
 * boneNames[j] / bindPos[j] (3 numbers) for every joint index j.
 */
export function reshape(part: ShapePart, boneNames: string[], bindPos: Float32Array, from: Build, to: Build): void {
  const { base, out, joints, weights } = part
  const n = base.length / 3
  const nameOf = new Map(boneNames.map((nm, i) => [nm, i]))
  const bp = (i: number): V3 => [bindPos[i * 3], bindPos[i * 3 + 1], bindPos[i * 3 + 2]]
  // per joint: what kind of bone, its segment, and old / new factor tables
  type Info = { kind: 0 | 1 | 2; a: V3; ab: V3; L2: number; side: number; fromF: V3; toF: V3; inner: number; neck: boolean; s3: boolean }
  const info: (Info | null)[] = boneNames.map((nm, j) => {
    const side = nm.endsWith('_l') ? 1 : nm.endsWith('_r') ? -1 : 0
    const baseName = side ? nm.slice(0, -2) : nm
    const a = bp(j)
    if (SPINE[baseName]) {
      const c = nameOf.get(SPINE_CHILD[baseName])
      if (c === undefined) return null
      const b2 = bp(c)
      const ab: V3 = [b2[0] - a[0], b2[1] - a[1], b2[2] - a[2]]
      const m0 = spineMul(baseName, from), m1 = spineMul(baseName, to)
      return { kind: 1, a, ab, L2: ab[0] ** 2 + ab[1] ** 2 + ab[2] ** 2, side, inner: 0, neck: baseName === 'neck_01', s3: baseName === 'spine_03',
        fromF: SPINE[baseName].map((f) => k(f, m0)) as V3, toF: SPINE[baseName].map((f) => k(f, m1)) as V3 }
    }
    if (LIMB[baseName]) {
      const [child, e0, mid, e1, inner] = LIMB[baseName]
      const c = nameOf.get(child + (side > 0 ? '_l' : '_r'))
      if (c === undefined) return null
      const b2 = bp(c)
      const ab: V3 = [b2[0] - a[0], b2[1] - a[1], b2[2] - a[2]]
      const m0 = limbMul(baseName, from), m1 = limbMul(baseName, to)
      return { kind: 2, a, ab, L2: ab[0] ** 2 + ab[1] ** 2 + ab[2] ** 2, side, inner, neck: false, s3: false,
        fromF: [k(e0, m0), k(mid, m0), k(e1, m0)], toF: [k(e0, m1), k(mid, m1), k(e1, m1)] }
    }
    return null
  })
  const waistBones = new Set(['pelvis', 'spine_01', 'spine_02'].map((nm) => nameOf.get(nm)).filter((v) => v !== undefined))
  const wr = to.waist / (from.waist || 1)
  for (let v = 0; v < n; v++) {
    const px = base[v * 3], py = base[v * 3 + 1], pz = base[v * 3 + 2]
    let sx = 0, sy = 0, sz = 0, ws = 0, waistW = 0
    for (let c = 0; c < 4; c++) {
      const w = weights[v * 4 + c]
      if (w <= 0) continue
      const j = joints[v * 4 + c]
      ws += w
      if (waistBones.has(j)) waistW += w
      const I = info[j]
      if (!I) { sx += w * px; sy += w * py; sz += w * pz; continue }
      const dx = px - I.a[0], dy = py - I.a[1], dz = pz - I.a[2]
      const t = Math.min(1, Math.max(0, (dx * I.ab[0] + dy * I.ab[1] + dz * I.ab[2]) / I.L2))
      const cx = I.a[0] + t * I.ab[0], cy = I.a[1] + t * I.ab[1], cz = I.a[2] + t * I.ab[2]
      let rx = px - cx, ry = py - cy, rz = pz - cz
      if (I.kind === 1) {
        // spine / neck: x by width, z by front or back depth, faded near the neck hole / jaw
        const fade = I.neck ? 1 - smooth(1.545, 1.565, py) : I.s3 ? 1 - 0.5 * smooth(1.45, 1.5, py) : 1
        const fx0 = 1 + (I.fromF[0] - 1) * fade, fx1 = 1 + (I.toF[0] - 1) * fade
        const zi = rz > 0 ? 1 : 2
        const fz0 = 1 + (I.fromF[zi] - 1) * fade, fz1 = 1 + (I.toF[zi] - 1) * fade
        rx *= fx1 / fx0
        rz *= fz1 / fz0
      } else {
        // limb: grow away from the bone, less on the side facing the body
        const L = Math.sqrt(I.L2)
        const ax = I.ab[0] / L, ay = I.ab[1] / L, az = I.ab[2] / L
        const al = rx * ax + ry * ay + rz * az
        const qx = rx - al * ax, qy = ry - al * ay, qz = rz - al * az
        const qn = Math.hypot(qx, qy, qz) + 1e-9
        const toward = Math.min(1, Math.max(0, -(qx * I.side) / qn))
        const adj = (f: number) => 1 + (f - 1) * (1 - (1 - I.inner) * toward)
        const f0 = adj(profile(t, I.fromF[0], I.fromF[1], I.fromF[2]))
        const f1 = adj(profile(t, I.toF[0], I.toF[1], I.toF[2]))
        const r = f1 / f0
        rx = al * ax + qx * r
        ry = al * ay + qy * r
        rz = al * az + qz * r
      }
      sx += w * (cx + rx); sy += w * (cy + ry); sz += w * (cz + rz)
    }
    if (ws <= 0) { out[v * 3] = px; out[v * 3 + 1] = py; out[v * 3 + 2] = pz; continue }
    sx /= ws; sy /= ws; sz /= ws
    // waist (torso.py): narrower / wider around the spine below the chest
    if (wr !== 1 && waistW > 0) {
      const kk = (waistW / ws) * (1 - smooth(1.2, 1.3, py))
      const f = 1 + (wr - 1) * kk
      sx *= f
      sz = 0.01 + (sz - 0.01) * f
    }
    out[v * 3] = sx; out[v * 3 + 1] = sy; out[v * 3 + 2] = sz
  }
}
