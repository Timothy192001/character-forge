// The realistic look: skin, eyes, cloth, leather and metal that behave like the real thing under light.
//
//   const look = new RealisticLook(fighter.root)      // a character that is already loaded
//   look.refresh()                                    // after putting something new on it (gear)
//   look.update(dt)                                   // every frame: lets loose cloth ripple when it moves
//
// Everything happens while drawing. Files, meshes and textures stay as they are, so exports do not change: each character gets
// its own copies of its materials, recognised by their names (skin, eyes, hair, cloth, leather, metal, lacquer), and a material
// with any other name is left alone. Colours (skin tones, palettes) always come from the file.
import * as THREE from 'three'

export type Surface = 'skin' | 'eyes' | 'hair' | 'cloth' | 'leather' | 'trim' | 'metal' | 'lacquer'

/** Which kind of surface a material is, by its name in the files of the bending library and of Character Forge. */
export function surfaceOf(name: string): Surface | null {
  const n = name.toLowerCase()
  if (/nail/.test(n)) return null
  if (/hair|brow|lash/.test(n)) return 'hair'
  if (/eye/.test(n)) return 'eyes'
  if (/skin/.test(n)) return 'skin'
  if (/lacquer/.test(n)) return 'lacquer'
  if (/leather|sole/.test(n)) return 'leather'
  if (/trim/.test(n)) return 'trim'
  if (/metal|gold|armour|guard/.test(n)) return 'metal'
  if (/cloth|fabric|coat|under|wrap|outfit/.test(n)) return 'cloth'
  return null
}

interface Grain {
  picture: 'pores' | 'fibres' | 'brushed'
  /** Metres of surface that one tile of the grain covers. */
  tile: number
  /** Depth of the relief. */
  relief: number
  /** How much roughness goes up and down with the grain, and over larger patches. */
  rough: number
  patches: number
  /** Darker in the depth of the grain (0 to 1). */
  depth: number
}
const GRAIN: Partial<Record<Surface, Grain>> = {
  skin: { picture: 'pores', tile: 0.03, relief: 0.15, rough: 0.1, patches: 0.12, depth: 0.05 },
  cloth: { picture: 'fibres', tile: 0.035, relief: 0.2, rough: 0.12, patches: 0.1, depth: 0.3 },
  leather: { picture: 'pores', tile: 0.07, relief: 0.22, rough: 0.2, patches: 0.22, depth: 0.12 },
  trim: { picture: 'fibres', tile: 0.05, relief: 0.2, rough: 0.12, patches: 0.1, depth: 0.12 },
  metal: { picture: 'brushed', tile: 0.12, relief: 0.1, rough: 0.2, patches: 0.2, depth: 0.06 },
  lacquer: { picture: 'pores', tile: 0.12, relief: 0.05, rough: 0.08, patches: 0.1, depth: 0 },
}

// ---- grain pictures: made once, the same every time, tileable. R, G: slope; B: height; A: soft patches
const SIZE = 256
const pictures = new Map<string, THREE.DataTexture>()

function random(seed: number) {
  return () => {
    seed = (seed + 0x6d2b79f5) | 0
    let t = Math.imul(seed ^ (seed >>> 15), 1 | seed)
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296
  }
}

/** Smooth noise that repeats after SIZE pixels; nx, ny: how many bumps along each side. */
function noise(nx: number, ny: number, seed: number): (x: number, y: number) => number {
  const r = random(seed), v = Float32Array.from({ length: nx * ny }, r)
  const ease = (t: number) => t * t * (3 - 2 * t)
  return (x, y) => {
    const u = (x / SIZE) * nx, w = (y / SIZE) * ny
    const i = Math.floor(u), j = Math.floor(w), a = ease(u - i), b = ease(w - j)
    const at = (p: number, q: number) => v[(q % ny) * nx + (p % nx)]
    return (at(i, j) * (1 - a) + at(i + 1, j) * a) * (1 - b) + (at(i, j + 1) * (1 - a) + at(i + 1, j + 1) * a) * b
  }
}

function grainPicture(kind: Grain['picture']): THREE.DataTexture {
  const have = pictures.get(kind)
  if (have) return have
  const h = new Float32Array(SIZE * SIZE).fill(1)
  if (kind === 'pores') {
    // skin is a net of fine lines around small raised cells, with a pore where lines meet
    const cells = 26, r = random(7), px = Float32Array.from({ length: cells * cells * 2 }, r)
    for (let y = 0; y < SIZE; y++) for (let x = 0; x < SIZE; x++) {
      const u = (x / SIZE) * cells, w = (y / SIZE) * cells, i = Math.floor(u), j = Math.floor(w)
      let near = 9, next = 9
      for (let q = j - 1; q <= j + 1; q++) for (let p = i - 1; p <= i + 1; p++) {
        const k = (((q + cells) % cells) * cells + ((p + cells) % cells)) * 2
        const d = Math.hypot(p + px[k] - u, q + px[k + 1] - w)
        if (d < near) (next = near), (near = d)
        else if (d < next) next = d
      }
      h[y * SIZE + x] = Math.min(1, (next - near) * 2.2)
    }
  } else {
    const parts: [number, number, number][] = kind === 'fibres' ? [[110, 18, 0.3], [18, 110, 0.3], [64, 64, 0.4]] : [[4, 128, 0.6], [9, 200, 0.4]]
    parts.forEach(([nx, ny, share], s) => {
      const f = noise(nx, ny, 31 + s)
      for (let y = 0; y < SIZE; y++) for (let x = 0; x < SIZE; x++) h[y * SIZE + x] += (f(x, y) - 1) * share
    })
    for (let i = 0; i < h.length; i++) h[i] = Math.max(0, Math.min(1, h[i]))
  }
  const wide = noise(5, 5, 3), fine = noise(13, 13, 4)
  const data = new Uint8Array(SIZE * SIZE * 4)
  const at = (x: number, y: number) => h[((y + SIZE) % SIZE) * SIZE + ((x + SIZE) % SIZE)]
  const byte = (v: number) => Math.round(255 * Math.max(0, Math.min(1, v)))
  for (let y = 0; y < SIZE; y++) for (let x = 0; x < SIZE; x++) {
    const k = (y * SIZE + x) * 4
    data[k] = byte(0.5 + at(x + 1, y) - at(x - 1, y))
    data[k + 1] = byte(0.5 + at(x, y + 1) - at(x, y - 1))
    data[k + 2] = byte(at(x, y))
    data[k + 3] = byte(wide(x, y) * 0.65 + fine(x, y) * 0.35)
  }
  const t = new THREE.DataTexture(data, SIZE, SIZE)
  t.wrapS = t.wrapT = THREE.RepeatWrapping
  t.minFilter = THREE.LinearMipmapLinearFilter // from afar the grain averages out instead of glittering
  t.magFilter = THREE.LinearFilter
  t.generateMipmaps = true
  t.anisotropy = 4
  t.needsUpdate = true
  pictures.set(kind, t)
  return t
}

// ---- loose cloth
const LOOSE = /^(skirt|hem|sleeve|cuff|hood)(_|$)/
const EDGE = '_loose' // the leading underscore is how glTF marks an attribute of one's own, so an exporter may keep it

/** How far each point hangs on the cloth bones (0: goes with the body). Worked out once for each mesh. False: none does. */
function findLoose(mesh: THREE.SkinnedMesh): boolean {
  const g = mesh.geometry
  if (g.getAttribute(EDGE)) return true
  const joint = g.getAttribute('skinIndex'), weight = g.getAttribute('skinWeight')
  if (!joint || !weight) return false
  const hangs = mesh.skeleton.bones.map((b) => LOOSE.test(b.name))
  if (!hangs.includes(true)) return false
  const out = new Float32Array(joint.count)
  let most = 0
  for (let i = 0; i < joint.count; i++) {
    for (let k = 0; k < 4; k++) if (hangs[joint.getComponent(i, k)]) out[i] += weight.getComponent(i, k)
    most = Math.max(most, out[i])
  }
  if (most < 0.25) return false
  g.setAttribute(EDGE, new THREE.BufferAttribute(out, 1))
  return true
}

/** Shared by all materials of one character. */
interface Flow {
  phase: { value: number }
  /** 0: hangs still, 1: full ripple. */
  amount: { value: number }
}

// ---- the shader parts, added to three.js' own physical material
const VERTEX_HEAD = /* glsl */ `
varying vec3 vRkAt;
varying vec3 vRkFacing;
varying vec3 vRkX;
varying vec3 vRkY;
#ifdef RK_RIPPLE
attribute float ${EDGE};
uniform float rkPhase;
uniform float rkFlow;
#endif
`
// Folds run down the cloth. It only ever moves outward, so it cannot let anything below come through.
const VERTEX_NORMAL = /* glsl */ `
vRkAt = position;
vRkFacing = objectNormal;
vec3 rkMoved = vec3( 0.0 );
#ifdef RK_RIPPLE
{
	const vec3 k1 = vec3( 31.0, 17.0, 23.0 );
	const vec3 k2 = vec3( -19.0, 34.0, 29.0 );
	float a1 = dot( position, k1 ) + rkPhase;
	float a2 = dot( position, k2 ) + rkPhase * 1.37;
	float size = 0.0035 * ${EDGE} * rkFlow;
	rkMoved = objectNormal * size * ( 2.0 + sin( a1 ) + sin( a2 ) );
	vec3 slope = size * ( k1 * cos( a1 ) + k2 * cos( a2 ) );
	objectNormal = normalize( objectNormal - slope + objectNormal * dot( slope, objectNormal ) );
}
#endif
`
const VERTEX_AXES = /* glsl */ `
{
	vec3 rkX = vec3( 1.0, 0.0, 0.0 ), rkY = vec3( 0.0, 1.0, 0.0 );
	#ifdef USE_SKINNING
		rkX = ( skinMatrix * vec4( rkX, 0.0 ) ).xyz;
		rkY = ( skinMatrix * vec4( rkY, 0.0 ) ).xyz;
	#endif
	vRkX = normalMatrix * rkX;
	vRkY = normalMatrix * rkY;
}
`
const FRAGMENT_HEAD = /* glsl */ `
varying vec3 vRkAt;
varying vec3 vRkFacing;
varying vec3 vRkX;
varying vec3 vRkY;
uniform sampler2D rkGrain;
uniform float rkTile, rkRelief, rkRough, rkPatches, rkDepth;
vec3 rkSlope;
float rkHeight, rkPatch;
// The grain is laid on in the pose of the file from three sides, so it has the same size everywhere and no seams, and sticks to the moving body.
void rkLook() {
	vec3 w = pow( abs( normalize( vRkFacing ) ), vec3( 4.0 ) );
	w /= w.x + w.y + w.z;
	vec3 p = vRkAt / rkTile;
	vec4 a = texture2D( rkGrain, p.zy ), b = texture2D( rkGrain, p.xz ), c = texture2D( rkGrain, p.xy );
	vec2 sa = a.xy * 2.0 - 1.0, sb = b.xy * 2.0 - 1.0, sc = c.xy * 2.0 - 1.0;
	rkSlope = vec3( 0.0, sa.y, sa.x ) * w.x + vec3( sb.x, 0.0, sb.y ) * w.y + vec3( sc.xy, 0.0 ) * w.z;
	rkHeight = a.z * w.x + b.z * w.y + c.z * w.z;
	rkPatch = texture2D( rkGrain, vRkAt.xy * 1.9 + vRkAt.z * vec2( 1.3, 0.9 ) ).a;
}
`
const FRAGMENT_ROUGH = /* glsl */ `
rkLook();
roughnessFactor = clamp( roughnessFactor * ( 1.0 + rkRough * ( 1.0 - 2.0 * rkHeight ) + rkPatches * ( rkPatch * 2.0 - 1.0 ) ), 0.06, 1.0 );
diffuseColor.rgb *= 1.0 - rkDepth * ( 1.0 - rkHeight );
`
const FRAGMENT_NORMAL = /* glsl */ `
{
	vec3 x = normalize( vRkX ), y = normalize( vRkY );
	vec3 s = x * rkSlope.x + y * rkSlope.y + cross( x, y ) * rkSlope.z;
	normal = normalize( normal - rkRelief * ( s - normal * dot( normal, s ) ) );
}
`
// Skin: light goes in, wanders and comes out reddish a little further on. So the edge between light and shade is wide and warm, broad forms
// count more for the diffuse light than pores do, and the shine has two layers (dry skin, and a thin film of oil).
const SKIN_HEAD = /* glsl */ `
uniform vec3 rkBleed;
vec3 rkSoft;
void RE_Direct_Skin( const in IncidentLight directLight, const in vec3 geometryPosition, const in vec3 geometryNormal, const in vec3 geometryViewDir, const in vec3 geometryClearcoatNormal, const in PhysicalMaterial material, inout ReflectedLight reflectedLight ) {
	float sharp = dot( geometryNormal, directLight.direction );
	vec3 bent = mix( vec3( sharp ), vec3( dot( rkSoft, directLight.direction ) ), vec3( 0.75, 0.4, 0.25 ) );
	vec3 lit = pow( saturate( ( bent + rkBleed ) / ( 1.0 + rkBleed ) ), 1.0 + rkBleed );
	vec3 irradiance = saturate( sharp ) * directLight.color;
	#ifdef USE_SHEEN
		sheenSpecularDirect += irradiance * BRDF_Sheen( directLight.direction, geometryViewDir, geometryNormal, material.sheenColor, material.sheenRoughness );
	#endif
	irradiance *= mix( 0.25, 1.0, smoothstep( -0.7, 0.3, dot( directLight.direction, geometryViewDir ) ) ); // a rim light draws a line on skin, not a white patch
	PhysicalMaterial oil = material;
	oil.roughness = max( material.roughness * 0.62, 0.2 );
	reflectedLight.directSpecular += irradiance * mix( BRDF_GGX( directLight.direction, geometryViewDir, geometryNormal, material ), BRDF_GGX( directLight.direction, geometryViewDir, geometryNormal, oil ), 0.1 );
	reflectedLight.directDiffuse += lit * directLight.color * BRDF_Lambert( material.diffuseColor );
}
#undef RE_Direct
#define RE_Direct RE_Direct_Skin
`
// Shade in folds of skin is red, not grey.
const SKIN_SHADE = /* glsl */ `
#ifdef USE_AOMAP
	reflectedLight.indirectDiffuse *= pow( vec3( max( ambientOcclusion, 0.05 ) ), vec3( -0.22, -0.08, 0.0 ) );
	reflectedLight.directSpecular *= smoothstep( 0.15, 0.75, ambientOcclusion ); // no shine deep in the mouth or between the lids
#endif
`

const after = (code: string, chunk: string, more: string) => {
  const line = `#include <${chunk}>`
  if (!code.includes(line)) throw Error(`three.js has no ${chunk} any more: realism.ts has to be adapted`)
  return code.replace(line, line + '\n' + more)
}

/** A copy of a material with the realistic surface; colours and textures are those of the original. Null if its name says nothing. */
export function realisticMaterial(from: THREE.Material, flow?: Flow): THREE.MeshPhysicalMaterial | null {
  const kind = surfaceOf(from.name)
  if (!kind || !(from instanceof THREE.MeshStandardMaterial)) return null
  const m = new THREE.MeshPhysicalMaterial()
  if (from instanceof THREE.MeshPhysicalMaterial) m.copy(from)
  else {
    THREE.MeshStandardMaterial.prototype.copy.call(m, from)
    m.defines = { STANDARD: '', PHYSICAL: '' } // copy() of the simpler material sets only the first
  }
  for (const t of [m.map, m.normalMap, m.roughnessMap]) if (t && t.anisotropy < 8) (t.anisotropy = 8), t.source.data && (t.needsUpdate = true)

  if (kind === 'eyes') {
    // wet and clear: a smooth cornea that mirrors the lamps over a dull eyeball; the painted white is darker than a real one
    m.clearcoat = 1
    m.clearcoatRoughness = 0.02
    m.roughness = Math.max(m.roughness, 0.5)
    m.color.multiplyScalar(1.45)
    m.envMapIntensity = 1.25
  }
  if (kind === 'skin') m.roughness *= 1.12
  if (kind === 'hair') m.envMapIntensity = 0.75
  if (kind === 'cloth') {
    // the fuzz of the threads catches light along the edges, in a paler tone of the cloth's own colour
    const pale = m.color.clone()
    pale.multiplyScalar(1 / Math.max(pale.r, pale.g, pale.b, 1e-3)).lerp(new THREE.Color(1, 1, 1), 0.25)
    m.sheen = 1
    m.sheenColor.lerp(pale.multiplyScalar(0.11), 0.6)
    m.sheenRoughness = 0.42
    m.normalScale.multiplyScalar(1.35)
  }
  if (kind === 'leather') {
    // waxed: a weak, broad second shine on top of the grain
    if (!m.clearcoat) (m.clearcoat = 0.16), (m.clearcoatRoughness = 0.42)
    m.normalScale.multiplyScalar(1.3)
  }
  if (kind === 'metal') {
    m.normalScale.multiplyScalar(1.2)
    if (m.normalMap && m.metalness > 0.5) m.anisotropy = 0.4 // brushed and hammered: highlights stretch across the strokes
    m.envMapIntensity = 1.15
  }

  const grain = GRAIN[kind]
  if (!grain) return m
  const ripple = !!flow && (kind === 'cloth' || kind === 'trim')
  if (ripple) m.defines!.RK_RIPPLE = ''
  const uniforms: Record<string, THREE.IUniform> = {
    rkGrain: { value: grainPicture(grain.picture) },
    rkTile: { value: grain.tile },
    rkRelief: { value: grain.relief },
    rkRough: { value: grain.rough },
    rkPatches: { value: grain.patches },
    rkDepth: { value: grain.depth },
  }
  if (kind === 'skin') uniforms.rkBleed = { value: new THREE.Vector3(0.16, 0.07, 0.04) }
  if (ripple) (uniforms.rkPhase = flow.phase), (uniforms.rkFlow = flow.amount)
  // a material that has shader parts already (another skin tone, bending/game/looks.ts) keeps them: its own come first
  const own = Object.hasOwn(from, 'onBeforeCompile') ? from : null
  m.customProgramCacheKey = () => (kind === 'skin' ? 'forge-skin' : 'forge-grain') + (own ? own.customProgramCacheKey() : '')
  m.onBeforeCompile = (shader, renderer) => {
    own?.onBeforeCompile(shader, renderer)
    Object.assign(shader.uniforms, uniforms)
    let v = VERTEX_HEAD + shader.vertexShader
    v = after(v, 'beginnormal_vertex', VERTEX_NORMAL)
    v = after(v, 'skinnormal_vertex', VERTEX_AXES)
    v = after(v, 'begin_vertex', 'transformed += rkMoved;')
    let f = after(shader.fragmentShader, 'common', FRAGMENT_HEAD)
    f = after(f, 'roughnessmap_fragment', FRAGMENT_ROUGH + (kind === 'skin' ? 'roughnessFactor = max( roughnessFactor, 0.42 );' : '')) // lips are moist, not glass
    f = after(f, 'normal_fragment_maps', FRAGMENT_NORMAL + (kind === 'skin' ? 'rkSoft = nonPerturbedNormal;' : ''))
    if (kind === 'skin') {
      f = after(f, 'lights_physical_pars_fragment', SKIN_HEAD)
      f = after(f, 'aomap_fragment', SKIN_SHADE)
    }
    shader.vertexShader = v
    shader.fragmentShader = f
  }
  return m
}

const PROBES = ['pelvis', 'Head', 'calf_l', 'calf_r', 'hand_l', 'hand_r']
const _p = new THREE.Vector3()

/** The realistic look of one character. */
export class RealisticLook {
  private root: THREE.Object3D
  private made = new Map<THREE.Material, THREE.Material>()
  private mine = new Set<THREE.Material>()
  private flow: Flow = { phase: { value: 0 }, amount: { value: 0 } }
  private probes: { bone: THREE.Object3D; last: THREE.Vector3 }[] = []
  private started = false

  constructor(root: THREE.Object3D) {
    this.root = root
    for (const name of PROBES) {
      const bone = root.getObjectByName(name)
      if (bone) this.probes.push({ bone, last: new THREE.Vector3() })
    }
    this.refresh()
  }

  /** Dress whatever is on the character now and was not before. */
  refresh(): void {
    this.root.traverse((o) => {
      const mesh = o as THREE.SkinnedMesh
      if (!mesh.isMesh) return
      const loose = !!mesh.isSkinnedMesh && findLoose(mesh)
      const swap = (from: THREE.Material) => {
        if (this.mine.has(from)) return from
        // a mesh without loose cloth must not ask for the attribute, so the two never share a material
        const flow = loose ? this.flow : undefined
        const kept = loose ? this.made : this.plain
        let m = kept.get(from)
        if (!m) {
          m = realisticMaterial(from, flow) ?? from
          kept.set(from, m)
          if (m !== from) this.mine.add(m)
        }
        return m
      }
      mesh.material = Array.isArray(mesh.material) ? mesh.material.map(swap) : swap(mesh.material)
    })
  }
  private plain = new Map<THREE.Material, THREE.Material>()

  /** How strongly loose cloth ripples now, 0 to 1. */
  get ripple(): number {
    return this.flow.amount.value
  }

  /** After the pose of the frame. Cloth ripples while the body moves and calms down when it stops; a pause (dt 0) freezes it. */
  update(dt: number): void {
    if (dt <= 0 || !this.probes.length) return
    let fastest = 0
    for (const p of this.probes) {
      p.bone.getWorldPosition(_p)
      const way = _p.distanceTo(p.last)
      if (this.started && way < 1.5) fastest = Math.max(fastest, way / dt) // further than that in one frame: it was put somewhere else
      p.last.copy(_p)
    }
    this.started = true
    const goal = THREE.MathUtils.smoothstep(fastest, 0.6, 6)
    const a = this.flow.amount
    a.value += (goal - a.value) * (1 - Math.exp(-dt / (goal > a.value ? 0.12 : 0.5)))
    this.flow.phase.value = (this.flow.phase.value - dt * (4 + 9 * a.value)) % (Math.PI * 200)
  }

  /** Free the copies when the character leaves for good. Textures belong to the files and stay. */
  dispose(): void {
    for (const m of this.mine) m.dispose()
  }
}
