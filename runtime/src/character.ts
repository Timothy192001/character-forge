// Load a Character Forge character into a three.js scene.
//
//   const hero = await loadCharacter('./characters/fire_samurai.json')
//   scene.add(hero.root)
//
// Files are cached, so loading the same character twice (a squad of soldiers) downloads it once;
// every copy gets its own skeleton and materials.
import * as THREE from 'three'
import { GLTFLoader } from 'three/addons/loaders/GLTFLoader.js'
import { clone as cloneSkinned } from 'three/addons/utils/SkeletonUtils.js'
import { MeshoptDecoder } from 'three/addons/libs/meshopt_decoder.module.js'
import { CharacterAnimator, attachKatana } from './animator.ts'
import { realisticMaterial } from './realism.ts'
import type { CharacterMeta } from './types.ts'

/** Height every Forge model is built at (metres); meta.height scales from this. */
export const BUILT_HEIGHT = 1.85

export interface Character {
  /** Put this in your scene and move / turn it (CharacterController does that for you). */
  root: THREE.Group
  /** The skinned model inside root (scaled to the character's height). */
  model: THREE.Group
  animator: CharacterAnimator
  meta: CharacterMeta
  /** The body's material, for hit flashes (set .emissive). */
  material: THREE.MeshStandardMaterial | null
  /** The drawn katana in the right hand (shown only while fighting). */
  sword: THREE.Object3D | null
  /** Full and simplified meshes (the simplified ones only if loaded with { lod: true }). */
  detail: { high: THREE.SkinnedMesh[]; low: THREE.SkinnedMesh[]; level: 'high' | 'low' }
}

/** Show the full or the simplified meshes (both are driven by the same skeleton). */
export function setDetail(c: Character, level: 'high' | 'low'): void {
  if (!c.detail.low.length) level = 'high'
  if (c.detail.level === level) return
  c.detail.level = level
  for (const m of c.detail.high) m.visible = level === 'high'
  for (const m of c.detail.low) m.visible = level === 'low'
}

/** Pick the detail level from the distance to the camera (switch at `far` metres, with a little slack). */
export function updateDetail(c: Character, camera: THREE.Camera, far = 22): void {
  if (!c.detail.low.length) return
  const d = c.root.getWorldPosition(_p).distanceTo(camera.getWorldPosition(_q))
  if (c.detail.level === 'high' && d > far * 1.08) setDetail(c, 'low')
  else if (c.detail.level === 'low' && d < far * 0.92) setDetail(c, 'high')
}
const _p = new THREE.Vector3()
const _q = new THREE.Vector3()

const loader = new GLTFLoader()
loader.setMeshoptDecoder(MeshoptDecoder) // Forge models and animations are meshopt-compressed
const fittedClips = new Map<string, THREE.AnimationClip[]>()

/**
 * Animations for a MakeHuman-rigged character: its bones keep their own lengths, so only the
 * rotations are played, plus the hip (and root) movement scaled to the body.
 */
function fitClips(clips: THREE.AnimationClip[], hipScale: number): THREE.AnimationClip[] {
  const key = `${clips.length}:${hipScale}`
  const hit = fittedClips.get(key)
  if (hit) return hit
  const out = clips.map((c) => {
    const k = c.clone()
    k.tracks = k.tracks.filter((t) => !t.name.endsWith('.position') || /^(pelvis|root)\./.test(t.name))
    for (const t of k.tracks) {
      if (!t.name.endsWith('.position')) continue
      const v = t.values // clone() copied the arrays, so this only changes our copy
      for (let i = 0; i < v.length; i++) v[i] *= hipScale
    }
    return k
  })
  fittedClips.set(key, out)
  return out
}
const gltfCache = new Map<string, Promise<{ scene: THREE.Group; animations: THREE.AnimationClip[] }>>()
const metaCache = new Map<string, Promise<CharacterMeta>>()

function loadGltf(url: string) {
  let p = gltfCache.get(url)
  if (!p) {
    p = loader.loadAsync(url).then((g) => ({ scene: g.scene as THREE.Group, animations: g.animations }))
    gltfCache.set(url, p)
  }
  return p
}

function loadMeta(url: string): Promise<CharacterMeta> {
  let p = metaCache.get(url)
  if (!p) {
    p = fetch(url, { cache: 'no-store' }).then((r) => {
      if (!r.ok) throw new Error(`Character file not found: ${url}`)
      return r.json() as Promise<CharacterMeta>
    })
    metaCache.set(url, p)
  }
  return p
}

/**
 * Load a character from its JSON file (written by Character Forge next to the .glb).
 * plain: the materials exactly as in the file, without the realistic look (see realism.ts).
 * reload: fetch the files again even if loaded before (after rebuilding the character).
 */
export async function loadCharacter(metaUrl: string, opts: { reload?: boolean; lod?: boolean; plain?: boolean } = {}): Promise<Character> {
  if (opts.reload) metaCache.delete(metaUrl)
  const meta = await loadMeta(metaUrl)
  const base = new URL(metaUrl, document.baseURI)
  let modelUrl = new URL(meta.model, base).href
  if (opts.reload) modelUrl += `?v=${Date.now()}`
  const [model, anims] = await Promise.all([
    loadGltf(modelUrl),
    loadGltf(new URL(meta.animations, base).href),
  ])
  const dress = (m: THREE.Material) => ((!opts.plain && realisticMaterial(m)) || m.clone()) as THREE.MeshStandardMaterial
  const inner = cloneSkinned(model.scene) as THREE.Group
  inner.scale.setScalar((meta.height || BUILT_HEIGHT) / (meta.builtHeight || BUILT_HEIGHT))
  let material: THREE.MeshStandardMaterial | null = null
  let biggest = -1
  inner.traverse((o: THREE.Object3D) => {
    const m = o as THREE.SkinnedMesh
    if (!m.isSkinnedMesh) return
    m.castShadow = true
    m.receiveShadow = true
    // Skinned bounds don't follow the animation; keep the character from popping out at screen edges.
    m.frustumCulled = false
    // Own material per copy, so a hit flash only touches this one.
    const own = dress(Array.isArray(m.material) ? m.material[0] : m.material)
    m.material = own
    const verts = m.geometry.getAttribute('position').count
    if (verts > biggest && !own.name.includes('hair')) {
      biggest = verts
      material = own
    }
  })
  const high: THREE.SkinnedMesh[] = []
  inner.traverse((o) => { if ((o as THREE.SkinnedMesh).isSkinnedMesh) high.push(o as THREE.SkinnedMesh) })
  // far-away version: its meshes are bound to this character's own skeleton, hidden until needed
  const low: THREE.SkinnedMesh[] = []
  if (opts.lod && meta.lod && high.length) {
    let lodUrl = new URL(meta.lod, base).href
    if (opts.reload) lodUrl += `?v=${Date.now()}`
    const lg = await loadGltf(lodUrl).catch(() => null)
    const skeleton = high[0].skeleton
    lg?.scene.traverse((o) => {
      const s = o as THREE.SkinnedMesh
      if (!s.isSkinnedMesh) return
      const m = new THREE.SkinnedMesh(s.geometry, dress(s.material as THREE.Material))
      m.name = s.name + '_lod'
      m.castShadow = true
      m.frustumCulled = false
      m.visible = false
      high[0].parent!.add(m)
      m.bind(skeleton, high[0].bindMatrix)
      low.push(m)
    })
  }
  const root = new THREE.Group()
  root.name = meta.id
  root.add(inner)
  const sword = attachKatana(inner)
  const clips = meta.rig === 'makehuman' ? fitClips(anims.animations, meta.hipScale ?? 1) : anims.animations
  const animator = new CharacterAnimator(inner, clips, meta.fightingStyle)
  animator.sword = sword
  return { root, model: inner, animator, meta, material, sword, detail: { high, low, level: 'high' } }
}
