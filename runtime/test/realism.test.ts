// The realistic look without a screen: names, colours and textures kept, loose cloth found and moved, exports untouched, shader seams in place.
import assert from 'node:assert/strict'
import * as T from 'three'
import { RealisticLook, realisticMaterial, surfaceOf } from '../src/realism.ts'
import { CharacterLights } from '../src/studio.ts'

for (const [name, kind] of Object.entries({
  skin: 'skin', eyes: 'eyes', hair: 'hair', coat: 'cloth', under: 'cloth', wrap: 'cloth', leather: 'leather', trim: 'trim', metal: 'metal', armour: 'metal', guard: 'metal',
  fire_face_skin: 'skin', fire_hand_nail: null, fire_torso_lacquer: 'lacquer', fire_gauntlet_gold: 'metal', fire_leg_sole: 'leather', fire_brows: 'hair', mh_skin: 'skin', mh_outfit: 'cloth', '': null, stone: null,
})) assert.equal(surfaceOf(name), kind, name)

/** A strip of cloth: the upper half goes with the body, the lower half hangs on a cloth bone. */
function strip(material: T.Material, cloth = 'skirt_front_l') {
  const g = new T.PlaneGeometry(1, 1, 1, 2), n = g.getAttribute('position').count
  const joints = new Uint16Array(n * 4), weights = new Float32Array(n * 4)
  for (let i = 0; i < n; i++) (joints[i * 4] = i < n / 2 ? 0 : 1), (weights[i * 4] = 1)
  g.setAttribute('skinIndex', new T.BufferAttribute(joints, 4)).setAttribute('skinWeight', new T.BufferAttribute(weights, 4))
  const pelvis = new T.Bone(), skirt = new T.Bone(), root = new T.Group(), mesh = new T.SkinnedMesh(g, material)
  pelvis.name = 'pelvis'
  skirt.name = cloth
  pelvis.add(skirt)
  root.add(pelvis, mesh)
  mesh.bind(new T.Skeleton([pelvis, skirt]))
  return { root, mesh, pelvis }
}

const coat = new T.MeshPhysicalMaterial({ name: 'coat', color: 0x803020, map: new T.Texture() })
const before = JSON.stringify([coat.color, coat.sheen, coat.roughness, coat.sheenColor, coat.normalScale])
const a = strip(coat), look = new RealisticLook(a.root), dressed = a.mesh.material as T.MeshPhysicalMaterial
assert.notEqual(dressed, coat)
assert.equal(JSON.stringify([coat.color, coat.sheen, coat.roughness, coat.sheenColor, coat.normalScale]), before, 'the material of the file changed')
assert.equal(dressed.map, coat.map)
assert.ok(dressed.color.equals(coat.color), 'cloth changed its colour')
assert.deepEqual([...a.mesh.geometry.getAttribute('_loose').array], [0, 0, 0, 1, 1, 1])
look.refresh()
assert.equal(a.mesh.material, dressed, 'dressed twice')
// skin tones are the file's business
const skin = new T.MeshStandardMaterial({ name: 'skin', color: 0xaa7755 })
assert.ok(realisticMaterial(skin)!.color.equals(skin.color))
assert.equal(realisticMaterial(new T.MeshStandardMaterial({ name: 'rock' })), null)
// no cloth bones: no ripple, and no attribute that the shader would miss
const b = strip(coat, 'spine_01')
new RealisticLook(b.root)
assert.equal(b.mesh.geometry.getAttribute('_loose'), undefined)
assert.ok(!('RK_RIPPLE' in (b.mesh.material as T.MeshPhysicalMaterial).defines!))

const run = (speed: number, seconds: number) => {
  for (let t = 0; t < seconds; t += 1 / 60) (a.pelvis.position.x += speed / 60), look.update(1 / 60)
}
run(0, 0.5)
assert.equal(look.ripple, 0, 'cloth moves on a body that stands still')
run(6, 1)
assert.ok(look.ripple > 0.9, `running: ${look.ripple}`)
const held = look.ripple
look.update(0)
assert.equal(look.ripple, held, 'a pause changes the cloth')
run(0, 4)
assert.ok(look.ripple < 0.01, `still moving after 4 s: ${look.ripple}`)
a.pelvis.position.x += 50
look.update(1 / 60)
assert.ok(look.ripple < 0.01, 'a jump to another place counts as speed')

// every place where the shader is extended exists in this version of three.js
const shader = { uniforms: {}, vertexShader: T.ShaderLib.physical.vertexShader, fragmentShader: T.ShaderLib.physical.fragmentShader }
for (const name of ['skin', 'coat', 'metal']) {
  const s = { ...shader, uniforms: {} as Record<string, unknown> }
  realisticMaterial(new T.MeshPhysicalMaterial({ name }))!.onBeforeCompile(s as any, null as any)
  assert.ok(s.uniforms.rkGrain && s.fragmentShader.includes('rkLook();') && s.vertexShader.includes('rkMoved'))
}

// a material that brings its own shader parts (another skin tone, bending/game/looks.ts) keeps them, and never shares a program with a plain one
const toned = new T.MeshPhysicalMaterial({ name: 'skin' })
toned.onBeforeCompile = (s) => void ((s.uniforms.lookTone = { value: 1 }), (s.fragmentShader = s.fragmentShader.replace('#include <map_fragment>', '#include <map_fragment>\n// toned')))
toned.customProgramCacheKey = () => 'forge-look'
const both = { ...shader, uniforms: {} as Record<string, unknown> }, plain = realisticMaterial(new T.MeshPhysicalMaterial({ name: 'skin' }))!
realisticMaterial(toned)!.onBeforeCompile(both as any, null as any)
assert.ok(both.uniforms.lookTone && both.uniforms.rkGrain && both.fragmentShader.includes('// toned') && both.fragmentShader.includes('rkLook();'))
assert.notEqual(realisticMaterial(toned)!.customProgramCacheKey(), plain.customProgramCacheKey())

// lights: rims stay behind the character as the camera sees it, also from straight above
const lights = Object.create(CharacterLights.prototype) as any
for (const l of ['key', 'fill', 'rim', 'kick']) lights[l] = new T.DirectionalLight()
Object.assign(lights, { from: new T.Vector3(3, 3.6, 3), fillPower: 1 })
const camera = new T.PerspectiveCamera(), target = new T.Vector3(1, 1, 2), away = new T.Vector3(), to = new T.Vector3()
for (const p of [[0, 1, 5], [0, 0.4, -5], [4, 1, 0], [-3, 2, -3], [0, 5, 0]]) {
  camera.position.fromArray(p).add(target)
  camera.lookAt(target)
  camera.updateMatrixWorld()
  lights.follow(target, camera)
  camera.getWorldDirection(away)
  if (p[0] || p[2]) for (const l of [lights.rim, lights.kick]) assert.ok(to.subVectors(l.position, target).dot(away) > 0, 'rim light in front')
  for (const l of [lights.key, lights.fill, lights.rim, lights.kick]) assert.ok(Number.isFinite(l.position.lengthSq()))
}
console.log('realism: all fine')
