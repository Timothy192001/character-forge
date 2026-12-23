// Skin tones and hair for the fighters of the bending library: what `Bender.look()` does to the materials.
//
// A fighter's file holds one skin picture. Its colours were laid down in layers that multiply, so another tone is one multiplication for the
// skin itself, another one for lips, palms and nails, and a third for the painted hairs (brows, stubble, scalp). Two small pictures per fighter
// (bending/skins/) say where which layer lies. All of it happens in the skin's shader: no second fighter, no second set of large pictures.
import * as T from 'three'

/** Red, green, blue as in a colour picker, 0 to 255. */
export type Rgb = [number, number, number]
export type SkinTone = 'fair' | 'beige' | 'olive' | 'golden' | 'brown' | 'ebony'
export type HairStyle = 'shaved' | 'buzz' | 'crop' | 'topknot' | 'swept' | 'braids' | 'locs' | 'ponytail'
export type HairColour = 'black' | 'espresso' | 'chestnut' | 'auburn' | 'copper' | 'blond' | 'ash' | 'white'
export type SkinColours = { tone: Rgb; palm: Rgb; lips: Rgb; nails: Rgb }
/** What to change about a fighter. Whatever is left out stays as the fighter was made. Own colours are fine too. */
export type Look = { skin?: SkinTone | SkinColours; hair?: HairStyle; hairColour?: HairColour | Rgb }

export type SkinTable = {
  tones: Record<SkinTone, SkinColours & { name: string }>
  /** What each fighter's own picture was painted with, and where the scalp fades out: heights in the file's rest pose. */
  of: Record<string, SkinColours & { ink: Rgb; hair: Rgb; fade: [number, number]; masks: { ink: string; zones: string } }>
}
export type HairTable = {
  /** scalp: how much of the scalp is painted with short hair; fade: less of it toward neck and ears. */
  styles: Record<HairStyle, { name: string; scalp: number; fade: boolean }>
  colours: Record<HairColour, { name: string; rgb: Rgb }>
  /** The colour in which the hair picture of the files is painted. */
  picture: Rgb
  files: Record<string, string>
}
export type Masks = { ink: T.Texture; zones: T.Texture }

const linear = (c: Rgb) => new T.Color().setRGB(c[0] / 255, c[1] / 255, c[2] / 255, T.SRGBColorSpace)
const logOf = (c: T.Color) => new T.Vector3(Math.log(c.r), Math.log(c.g), Math.log(c.b))
const ratio = (to: Rgb, from: Rgb) => logOf(linear(to)).sub(logOf(linear(from)))
/** Painted hairs are a little darker than hair that light falls on. */
const inkOf = (c: Rgb): Rgb => [c[0] * 0.8, c[1] * 0.8, c[2] * 0.8]

const HEAD = /* glsl */ `
uniform sampler2D lookInk, lookZones;
uniform vec3 lookTone, lookPalm, lookLips, lookNails, lookInkGain, lookInkNow, lookFlat;
uniform vec3 lookScalp; // how much is painted, whether it replaces what was there, whether it fades out
uniform vec2 lookFade;
varying vec2 vLookAt; // beside the middle and up, in the pose of the file: arms stretched out
`
// tex = skin * (1 - k) + ink * k, all of it in logarithms
const BODY = /* glsl */ `
{
  vec3 zones = texture2D(lookZones, vMapUv).rgb, inks = texture2D(lookInk, vMapUv).rgb;
  float hand = step(.35, abs(vLookAt.x));
  vec3 gain = mix(mix(mix(lookTone, lookPalm, zones.r * hand), lookLips, zones.g), lookNails, zones.b);
  float k = 1. - (1. - inks.r) * (1. - inks.g);
  vec3 c = log(max(diffuseColor.rgb, vec3(.0005))) + mix(gain, lookInkGain, k);
  if (lookScalp.y > .5) {
    vec3 bare = (c - inks.g * lookInkNow) / max(1. - inks.g, .2) + zones.r * (1. - hand) * vec3(.27, .34, .36);
    bare = mix(bare, lookFlat, smoothstep(.2, .6, inks.g));
    float s = inks.b * lookScalp.x * mix(1., smoothstep(lookFade.x, lookFade.y, vLookAt.y), lookScalp.z);
    c = mix(bare, lookInkNow, s);
  }
  diffuseColor.rgb = exp(c);
}
`

/** The skin of face, neck and hands (or, with `body`, of trunk and arms, which has no hair) in another tone. */
export function skinMaterial(from: T.Material, who: string, look: Look, skins: SkinTable, hair: HairTable, masks: Masks | null) {
  const m = from.clone() as T.MeshPhysicalMaterial
  const own = skins.of[who]
  const to = look.skin ? (typeof look.skin === 'string' ? skins.tones[look.skin] : look.skin) : own
  const tone = ratio(to.tone, own.tone)
  const light = Math.min(1, Math.exp((tone.x + tone.y + tone.z) / 3))
  if (m.sheenColor) m.sheenColor.multiplyScalar(light)
  if (!masks) {
    // color is a plain factor here
    m.color.multiply(new T.Color(Math.exp(tone.x), Math.exp(tone.y), Math.exp(tone.z)))
    return m
  }
  const wanted = look.hairColour && (typeof look.hairColour === 'string' ? hair.colours[look.hairColour].rgb : look.hairColour)
  const ink = wanted ? inkOf(wanted) : own.ink
  const style = look.hair && hair.styles[look.hair]
  const uniforms = {
    lookInk: { value: masks.ink },
    lookZones: { value: masks.zones },
    lookTone: { value: tone },
    lookPalm: { value: ratio(to.palm, own.palm) },
    lookLips: { value: ratio(to.lips, own.lips) },
    lookNails: { value: ratio(to.nails, own.nails) },
    lookInkGain: { value: ratio(ink, own.ink) },
    lookInkNow: { value: logOf(linear(ink)) },
    lookFlat: { value: logOf(linear(to.tone)) },
    lookScalp: { value: new T.Vector3(style ? style.scalp : 0, style ? 1 : 0, style?.fade ? 1 : 0) },
    lookFade: { value: new T.Vector2(...own.fade) },
  }
  m.onBeforeCompile = (shader) => {
    Object.assign(shader.uniforms, uniforms)
    shader.vertexShader = shader.vertexShader
      .replace('#include <common>', '#include <common>\nvarying vec2 vLookAt;')
      .replace('#include <begin_vertex>', '#include <begin_vertex>\nvLookAt = position.xy;')
    shader.fragmentShader = shader.fragmentShader
      .replace('#include <common>', '#include <common>' + HEAD)
      .replace('#include <map_fragment>', '#include <map_fragment>' + BODY)
  }
  m.customProgramCacheKey = () => 'forge-look'
  return m
}

/** Hair in any colour: the neutral picture of the hair files, multiplied. */
export function hairMaterial(neutral: T.Material, colour: HairColour | Rgb, hair: HairTable) {
  const m = neutral.clone() as T.MeshStandardMaterial
  const gain = ratio(typeof colour === 'string' ? hair.colours[colour].rgb : colour, hair.picture)
  m.color.setRGB(Math.exp(gain.x), Math.exp(gain.y), Math.exp(gain.z), T.LinearSRGBColorSpace)
  return m
}

/** The mask pictures lie on the skin like its own picture does. */
export function maskTexture(t: T.Texture) {
  t.flipY = false
  t.colorSpace = T.NoColorSpace
  t.wrapS = t.wrapT = T.RepeatWrapping
  t.needsUpdate = true
  return t
}

/** How a hairstyle gives way: flat below a raised hood, pressed down below a headband. */
export function pressHair(o: T.Mesh, hooded: boolean, band: boolean) {
  const at = o.morphTargetDictionary
  if (at && o.morphTargetInfluences) {
    o.morphTargetInfluences[at.hood] = hooded ? 1 : 0
    o.morphTargetInfluences[at.band] = band && !hooded ? 1 : 0
  }
  if (o.userData.loose) o.visible = !hooded
}
