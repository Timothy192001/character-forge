// Contact sheets of a fighter, still or in motion, drawn by the same three.js the game uses.
//
//   node bending/source/preview/shoot.mjs --out sheet.png [--fighter F.glb] [--pack P.glb --clip NAME]
//        [--frames 1,8,20 | --count 12 | --every 4] [--views quarter,side] [--cell 300x400] [--columns 6]
//        [--gear forged,menpo,cape]                       (put on over the fighter's outfit, see bending/gear/)
//        [--skin olive] [--hair locs] [--hair-colour auburn]     (another look, see bending/game/looks.ts)
//        [--trail hand_l,hand_r] [--clay] [--light studio|outdoor|room] [--fixed] [--zoom 1.2] [--turn 30] [--bones] [--quality 2] [--plain] [--fit]
//        [--face "effort/blink=.5,smirk=1"]               (one picture for every face between the strokes: names of shapes in the file; a name
//                                                          with a second half for the mouth moves both)
//        [--look]                                         (the realistic look and the studio light of the viewer, from runtime/src/)
//
// Frames count from 1. Each row of the sheet is one view. Views: front, quarter, quarter2, side, side2, back, top, low, face, face34, nape,
// profile, portrait, eyes, mouth, mouth34, hands, hand_l, hand_r, palm_l, palm_r, bust, feet. The camera follows the fighter's travel unless --fixed is given. Grid lines are 0.5 m apart.
import { createServer } from 'node:http'
import { existsSync, readFileSync, statSync, writeFileSync } from 'node:fs'
import { createRequire, stripTypeScriptTypes } from 'node:module'
import { dirname, extname, join, resolve } from 'node:path'
import { fileURLToPath } from 'node:url'

const HERE = dirname(fileURLToPath(import.meta.url)), ROOT = resolve(HERE, '..', '..', '..')
const arg = {}
for (let i = 2; i < process.argv.length; i++) {
  const k = process.argv[i].replace(/^--/, ''), v = process.argv[i + 1]
  if (v === undefined || v.startsWith('--')) arg[k] = true
  else (arg[k] = v), i++
}
const TYPES = { '.html': 'text/html', '.js': 'text/javascript', '.ts': 'text/javascript', '.mjs': 'text/javascript', '.json': 'application/json', '.glb': 'model/gltf-binary', '.png': 'image/png', '.jpg': 'image/jpeg' }
const files = new Map() // short address -> file on disk, so that files outside the project work too
const give = (p) => {
  const full = resolve(p)
  if (!existsSync(full)) throw Error('no such file: ' + full)
  const key = '/file/' + files.size + extname(full)
  files.set(key, full)
  return key
}
let fighter = arg.fighter
if (!fighter) fighter = ['stone', 'earth', 'fire', 'water', 'air'].map((n) => join(ROOT, 'bending/fighters', n + '.glb')).find(existsSync) ?? join(ROOT, 'assets/ubc/Base Characters/Godot - UE/Superhero_Male_FullBody.gltf')
const isGltf = fighter.endsWith('.gltf')
const light = arg.light ?? 'room'
const hdr = { studio: 'studio_small_08.hdr', outdoor: 'kloofendal_48d_partly_cloudy_puresky.hdr', photo: 'brown_photostudio_02.hdr' }[light]
const hdrDirs = [process.env.FORGE_HDRI ?? '', join(ROOT, 'bending/source/preview/hdri')]
const hdrFile = hdr && hdrDirs.map((d) => join(d, hdr)).find((p) => existsSync(p))
const config = {
  fighter: isGltf ? '/root/' + encodeURI(resolve(fighter).slice(ROOT.length + 1)) : give(fighter),
  pack: arg.pack ? give(arg.pack) : null, clip: arg.clip ?? null, hdr: hdrFile ? give(hdrFile) : null,
  frames: arg.frames ? String(arg.frames).split(',').map(Number) : null, count: +(arg.count ?? 8), every: arg.every ? +arg.every : null,
  views: String(arg.views ?? 'quarter,side').split(','), cell: String(arg.cell ?? '300x400').split('x').map(Number), columns: arg.columns ? +arg.columns : null,
  trail: arg.trail ? String(arg.trail).split(',') : [], clay: !!arg.clay, fixed: !!arg.fixed, zoom: +(arg.zoom ?? 1), bones: !!arg.bones, turn: +(arg.turn ?? 0),
  quality: +(arg.quality ?? 1), light, hide: arg.hide ? String(arg.hide).split(',') : [], only: arg.only ? String(arg.only).split(',') : [], wire: !!arg.wire, plain: !!arg.plain, look: !!arg.look, face: arg.face ? String(arg.face).split('/') : null, fit: !!arg.fit, exposure: +(arg.exposure ?? 1),
}
if (arg.gear) { // whose it is and what he wears: from the name of the file
  const [who, outfit = 'robe'] = fighter.split('/').pop().replace('.glb', '').split('_')
  const folder = join(dirname(resolve(fighter)), '../gear'), { file: first, items, more } = JSON.parse(readFileSync(join(folder, 'gear.json'), 'utf8'))[who]
  const file = more?.outfits.includes(outfit) ? more.file : first
  const worn = String(arg.gear).split(',')
  config.gear = { file: give(join(folder, file.split('/').pop())), outfit, items: worn, hides: worn.flatMap((i) => items[i].hides) }
}
if (arg.skin || arg.hair || arg['hair-colour']) {
  const id = fighter.split('/').pop().replace('.glb', ''), who = id.split('_')[0], home = join(ROOT, 'bending')
  const { skins, hair, characters, outfits } = JSON.parse(readFileSync(join(home, 'animation-manifest.json'), 'utf8')), { ink, zones } = skins.of[who].masks
  config.style = { who, skins, hair, hooded: !![...characters, ...outfits].find((c) => c.id === id)?.hood, look: { skin: arg.skin, hair: arg.hair, hairColour: arg['hair-colour'] },
    files: { ink: give(join(home, ink)), zones: give(join(home, zones)), hair: give(join(home, hair.files[who])) } }
}
const server = createServer((q, r) => {
  const url = decodeURI(q.url.split('?')[0])
  let p = files.get(url)
  if (!p && url === '/') return r.setHeader('content-type', 'text/html'), r.end(`<!doctype html><script type="importmap">{"imports":{"three":"/root/node_modules/three/build/three.module.js","three/addons/":"/root/node_modules/three/examples/jsm/"}}</script><body style="margin:0"><script type="module" src="/root/bending/source/preview/stage.js"></script>`)
  if (!p && url.startsWith('/root/')) p = join(ROOT, url.slice(6))
  if (!p || !existsSync(p) || !statSync(p).isFile()) return (r.statusCode = 404), r.end()
  r.setHeader('content-type', TYPES[extname(p)] ?? 'application/octet-stream')
  r.end(p.endsWith('.ts') ? stripTypeScriptTypes(readFileSync(p, 'utf8')) : readFileSync(p))
})
await new Promise((ok) => server.listen(0, '127.0.0.1', ok))
const require = createRequire(import.meta.url)
let playwright
for (const m of ['playwright', 'playwright-core', '/opt/node22/lib/node_modules/playwright']) { try { playwright = require(m); break } catch {} }
if (!playwright) { const { execSync } = await import('node:child_process'); playwright = createRequire(join(execSync('npm root -g').toString().trim(), 'x.js'))('playwright') }
const browser = await playwright.chromium.launch({ args: ['--use-angle=swiftshader', '--enable-unsafe-swiftshader', '--ignore-gpu-blocklist', '--disable-gpu-sandbox'] })
let code = 0
try {
  const page = await browser.newPage({ viewport: { width: 400, height: 300 } })
  page.on('console', (m) => { if (['error', 'warning'].includes(m.type()) && !/GPU stall|GL Driver|swiftshader|favicon|404/i.test(m.text())) console.error('[page]', m.text()) })
  page.on('pageerror', (e) => console.error('[page]', e.message))
  await page.goto(`http://127.0.0.1:${server.address().port}/`)
  await page.waitForFunction(() => window.shoot, null, { timeout: 60000 })
  const { data, info } = await page.evaluate((c) => window.shoot(c), config)
  const out = resolve(arg.out ?? 'sheet.png')
  writeFileSync(out, Buffer.from(data.split(',')[1], 'base64'))
  console.log(`${out}  ${info}`)
} catch (e) {
  console.error('FAILED:', e.message.split('\n')[0])
  code = 1
} finally {
  await browser.close()
  server.close()
}
process.exit(code)
