import { defineConfig, type Plugin } from 'vite'
import { existsSync, mkdirSync, readFileSync, readdirSync, statSync, writeFileSync } from 'node:fs'
import { tmpdir } from 'node:os'
import { execFile } from 'node:child_process'
import { join } from 'node:path'
import { fileURLToPath } from 'node:url'

const ROOT = fileURLToPath(new URL('.', import.meta.url))
const RECIPES = join(ROOT, 'recipes')
const CHARS = join(ROOT, 'characters')
const ID = /^[a-z0-9_]{2,40}$/

// The editor's small server side (only while `npm run editor` / Open Editor is running):
//   GET  /api/defaults   the default recipe (builder/recipe.py DEFAULT)
//   GET  /api/recipes    every recipe, with whether / when it was built
//   POST /api/recipe     save a recipe   { recipe }
//   POST /api/build      build one       { id, preview? }  -> { ok, log }
//   POST /api/preview    build an unsaved recipe into characters/_preview (nothing saved) -> { ok, log, id }
function forgeApi(): Plugin {
  const py = (args: string[], timeout = 120000) =>
    new Promise<{ ok: boolean; out: string }>((resolve) => {
      execFile('python3', args, { cwd: ROOT, timeout, maxBuffer: 1 << 24 }, (err, stdout, stderr) =>
        resolve({ ok: !err, out: (stdout + (stderr ? '\n' + stderr : '')).trim() }))
    })
  const body = (req: any) =>
    new Promise<any>((resolve, reject) => {
      let s = ''
      req.on('data', (c: Buffer) => (s += c))
      req.on('end', () => { try { resolve(JSON.parse(s || '{}')) } catch (e) { reject(e) } })
    })
  let building = false
  return {
    name: 'forge-api',
    configureServer(server) {
      server.middlewares.use('/api', async (req, res) => {
        const send = (code: number, data: unknown) => {
          res.statusCode = code
          res.setHeader('Content-Type', 'application/json')
          res.end(JSON.stringify(data))
        }
        try {
          const url = (req.url ?? '').split('?')[0]
          if (req.method === 'GET' && url === '/defaults') {
            const r = await py(['-c', "import json,sys; sys.path.insert(0,'builder'); import recipe; print(json.dumps(recipe.DEFAULT))"])
            return r.ok ? send(200, JSON.parse(r.out)) : send(500, { error: r.out })
          }
          if (req.method === 'GET' && url === '/recipes') {
            const list = readdirSync(RECIPES).filter((f) => f.endsWith('.json')).sort().map((f) => {
              const recipe = JSON.parse(readFileSync(join(RECIPES, f), 'utf8'))
              const id = recipe.id ?? f.replace(/\.json$/, '')
              const meta = join(CHARS, id + '.json')
              return {
                file: f, id, recipe,
                built: existsSync(meta) && existsSync(join(CHARS, id + '.glb')),
                builtAt: existsSync(meta) ? statSync(meta).mtimeMs : 0,
                savedAt: statSync(join(RECIPES, f)).mtimeMs,
              }
            })
            return send(200, list)
          }
          if (req.method === 'POST' && url === '/recipe') {
            const { recipe } = await body(req)
            if (!recipe || !ID.test(recipe.id ?? '')) return send(400, { error: 'The id must be 2-40 lowercase letters, numbers or _' })
            writeFileSync(join(RECIPES, recipe.id + '.json'), JSON.stringify(recipe, null, 2) + '\n')
            return send(200, { ok: true })
          }
          if (req.method === 'POST' && url === '/build') {
            const { id, preview } = await body(req)
            if (!ID.test(id ?? '') || !existsSync(join(RECIPES, id + '.json'))) return send(400, { error: 'Save the recipe first' })
            if (building) return send(409, { error: 'Another build is running' })
            building = true
            try {
              const r = await py(['builder/forge.py', ...(preview ? ['--preview'] : []), join('recipes', id + '.json')], 300000)
              return send(r.ok ? 200 : 500, { ok: r.ok, log: r.out })
            } finally {
              building = false
            }
          }
          if (req.method === 'POST' && url === '/preview') {
            const { recipe } = await body(req)
            if (!recipe || !ID.test(recipe.id ?? '')) return send(400, { error: 'Give the character a name first' })
            if (building) return send(409, { error: 'busy' })
            building = true
            try {
              const file = join(tmpdir(), `forge_preview_${recipe.id}.json`)
              writeFileSync(file, JSON.stringify(recipe))
              mkdirSync(join(CHARS, '_preview'), { recursive: true })
              const r = await py(['builder/forge.py', '--fast', '--out', join(CHARS, '_preview'), file], 300000)
              return send(r.ok ? 200 : 500, { ok: r.ok, log: r.out, id: recipe.id })
            } finally {
              building = false
            }
          }
          send(404, { error: 'unknown' })
        } catch (e) {
          send(500, { error: String(e) })
        }
      })
    },
  }
}

// Pages: /editor/ (character editor) and /demo/ (playground). Built characters are served from /.
export default defineConfig({
  root: '.',
  publicDir: 'characters',
  base: './',
  plugins: [forgeApi()],
  build: {
    outDir: 'dist',
    emptyOutDir: true,
    rollupOptions: { input: { demo: join(ROOT, 'demo/index.html'), editor: join(ROOT, 'editor/index.html') } },
  },
})
