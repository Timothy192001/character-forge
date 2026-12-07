# Character Forge: build a finished, rigged, animated-ready game character from a recipe.
#
#   python3 builder/forge.py recipes/fire_samurai.json            build one
#   python3 builder/forge.py recipes/*.json                       build several
#   python3 builder/forge.py --preview recipes/fire_samurai.json  also draw a preview picture
#
# Output, per recipe, in characters/:
#   <id>.glb   the model: 65-bone skeleton (Quaternius UAL), skinned body, face, hair, armour
#   <id>.json  game settings for the movement code (height, fighting style, files)
#   <id>.png   (with --preview) front / side / back in three poses
#
# Steps, in order (each is its own script in builder/, all re-runnable):
#   hands -> arms -> torso -> head (face, eyes, brows, base hair) -> face (expression, skin, topknot)
#   -> legs -> physique (muscle, neck, collar) -> merge (fewer draw calls) -> paint (recipe colours)
#   -> compact (fixed normals) -> optimize (smaller download: textures capped, weights as bytes)
import sys, os, json, shutil, subprocess, tempfile, time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import recipe as recipe_mod


def run(step, *args, env):
    t = time.time()
    r = subprocess.run([sys.executable, os.path.join(HERE, step), HERE, *args], env=env, capture_output=True, text=True)
    if r.returncode != 0:
        print(r.stdout[-3000:]); print(r.stderr[-3000:])
        raise SystemExit(f'step {step} failed')
    print(f'  {step:<12} {time.time() - t:4.1f} s')


def build(recipe_path, preview=False, out_dir=None):
    R = recipe_mod.load(recipe_path)
    cid = R['id']
    print(f'== {R["name"]} ({cid}) ==')
    env = dict(os.environ, FORGE_RECIPE=os.path.abspath(recipe_path))
    out_dir = out_dir or os.path.join(ROOT, 'characters'); os.makedirs(out_dir, exist_ok=True)
    ubc = os.path.join(ROOT, 'assets', 'ubc')
    hair = recipe_mod.UBC_HAIR.get(R['hair']['style'], 'Hair_Buzzed')
    if hair == 'Hair_Buzzed' and R.get('body') == 'female': hair = 'Hair_BuzzedFemale'
    with tempfile.TemporaryDirectory() as tmp:
        p = lambda n: os.path.join(tmp, n)
        glb = os.path.join(out_dir, cid + '.glb')
        final = p('final.glb')
        if R.get('outfit') == 'makehuman':
            run('mh_body.py', os.path.join(ROOT, 'assets', 'skeleton_base.glb'), p('1.glb'), env=env)
            run('paint.py', p('1.glb'), p('pre.glb'), env=env)
        else:
            run_samurai(p, R, env, ubc, hair)
        if R.get('springs', True):
            run('springs.py', p('pre.glb'), p('pre_s.glb'), env=env)   # swinging hair
            os.replace(p('pre_s.glb'), p('pre.glb'))
        run('optimize.py', p('pre.glb'), final, env=env)
        lod = None
        if os.environ.get('FORGE_FAST') or not can_pack():
            shutil.copyfile(final, glb)
        else:
            # meshopt compression, and a simplified copy for far-away characters (same skeleton)
            node('compress', final, glb)
            run('optimize.py', p('pre.glb'), p('lodtex.glb'), env=dict(env, FORGE_TEXLIMIT='256'))
            node('lod', p('lodtex.glb'), p('lod.glb'), '0.2')
            lod = cid + '.lod.glb'
            node('compress', p('lod.glb'), os.path.join(out_dir, lod))
        write_meta(R, recipe_path, out_dir, cid, glb, preview, final, lod)


def can_pack():
    """node + meshoptimizer available (npm install in this folder; the game's folder also works)."""
    if shutil.which('node') is None: return False
    return any(os.path.exists(os.path.join(b, 'node_modules', 'meshoptimizer', 'index.js')) for b in (ROOT, os.path.join(os.path.dirname(ROOT), 'elemental-bastions')))


def node(*args):
    t = time.time()
    r = subprocess.run(['node', os.path.join(HERE, 'pack.mjs'), *args], capture_output=True, text=True)
    if r.returncode != 0:
        print(r.stdout[-2000:]); print(r.stderr[-2000:]); raise SystemExit('pack.mjs ' + args[0] + ' failed')
    print(f'  pack {args[0]:<8} {time.time() - t:4.1f} s')


def packed_animations():
    """assets/animations.glb compressed once (rotations with meshopt's quaternion filter)."""
    src = os.path.join(ROOT, 'assets', 'animations.glb'); dst = os.path.join(ROOT, 'assets', 'animations.packed.glb')
    if not can_pack(): return src
    if not os.path.exists(dst) or os.path.getmtime(dst) < os.path.getmtime(src): node('compress', src, dst)
    return dst


def run_samurai(p, R, env, ubc, hair):
    run('hands.py', os.path.join(ROOT, 'assets', 'skeleton_base.glb'), p('1.glb'), env=env)
    run('arms.py', p('1.glb'), p('2.glb'), env=env)
    run('torso.py', p('2.glb'), p('3.glb'), env=env)
    if R.get('head') == 'makehuman':
        run('mh_head.py', p('3.glb'), p('5.glb'), env=env)   # MakeHuman face, eyes, brows, lashes, hair
    else:
        run('head.py', p('3.glb'), p('4.glb'), ubc, hair, '1' if R['hair'].get('beard') else '0', R['skin'], env=env)
        run('face.py', p('4.glb'), p('5.glb'), env=env)
    run('legs.py', p('5.glb'), p('6.glb'), env=env)
    run('physique.py', p('6.glb'), p('7.glb'), env=env)
    if R.get('helmet', 'none') != 'none' or R.get('mask', 'none') != 'none':
        run('helmet.py', p('7.glb'), p('7h.glb'), env=env)   # kabuto / menpo shaped from the head
        os.replace(p('7h.glb'), p('7.glb'))
    run('merge.py', p('7.glb'), p('8.glb'), env=env)
    run('paint.py', p('8.glb'), p('9.glb'), env=env)
    run('finish.py', p('9.glb'), p('9f.glb'), env=env)   # one lacquer finish, relief maps, leather grain, hand skin
    run('compact.py', p('9f.glb'), p('pre.glb'), env=env)


def write_meta(R, recipe_path, out_dir, cid, glb, preview, final=None, lod=None):
    from gltf import GLB
    extras = GLB(final or glb).json.get('asset', {}).get('extras', {})
    meta = {
        'name': R['name'], 'id': cid, 'model': cid + '.glb', 'animations': 'animations.glb',
        'height': R['height'], 'fightingStyle': R['fighting_style'], 'skeleton': 'Quaternius UAL (65 bones)',
        'builtFrom': os.path.basename(recipe_path),
        'recipe': R,
    }
    if lod: meta['lod'] = lod
    if extras.get('forge_rig') == 'makehuman':
        # own bone lengths: games play only the rotations of animations, hips scaled by hipScale
        meta['rig'] = 'makehuman'; meta['hipScale'] = extras.get('hipScale', 1.0)
        # built at the MakeHuman body's own height (its height slider), shown at that height
        meta['height'] = meta['builtHeight'] = round(extras.get('height', R['height']), 3)
        meta['recipe'] = dict(R, height=meta['height'])
    with open(os.path.join(out_dir, cid + '.json'), 'w') as f: json.dump(meta, f, indent=2)
    anim_dst = os.path.join(out_dir, 'animations.glb')
    anim_src = os.path.join(ROOT, 'assets', 'animations.glb') if os.environ.get('FORGE_FAST') else packed_animations()
    if not os.path.exists(anim_dst) or os.path.getsize(anim_dst) != os.path.getsize(anim_src): shutil.copyfile(anim_src, anim_dst)
    print(f'  wrote characters/{cid}.glb ({os.path.getsize(glb) / 1e6:.1f} MB) and {cid}.json')
    if preview:
        png = os.path.join(out_dir, cid + '.png')
        r = subprocess.run([sys.executable, os.path.join(HERE, 'arms_test.py'), HERE, final or glb, os.path.join(ROOT, 'assets', 'animations.glb'), png, 'torso', '3'],
                           capture_output=True, text=True, cwd=HERE)
        print('  preview', 'characters/' + cid + '.png' if r.returncode == 0 else 'failed (needs matplotlib): ' + r.stderr[-300:])


def write_index():
    """characters/index.json: every built character, for menus and the playground."""
    d = os.path.join(ROOT, 'characters')
    metas = []
    for f in sorted(os.listdir(d)):
        if f.endswith('.json') and f != 'index.json':
            with open(os.path.join(d, f)) as fh: m = json.load(fh)
            if os.path.exists(os.path.join(d, m.get('model', ''))): metas.append(m)
    metas.sort(key=lambda m: (m['id'] != 'fire_samurai', m['id']))
    with open(os.path.join(d, 'index.json'), 'w') as fh: json.dump(metas, fh, indent=2)


if __name__ == '__main__':
    args = sys.argv[1:]
    preview = '--preview' in args
    out = None
    if '--fast' in args:
        os.environ['FORGE_FAST'] = '1'; args.remove('--fast')  # previews: skip the slow WebP step
    if '--out' in args:
        k = args.index('--out'); out = os.path.abspath(args[k + 1]); del args[k:k + 2]
    paths = [a for a in args if not a.startswith('--')]
    if not paths:
        paths = sorted(os.path.join(ROOT, 'recipes', f) for f in os.listdir(os.path.join(ROOT, 'recipes')) if f.endswith('.json'))
    for rp in paths: build(rp, preview, out)
    if out is None: write_index()
