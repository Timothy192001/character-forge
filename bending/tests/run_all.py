"""Every test and check of the bending library, side by side.   python3 bending/tests/run_all.py [--quick] [name ...]

  --quick   leaves out the slow ones that measure every clip on every fighter
  name ...  only these, for example: run_all.py library game

Takes about 35 minutes on four cores. Exit code 0 only if everything that could be run is fine; what could not be run is named at the end.
"""
import os
import shutil
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
NODE = ['node', '--experimental-transform-types', '--disable-warning=ExperimentalWarning']
QA = 'bending/source/qa/'
# name: (what it proves, command, does it take long)
TESTS = {
    'delivered': ('feet, floor and arms: every clip on every fighter', [sys.executable, QA + 'delivered.py', '--jobs', '2'], True),
    'garments': ('robes, armour and faces: every clip on every fighter in every outfit', [sys.executable, QA + 'check_garments.py'], True),
    'gear': ('gauntlets and accessories: every clip, over every outfit', [sys.executable, QA + 'check_garments.py', '--gear'], True),
    'looks': ('hairstyles: faces stay free, nothing comes out of hoods and headbands, every clip', [sys.executable, QA + 'check_looks.py', '--every', '8'], True),
    'motion': ('the motion solver keeps its promises', [sys.executable, 'bending/tests/test_motion.py'], False),
    'checks': ('the checks find what they should find', [sys.executable, 'bending/tests/test_checks.py'], False),
    'library': ('the files are what the manifest says', [sys.executable, 'bending/tests/test_library.py'], False),
    'game': ('it plays in three.js as a game uses it', [*NODE, 'bending/tests/test_game.ts'], False),
    'faces': ('lids shut, lips part, nothing comes through a cheek', [sys.executable, 'bending/tests/test_faces.py'], False),
    'expressions': ('faces by name, blinking and breath in three.js', [*NODE, 'bending/tests/test_expressions.ts'], False),
    'gltf': ('the official glTF validator and the three.js loader', ['node', QA + 'validate.mjs'], False),
    'blender': ('every file opens in Blender', ['blender', '-b', '--factory-startup', '-P', QA + 'in_blender.py', '--'], True),
    'types': ('TypeScript', ['node', 'node_modules/typescript/bin/tsc', '--noEmit'], False),
}


def run(name):
    what, command, _ = TESTS[name]
    start = time.time()
    try:
        r = subprocess.run(command, cwd=ROOT, capture_output=True, text=True, env={**os.environ, 'OMP_NUM_THREADS': '1', 'OPENBLAS_NUM_THREADS': '1'})
        code, text = r.returncode, r.stdout + r.stderr
    except OSError as e:
        code, text = 1, str(e)
    print(f"{'ok    ' if code == 0 else 'FAILED'}  {name:10} {time.time() - start:5.0f} s  {what}", flush=True)
    return name, code, text


def main():
    only = [a for a in sys.argv[1:] if not a.startswith('-')]
    names = [n for n in TESTS if (n in only if only else '--quick' not in sys.argv or not TESTS[n][2])]
    skipped = []
    if 'blender' in names and not shutil.which('blender'):
        skipped.append('blender: Blender is not installed here')
    if not os.path.isdir(os.path.join(ROOT, 'node_modules')):
        skipped += [f'{n}: run `npm install` in the character-forge folder once' for n in names if TESTS[n][1][0] == 'node']
    names = [n for n in names if not any(s.startswith(n + ':') for s in skipped)]
    with ThreadPoolExecutor(max(1, min(3, (os.cpu_count() or 2) - 1))) as pool:
        done = list(pool.map(run, names))
    failed = [d for d in done if d[1]]
    for name, _, text in failed:
        print(f'\n---- {name}\n' + '\n'.join(text.strip().splitlines()[-40:]))
    for s in skipped:
        print('not run   ' + s)
    print(f'{len(done) - len(failed)} of {len(done)} fine' + (f', {len(skipped)} not run' if skipped else ''))
    return 1 if failed or not done else 0


if __name__ == '__main__':
    sys.exit(main())
