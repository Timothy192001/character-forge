"""Runs every test of the bending kit and says in plain words what passed.

  python3 qa/bending_qa/run_tests.py                     needs Blender 4.3.2 for most tests; finds it by itself
  python3 qa/bending_qa/run_tests.py --blender PATH      use this Blender
  python3 qa/bending_qa/run_tests.py --write-docs        only write REPORT_FORMAT.md again

Without Blender the tests that need it are left out, and the summary says so. Exit code: 0 = nothing failed, 1 = something did.
"""
import argparse
import importlib.util
import os
import re
import shutil
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

HERE = os.path.dirname(os.path.abspath(__file__))
WANTED = '4.3'
MAC = '/Applications/Blender.app/Contents/MacOS/Blender'
# file, what it covers, needs (python, numpy or blender), number of processes
GROUPS = (('test_static.py', 'scripts read, nothing run', 'python', 1),
          ('test_maths.py', 'maths against known answers', 'numpy', 1),
          ('test_video.py', 'videos made and read back', 'blender', 4),
          ('test_checks.py', 'broken motion must fail each check', 'blender', 3),
          ('test_rig.py', 'rig, safety and Blender functions', 'blender', 1),
          ('test_clips.py', 'the clips on two kinds of rig', 'blender', 4))


def find_blender(given=None):
    """(path, version) of the Blender to use, or (None, reason)."""
    for path in (given, os.environ.get('BLENDER'), shutil.which('blender'), MAC):
        if path and os.path.exists(path):
            out = subprocess.run([path, '--version'], capture_output=True, text=True).stdout
            found = re.search(r'Blender (\S+)', out)
            return (path, found[1]) if found else (None, f'{path} does not answer like Blender')
        if path and path == given:
            return None, f'{path} does not exist'
    return None, 'Blender was not found; give its place with --blender'


def command(name, needs, part, blender):
    """How to start one test process, or None if what it needs is missing."""
    path = os.path.join(HERE, 'tests', name)
    if needs == 'python' or (needs == 'numpy' and importlib.util.find_spec('numpy')):
        return [sys.executable, path, part]
    return [blender, '-b', '--factory-startup', '-P', path, '--', part] if blender else None


def run(cmd):
    t = time.time()
    p = subprocess.run(cmd, capture_output=True, text=True, errors='replace', cwd=os.path.join(HERE, '..', '..'))
    text = p.stdout + p.stderr
    count = re.findall(r'^Ran (\d+) test', text, re.M)
    return p.returncode == 0 and bool(count), int(count[-1]) if count else 0, text, time.time() - t


def failures(text):
    """The part of a test's output that explains what failed."""
    cut = text.find('=' * 70)
    body = text[cut:] if cut >= 0 else '\n'.join(text.splitlines()[-40:])
    return '\n'.join('    ' + x for x in body.splitlines() if 'Cannot read' not in x and '| ERROR: Missing image' not in x)


def write_docs():
    sys.path.insert(0, HERE)
    import qa_report
    path = os.path.join(HERE, 'REPORT_FORMAT.md')
    with open(path, 'w', encoding='utf-8') as f:
        f.write(qa_report.format_page())
    print('Written:', path)


def main():
    p = argparse.ArgumentParser(prog='run_tests.py', description='Test the bending animations kit and its QA.')
    p.add_argument('--blender', metavar='PATH', help='the Blender program (default: found by itself)')
    p.add_argument('--jobs', type=int, default=os.cpu_count() or 4, help='processes at the same time (default: one per core)')
    p.add_argument('--only', nargs='+', metavar='NAME', help='only these test files, e.g. static maths')
    p.add_argument('--write-docs', action='store_true', help='write REPORT_FORMAT.md again and stop')
    a = p.parse_args()
    if a.write_docs:
        return write_docs()
    t = time.time()
    blender, version = find_blender(a.blender)
    if a.blender and not blender:
        p.error(version)
    print(f'Blender {version}: {blender}' if blender else version + '.')
    if blender and not version.startswith(WANTED):
        print(f'Note: this kit is made for Blender {WANTED}.2; other versions may behave differently.')
    jobs, skipped = {}, []
    with ThreadPoolExecutor(a.jobs) as pool:
        for name, about, needs, parts in GROUPS:
            if a.only and not any(o in name for o in a.only):
                continue
            for k in range(1, parts + 1):
                cmd = command(name, needs, f'part={k}/{parts}', blender)
                if cmd:
                    jobs[pool.submit(run, cmd)] = f'{name[5:-3]:7s} {about}' + (f' ({k} of {parts})' if parts > 1 else '')
                elif k == 1:
                    skipped.append(f'{name[5:-3]:7s} {about}')
        good = tests = 0
        for j in as_completed(jobs):
            ok, n, text, took = j.result()
            good, tests = good + ok, tests + n
            print(f"{'PASS' if ok else 'FAIL'}  {jobs[j]:52s} {n:3d} tests  {took:4.0f} s", flush=True)
            if not ok:
                print(failures(text))
    for s in skipped:
        print('SKIP  ' + s)
    bad = len(jobs) - good
    print(f"\n{'Something failed' if bad else 'All tests pass' if jobs else 'Nothing to run'}: {tests} tests in {time.time() - t:.0f} s"
          + (f', {bad} of {len(jobs)} groups failed.' if bad else '.')
          + (f' NOT tested, because Blender is missing: {len(skipped)} groups.' if skipped else ''))
    return 1 if bad or not jobs else 0


if __name__ == '__main__':
    sys.exit(main())
