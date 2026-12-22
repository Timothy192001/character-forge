"""Reads every script of the bending kit without running it, and tries the launcher and the test runner with a make-believe
Blender. Needs only Python: no Blender, no numpy."""
import ast
import builtins
import glob
import importlib.util
import io
import os
import re
import shutil
import stat
import subprocess
import symtable
import tempfile
import tokenize
import unittest
import warnings
from contextlib import redirect_stderr, redirect_stdout
from unittest import mock

import support                                                    # puts the scripts on the path
import run_tests

FOLDERS = (support.KIT, support.QA, support.TESTS)
FILES = sorted(f for d in FOLDERS for f in glob.glob(os.path.join(d, '*.py')))
READMES = [os.path.join(d, 'README.md') for d in FOLDERS[:2]]
OURS = {os.path.basename(f)[:-3]: f for f in FILES}
IN_BLENDER = ('bpy', 'blf', 'bmesh', 'mathutils', 'numpy')        # comes with Blender 4.3.2; anything else would need an install
SPECIAL = {'__file__', '__name__', '__doc__', '__class__', '__annotations__'}
rel = lambda path: os.path.relpath(path, support.ROOT)


def source(path):
    with open(path, encoding='utf-8') as f:
        return f.read()


def tree(path):
    return ast.parse(source(path), path)


def top_names(path):
    """Everything another script can import from this one."""
    return {s.get_name() for s in symtable.symtable(source(path), path, 'exec').get_symbols()
            if s.is_assigned() or s.is_imported() or s.is_namespace()}


def scopes(table):
    yield table
    for child in table.get_children():
        yield from scopes(child)


def flags_of(name, seen=()):
    """--options a script understands: its own and those of the modules it takes options from."""
    out, t = set(), tree(OURS[name])
    alias = {a.asname or a.name: a.name for n in ast.walk(t) if isinstance(n, ast.Import) for a in n.names}
    for n in ast.walk(t):
        if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute):
            base = alias.get(getattr(n.func.value, 'id', None))
            if n.func.attr == 'add_argument':
                out |= {a.value for a in n.args if isinstance(a, ast.Constant) and str(a.value).startswith('-')}
            elif n.func.attr.endswith('_options') or n.func.attr == 'options':
                if base in OURS and base != name and base not in seen:
                    out |= flags_of(base, (*seen, name))
    return out


class Scripts(unittest.TestCase):
    def each(self, check):
        """Run check(path) on every script and list all findings at once."""
        bad = [f'{rel(f)}{x}' for f in FILES for x in check(f)]
        self.assertEqual(bad, [], '\n' + '\n'.join(bad))

    def test_found_the_scripts(self):
        self.assertGreater(len(FILES), 15)
        for name in ('build_water_stone', 'run_bending_qa', 'compare_bending', 'motion_quality', 'run_tests'):
            self.assertIn(name, OURS)

    def test_compiles_without_warnings(self):
        def check(f):
            with warnings.catch_warnings(record=True) as w:
                warnings.simplefilter('always')
                compile(source(f), f, 'exec', dont_inherit=True)
            return [f':{x.lineno}: {x.message}' for x in w]
        self.each(check)

    def test_no_stubs(self):
        """No empty functions, no 'not implemented', no reminders to finish something later."""
        def check(f):
            for n in ast.walk(tree(f)):
                if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    body = [x for x in n.body if not (isinstance(x, ast.Expr) and isinstance(x.value, ast.Constant))]
                    if all(isinstance(x, ast.Pass) for x in body):
                        yield f':{n.lineno}: {n.name}() does nothing'
                if isinstance(n, ast.Name) and n.id in ('NotImplementedError', 'NotImplemented'):
                    yield f':{n.lineno}: {n.id}'
            for t in tokenize.generate_tokens(io.StringIO(source(f)).readline):
                if t.type == tokenize.COMMENT and re.search(r'\b(TO' + r'DO|FIX' + r'ME|XXX|HACK|TBD)\b', t.string):
                    yield f':{t.start[0]}: {t.string}'
        self.each(check)

    def test_no_swallowed_errors(self):
        def check(f):
            for n in ast.walk(tree(f)):
                if isinstance(n, ast.ExceptHandler):
                    if n.type is None:
                        yield f':{n.lineno}: except without a type'
                    elif isinstance(n.type, ast.Name) and n.type.id in ('Exception', 'BaseException') and \
                            not any(isinstance(x, (ast.Raise, ast.Call)) for x in ast.walk(ast.Module(n.body, []))):
                        yield f':{n.lineno}: hides every error'
        self.each(check)

    def test_imports(self):
        """Everything imported exists, comes with Blender and is used."""
        def check(f):
            lines = source(f).splitlines()
            used = {n.id for n in ast.walk(tree(f)) if isinstance(n, ast.Name)}
            for n in ast.walk(tree(f)):
                if not isinstance(n, (ast.Import, ast.ImportFrom)):
                    continue
                for a in n.names:
                    mod = (n.module if isinstance(n, ast.ImportFrom) else a.name).split('.')[0]
                    if mod in OURS:
                        if isinstance(n, ast.ImportFrom) and a.name not in top_names(OURS[mod]):
                            yield f':{n.lineno}: {mod} has no {a.name}'
                    elif mod not in IN_BLENDER and importlib.util.find_spec(mod) is None:
                        yield f':{n.lineno}: {mod} does not come with Blender'
                    if (a.asname or a.name).split('.')[0] not in used and 'F401' not in lines[n.lineno - 1]:
                        yield f':{n.lineno}: {a.asname or a.name} is never used'
        self.each(check)

    def test_every_name_is_defined(self):
        def check(f):
            top = symtable.symtable(source(f), f, 'exec')
            known = {s.get_name() for s in top.get_symbols() if s.is_assigned() or s.is_imported() or s.is_namespace()}
            known |= set(dir(builtins)) | SPECIAL
            for t in scopes(top):
                for s in t.get_symbols():
                    if s.is_referenced() and (s.is_global() or t is top) and s.get_name() not in known:
                        yield f':{t.get_lineno()}: {s.get_name()} is not defined (in {t.get_name()})'
        self.each(check)

    def test_no_outside_programs(self):
        """Stock Blender only. The runner of the tests is the one script that starts other programs."""
        def check(f):
            if os.path.basename(f) in ('run_tests.py', 'test_static.py', 'test_video.py', 'test_clips.py'):
                return
            for n in ast.walk(tree(f)):
                name = n.attr if isinstance(n, ast.Attribute) else n.id if isinstance(n, ast.Name) else ''
                if name in ('subprocess', 'system', 'popen', 'urlopen', 'execv', 'spawnv'):
                    yield f':{n.lineno}: {name}'
        self.each(check)


class Pages(unittest.TestCase):
    """What the README files promise."""

    def commands(self, page):
        """(script name, arguments after --) of every command in a README."""
        for block in re.findall(r'```[a-z]*\n(.*?)```', source(page), re.S):
            for line in block.replace('\\\n', ' ').splitlines():
                m = re.search(r'([\w/]+)\.py\b(.*)', line)
                if m:
                    yield os.path.basename(m[1]), m[2]

    def test_commands_and_options_exist(self):
        found = 0
        for page in READMES:
            for script, args in self.commands(page):
                self.assertIn(script, OURS, page)
                known = flags_of(script)
                for flag in re.findall(r'(?<![\w-])--[a-z][\w-]*', args):
                    self.assertIn(flag, known, f'{rel(page)}: {script}.py has no {flag}')
                    found += 1
        self.assertGreater(found, 5)

    def test_options_in_the_text_exist(self):
        every = set().union(*(flags_of(n) for n in OURS)) | {'--factory-startup', '--background', '--python'}
        for page in READMES:
            for flag in re.findall(r'`(--[a-z][\w-]*)', source(page)):
                self.assertIn(flag, every, rel(page))

    def test_files_exist(self):
        """Every file of this repository that is named in a README is there."""
        for page in READMES:
            here = os.path.dirname(page)
            for name in re.findall(r'`([\w./-]+\.(?:py|md|command|json))`', source(page)):
                if '/' not in name and name.startswith(('report', 'comparison', 'per_frame')):
                    continue                                      # written by the tools, not part of the repository
                self.assertTrue(any(os.path.exists(os.path.join(d, name)) for d in (here, support.ROOT, support.QA, support.KIT)),
                                f'{rel(page)} names {name}')


def write_program(path, text):
    with open(path, 'w', encoding='utf-8') as f:
        f.write(text)
    os.chmod(path, 0o755)


@unittest.skipUnless(shutil.which('sh'), 'needs a Unix shell')
class Launcher(unittest.TestCase):
    """'Run Bending QA.command' in a copy of the folders, with stand-ins for Blender and for the Mac's open command."""

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.at = lambda *p: os.path.join(os.path.realpath(tmp.name), *p)
        os.makedirs(self.at('kit folder', 'qa', 'bending_qa'))
        os.makedirs(self.at('bin'))
        self.script = shutil.copy(os.path.join(support.QA, 'Run Bending QA.command'), self.at('kit folder', 'qa', 'bending_qa'))
        write_program(self.at('bin', 'blender'), """#!/bin/sh
[ "$1" = --version ] && { echo "Blender ${FAKE_VERSION:-4.3.2}"; echo "  build date"; exit 0; }
for x in "$@"; do echo "$x"; done > "$FAKE_LOG"
echo "Fra:1 Mem:12M"; echo "  PASS  Water Jet"; echo "          Leg to leg: 1 mm"; echo "warning on stderr" >&2
exit ${FAKE_CODE:-0}
""")
        write_program(self.at('bin', 'open'), '#!/bin/sh\nfor x in "$@"; do echo "open $x"; done\n')

    def start(self, answer='', *words, cwd=None, **env):
        """Double-click it and type an answer. Returns (exit code, what the window shows, what Blender was given)."""
        log = self.at('blender.log')
        if os.path.exists(log):
            os.remove(log)
        path = os.pathsep.join([self.at('bin'), '/usr/bin', '/bin'])
        p = subprocess.run([self.script, *words], input=answer + '\n', capture_output=True, text=True, cwd=cwd or self.at(),
                           env={'PATH': path, 'HOME': self.at(), 'FAKE_LOG': log, **env})
        return p.returncode, p.stdout + p.stderr, source(log).splitlines() if os.path.exists(log) else None

    def test_can_be_double_clicked(self):
        self.assertTrue(os.stat(os.path.join(support.QA, 'Run Bending QA.command')).st_mode & stat.S_IXUSR)

    def test_built_in_body(self):
        code, text, given = self.start('')
        out = 'qa/bending_qa/results/test_body'
        self.assertEqual((code, given), (0, ['-b', '--factory-startup', '-P', 'qa/bending_qa/run_bending_qa.py', '--', '--standin', '--out', out, '--video']))
        for line in ('Everything passes.', '  PASS  Water Jet', '          Leg to leg: 1 mm', f'open {out}/report.md', f'open {out}/water_stone_showcase.mp4'):
            self.assertIn(line, text.splitlines())
        self.assertNotIn('Fra:1', text)
        saved = source(self.at('kit folder', out, 'log.txt'))
        self.assertIn('Fra:1', saved)
        self.assertIn('warning on stderr', saved)
        self.assertEqual(os.listdir(self.at('kit folder', out)), ['log.txt'])

    def test_dragged_in_file(self):
        """Terminal puts a backslash before every special character and a space at the end; others use quotes."""
        for name in ('Athlete V68 (Fit 1.4).blend', "Tim's & new.blend"):
            path = self.at(name)
            open(path, 'w').close()
            dragged = re.sub(r"([ ()&'])", r'\\\1', path) + ' '
            for answer in (dragged, f'"{path}"', *([f"'{path}'"] if "'" not in path else [])):
                code, text, given = self.start(answer)
                self.assertEqual((code, given and given[:2]), (0, ['-b', path]), answer + text)
                self.assertEqual(given[2:], ['-P', 'qa/bending_qa/run_bending_qa.py', '--', '--out', 'qa/bending_qa/results/' + name[:-6], '--video'])

    def test_file_as_an_argument(self):
        open(self.at('My V68.blend'), 'w').close()
        code, _, given = self.start('', 'My V68.blend')
        self.assertEqual((code, given[1]), (0, self.at('My V68.blend')))

    def test_wrong_files(self):
        for answer, words in ((self.at('gone.blend'), 'There is no such file'), (self.script, 'This is not a .blend file')):
            code, text, given = self.start(re.sub(' ', r'\\ ', answer))
            self.assertEqual((code, given), (2, None))
            self.assertIn(words, text)

    def test_results(self):
        code, text, _ = self.start(FAKE_CODE='1')
        self.assertEqual(code, 0)                                 # it did its work; the checks speak for themselves
        self.assertIn('Some checks failed.', text)
        self.assertIn('open qa/bending_qa/results/test_body/report.md', text)
        for broken in ('2', '139'):
            code, text, _ = self.start(FAKE_CODE=broken)
            self.assertEqual(code, 2)
            self.assertIn('It could not finish.', text)
            self.assertNotIn('open ', text)

    def test_which_blender(self):
        code, text, _ = self.start(FAKE_VERSION='5.1.0')
        self.assertEqual(code, 0)
        self.assertIn('Note: this was made for Blender 4.3.2, but found 5.1.0.', text)
        apps = self.at('Applications', 'Blender 4.3.app', 'Contents', 'MacOS')
        os.makedirs(apps)
        write_program(os.path.join(apps, 'Blender'), source(self.at('bin', 'blender')).replace('${FAKE_VERSION:-4.3.2}', '4.3.2'))
        _, text, given = self.start(FAKE_VERSION='5.1.0')         # the right one is preferred, wherever it is
        self.assertNotIn('Note:', text)
        self.assertTrue(given)
        os.remove(self.at('bin', 'blender'))
        self.assertEqual(self.start()[0], 0)
        shutil.rmtree(self.at('Applications'))
        if not os.path.exists('/Applications'):
            code, text, _ = self.start()
            self.assertEqual(code, 2)
            self.assertIn('Blender was not found.', text)


class Runner(unittest.TestCase):
    """run_tests.py tells good test files from failing, crashing and empty ones, and says what it left out."""

    FILES = {'test_good.py': 'print("Ran 3 tests in 0.1s")', 'test_bad.py': 'print("=" * 70 + "\\nFAIL: test_x\\nAssertionError: 1 != 2\\nRan 2 tests"); raise SystemExit(1)',
             'test_crash.py': 'import os; os._exit(0)', 'test_blend.py': 'print("Ran 5 tests in 0.1s")'}

    def go(self, names, *options, blender=None):
        with tempfile.TemporaryDirectory() as tmp:
            os.makedirs(os.path.join(tmp, 'a', 'b', 'tests'))
            for n, text in self.FILES.items():
                write_program(os.path.join(tmp, 'a', 'b', 'tests', n), text)
            fake = os.path.join(tmp, 'blender')
            write_program(fake, f'#!/bin/sh\n[ "$1" = --version ] && echo "Blender {blender}" || echo "Ran 5 tests, $7"\n')
            groups = [(n, 'about ' + n, 'blender' if 'blend' in n else 'python', 2 if 'blend' in n else 1) for n in names]
            out, options = io.StringIO(), [*options, *(['--blender', fake] if blender else [])]
            with mock.patch.multiple(run_tests, HERE=os.path.join(tmp, 'a', 'b'), GROUPS=groups, MAC='/nowhere'), \
                    mock.patch.object(run_tests.shutil, 'which', lambda _: None), mock.patch.dict(os.environ, BLENDER=''), \
                    mock.patch('sys.argv', ['run_tests.py', *options]), redirect_stdout(out), redirect_stderr(out):
                try:
                    return run_tests.main(), out.getvalue()
                except SystemExit as e:
                    return e.code, out.getvalue()

    def test_all_good(self):
        code, text = self.go(['test_good.py'])
        self.assertEqual(code, 0, text)
        self.assertIn('All tests pass: 3 tests', text)

    def test_failure_and_crash(self):
        """Also a test file that ends quietly without having run anything counts as failed."""
        code, text = self.go(['test_good.py', 'test_bad.py', 'test_crash.py'])
        self.assertEqual(code, 1)
        self.assertIn('AssertionError: 1 != 2', text)
        self.assertIn('Something failed: 5 tests', text)
        self.assertIn('2 of 3 groups failed', text)

    def test_without_blender(self):
        code, text = self.go(['test_good.py', 'test_blend.py'])
        self.assertEqual(code, 0)
        self.assertIn('SKIP  blend', text)
        self.assertIn('NOT tested, because Blender is missing: 1 groups', text)
        self.assertEqual(self.go(['test_blend.py'])[0], 1)        # nothing was tested, so nothing is claimed
        self.assertEqual(self.go(['test_good.py'], '--blender', '/nowhere/blender')[0], 2)

    @unittest.skipUnless(shutil.which('sh'), 'needs a Unix shell')
    def test_with_blender(self):
        code, text = self.go(['test_good.py', 'test_blend.py'], blender='4.3.2')
        self.assertEqual((code, text.count('PASS')), (0, 3), text)
        self.assertIn('All tests pass: 13 tests', text)
        self.assertIn('Note: this kit is made for Blender 4.3.2', self.go(['test_blend.py'], blender='5.0.1')[1])

    def test_groups_cover_every_file(self):
        files = {os.path.basename(f) for f in glob.glob(os.path.join(support.TESTS, 'test_*.py'))}
        self.assertEqual(files, {g[0] for g in run_tests.GROUPS})


if __name__ == '__main__':
    support.main(__name__)
