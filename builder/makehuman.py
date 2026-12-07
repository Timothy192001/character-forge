# MakeHuman body support (groundwork; CC0 assets from the MakeHuman project).
#
# What MakeHuman gives us: one realistic base body mesh (base.obj) and thousands of "targets": small
# files that each move some vertices (a bigger nose, an older face, more muscle...). A character is
# the base mesh plus a weighted sum of targets. The big body sliders ("macro" sliders: gender, age,
# muscle, weight, height, proportions) each pick and blend a family of targets.
#
# This file: find the downloaded packs, read the base mesh and targets, and compute the macro
# blend. Fitting the result onto our skeleton (so the animations, armour and movement code work)
# comes next, once the real files are here.
#
#   python3 builder/makehuman.py find            where are the MakeHuman files?
#   python3 builder/makehuman.py unpack          unzip the packs from the character-forge folder
#   python3 builder/makehuman.py test            check the blending maths on made-up data
import sys, os, gzip, io, re, zipfile, tarfile, json, numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
MH_DIR = os.path.join(ROOT, 'assets', 'makehuman')


# ---------------- finding and unpacking the downloads ----------------
def downloads():
    """The MakeHuman zips Tim dropped into the character-forge folder (any name)."""
    out = []
    for f in sorted(os.listdir(ROOT)):
        n = f.lower()
        if n.endswith('.zip') and ('makehuman' in n or 'mpfb' in n or 'skins' in n):
            out.append(os.path.join(ROOT, f))
    return out


def unpack():
    os.makedirs(MH_DIR, exist_ok=True)
    for z in downloads():
        name = os.path.splitext(os.path.basename(z))[0]
        dest = os.path.join(MH_DIR, name)
        if os.path.isdir(dest): print('already unpacked', name); continue
        with zipfile.ZipFile(z) as zf: zf.extractall(dest)
        print('unpacked', name)
    # MPFB may keep its targets as compressed bundles inside the add-on
    for root, _, files in os.walk(MH_DIR):
        for f in files:
            if f.endswith(('.tar.gz', '.tgz')) and 'target' in f.lower():
                d = os.path.join(root, f + '.d')
                if not os.path.isdir(d):
                    with tarfile.open(os.path.join(root, f)) as tf: tf.extractall(d)
                    print('unpacked', f)


def find():
    """Locate the base mesh and the target folder inside whatever was unpacked."""
    base, targets = None, None
    for root, dirs, files in os.walk(MH_DIR):
        if base is None and 'base.obj' in files: base = os.path.join(root, 'base.obj')
        if targets is None and os.path.basename(root) == 'targets' and 'macrodetails' in dirs: targets = root
    return {'base': base, 'targets': targets}


# ---------------- reading ----------------
def read_obj(path):
    """Vertices, faces (as vertex index lists, quads kept), uv, and the group each face is in."""
    V, VT, F, FT, G = [], [], [], [], []
    group = ''
    with open(path) as f:
        for line in f:
            if line.startswith('v '): V.append([float(x) for x in line.split()[1:4]])
            elif line.startswith('vt '): VT.append([float(x) for x in line.split()[1:3]])
            elif line.startswith('g '): group = line.split(None, 1)[1].strip()
            elif line.startswith('f '):
                parts = [p.split('/') for p in line.split()[1:]]
                F.append([int(p[0]) - 1 for p in parts])
                FT.append([int(p[1]) - 1 if len(p) > 1 and p[1] else -1 for p in parts])
                G.append(group)
    return {'V': np.array(V, float), 'VT': np.array(VT, float) if VT else None, 'F': F, 'FT': FT, 'G': G}


def read_target(path):
    """A target: vertex indices and their offsets. Text lines 'index dx dy dz' (.target or .target.gz)."""
    op = gzip.open if path.endswith('.gz') else open
    idx, d = [], []
    with op(path, 'rt') as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith('#'): continue
            p = line.split()
            idx.append(int(p[0])); d.append([float(p[1]), float(p[2]), float(p[3])])
    return np.array(idx, int), np.array(d, float).reshape(-1, 3)


def target_index(targets_dir):
    """Every target file under the folder, by name without extension (e.g. 'universal-male-young-...')."""
    out = {}
    for root, _, files in os.walk(targets_dir):
        for f in files:
            m = re.match(r'(.+)\.target(\.gz)?$', f)
            if m: out[os.path.relpath(os.path.join(root, m.group(1)), targets_dir)] = os.path.join(root, f)
    return out


# ---------------- the macro sliders (as in MakeHuman) ----------------
# All sliders run 0..1. gender: 0 female .. 1 male. age: 0 = 1 year, 0.1875 = 11, 0.5 = 25, 1 = 90.
# muscle, weight, height, proportions: 0.5 = average.
def _three(v, lo, mid, hi):
    """Weights for a 0..1 slider whose middle is 'average' (min / average / max)."""
    if v < 0.5: return {lo: 1 - v / 0.5, mid: v / 0.5}
    return {mid: 1 - (v - 0.5) / 0.5, hi: (v - 0.5) / 0.5}


def macro_parts(gender, age, muscle, weight):
    g = {'female': 1 - gender, 'male': gender}
    if age < 0.1875: a = {'baby': 1 - age / 0.1875, 'child': age / 0.1875}
    elif age < 0.5: a = {'child': 1 - (age - 0.1875) / 0.3125, 'young': (age - 0.1875) / 0.3125}
    else: a = {'young': 1 - (age - 0.5) / 0.5, 'old': (age - 0.5) / 0.5}
    m = _three(muscle, 'minmuscle', 'averagemuscle', 'maxmuscle')
    w = _three(weight, 'minweight', 'averageweight', 'maxweight')
    return g, a, m, w


def macro_weights(gender=1.0, age=0.5, muscle=0.5, weight=0.5, height=0.5, proportions=0.5):
    """{target name: weight} for the macro sliders, using MakeHuman's target naming."""
    g, a, m, w = macro_parts(gender, age, muscle, weight)
    out = {}
    for gk, gv in g.items():
        for ak, av in a.items():
            for mk, mv in m.items():
                for wk, wv in w.items():
                    k = gv * av * mv * wv
                    if k < 1e-6: continue
                    out[f'macrodetails/universal-{gk}-{ak}-{mk}-{wk}'] = out.get(f'macrodetails/universal-{gk}-{ak}-{mk}-{wk}', 0) + k
                    if height != 0.5:
                        hk = 'maxheight' if height > 0.5 else 'minheight'
                        out[f'macrodetails/height/{gk}-{ak}-{mk}-{wk}-{hk}'] = k * abs(height - 0.5) * 2
                    if proportions != 0.5:
                        pk = 'idealproportions' if proportions > 0.5 else 'uncommonproportions'
                        out[f'macrodetails/proportions/{gk}-{ak}-{mk}-{wk}-{pk}'] = k * abs(proportions - 0.5) * 2
    return {k: v for k, v in out.items() if v > 1e-6}


def apply_targets(base_V, weights, index, missing=None):
    """Base mesh + weighted targets. index: from target_index(). Unknown names are listed in missing."""
    V = base_V.copy()
    for name, k in weights.items():
        path = index.get(name)
        if path is None:
            if missing is not None: missing.append(name)
            continue
        idx, d = read_target(path)
        V[idx] += k * d
    return V


# ---------------- test on made-up data ----------------
def _test():
    import tempfile
    # weights always add up to 1 across the universal targets
    for args in [(1, 0.5, 0.5, 0.5), (0, 0.9, 0.1, 0.8), (0.3, 0.1, 1, 0), (0.5, 0.5, 0.5, 0.5)]:
        ws = macro_weights(*args)
        s = sum(v for k, v in ws.items() if '/universal-' in k)
        assert abs(s - 1) < 1e-9, (args, s)
    ws = macro_weights(1, 0.5, 0.5, 0.5)
    assert ws == {'macrodetails/universal-male-young-averagemuscle-averageweight': 1.0}, ws
    ws = macro_weights(1, 0.5, 1.0, 0.5, height=1.0)
    assert abs(ws['macrodetails/universal-male-young-maxmuscle-averageweight'] - 1) < 1e-9
    assert abs(ws['macrodetails/height/male-young-maxmuscle-averageweight-maxheight'] - 1) < 1e-9
    with tempfile.TemporaryDirectory() as d:
        os.makedirs(os.path.join(d, 'targets', 'macrodetails'))
        with open(os.path.join(d, 'base.obj'), 'w') as f:
            f.write('v 0 0 0\nv 1 0 0\nv 0 1 0\nv 0 0 1\nvt 0 0\nvt 1 0\nvt 0 1\ng body\nf 1/1 2/2 3/3\nf 1/1 3/3 4/1\n')
        with open(os.path.join(d, 'targets', 'macrodetails', 'universal-male-young-maxmuscle-averageweight.target'), 'w') as f:
            f.write('# test\n1 0.5 0 0\n')
        with gzip.open(os.path.join(d, 'targets', 'macrodetails', 'universal-male-young-averagemuscle-averageweight.target.gz'), 'wt') as f:
            f.write('2 0 0.2 0\n')
        ob = read_obj(os.path.join(d, 'base.obj'))
        assert ob['V'].shape == (4, 3) and len(ob['F']) == 2 and ob['G'][0] == 'body'
        idx = target_index(os.path.join(d, 'targets'))
        assert len(idx) == 2
        miss = []
        V = apply_targets(ob['V'], macro_weights(1, 0.5, 0.75, 0.5), idx, miss)
        assert np.allclose(V[1], [1.25, 0, 0]) and np.allclose(V[2], [0, 1.1, 0]) and not miss, (V, miss)
    print('makehuman tests: all passed')


if __name__ == '__main__':
    cmd = sys.argv[1] if len(sys.argv) > 1 else 'find'
    if cmd == 'test': _test()
    elif cmd == 'unpack': unpack(); print(json.dumps(find(), indent=2))
    else:
        print('downloads found:', [os.path.basename(z) for z in downloads()] or 'none yet')
        print(json.dumps(find() if os.path.isdir(MH_DIR) else {}, indent=2))
