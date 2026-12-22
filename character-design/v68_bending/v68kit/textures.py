"""Procedural texture set (numpy only, written as PNG). Tiles are made at real size so detail is physically scaled.

  skin_micro   3 cm tile    pores ~0.55 mm apart, fine crossing lines   (normal, roughness)
  weave        6 cm tile    2/1 twill, 16 threads per cm, near-black    (colour, normal, ORM)
  matte        6 cm tile    plain weave underlayer                      (colour, normal, ORM)
  folds        60 cm tile   creases, faded crowns and dust in the cloth (normal, wear factor: mid grey = unchanged)
  leather      12 cm tile   grain and creases                           (colour, normal, ORM)
  strap        12 cm long, full strap width, two stitch rows            (colour, normal, ORM)
  iris         eye map: sclera, veins, limbal ring, iris fibres, pupil  (colour, normal, roughness)
  hair_card    strand card                                              (colour + alpha, normal)
"""
import os
import struct
import zlib
import numpy as np

SIZES = dict(skin_micro=.03, weave=.06, matte=.06, folds=.60, leather=.12, strap=.12)     # metres per tile


def png(path, a):
    a = np.clip(np.asarray(a) * 255 + .5, 0, 255).astype(np.uint8)
    if a.ndim == 2:
        a = a[..., None]
    h, w, c = a.shape
    raw = np.hstack([np.zeros((h, 1), np.uint8), a.reshape(h, -1)]).tobytes()
    ch = lambda t, d: struct.pack('>I', len(d)) + t + d + struct.pack('>I', zlib.crc32(t + d))
    with open(path + '.part', 'wb') as f:                                # finished files only: another process may be reading
        f.write(b'\x89PNG\r\n\x1a\n' + ch(b'IHDR', struct.pack('>IIBBBBB', w, h, 8, {1: 0, 3: 2, 4: 6}[c], 0, 0, 0)) +
                ch(b'IDAT', zlib.compress(raw, 6)) + ch(b'IEND', b''))
    os.replace(path + '.part', path)
    return path


def noise(n, lo, hi, seed, stretch=(1, 1)):
    """Tiling band-limited noise with features between lo and hi cycles per tile, range about -1..1."""
    r = np.random.default_rng(seed)
    f = np.hypot(np.fft.fftfreq(n)[:, None] * n * stretch[1], np.fft.fftfreq(n)[None] * n * stretch[0])
    m = np.exp(-.5 * ((np.log(np.maximum(f, 1e-3)) - np.log(np.sqrt(lo * hi))) / max(np.log(hi / lo) / 2, .1)) ** 2)
    m[0, 0] = 0
    x = np.fft.ifft2(np.fft.fft2(r.normal(size=(n, n))) * m).real
    return x / (x.std() * 2.5)


def cells(n, count, seed):
    """Tiling cell pattern: distance to the nearest and second nearest point, in units of the mean spacing."""
    g = int(round(np.sqrt(count)))
    r = np.random.default_rng(seed)
    jit = r.uniform(.12, .88, (g, g, 2))
    y, x = np.mgrid[0:n, 0:n] / n * g
    iy, ix = y.astype(int), x.astype(int)
    d1, d2 = np.full((n, n), 9.), np.full((n, n), 9.)
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            j = jit[(iy + dy) % g, (ix + dx) % g]
            d = np.hypot(iy + dy + j[..., 0] - y, ix + dx + j[..., 1] - x)
            d2 = np.where(d < d1, d1, np.minimum(d2, d))
            d1 = np.minimum(d1, d)
    return d1, d2


def normal(height_m, tile_m):
    """Tangent normal map (OpenGL, +Y up) from a height field in metres."""
    n = height_m.shape[0]
    px = tile_m / n
    dx = (np.roll(height_m, -1, 1) - np.roll(height_m, 1, 1)) / (2 * px)
    dy = (np.roll(height_m, -1, 0) - np.roll(height_m, 1, 0)) / (2 * px)
    v = np.stack([-dx, dy, np.ones_like(dx)], -1)                         # image rows go down, V goes up
    return v / np.linalg.norm(v, axis=-1, keepdims=True) * .5 + .5


def lin_srgb(c):
    c = np.clip(c, 0, 1)
    return np.where(c < .0031308, c * 12.92, 1.055 * c ** (1 / 2.4) - .055)


def srgb_lin(c):
    return np.where(c < .04045, c / 12.92, ((c + .055) / 1.055) ** 2.4)


def smooth(a, b, x):
    t = np.clip((x - a) / (b - a), 0, 1)
    return t * t * (3 - 2 * t)


def skin_micro(d, n=1024):
    T = SIZES['skin_micro']
    d1, d2 = cells(n, (T / .00055) ** 2 / 1.0, 3)
    pore = -np.exp(-(d1 / .22) ** 2)
    lines = -np.exp(-((d2 - d1) / .13) ** 2)                              # fine polygonal furrows between pores
    big = noise(n, 14, 40, 5)
    h = pore * 26e-6 + lines * 14e-6 + big * 15e-6 + noise(n, 120, 260, 6) * 3e-6
    png(os.path.join(d, 'skin_micro_normal.png'), normal(h, T))
    png(os.path.join(d, 'skin_micro_rough.png'), np.clip(.5 + .16 * lines + .22 * pore + .10 * big, 0, 1))


def cloth(d, name, twill, base, warm, seed, threads=96, n=1024):
    """Woven cloth from real thread geometry: over / under order, round threads, twist fibres, slubs."""
    T = SIZES[name]
    y, x = (np.mgrid[0:n, 0:n] + .5) / n
    wob = noise(n, 3, 10, seed) * .10
    u, v = x * threads + wob, y * threads + np.roll(wob, 37, 0)
    iu, iv = np.floor(u).astype(int), np.floor(v).astype(int)
    over = ((iu + iv) % 3 != 0) if twill else ((iu + iv) % 2 == 0)       # warp on top?
    fu, fv = u % 1 - .5, v % 1 - .5
    rnd = np.random.default_rng(seed)
    tw, tf = rnd.normal(0, 1, threads), rnd.normal(0, 1, threads)        # thread-to-thread variation
    warp, weft = np.sqrt(np.clip(1 - (fu / .50) ** 2, 0, 1)), np.sqrt(np.clip(1 - (fv / .50) ** 2, 0, 1))
    bow = lambda a: np.cos(a * np.pi) ** .5
    h = np.where(over, warp * (.55 + .45 * bow(fv)), weft * (.55 + .45 * bow(fu)))
    twist = np.where(over, np.sin((fv * 2.2 + fu * 1.4) * 2 * np.pi), np.sin((fu * 2.2 + fv * 1.4) * 2 * np.pi))
    fibre = noise(n, 150, 400, seed + 1)
    hm = (h * .16 + twist * .012 + fibre * .018) * 1e-3
    png(os.path.join(d, name + '_normal.png'), normal(hm, T))
    thread = np.where(over, tw[iu % threads], tf[iv % threads])
    worn = smooth(.75, 1., h) * np.clip(.5 + noise(n, 2, 7, seed + 2), 0, 1)   # crowns of the threads fade first
    lum = (.55 + .55 * h) * (1 + .10 * thread + .12 * fibre + .10 * noise(n, 2, 9, seed + 3))
    col = np.array(base) * lum[..., None] * (1 - .55 * worn[..., None]) + np.array(warm) * (.55 * worn * lum)[..., None]
    png(os.path.join(d, name + '_color.png'), lin_srgb(col))
    ao = .55 + .45 * smooth(.0, .8, h)
    rough = np.clip(.86 - .10 * worn + .05 * fibre, 0, 1)
    png(os.path.join(d, name + '_orm.png'), np.stack([ao, rough, np.zeros_like(ao)], -1))


def shifted(a, dx, dy):
    """Tiling bilinear lookup of image a at positions moved by dx, dy pixels."""
    n = a.shape[0]
    y, x = np.mgrid[0:n, 0:n]
    x, y = x + dx, y + dy
    ix, iy = np.floor(x).astype(int), np.floor(y).astype(int)
    u, v = x - ix, y - iy
    p = lambda i, j: a[(iy + j) % n, (ix + i) % n]
    return (p(0, 0) * (1 - u) + p(1, 0) * u) * (1 - v) + (p(0, 1) * (1 - u) + p(1, 1) * u) * v


def folds(d, n=1024):
    """What years on the road do to cloth: creases that run together and fade out, worn crowns, dust in the valleys."""
    T = SIZES['folds']
    wx, wy = noise(n, 2, 6, 51) * n * .035, noise(n, 2, 6, 52) * n * .035
    h = noise(n, 2, 5, 53) * 2.2e-3
    crown = np.zeros((n, n))
    for lo, hi, st, seed, depth, thin in ((3, 7, (1, 2.4), 54, 2.6e-3, .30), (3, 7, (2.2, 1), 55, 1.7e-3, .30), (8, 18, (1, 1.8), 56, .9e-3, .26), (8, 18, (1.8, 1), 57, .7e-3, .26)):
        a = shifted(noise(n, lo, hi, seed, st), wx, wy)
        r = np.exp(-(a / thin) ** 2) * smooth(-.25, .55, shifted(noise(n, 2, 6, seed + 20), wy, wx))
        h += r * depth
        crown = np.maximum(crown, r * (depth / 2.6e-3) ** .5)
    h += noise(n, 30, 90, 60) * .10e-3
    patch = noise(n, 1.5, 5, 61)
    wear = .5 + .17 * crown + .17 * smooth(.0, .9, patch) - .10 * smooth(.0, .9, -patch) + .05 * noise(n, 40, 140, 62)
    png(os.path.join(d, 'folds_normal.png'), normal(h, T))
    png(os.path.join(d, 'folds_wear.png'), np.clip(wear, 0, 1))


def grain(n, T, seed):
    d1, d2 = cells(n, (T / .0016) ** 2, seed)
    e1, e2 = cells(n, (T / .0042) ** 2, seed + 1)
    crease = np.exp(-((e2 - e1) / .10) ** 2) * np.clip(.5 + noise(n, 2, 6, seed + 2), 0, 1)
    h = smooth(.02, .45, d2 - d1) * .09 - crease * .13 + noise(n, 2, 6, seed + 3) * .10
    return h, crease


def leather(d, n=1024):
    for name, stitched in (('leather', False), ('strap', True)):
        T = SIZES[name]
        h, crease = grain(n, T, 21)
        y, x = (np.mgrid[0:n, 0:n] + .5) / n
        wear = np.clip(.45 + .8 * noise(n, 1.5, 5, 25), 0, 1)
        dark, mid, worn = np.array([.030, .014, .007]), np.array([.105, .047, .021]), np.array([.24, .125, .062])
        t = np.clip(.45 + 2.2 * h + .25 * noise(n, 4, 20, 26), 0, 1)
        col = dark + (mid - dark) * t[..., None] + (worn - mid) * (wear * smooth(.55, 1, t))[..., None] * .8
        rough = np.clip(.56 - .12 * wear + .22 * crease + .05 * noise(n, 30, 90, 27), 0, 1)
        ao = np.clip(1 - .5 * crease, 0, 1)
        hm = h * 1e-3
        if stitched:                                                      # U along the strap, V across
            e = np.minimum(y, 1 - y)
            edge = smooth(0, .07, e)
            col = col * (.35 + .65 * edge)[..., None] + worn * (.35 * np.exp(-((e - .035) / .02) ** 2) * wear)[..., None]
            groove = np.exp(-((e - .14) / .018) ** 2)
            hm = hm + (edge - 1) * .5e-3 - groove * .35e-3
            k = 20                                                        # 6 mm stitches
            fu = (x * k) % 1 - .5
            slant = (e - .14) / .020 + fu * .5 * np.sign(.5 - y)
            thread = np.exp(-(slant / .62) ** 4) * smooth(.46, .38, np.abs(fu))
            hole = np.exp(-(((np.abs(fu) - .47) / .05) ** 2 + ((e - .14) / .012) ** 2))
            rope = .8 + .2 * np.sin((fu * 4 + slant) * 2 * np.pi)
            col = col * (1 - thread[..., None]) + np.array([.36, .27, .17]) * (thread * rope)[..., None]
            col = col * (1 - .8 * hole[..., None])
            hm = hm + thread * .55e-3 * rope - hole * .4e-3
            rough = rough * (1 - thread) + .82 * thread
            ao = ao * (1 - .4 * groove * (1 - thread))
        png(os.path.join(d, name + '_color.png'), lin_srgb(col))
        png(os.path.join(d, name + '_normal.png'), normal(hm, T))
        png(os.path.join(d, name + '_orm.png'), np.stack([ao, rough, np.zeros_like(ao)], -1))


def iris(d, n=1024, centre=(.5, .5), radius=.105):
    """Eye map in the layout of the V68 / UBC eye mesh (iris centred, radius 0.105 of the map)."""
    y, x = (np.mgrid[0:n, 0:n] + .5) / n
    dx, dy = x - centre[0], (1 - y) - centre[1]
    r, a = np.hypot(dx, dy) / radius, np.arctan2(dy, dx)
    rng = np.random.default_rng(8)

    def rad(freqs, seed):                                                 # noise that runs along the iris fibres
        g = np.random.default_rng(seed)
        return sum(np.sin(a * k + g.uniform(0, 6.28) + r * g.normal(0, 1.4)) * g.uniform(.5, 1) for k in freqs) / len(freqs) ** .5
    fib = rad(rng.integers(40, 150, 26), 9)
    coarse = rad(rng.integers(5, 22, 12), 10)
    pupil = smooth(.36, .31, r + .008 * coarse)
    collar = np.exp(-((r - .52 - .035 * coarse) / .08) ** 2)
    amber, brown, deep = np.array([.150, .064, .020]), np.array([.046, .019, .008]), np.array([.016, .008, .005])
    k = np.clip(.42 + .26 * fib + .16 * coarse + .35 * collar, 0, 1)
    ic = brown * (1 - k[..., None]) + amber * k[..., None]
    limb = smooth(.74, 1.0, r)
    ic = ic * (1 - limb[..., None] * .9) + deep * limb[..., None] * .9
    ic = ic * (1 - pupil[..., None]) + .0015 * pupil[..., None]
    vein = np.zeros_like(r)
    for i in range(46):                                                   # veins: thin, branching in from the corners
        a0, r0 = rng.uniform(0, 6.283), rng.uniform(1.35, 2.2)
        w = a - a0 - .10 * np.sin(r * rng.uniform(3, 7) + i) - .05 * np.sin(r * 17 + i * 2)
        w = (w + np.pi) % (2 * np.pi) - np.pi
        vein = np.maximum(vein, np.exp(-(w * r / rng.uniform(.012, .026)) ** 2) * smooth(r0, r0 + 1.2, r) * rng.uniform(.3, 1))
    corner = smooth(1.7, 4.2, r)
    sc = np.array([.60, .55, .50]) * (1 - .18 * corner[..., None]) - vein[..., None] * np.array([.10, .28, .27])
    sc = sc * (1 - .55 * corner[..., None]) + np.array([.52, .21, .17]) * .55 * corner[..., None]
    m = smooth(1.06, .95, r)[..., None]
    col = sc * (1 - m) + ic * m
    png(os.path.join(d, 'eye_color.png'), lin_srgb(col))
    h = (fib * .3 + collar * .5) * m[..., 0] * (1 - pupil) * .0010
    png(os.path.join(d, 'eye_normal.png'), normal(h, .12))
    png(os.path.join(d, 'eye_rough.png'), np.clip(.10 + .10 * vein + .20 * corner, 0, 1))


def hair_card(d, n=512):
    y, x = (np.mgrid[0:n, 0:n] + .5) / n
    t = 1 - y                                                             # 0 = root, 1 = tip (V up)
    rng = np.random.default_rng(12)
    al, lum, hgt = np.zeros((n, n)), np.zeros((n, n)), np.zeros((n, n))
    for i in range(64):
        x0, end, root = rng.uniform(.06, .94), rng.uniform(.70, 1.0), rng.uniform(0, .20)
        cx = x0 + rng.normal(0, .045) * t + rng.normal(0, .05) * t * t + .006 * np.sin(t * 9 + i)
        w = .0125 * np.clip(1 - (t / end) ** 3, 0, 1) * np.clip((t - root) / .06, 0, 1) + 1e-5
        p = np.clip(1 - ((x - cx) / w) ** 2, 0, 1) * (t < end) * (t > root)
        s = np.sqrt(p)
        top = s > hgt
        hgt = np.where(top, s, hgt)
        lum = np.where(top & (p > 0), rng.uniform(.6, 1.35), lum)
        al = np.maximum(al, smooth(0, .5, p))
    col = np.array([.020, .013, .009]) * (np.maximum(lum, .7) * (.7 + .5 * t))[..., None]
    png(os.path.join(d, 'hair_card_color.png'), np.dstack([lin_srgb(col), al]))
    png(os.path.join(d, 'hair_card_normal.png'), normal(hgt * .00008, .02))


def generate(d, force=False):
    os.makedirs(d, exist_ok=True)
    mark = os.path.join(d, '.version')
    if not force and os.path.exists(mark) and open(mark).read() == '6':
        return d
    skin_micro(d)
    cloth(d, 'weave', True, (.0130, .0125, .0132), (.046, .040, .034), 31)
    cloth(d, 'matte', False, (.016, .0140, .0125), (.030, .026, .021), 41, threads=60)
    folds(d)
    leather(d)
    iris(d)
    hair_card(d)
    open(mark, 'w').write('6')
    return d
