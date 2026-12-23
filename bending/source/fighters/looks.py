"""What a game needs to give a fighter another skin tone or hair colour without another file of the fighter (numpy + Pillow).

python3 bending/source/fighters/looks.py [stone earth water fire air]                 (no names: all five; about a minute)

skin.py paints in layers that multiply, and every painted hair is a step toward one ink. So a new tone is a multiplication, if one knows for
every pixel how much of it is ink. That is written down here, small enough for the web, in bending/skins/:
  <fighter>_ink.jpg     red: ink of brows, beard and stubble; green: ink of the scalp as it is; blue: ink of a scalp with cropped hair
  <fighter>_zones.jpg   red: palms, and on the head the shade below the edge of long hair; green: lips; blue: nails
  skins.json            the tones on offer, and the colours that each fighter was painted with
The shader that puts it together is ../../game/looks.ts.
"""
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor

for _v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS'):
    os.environ.setdefault(_v, '1')
import numpy as np                                                # noqa: E402
from PIL import Image                                             # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import body as human                                              # noqa: E402
import recipes as book                                            # noqa: E402
import rig                                                        # noqa: E402
import skin                                                       # noqa: E402

OUT = os.path.join(rig.ROOT, 'bending', 'skins')
PIXELS = 1024
# sRGB, light on it taken away; palms, lips and nails go with the tone
TONES = {
    'fair': dict(name='Fair', tone=[214, 169, 145], palm=[220, 170, 148], lips=[176, 106, 98], nails=[226, 184, 168]),
    'beige': dict(name='Warm beige', tone=[204, 156, 126], palm=[212, 162, 136], lips=[162, 98, 86], nails=[216, 170, 148]),
    'olive': dict(name='Olive', tone=[174, 131, 96], palm=[194, 147, 114], lips=[142, 90, 74], nails=[200, 156, 128]),
    'golden': dict(name='Golden brown', tone=[150, 102, 68], palm=[184, 131, 98], lips=[126, 78, 62], nails=[186, 138, 110]),
    'brown': dict(name='Rich brown', tone=[106, 70, 50], palm=[166, 115, 90], lips=[102, 64, 54], nails=[156, 110, 90]),
    'ebony': dict(name='Deep ebony', tone=[80, 53, 41], palm=[148, 102, 82], lips=[84, 55, 49], nails=[130, 94, 80])}


def make(who):
    t0, recipe = time.time(), book.everyone()[who]
    person = human.fit_body({**recipe, 'name': who})
    look = {k: v for k, v in recipe['skin'].items() if k != 'body'}
    c, *_ = skin.paint(person, look, np.zeros(len(person.design)), look.get('hair', (30, 24, 21)))
    Q, P = c.Q, c.P
    face, seed = c.piece == skin.HEAD, look.get('seed', 1)
    # the scalp of someone with cropped hair, as paint() does it
    soft, mid = skin.noise(P, .013, seed), skin.noise(P, .0045, seed + 1)
    scalp = skin.hair_zone(Q, .02 * soft + .02 * mid, look.get('recede', 0.)) * face
    from_crown = P - np.float32([0, person.landmarks['crown'][1] - .012, person.landmarks['ear_l'][2] - .02])
    way = from_crown + np.float32([0, 0, .06]) * (Q[:, 1:2] > 8) - np.float32([0, .05, 0])
    left = (1 - scalp ** 2 * .66) * (1 - .9 * skin.strokes(c, scalp * 260, way, .0017, seed + 32, .6, .1))
    if not look.get('cropped') and look.get('sideburns'):
        left *= 1 - skin.sideburn_zone(Q) ** 2 * face * .40
    os.makedirs(OUT, exist_ok=True)
    files = {}
    for name, three in (('ink', (c.inked, c.scalped, 1 - left)), ('zones', (np.maximum(c.palm, c.fringe), c.mouth, c.nail))):
        im = skin.flood(np.stack([c.image(np.asarray(v, np.float32)) for v in three], -1), c.mask)
        files[name] = f'skins/{who}_{name}.jpg'
        im = Image.fromarray(np.round(np.clip(im, 0, 1) * 255).astype(np.uint8)).resize((PIXELS, PIXELS), Image.LANCZOS)
        im.save(os.path.join(OUT, f'{who}_{name}.jpg'), quality=88, subsampling=0, optimize=True)
    world = person.rest_landmarks
    ear, crown = (world['ear_l'][1] + world['ear_r'][1]) / 2, world['crown'][1]
    keep = {k: list(look[k]) for k in ('tone', 'palm', 'lips', 'nails')}
    return who, dict(**keep, hair=list(recipe['hair']['colour']), ink=list(look.get('hair', (30, 24, 21))), fade=[round(float(ear - .006), 4), round(float(ear + .36 * (crown - ear)), 4)], masks=files), time.time() - t0


def main(names):
    names = names or list(book.load())
    path = os.path.join(OUT, 'skins.json')
    table = json.load(open(path))['of'] if os.path.exists(path) else {}
    with ProcessPoolExecutor(min(len(names), os.cpu_count() or 1, 4)) as pool:
        for who, entry, seconds in pool.map(make, names):
            table[who] = entry
            print(f'{who}: {seconds:.0f} s, {sum(os.path.getsize(os.path.join(rig.ROOT, "bending", f)) for f in entry["masks"].values()) / 1e3:.0f} kB', flush=True)
    line = lambda t: ',\n'.join(f'  {json.dumps(k)}: {json.dumps(v)}' for k, v in t.items())
    with open(path, 'w') as f:
        f.write('{"tones": {\n' + line(TONES) + '},\n"of": {\n' + line({k: table[k] for k in book.load() if k in table}) + '}}\n')


if __name__ == '__main__':
    main(sys.argv[1:])
