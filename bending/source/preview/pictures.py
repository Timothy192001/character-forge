"""The two pictures in the guide, taken from the finished files.   python3 bending/source/preview/pictures.py [fighters|moves]

  bending/pictures/fighters.jpg   the five fighters side by side
  bending/pictures/moves.jpg      a few moments out of the moves

Set FORGE_BENDING=<folder> to take them from another folder. Needs Node (npm install once), Playwright and Pillow.
"""
import json
import os
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor

from PIL import Image, ImageDraw, ImageFont

HERE = os.path.dirname(os.path.abspath(__file__))
HOME = os.path.abspath(os.environ.get('FORGE_BENDING') or os.path.join(HERE, '..', '..'))
OUT = os.environ.get('PICTURES') or os.path.join(HERE, '..', '..', 'pictures')
FIGHTERS = ('stone', 'earth', 'water', 'fire', 'air')
BAR = 18                                                            # the line of writing above each picture of shoot.mjs
# fighter, move, frame, view, turn, how much closer
MOVES = (('stone', 'Earth_Splitstone', None, 'quarter', 0, 1.), ('earth', 'Earth_Boulder_Hurl', None, 'quarter', 0, 1.), ('stone', 'Stone_Mountain_Spikes_Twin_Fist', 30, 'quarter', 0, 1.),
         ('earth', 'Earth_Ground_Fissure', None, 'quarter', 0, 1.), ('stone', 'Dodge_Torso_Spin', 9, 'quarter', 0, 1.),
         ('water', 'Water_Whip_1', None, 'quarter', 0, 1.), ('water', 'Ice_Spikes_Thrust', None, 'quarter', 0, 1.), ('water', 'Water_Wave_Surf', 40, 'quarter', 0, 1.),
         ('fire', 'Fire_Spin_Kick', None, 'quarter', 0, 1.), ('fire', 'Fire_Lightning_Draw', None, 'quarter', 0, 1.),
         ('fire', 'Fire_Jab_Left', None, 'quarter', 0, 1.), ('air', 'Air_Cyclone_Spin', None, 'quarter', 0, 1.), ('air', 'Air_Wind_Leap', 33, 'quarter', 0, 1.),
         ('air', 'Air_Gale_Push', None, 'quarter', 0, 1.), ('earth', 'Sprint_Loop', 8, 'quarter', 0, 1.))


def font(size):
    for f in ('/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf', '/System/Library/Fonts/Supplemental/Arial Bold.ttf'):
        if os.path.exists(f):
            return ImageFont.truetype(f, size)
    return ImageFont.load_default()


def shoot(fighter, clip, frame, view, cell, turn=0, zoom=1., quality=2, fit=()):
    m = json.load(open(os.path.join(HOME, 'animation-manifest.json')))
    c = {**m['clips'], **m['extra_clips']}[clip]
    if frame is None:                                               # the moment of the blow, or of the effect
        frame = c['hit'][0] + 1 if c.get('hit') else c['fx'][0]['frame']
    with tempfile.TemporaryDirectory() as tmp:
        out = os.path.join(tmp, 'x.png')
        r = subprocess.run(['node', os.path.join(HERE, 'shoot.mjs'), '--out', out, '--fighter', f'{HOME}/fighters/{fighter}.glb', '--pack', os.path.join(HOME, c['file']), '--clip', clip,
                            '--frames', str(frame), '--views', view, '--cell', f'{cell[0]}x{cell[1]}', '--turn', str(turn), '--zoom', str(zoom), '--quality', str(quality), '--light', 'studio', '--plain', *fit],
                           capture_output=True, text=True)
        if r.returncode:
            sys.exit(f'{clip}: {r.stderr[-400:]}')
        return Image.open(out).convert('RGB').crop((0, BAR, cell[0] * quality, BAR + cell[1] * quality)).resize(cell, Image.LANCZOS), c['title']


def sheet(name, pictures, columns, words, quality=86):
    w, h = pictures[0].size
    rows = -(-len(pictures) // columns)
    im = Image.new('RGB', (w * columns, h * rows))
    d = ImageDraw.Draw(im)
    for i, (p, t) in enumerate(zip(pictures, words)):
        x, y = i % columns * w, i // columns * h
        im.paste(p, (x, y))
        d.text((x + 13, y + h - 29), t, font=font(15), fill=(30, 28, 26))
        d.text((x + 12, y + h - 30), t, font=font(15), fill=(250, 246, 238))
    os.makedirs(OUT, exist_ok=True)
    path = os.path.normpath(os.path.join(OUT, name))
    im.save(path, quality=quality, optimize=True, progressive=True)
    print(f'{os.path.relpath(path)}  {im.width}x{im.height}, {os.path.getsize(path) / 1000:.0f} kB')


def main():
    only = sys.argv[1:] or ['fighters', 'moves']
    with ThreadPoolExecutor(2) as pool:
        if 'fighters' in only:
            idle = {'stone': 'Idle_Stone', 'earth': 'Idle_Earth', 'water': 'Idle_Water', 'fire': 'Idle_Fire', 'air': 'Idle_Air'}
            got = list(pool.map(lambda f: shoot(f, idle[f], 1, 'quarter', (300, 520), -14, 1.02), FIGHTERS))
            sheet('fighters.jpg', [g[0] for g in got], 5, [f.capitalize() for f in FIGHTERS], 88)
        if 'moves' in only:
            got = list(pool.map(lambda m: shoot(*m[:4], (300, 300), *m[4:], fit=('--fit',)), MOVES))
            sheet('moves.jpg', [g[0] for g in got], 5, [g[1] for g in got])


if __name__ == '__main__':
    main()
