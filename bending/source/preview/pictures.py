"""The pictures in the guide, taken from the finished files.   python3 bending/source/preview/pictures.py [fighters|moves|air]

  bending/pictures/fighters.jpg   the five fighters side by side
  bending/pictures/moves.jpg      a few moments out of the moves
  bending/pictures/air_moves.jpg  the twelve moves that Air has beside the 100, four moments of each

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

# the twelve further moves of Air: four frames of each, from the wind-up to the landing
AIR = {'Air_Crescent_Kick': (10, 20, 26, 38), 'Air_Butterfly_Kick': (11, 22, 28, 40), 'Air_Tornado_Sweep_Kick': (9, 17, 24, 35),
       'Air_Flying_Double_Kick': (10, 21, 28, 41), 'Air_Back_Snap_Kick': (6, 14, 20, 32), 'Air_Blade_Volley': (7, 12, 22, 35),
       'Air_Wind_Tunnel': (12, 24, 34, 58), 'Air_Cyclone_Shield': (8, 21, 34, 46), 'Air_Updraft_Launch': (8, 16, 24, 38),
       'Air_Glider_Hover': (1, 19, 37, 55), 'Air_Spiral_Counter': (8, 17, 28, 40), 'Air_Hurricane_Finisher': (20, 48, 62, 88)}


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
    only = sys.argv[1:] or ['fighters', 'moves', 'air']
    with ThreadPoolExecutor(2) as pool:
        if 'fighters' in only:
            idle = {'stone': 'Idle_Stone', 'earth': 'Idle_Earth', 'water': 'Idle_Water', 'fire': 'Idle_Fire', 'air': 'Idle_Air'}
            got = list(pool.map(lambda f: shoot(f, idle[f], 1, 'quarter', (300, 520), -14, 1.02), FIGHTERS))
            sheet('fighters.jpg', [g[0] for g in got], 5, [f.capitalize() for f in FIGHTERS], 88)
        if 'moves' in only:
            got = list(pool.map(lambda m: shoot(*m[:4], (300, 300), *m[4:], fit=('--fit',)), MOVES))
            sheet('moves.jpg', [g[0] for g in got], 5, [g[1] for g in got])
        if 'air' in only:
            jobs = [('air', clip, frame, 'quarter', (200, 236)) for clip, frames in AIR.items() for frame in frames]
            got = list(pool.map(lambda j: shoot(*j, fit=('--fit',)), jobs))
            sheet('air_moves.jpg', [g[0] for g in got], 8, [t if j[2] == AIR[j[1]][0] else f'frame {j[2]}' for (_, t), j in zip(got, jobs)], 84)


if __name__ == '__main__':
    main()
