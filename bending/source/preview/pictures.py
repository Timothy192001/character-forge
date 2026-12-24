"""The pictures in the guide, taken from the finished files.   python3 bending/source/preview/pictures.py [fighters|faces|battlegear|samurai|shirtless|outfits|skin|hair|gear|moves|fire|air|acrobatics|flips]

  bending/pictures/fighters.jpg   the five fighters side by side
  bending/pictures/faces.jpg      the expressions of all five
  bending/pictures/battlegear.jpg the four outfits without robes side by side; battlegear_moves.jpg a move in each
  bending/pictures/samurai.jpg    the armour of the four elements, samurai_moves.jpg a move in each
  bending/pictures/shirtless.jpg  the warrior outfit on all five, from in front and behind; shirtless_moves.jpg: a move in each
  bending/pictures/outfits.jpg    warrior, monk, wanderer, soldier and royal robes, each on all five
  bending/pictures/skin_tones.jpg the six skin tones (skin_faces.jpg: closer), on one and the same file
  bending/pictures/hairstyles.jpg the eight hairstyles in different colours; hair_and_hoods.jpg: below a hood and a headband
  bending/pictures/gear.jpg       gauntlets and accessories over the three outfits
  bending/pictures/moves.jpg      a few moments out of the moves
  bending/pictures/fire_moves.jpg the twelve newer fire moves, six moments of each
  bending/pictures/air_moves.jpg  the twelve moves that Air has beside the 100, four moments of each
  bending/pictures/acrobatics.jpg the flips of the double jump and the ground pound, moment by moment
  bending/pictures/flips.jpg      the four flips larger and without robes, so that knees and back can be seen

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
# outfit, whose it is, where he stands, a move in it with its frame
GEAR = (('stone', 'Earth and Stone', 'Idle_Stone', 'Earth_Splitstone', None), ('water', 'Water', 'Idle_Water', 'Ice_Spikes_Thrust', None),
        ('fire', 'Fire', 'Idle_Fire', 'Fire_Roundhouse_Kick', 17), ('air', 'Air', 'Idle_Air', 'Air_Flying_Double_Kick', 21))
# picture of the gear: whose, outfit, what is on, view, title
WORN = (('stone', '_samurai', 'forged,menpo,pauldrons', 'bust', 'Forged gauntlets, menpo, pauldrons'), ('water', '_battlegear', 'kote,headband', 'bust', 'Samurai kote, headband'),
        ('fire', '_battlegear', 'wraps,menpo,headband', 'bust', 'Martial wraps, menpo, headband'), ('air', '_samurai', 'forged,headband,pauldrons', 'bust', 'Forged gauntlets, headband, pauldrons'),
        ('stone', '', 'forged,pauldrons', 'quarter', 'Over the robe'), ('water', '_samurai', 'kote,menpo,cape', 'back34', 'Shoulder cape on armour'),
        ('fire', '', 'kote,menpo,cape', 'back34', 'Shoulder cape on a robe'), ('air', '_battlegear', 'wraps,headband,cape', 'quarter', 'Over battlegear'))
NEWER = (('warrior', 'Shirtless warrior'), ('monk', 'Monk gi'), ('wanderer', 'Desert wanderer'), ('soldier', 'Soldier bender'), ('royal', 'Royal robes'))
BLOW = {'stone': ('Earth_Splitstone', None), 'earth': ('Earth_Boulder_Hurl', None), 'water': ('Ice_Spikes_Thrust', None), 'fire': ('Fire_Roundhouse_Kick', 17), 'air': ('Air_Flying_Double_Kick', 21)}
TONES = ('fair', 'Fair'), ('beige', 'Warm beige'), ('olive', 'Olive'), ('golden', 'Golden brown'), ('brown', 'Rich brown'), ('ebony', 'Deep ebony')
# whose head, style, colour, skin (None: the own one), writing
HAIR = (('stone', 'shaved', 'black', None, 'Shaved'), ('fire', 'buzz', 'espresso', None, 'Buzz cut with a fade'), ('earth', 'crop', 'black', None, 'Textured crop'),
        ('fire', 'topknot', 'black', 'olive', 'Warrior topknot'), ('water', 'swept', 'blond', 'fair', 'Swept back'), ('air', 'braids', 'auburn', None, 'Warrior braids'),
        ('stone', 'locs', 'espresso', None, 'Locs'), ('water', 'ponytail', 'copper', 'beige', 'High ponytail'))
# fighter, move, frame, view, turn, how much closer
MOVES = (('stone', 'Earth_Splitstone', None, 'quarter', 0, 1.), ('earth', 'Earth_Boulder_Hurl', None, 'quarter', 0, 1.), ('stone', 'Stone_Mountain_Spikes_Twin_Fist', 30, 'quarter', 0, 1.),
         ('earth', 'Earth_Ground_Fissure', None, 'quarter', 0, 1.), ('stone', 'Dodge_Torso_Spin', 9, 'quarter', 0, 1.),
         ('water', 'Water_Whip_1', None, 'quarter', 0, 1.), ('water', 'Ice_Spikes_Thrust', None, 'quarter', 0, 1.), ('water', 'Water_Wave_Surf', 40, 'quarter', 0, 1.),
         ('fire', 'Fire_Spin_Kick', None, 'quarter', 0, 1.), ('fire', 'Fire_Lightning_Draw', None, 'quarter', 0, 1.),
         ('fire', 'Fire_Jab_Left', None, 'quarter', 0, 1.), ('air', 'Air_Cyclone_Spin', None, 'quarter', 0, 1.), ('air', 'Air_Wind_Leap', 33, 'quarter', 0, 1.),
         ('air', 'Air_Gale_Push', None, 'quarter', 0, 1.), ('earth', 'Sprint_Loop', 8, 'quarter', 0, 1.))

FIRE = {'Fire_Roundhouse_Kick': (6, 13, 15, 17, 20, 25), 'Fire_Spinning_Heel_Kick': (7, 15, 18, 20, 23, 34), 'Fire_Axe_Kick': (6, 14, 18, 23, 26, 30),
        'Fire_Tornado_Kick': (5, 15, 21, 26, 29, 43), 'Fire_Low_Sweep_Kick': (6, 14, 17, 20, 24, 35), 'Fire_Wall': (7, 17, 23, 27, 33, 39),
        'Fire_Whip_Lash': (9, 13, 16, 19, 28, 34), 'Fire_Shield_Disperse': (7, 10, 17, 26, 32, 37), 'Fire_Combustion_Blast': (10, 17, 25, 29, 31, 36),
        'Fire_Lightning_Charged': (12, 23, 46, 58, 70, 86), 'Fire_Jet_Hover': (11, 16, 24, 38, 54, 82), 'Fire_Combo_Barrage': (9, 15, 22, 34, 51, 64)}

# the twelve further moves of Air: four frames of each, from the wind-up to the landing
AIR = {'Air_Crescent_Kick': (10, 20, 26, 38), 'Air_Butterfly_Kick': (11, 22, 28, 40), 'Air_Tornado_Sweep_Kick': (9, 17, 24, 35),
       'Air_Flying_Double_Kick': (10, 21, 28, 41), 'Air_Back_Snap_Kick': (6, 14, 20, 32), 'Air_Blade_Volley': (7, 12, 22, 35),
       'Air_Wind_Tunnel': (12, 24, 34, 58), 'Air_Cyclone_Shield': (8, 21, 34, 46), 'Air_Updraft_Launch': (8, 16, 24, 38),
       'Air_Glider_Hover': (1, 19, 37, 55), 'Air_Spiral_Counter': (8, 17, 28, 40), 'Air_Hurricane_Finisher': (20, 48, 62, 88)}

# fighter, view, line of writing, ((move, frames), ...): one row each
ROWS = (('earth', 'side', 'Front flip', (('DoubleJump_FrontFlip', (1, 5, 8, 11, 14, 18, 22, 26, 29, 34)),)),
        ('fire', 'side', 'Back flip', (('DoubleJump_BackFlip', (1, 5, 8, 11, 14, 18, 22, 25, 29, 34)),)),
        ('water', 'front', 'Side flip left', (('DoubleJump_SideFlip_Left', (1, 6, 9, 12, 15, 19, 22, 25, 28, 34)),)),
        ('air', 'front', 'Side flip right', (('DoubleJump_SideFlip_Right', (1, 5, 8, 11, 14, 18, 22, 25, 29, 34)),)),
        ('stone', 'quarter', 'Ground pound', (('GroundPound_Drop', (1, 4, 6, 10, 18)), ('GroundPound_Impact', (4, 8, 12, 32, 43)))))
# the same without robes: outfit instead of fighter
FLIPS = tuple((f'{who}_battlegear', view, title, ((clip, (3, 6, 9, 12, 15, 18, 21, 24, land, land + 4)),)) for who, view, title, clip, land in (
    ('earth', 'side', 'Front flip', 'DoubleJump_FrontFlip', 29), ('fire', 'side', 'Back flip', 'DoubleJump_BackFlip', 29),
    ('water', 'front', 'Side flip left', 'DoubleJump_SideFlip_Left', 28), ('air', 'front', 'Side flip right', 'DoubleJump_SideFlip_Right', 29)))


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


def expressions(fighter, faces, cell=(300, 330)):
    """One fighter with several faces, in the light of the viewer."""
    with tempfile.TemporaryDirectory() as tmp:
        out = os.path.join(tmp, 'x.png')
        subprocess.run(['node', os.path.join(HERE, 'shoot.mjs'), '--out', out, '--fighter', f'{HOME}/fighters/{fighter}.glb', '--views', 'portrait', '--look', '--plain', '--cell',
                        f'{cell[0]}x{cell[1]}', '--quality', '2', '--face', '/'.join(faces), '--columns', str(len(faces))], check=True, capture_output=True)
        im = Image.open(out).convert('RGB').crop((0, BAR, cell[0] * 2 * len(faces), BAR + cell[1] * 2)).resize((cell[0] * len(faces), cell[1]), Image.LANCZOS)
    return [im.crop((i * cell[0], 0, (i + 1) * cell[0], cell[1])) for i in range(len(faces))]


def strip(clip, frames, cell=(170, 200)):
    """Moments of one move side by side, with its name."""
    m = json.load(open(os.path.join(HOME, 'animation-manifest.json')))
    c = {**m['clips'], **m['extra_clips']}[clip]
    with tempfile.TemporaryDirectory() as tmp:
        out = os.path.join(tmp, 'x.png')
        r = subprocess.run(['node', os.path.join(HERE, 'shoot.mjs'), '--out', out, '--fighter', f'{HOME}/fighters/fire.glb', '--pack', os.path.join(HOME, c['file']), '--clip', clip,
                            '--frames', ','.join(map(str, frames)), '--views', 'quarter', '--cell', f'{cell[0]}x{cell[1]}', '--columns', str(len(frames)), '--quality', '2',
                            '--light', 'studio', '--plain', '--zoom', '.88'], capture_output=True, text=True)
        if r.returncode:
            sys.exit(f'{clip}: {r.stderr[-400:]}')
        im = Image.open(out).convert('RGB')
        return im.crop((0, BAR, im.width, BAR + cell[1] * 2)).resize((cell[0] * len(frames), cell[1]), Image.LANCZOS), c['title']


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


def row(fighter, view, title, moves, cell=(190, 230), quality=2, zoom=.8):
    """One row: moments of one move or of two that follow each other, each with its frame."""
    m = json.load(open(os.path.join(HOME, 'animation-manifest.json')))
    clips, out = {**m['clips'], **m['extra_clips']}, []
    for clip, frames in moves:
        c = clips[clip]
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, 'x.png')
            subprocess.run(['node', os.path.join(HERE, 'shoot.mjs'), '--out', path, '--fighter', f'{HOME}/fighters/{fighter}.glb', '--pack', os.path.join(HOME, c['file']), '--clip', clip, '--frames',
                            ','.join(map(str, frames)), '--columns', str(len(frames)), '--views', view, '--cell', f'{cell[0]}x{cell[1]}', '--quality', str(quality), '--zoom', str(zoom), '--light', 'studio', '--plain'],
                           check=True, capture_output=True)
            im = Image.open(path).convert('RGB').crop((0, BAR, cell[0] * quality * len(frames), BAR + cell[1] * quality)).resize((cell[0] * len(frames), cell[1]), Image.LANCZOS)
        marks = {x['frame']: x['name'] for x in c['fx'] if not x.get('cue')}
        for i, f in enumerate(frames):
            out.append((im.crop((i * cell[0], 0, (i + 1) * cell[0], cell[1])), (f'{title}, ' if not out else '') + f'{f}' + (f' {marks[f]}' if f in marks else '')))
    return out


def main():
    only = sys.argv[1:] or ['fighters', 'faces', 'battlegear', 'samurai', 'shirtless', 'outfits', 'skin', 'hair', 'gear', 'moves', 'fire', 'air', 'acrobatics', 'flips']
    with ThreadPoolExecutor(2) as pool:
        if 'fighters' in only:
            idle = {'stone': 'Idle_Stone', 'earth': 'Idle_Earth', 'water': 'Idle_Water', 'fire': 'Idle_Fire', 'air': 'Idle_Air'}
            got = list(pool.map(lambda f: shoot(f, idle[f], 1, 'quarter', (300, 520), -14, 1.02), FIGHTERS))
            sheet('fighters.jpg', [g[0] for g in got], 5, [f.capitalize() for f in FIGHTERS], 88)
        if 'faces' in only:
            faces = ('', 'focus', 'effort', 'pain', 'smirk')
            got = list(pool.map(lambda f: expressions(f, faces), ('stone_battlegear', 'earth_battlegear', 'water_battlegear', 'fire', 'air_battlegear')))
            sheet('faces.jpg', [p for g in got for p in g], 5, ['neutral', 'focus', 'effort (shout)', 'pain', 'smirk'] + [''] * 20, 86)
        for outfit in [o for o in ('battlegear', 'samurai') if o in only]:
            jobs = [(f'{f}_{outfit}', clip, frame, view, cell, turn, zoom) for clips, view, cell, turn, zoom in (('idle', 'quarter', (400, 640), -14, .97), ('move', 'quarter', (400, 400), 0, 1.))
                    for f, _, idle, move, at in GEAR for clip, frame in [(idle, 1) if clips == 'idle' else (move, at)]]
            got = list(pool.map(lambda j: shoot(*j, fit=('--fit',) if j[4][0] == j[4][1] else ()), jobs))
            rows = [got[i:i + 4] for i in (0, 4)]
            sheet(f'{outfit}.jpg', [g[0] for g in rows[0]], 4, [who for _, who, *_ in GEAR], 88)
            sheet(f'{outfit}_moves.jpg', [g[0] for g in rows[1]], 4, [g[1] for g in rows[1]], 86)
        idle = lambda who: f'Idle_{who.capitalize()}'
        if 'shirtless' in only:
            jobs = [(f'{f}_warrior', idle(f), 1, view, (320, 500), 0, .98) for view in ('quarter', 'back34') for f in FIGHTERS]
            jobs += [(f'{f}_warrior', *BLOW[f], 'quarter', (320, 340)) for f in FIGHTERS]
            got = list(pool.map(lambda j: shoot(*j, fit=('--fit',) if j[4][1] == 340 else ()), jobs))
            tall = [g[0] for g in got[:10]]
            sheet('shirtless.jpg', tall, 5, [f.capitalize() for f in FIGHTERS] + [''] * 5, 88)
            sheet('shirtless_moves.jpg', [g[0] for g in got[10:]], 5, [g[1] for g in got[10:]], 86)
        if 'outfits' in only:
            jobs = [(f'{f}_{o}', idle(f), 1, 'quarter', (280, 440), -14, .97) for o, _ in NEWER for f in FIGHTERS]
            got = list(pool.map(lambda j: shoot(*j), jobs))
            sheet('outfits.jpg', [g[0] for g in got], 5, [t if f == 'stone' else '' for _, t in NEWER for f in FIGHTERS], 86)
        if 'skin' in only:
            jobs = [('fire_warrior', 'Idle_Fire', 1, view, cell, 0, zoom, 2, ('--skin', t, '--hair', 'crop', '--hair-colour', 'black'))
                    for view, cell, zoom in (('face', (270, 300), 1.35), ('quarter', (270, 440), 1.)) for t, _ in TONES]
            got = list(pool.map(lambda j: shoot(*j), jobs))
            for name, part, words in (('skin_faces.jpg', got[:6], [w for _, w in TONES]), ('skin_tones.jpg', got[6:], [w for _, w in TONES])):
                sheet(name, [g[0] for g in part], 6, words, 88)
        if 'hair' in only:
            wish = lambda style, colour, skin: ('--hair', style, '--hair-colour', colour, *(('--skin', skin) if skin else ()))
            jobs = [(f'{f}_warrior', idle(f), 1, view, (300, 320), turn, 1.45, 2, wish(style, colour, skin)) for half in (HAIR[:4], HAIR[4:])
                    for view, turn in (('face', 28), ('nape', 0)) for f, style, colour, skin, _ in half]
            got = list(pool.map(lambda j: shoot(*j), jobs))
            sheet('hairstyles.jpg', [g[0] for g in got], 4, [w for half in (HAIR[:4], HAIR[4:]) for w in [h[4] for h in half] + [''] * 4], 88)
            jobs = [('water', idle('water'), 1, 'face', (300, 320), 28, 1.45, 2, wish('swept', 'blond', 'fair')), ('air', idle('air'), 1, 'face', (300, 320), 28, 1.45, 2, wish('braids', 'auburn', None)),
                    ('stone_warrior', idle('stone'), 1, 'face', (300, 320), 28, 1.45, 2, (*wish('locs', 'espresso', None), '--gear', 'headband')),
                    ('fire_wanderer', idle('fire'), 1, 'face', (300, 320), 28, 1.45, 2, (*wish('topknot', 'black', 'olive'), '--gear', 'headband,menpo'))]
            got = list(pool.map(lambda j: shoot(*j), jobs))
            sheet('hair_and_hoods.jpg', [g[0] for g in got], 4, ['Swept back in a hood', 'Braids in a hood', 'Locs and a headband', 'Topknot, headband and menpo'], 88)
        if 'gear' in only:
            got = list(pool.map(lambda w: shoot(w[0] + w[1], f'Idle_{w[0].capitalize()}', 1, w[3], (400, 460), 0, 1., fit=('--gear', w[2])), WORN))
            sheet('gear.jpg', [g[0] for g in got], 4, [w[4] for w in WORN], 88)
        if 'moves' in only:
            got = list(pool.map(lambda m: shoot(*m[:4], (300, 300), *m[4:], fit=('--fit',)), MOVES))
            sheet('moves.jpg', [g[0] for g in got], 5, [g[1] for g in got])
        if 'fire' in only:
            got = list(pool.map(lambda x: strip(*x), FIRE.items()))
            sheet('fire_moves.jpg', [g[0] for g in got], 2, [g[1] for g in got])
        if 'acrobatics' in only:
            got = [g for r in pool.map(lambda r: row(*r), ROWS) for g in r]
            sheet('acrobatics.jpg', [g[0] for g in got], 10, [g[1] for g in got])
        if 'flips' in only:
            got = [g for r in pool.map(lambda r: row(*r, cell=(230, 280), zoom=.86), FLIPS) for g in r]
            sheet('flips.jpg', [g[0] for g in got], 10, [g[1] for g in got])
        if 'air' in only:
            jobs = [('air', clip, frame, 'quarter', (200, 236)) for clip, frames in AIR.items() for frame in frames]
            got = list(pool.map(lambda j: shoot(*j, fit=('--fit',)), jobs))
            sheet('air_moves.jpg', [g[0] for g in got], 8, [t if j[2] == AIR[j[1]][0] else f'frame {j[2]}' for (_, t), j in zip(got, jobs)], 84)


if __name__ == '__main__':
    main()
