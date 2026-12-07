# The character recipe: everything a builder step is allowed to vary.
# forge.py sets FORGE_RECIPE to the recipe file before running each step; a step imports R from here.
# Any setting left out of a recipe falls back to DEFAULT (the Fire Samurai as built in Elemental Bastions).
import json, os

DEFAULT = {
    'name': 'Fire Samurai',
    'id': 'fire_samurai',
    # Armour and clothing colours (hex). lacquer = the main armour plates, trim = the metal edges and
    # emblems, cloth = belt / cloth panels / hair cord, fabric = the sleeves and leggings under the
    # armour, leather = straps and laces.
    'palette': {
        'lacquer': '#700e12',
        'trim': '#a87c3c',
        'cloth': '#8a1418',
        'fabric': '#2a2828',
        'leather': '#2a1d17',
    },
    # Engraved emblem on the chest, back and shoulder plates: flame, wave, mountain, wind or none.
    # Enamel colour filled into the engraved emblems (e.g. ember orange for fire), or None for plain gold.
    'accent': None,
    'emblem': 'flame',
    # Body: 1.0 = the current Fire Samurai. Bigger numbers = more muscle (0 = no extra muscle at all).
    # waist: 1.0 = slim athletic waist; 1.15 = thicker, 0.9 = slimmer.
    'build': {'arms': 1.0, 'shoulders': 1.0, 'chest': 1.0, 'legs': 1.0, 'neck': 1.0, 'waist': 1.0},
    # Head. hair style: topknot (tied-back samurai hair), long, buns, parted, buzzed.
    'hair': {'style': 'topknot', 'color': '#100d0c', 'beard': False},
    # outfit: samurai (the armour builders) or makehuman (a realistic MakeHuman body in everyday clothes)
    'outfit': 'samurai',
    # head (samurai outfit): ubc (the original pack face + topknot) or makehuman (a MakeHuman face and
    # hair from the makehuman settings: gender, age, weight, skin, eyes, eyebrows, hair, hair_color)
    'head': 'ubc',
    # MakeHuman settings (outfit makehuman). Sliders 0..1, 0.5 = average. skin '' = picked from gender.
    'makehuman': {'gender': 1.0, 'age': 0.5, 'muscle': 0.6, 'weight': 0.5, 'height': 0.5, 'proportions': 0.6,
                  'cupsize': 0.5, 'firmness': 0.5, 'skin': '', 'hair': 'short02', 'hair_color': '',
                  'top': 'male_casualsuit01', 'shoes': 'shoes01', 'eye_color': 'brown', 'eyebrows': 'eyebrow001'},
    'body': 'male',           # male or female (face, eyes, brows, skin; set build / height to match)
    'skin': 'light',          # light or dark
    'collar': True,           # standing neck guard (eri)
    'helmet': 'none',         # none or kabuto (helmet shaped from the head; hair is removed under it)
    'crest': 'crescent',      # kabuto crest: crescent (gold horns), emblem (clan disc) or none
    'mask': 'none',           # none or menpo (half mask over nose, cheeks and chin; eyes stay visible)
    # Game-side settings, written next to the model for the movement code:
    'springs': True,          # long hair / ponytails swing with motion (spring bones)
    'quality': 'full',        # full (1024 textures) or phone (512 textures, smaller download)
    'height': 1.85,           # metres
    'fighting_style': 'fire', # fire, water, earth or air: sword combo cuts and how the character flies
}

UBC_HAIR = {'topknot': 'Hair_Buzzed', 'long': 'Hair_Long', 'buns': 'Hair_Buns', 'parted': 'Hair_SimpleParted', 'buzzed': 'Hair_Buzzed'}


def _merge(base, over):
    out = dict(base)
    for k, v in (over or {}).items():
        out[k] = _merge(base[k], v) if isinstance(v, dict) and isinstance(base.get(k), dict) else v
    return out


def load(path=None):
    path = path or os.environ.get('FORGE_RECIPE')
    if not path: return _merge(DEFAULT, {})
    with open(path) as f: return _merge(DEFAULT, json.load(f))


def hex_rgb(h):
    h = h.lstrip('#'); return tuple(int(h[i:i + 2], 16) for i in (0, 2, 4))


R = load()
