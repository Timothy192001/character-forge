"""Who the fighters are, and what else they can wear.

recipes.json      the five fighters in their robes
battlegear.json   the same people in close-fitting battlegear: each entry names the fighter it is made from (`of`), and says what is
                  different. The body, the face and the skeleton stay the same, so every move plays on it unchanged.
samurai.json      the same people in laced plate armour, listed in the same way
warrior.json      bare chest, sash and wraps (the women wear a chest wrap)
monk.json         a sleeveless gi with a layered belt and a long lower wrap
wanderer.json     a dusty tunic under a wide scarf and mantle, with straps and pouches
soldier.json      a plate carrier over a T-shirt, cargo trousers and combat boots
royal.json        ceremonial robes of patterned silk with stiff shoulders
`bare` in an entry: trunk and arms are painted as well (skin_body.py); `light`: smaller pictures.
`detail` and `skin` add to those of the fighter.
"""
import json
import os

OUTFITS = 'battlegear', 'samurai', 'warrior', 'monk', 'wanderer', 'soldier', 'royal'       # beside the robe; each has its file <outfit>.json
HERE = os.path.dirname(os.path.abspath(__file__))


def load(file='recipes.json'):
    with open(os.path.join(HERE, file)) as f:
        return json.load(f)


def everyone():
    """{name: recipe}: the five fighters, then their other outfits, complete."""
    table = load()
    for name, more in [x for outfit in OUTFITS for x in load(outfit + '.json').items()]:
        base = {k: v for k, v in table[more['of']].items() if k not in ('hooded', 'outfit')}
        table[name] = {**base, **{k: ({**base[k], **v} if k in ('skin', 'hair', 'detail') else v) for k, v in more.items()}}
    return table


def outfits():
    """{name of the outfit's file: the fighter it belongs to}"""
    return {name: r['of'] for name, r in everyone().items() if 'of' in r}
