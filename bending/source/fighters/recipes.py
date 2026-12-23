"""Who the fighters are, and what else they can wear.

recipes.json      the five fighters in their robes
battlegear.json   the same people in close-fitting battlegear: each entry names the fighter it is made from (`of`), and says what is
                  different. The body, the face and the skeleton stay the same, so every move plays on it unchanged.
samurai.json      the same people in laced plate armour, listed in the same way
"""
import json
import os

OUTFITS = 'battlegear', 'samurai'                                 # beside the robe; each has its file <outfit>.json
HERE = os.path.dirname(os.path.abspath(__file__))


def load(file='recipes.json'):
    with open(os.path.join(HERE, file)) as f:
        return json.load(f)


def everyone():
    """{name: recipe}: the five fighters, then their other outfits, complete."""
    table = load()
    for name, more in [x for outfit in OUTFITS for x in load(outfit + '.json').items()]:
        base = {k: v for k, v in table[more['of']].items() if k not in ('hooded', 'outfit')}
        table[name] = {**base, **{k: ({**base[k], **v} if k in ('skin', 'hair') else v) for k, v in more.items()}}
    return table


def outfits():
    """{name of the outfit's file: the fighter it belongs to}"""
    return {name: r['of'] for name, r in everyone().items() if 'of' in r}
