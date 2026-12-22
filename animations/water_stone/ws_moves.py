"""The Water & Stone library: every move in reel order. Poses and timing live in moves_water.py and moves_stone.py."""
from moves_stone import dodge, stone_ride
from moves_water import break_free, ice_spikes, ice_wall, rising_column, tidal_rush, water_jet


def library(mirrors=True):
    out = [water_jet(), tidal_rush(), ice_wall(), ice_spikes(), rising_column(), break_free(), stone_ride(), dodge()]
    return out + ([out[-1].mirror()] if mirrors else [])


def pick(moves, only=None):
    """Keep the moves whose code (S04) or name (DodgeMirror) is in only."""
    return [m for m in moves if not only or m.code in only or m.name in only]
