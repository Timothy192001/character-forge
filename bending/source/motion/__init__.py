"""Motion for the 65-bone fighters: an authoring language, a whole-body solver, checks and the pack writer."""
import os
import sys

SOURCE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ROOT = os.path.dirname(os.path.dirname(SOURCE))
for _p in (os.path.join(ROOT, 'animations', 'water_stone'), SOURCE):
    if _p not in sys.path:
        sys.path.insert(0, _p)
