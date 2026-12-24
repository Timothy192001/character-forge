# Credits

Everything third-party in the fighters and moves is CC0 (public domain: free for any use, no credit required). We say thank you anyway.

| What we use | Where it comes from | Licence |
|---|---|---|
| Body, faces and ages of the fighters: base mesh, body and face shapes, skin weights | MakeHuman base mesh `hm08`, its targets and its `game_engine` rig (in `assets/makehuman/mpfb/data`), (c) 2020 Data Collection AB, Joel Palmius, Jonas Hauquier, <http://www.makehumancommunity.org> | CC0 1.0 (released by its authors in September 2020) |
| Muscle movements behind the expressions, the place of the teeth, the tongue and the inside of the mouth | MakeHuman's `expression/units` and base mesh (in `assets/makehuman/mpfb/data`) and its `teeth_base` (in `assets/makehuman/system/teeth`), same authors; mixed, fitted to each face and rebuilt by `faces.py` and `mouth.py` | CC0 1.0 |
| Fine unevenness of the skin (pores, spots, wrinkles) under our own painting | MakeHuman system skins `middleage_african_male`, `middleage_asian_male`, `young_asian_female`, `young_caucasian_male`, `middleage_caucasian_female` (in `assets/makehuman/system/skins`), same authors | CC0 1.0 |
| Skeleton: 65 joints and their axes | Universal Base Characters by Quaternius (in `assets/ubc`) | CC0 1.0 (`assets/ubc/License_Standard.txt`) |
| Weave and grain of the clothes: wool `poly_wool_herringbone`, felt `caban`, linen `rough_linen`, twill `terlenka`, cotton `stretch_poplin`, gauze `hessian_380`, leather `brown_leather` | Scans of real cloth from Poly Haven, <https://polyhaven.com/textures>, recoloured and made smaller by `bending/source/fighters/textures/make_tiles.py` | CC0 1.0 (<https://polyhaven.com/license>) |

The armour, gauntlets and accessories are drawn and shaped by `bending/source/fighters/garments_armour.py` and `materials.py`.
The further outfits, the bare torso, all hairstyles and the skin tones come from `garments_outfits.py`, `skin_body.py`, `hair_styles.py` and `looks.py` beside them; no picture or mesh
from others was added for them.
The knit and the ripstop of the battlegear are drawn by `bending/source/fighters/textures/make_tech_tiles.py`; no picture from others is in them.
Eyes, hair, brows, lashes and all skin details (stubble, hairlines, scars, nails, knuckles) are made by the programs in `bending/source/fighters`.
The cut and the folds of the clothes come from our own small cloth simulator (`garments_cloth.c`), belts, buckles, plates and boots from the programs beside it.
All 109 moves are written by hand as key poses in `bending/source/moves` and turned into motion by `bending/source/motion`; there is no motion capture and no bought animation in them.

The preview pictures are lit with Poly Haven skies and studios (`brown_photostudio_02`, `kloofendal_48d_partly_cloudy_puresky`, `studio_small_08`, CC0 1.0). They are not part of any file here.
