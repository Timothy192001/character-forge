# How to write a clip

A clip is a small Python function in `moves/<pack>.py`. You say where the hands, hips, chest and feet should be on a few key frames;
the solver (`motion/`) turns that into the 65 bones of the body on every frame: it keeps the body in balance, lets jumps fly on a real parabola, nails
standing feet to the ground, keeps knees and elbows human and pushes arms out of the robe. Read `moves/_examples.py` (a jab) and
`moves/_tests.py` (turn, kip-up, scooter, jump, hand on the ground, run, run start, fall) first. Then:

    python3 bending/source/clips.py show Fire_Jab_Left --views quarter,side --count 14 --columns 7 --cell 240x300
    python3 bending/source/clips.py check --pack fire

`show` prints the checks and writes `$FORGE_TMP/<name>.png` (set FORGE_TMP to your scratch folder). Other options: `--frames 1,8,11,20`,
`--views front,back,top,low,bust,hands,feet`, `--trail hand_l,hand_r,foot_r` (draws the path of a bone: look for smooth arcs),
`--fixed` (camera does not follow), `--fighter bending/fighters/fire.glb` (a finished fighter instead of the plain body), `--out FILE`.

## Units and signs
Frame 1 is the first frame; 30 a second. Metres and degrees, for a fighter 1.96 m tall. A place is **(lat, fwd, up)**: lat = to the
fighter's own LEFT, fwd = where the fighter faces on frame 1. **yaw + turns left, pitch + leans forward, roll + leans to the left.**

## Controls: `m.k(frame, name=value, ...)`
A control only moves between its own keys, so key what matters and leave the rest alone.

| control | meaning | in the guard |
|---|---|---|
| `weight` | share of the weight on the LEFT foot, 0 to 1. The body really shifts, so give it 4+ frames | .5 |
| `lean` | (lat, fwd) moves the pressure under the feet a little | ~0 |
| `sink` | how far the hips drop from standing: .05 soft knees, .15 fighting stance, .28 deep lunge / horse, .42 squat | .012 |
| `pelvis`, `chest` | (yaw, pitch, roll) against the world. The spine bends between them: keep their yaw within 45, pitch within 45 | (-20,1.5,0), (-27,6.4,0) |
| `look` | the place the eyes aim at (lat, fwd, up). `nod`: extra head pitch | (0,4,1.62) |
| `headown`, `head` | headown=1: the head follows `head` (yaw, pitch, roll) against the chest instead of `look` | 0 |
| `handL`, `handR` | wrist seen from the middle between the shoulders, in the CHEST's own axes: (lat, fwd, up). The arm is .54 m long from its shoulder (which is .23 to the side), so (.23,.50,0) is a straight left arm. lat keeps its sign: the right hand is usually negative | (.394,.353,-.094), (-.180,.327,-.167) |
| `elbowL/R` | 0 = elbow hangs down, 90 = straight out to the side, 120+ = lifted. Punches 40-60, hooks 85, palms 25-35 | 28, 35 |
| `poseL/R` | hand direction: a name (guard guard_rear push scoop lift down press blade spear wide balance fist clamp burst) or ((point), (palm)): where fingers point and where the palm faces, chest axes, lat counted OUTWARD for both hands | guard, guard_rear |
| `gripL/R` | finger shape: soft water scoop ball splay claw spear fist strain burst balance | soft |
| `heelL/R` | lift the heel of a standing foot (degrees; below 0 = toes up, on the heel) | 0 |
| `tumble` | (yaw, pitch, roll) turns the WHOLE body about its middle: flips, rolls, lying (-88 = on the back, 88 = on the belly) | 0 |
| `legL/R`, `kneeL/R`, `flexL/R`, `toeL/R` | a free leg: ankle seen from its hip joint (outward, fwd, up) in the pelvis' axes; a leg is .968 long: .955 is a straight kick, .92 still a knee bent by 36 degrees (`motion/strike.py`: `long`, `STRAIGHT`), and (.02,0,-.90) hangs loose. knee: 0 = natural, + opens outward. flex: + = toes pointed (15 relaxed, 50 pointed, -15 pulled up) | |
| `hips` | (lat, fwd, up) of the pelvis while something carries it (`float`) or it lies (`lie`: only lat, fwd) | |
| `shrugL/R` | extra lift of a shoulder in degrees | 0 |
| `aim` | (lat, fwd, pull): where the middle of the body should be, for dashes that are quicker than shifting weight. pull 0 = off, 300 to 800 = firm. Key it off again | off |

Controls run THROUGH their keys in round arcs. `m.stop(f, 'handL', 'chest')` brings them to a real stop on f (an impact, a held block).
Wrists and fingers trail by themselves; `m.flow(drag=8)` makes them stiffer (Earth, Stone), 26 softer (Water, Air).

## Life
Every clip gets some of this by itself (`motion/alive.py`): a small wind-up before and an overshoot after each quick turn of hips and
chest, breath tied to the hits, a little sway of the weight while standing. `m.life = .9` makes it stronger, 0 switches it off
(default .6). `m.quiet = ((a, b), ...)` keeps it away from those frames (frozen in ice, dead still before a match). It never changes
the first and last frame. The big wind-up is still yours to key: go the other way first, let the weight load the rear foot, then hips,
chest and hand one after the other (2 frames apart).
Robe, sleeves and hood follow on their own (`motion/drape.py`, 13 cloth bones, worked out from the finished motion): nothing to key.

Stances that are held (loops) get their breath from `breathe(m, breaths, deep)` and a slow change of legs from `settle(m)` (`motion/breathing.py`). A gait keeps its head
on the target with `steady(m, turn, phase, nod, bob)` (`moves/locomotion.py`): give it the turn and the phase of the chest. Numbers for both, for the take-off and for the
landing: `python3 bending/source/qa/bodywork.py --old <folder>`.

## Weight and impact (Earth, Stone, Water, Ice)

`earth()` and `water()` return a `Grounded` clip (`motion/impact.py`). It has all of the above and two more:

- `m.impact(f, hold=3, snap=.6, hands='LR')`: the blow lands on f. The arms wait `snap` frames behind the hips before they are thrown, and the hands then
  stand still in the target for `hold` frames while the body runs on. 0 for a whip that must not stop. Earth's `strike()` calls it by itself.
- `m.heave(f0, f1, weight)`: something heavy is lifted from f0 to f1: everything runs late in the middle and is made good at the end. Keep `weight` under a
  sixth of the frames, or it jumps.

The way back is part of the move: `draw(m, f)` pulls the fists to the hips in a low stance (Earth), `closing(m, f0, f1)` opens the arms and presses the water down
(Water). Let steps end on whole frames: a foot that lands between two frames creeps. `python3 bending/source/qa/blows.py --old <folder>` prints for every blow
the order of hips, chest and hand, the load, the hold and the slip.

## Feet
- `m.step('L', f0, f1, (lat, fwd, yaw), lift=.07, heel=22)`: lifts after f0, stands on f1. Normal steps take 5-8 frames. heel < 0 lands heel
  first. `stamp=True` slams down. `around=180, tuck=.2` swings round the standing foot. `m.pivot('R', f0, f1, yaw)` turns on the ball.
- `m.home('L', travel=(lat, fwd), turn=0)`: where that foot stands in the guard after the fighter has moved. End every clip with the feet
  there, for the same travel as in `m.guard(...)`.
- `m.free('R', f0, f1, to)`: the leg swings freely from the hip (kicks, jumps), driven by legR / kneeR / flexR. f0 or f1 = None: open end.
- `m.leap(f0, f1, L=..., R=...)`: a whole jump: last contact f0, first contact f1. 12 frames in the air = 20 cm, 18 = 44 cm, 24 = 78 cm.
  Key the legs in between. `m.air(f0, f1, gravity=.7)` alone for one-legged or hanging jumps (Air only).

## Body
`m.float(f0, f1)` hips follow `hips` (air scooter, wave). `m.lie(f0, f1)` the lowest point of the body is kept on the floor. `m.hold('R', f0,
f1, (lat, fwd, up), point=, palm=)` hand rests on a place in the world (flat on the ground: up=.075, palm=(0,0,-1)). `m.whirl(f0, f1, 360)`
full spin with a head whip (+ = left); feet must step or be free. `m.jolt(f, power)` an impact runs through the body. `m.touch = True` if
the hands really meet. `m.wave('chest', (4,0,2), cycles, phase)` a swing for loops. `m.follow(Take('Roll', 1, 45, frames=40, over=True), f0, f1)`
starts from a recorded CC0 clip (`python3 bending/source/motion/take.py` lists them): use it for body language you cannot invent, then
retime and add keys. Platform clips (a slab, a column): set `m.platform = True` right after creating the clip; then everything is relative
to the platform and `root` = (lat, fwd, up, yaw, pitch, roll) moves the platform.

Flips with a natural spin: key only the shape of the body, and let `whirling` in `moves/acrobatics.py` work out how fast it turns.
`aloft` begins such a clip. In it a leg off the ground never locks (`m.soft_knees`, degrees that stay in the knee) and the skirt swings free of the legs
also upside down (`m.billows`). Write the legs with `bent(knee, out, fwd, up)`: 40-50 degrees in the leading leg, 55-70 in the trailing one. Key the
hips first and the chest and arms about a frame later, and let the back bend both ways: into the turn, and out of it before the landing.
The flips are meant to be wide: long legs, open arms. The turn is wound up over the first frames and runs out through the landing.
Kicks, punches and jumps in numbers (knee at the blow, hip lead, speed, landing), against an older build: `python3 bending/source/qa/strikes.py --old <folder>`.

## Start and end
- `m.guard(last, travel=.3, side=0, turn=0)`: back in the shared guard. All one-shot clips start and end in it unless your list says
  otherwise. Leave 8-12 frames for the way back.
- Loops: `Clip(name, frames, title, loop=True, start=dict(...))`; the last frame repeats the first. Only key frames between; the solver
  makes the seam smooth. `gait(m, (0, 1.4), ...)` (motion/gait.py) walks and runs in place.
- A step may lift as early as frame 2: the body then falls into it. For a blow that lands, or a dash that is already moving on frame 1:
  `m.still[0], m.enter, m.root_seat = False, (lat, fwd speed in m/s), ((.033, -.110), None)`.
- Joins: `m.starts = ('Other_Clip', frame)`, `m.finishes = (...)`, with `pose` and `arrive` from motion/chain.py. `None` = a pose of its own.
  `m.still = [True, False]` if it does not begin / end at rest.
- `Clip.mirror()` gives the other side. `adopt(move, name)` (motion/clip.py) takes a finished move of animations/water_stone.

## What the game needs: `event`, `hit`, `cancel`, `combo`, `window`, `cost`
    m.event(11, 'fire_jab', hand='l')            # exact frame on which the effect appears, and where: hand=, foot= 'l'/'r', bone='head', at=(lat, fwd, up)
    m.hit(11, 13, 'hand_l', size=.28, reach=2.2, damage=8, push=.3)     # frames in which the blow can land; at = bone or (lat, fwd, up)
    m.cancel(16, 30)                             # from here to there the player may cut into another move
    m.combo('Fire_Jab_Right', 13, 26)            # attack pressed in this span goes on with that clip
    m.window('immune', 4, 20)                    # 'immune', 'block' or 'armor' spans
    m.cost(6, .25)                               # stamina of 100 (below 0 gives back), cooldown in seconds

## What makes it lifelike
1. **Wind-up, strike, recovery.** Load against the direction of the blow for 4-7 frames, strike in 3-5, hold or follow through for 3-6,
   come back in 8-14. Vary the lengths: even timing is what makes a motion look like a machine.
2. **From the ground up.** Weight and hips start, the chest follows 1-2 frames later, then the shoulder, the hand arrives last. Turn the
   pelvis AND the chest: 25-45 degrees of difference in the wind-up, opposite at the blow.
3. **Weight.** Power needs a base: sink before you push, step INTO a strike, let the back heel lift (`heelR=25`) as the hip drives.
4. **Asymmetry.** Two hands never do the same thing at the same moment unless the move is about that; then offset them by a frame.
5. **The other hand has a job** (guard the face, pull back to the hip, balance).
6. **Breath and settle.** After a hard stop the body gives a little (`jolt`), then settles. The head stays on the opponent.
7. **Style.** Earth: rooted, wide, straight lines, hard stops. Stone: the same with fists and weight, like a heavy boxer. Water: never stops,
   circles, weight pours from foot to foot (tai chi). Ice: water that snaps still. Fire: explosive, long limbs, hips thrown, jumps and
   kicks (northern shaolin). Air: light, on the balls of the feet, circles and spirals, evasive (bagua).
8. **Readable silhouette** from the game camera: behind and above the fighter, about 6 m away (`--views back34`). Big shapes, clear lines.

## Limits (checked by the build, a clip that breaks one is not finished)
slide <= 20 mm (standing feet), under <= 5 mm (into the ground), arm <= 2 mm (forearm or hand in body or robe), ends <= 10 mm (first and last
frame in the promised pose). The numbers right of the bar are hints: `turn` above 62 or `limb` above 70 is usually a flip or a pop; look at
these frames (`--frames 11,12,13,14`) and give the solver more time or a pole (`elbow`, `knee`) that does not cross over.
"A standing leg is ... too short": step closer, sink deeper, or lift that heel. Do not flatten a move to please a hint.
