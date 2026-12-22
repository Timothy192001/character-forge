"""Earth and stone bending: wide stances, straight lines and sudden stops that shake the body. Stone adds fists and weight.

Every move starts in the ground: sink, load the hips, drive, and only then the hands. The places of the feet are (lat, fwd, yaw).
In this file hands and their poses are written UPRIGHT, turned only with the chest's yaw: key() and strike() turn them into the axes of a
chest that leans, so (.2, .1, -.5) always hangs down and a fist that points forward is level, however deep the bend is.
"""
import numpy as np

from motion.chain import arrive, pose
from motion.clip import Clip
from ws_channels import HANDS, ease

# Where the fingers (or knuckles) point and where the palm faces: (outward, forward, up).
PUNCH = (-.04, 1., .02), (-.45, .0, -.9)                          # straight fist, back of the hand on top
CHAMBER = (-.05, 1., .05), (-.30, -.1, 1.)                        # fist at the hip, palm up
RISE = (-.10, .22, .95), (-.30, -.95, .20)                        # knuckles up, palm to the face
AXE = (-.12, .10, 1.), (-1., .15, -.1)                            # fist high over the head
DOWN = (-.05, .12, -1.), (-.85, -.50, -.1)                        # fist driven into the ground
MEET = (-1., .06, .0), (.0, -.6, -.8)                             # knuckles against knuckles
DIG = (-.10, .35, -.92), (-.45, .80, .30)                         # hooked under something heavy
LIFT = (-.05, .97, .10), (-.15, -.10, 1.)                         # carries something heavy, palms up
RACK = (.12, -.75, .45), (.0, .45, .90)                           # palms up under a load at the shoulder or over the head
CUT = (.86, .50, .02), (.05, -.10, -1.)                           # knife hand that opens to the side
BRACE = (.05, .30, .95), (-.05, .95, -.30)                        # palm against a wall


def earth(name, frames, title, drag=8, **kw):
    """A clip with stiff wrists and quick fingers: earth does not wave."""
    return Clip(name, frames, title, **kw).flow(drag=drag, wrist=(7.5, .70), finger=(7., .65), ripple=.3, alive=.7)


def level(pitch, v):
    """A place or direction given upright, in the axes of a chest that leans forward by `pitch`."""
    c, s = np.cos(np.radians(pitch)), np.sin(np.radians(pitch))
    return v[0], v[1] * c - v[2] * s, v[1] * s + v[2] * c


def upright(k, both=None, pose=None, grip=None, elbow=None, pitch=None, late=.015):
    """Fills in keys for two hands that do the same (the right one a little behind: never twins) and levels all hands."""
    pitch = pitch if pitch is not None else k['chest'][1] if 'chest' in k else 0.
    for s, sg in (('L', 1), ('R', -1)):
        if both:
            k['hand' + s] = (sg * both[0], both[1] - late * (s == 'R'), both[2] - late * (s == 'R'))
        for n, v in (('pose', pose), ('grip', grip), ('elbow', elbow)):
            if v is not None:
                k.setdefault(n + s, v)
        if 'hand' + s in k:
            k['hand' + s] = level(pitch, k['hand' + s])
        if 'pose' + s in k:
            k['pose' + s] = tuple(level(pitch, v) for v in HANDS.get(k['pose' + s], k['pose' + s]))
    return k


def key(m, f, both=None, pose=None, grip=None, elbow=None, pitch=None, late=.015, **k):
    """m.k with upright hands. pitch: how far the chest leans at that moment, if `chest` is not part of the key."""
    return m.k(f, **upright(k, both, pose, grip, elbow, pitch, late))


def strike(m, f, early=2., jolt=0., stop=True, both=None, pose=None, grip=None, elbow=None, late=.015, **k):
    """A blow that lands exactly on frame f, from the ground up: legs and hips arrive `early` frames before, then the chest, the wrists
    set, and the hands last. (The solver lets hands trail their keys by .9 frames, which is made good here.)"""
    k = upright(k, both, pose, grip, elbow, None, late)
    for ahead, names in ((early, ('weight', 'sink', 'pelvis', 'lean')), (early / 2, ('chest',)), (1.7, ('poseL', 'poseR', 'gripL', 'gripR'))):
        have = {n: k.pop(n) for n in names if n in k}
        if have:
            m.k(f - ahead, **have)
    hands = {n: k.pop(n) for n in ('handL', 'handR', 'elbowL', 'elbowR') if n in k}
    m.k(f - .9, **hands)
    if stop:
        m.stop(f - .9, *[n for n in hands if n.startswith('hand')])
    if jolt:
        m.jolt(f, jolt)
    return m.k(f, **k)


def drop(m, f0, f1, low, high=0., give=.05):
    """The hips fall freely from f0 and are caught on f1, `low` metres under standing; the knees then give a little more."""
    for u in (0, .35, .7, 1):
        m.k(f0 + (f1 - f0) * u, sink=high + (low - high) * u * u)
    return m.k(f1 + 2.5, sink=low + give)


def planted(m, f0, f1, fwd, lat=.22, up=.137, into=3, out=4):
    """Both fists stand on the ground from f0 to f1."""
    for s, sg in (('L', 1), ('R', -1)):
        m.hold(s, f0, f1, (sg * lat, fwd - .07 * (s == 'R'), up), (0, .12, -1), (-.5 * sg, -.86, -.1), into, out)
    return m


def tremble(m, f0, f1, size=1.):
    """Muscles at their limit shake: small, quick, and never the same twice."""
    def shake(f, a, b, c):
        w = np.clip(min(f - f0, f1 - f) / 3., 0, 1) * size
        return w * np.array([np.sin(f * a), 1.2 * np.sin(f * b + 1), 1.3 * np.sin(f * c + 2)])
    m.add('chest', lambda f: shake(f, 1.9, 2.3, 1.6) * .7)
    m.add('handL', lambda f: shake(f, 2.1, 1.7, 2.4) * .004)
    return m.add('handR', lambda f: shake(f, 1.8, 2.2, 1.5) * .004)


def splitstone():
    """Dives between the knees, rips the wedge up along the middle line, rolls the hands over and cuts it apart."""
    m = earth('Earth_Splitstone', 46, 'Splitstone')
    m.aliases = ('Bend_E01_Splitstone_v01',)
    key(m, 4, weight=.12, sink=.05, pelvis=(-28, 2, -2), chest=(-38, 0, -4), handL=(.57, .20, .04), handR=(-.44, .18, .02),
        elbow=54, grip='claw', pose='balance')
    m.step('L', 4, 10, (.35, .38, 14), lift=.12, heel=-6)
    key(m, 8.5, both=(.38, .34, -.26), elbow=40, pitch=20)
    key(m, 12, weight=.55, sink=.46, pelvis=(-12, 36, 0), chest=(-14, 72, 0), look=(0, 1.5, .1), both=(.12, .16, -.53), pose=DIG, elbow=24)
    key(m, 14.8, sink=.45, chest=(-14, 70, 0), both=(.11, .15, -.53), pose=DIG, elbow=24)
    key(m, 17.8, both=(.10, .34, -.22), pose=LIFT, elbow=46, pitch=24)
    strike(m, 20.5, 2.4, stop=False, weight=.62, sink=-.02, pelvis=(-8, -8, 0), chest=(-10, -14, 0), look=(0, 3, 1.5), both=(.10, .32, .32),
           pose=RISE, elbow=70)
    strike(m, 24, jolt=1.1, weight=.56, sink=.34, pelvis=(-8, 8, 0), chest=(-10, 16, 0), look=(0, 4, 1.4), both=(.68, .22, -.05), pose=CUT,
           grip='spear', elbow=104)
    key(m, 29, sink=.28, chest=(-10, 13, 0), both=(.66, .20, -.12), pose=CUT)
    m.step('L', 30, 37, m.home('L'), lift=.06, heel=14)
    key(m, 38, sink=.06, pelvis=(-18, 3, 0), chest=(-22, 8, 0), grip='soft', handL=(.47, .32, -.22), handR=(-.34, .30, -.26), elbow=44,
        pose='down')
    m.event(13, 'dig').event(20, 'wedge', at=(0, 1.55, 0)).event(24, 'split', at=(0, 1.55, 1.15))
    m.hit(24, 30, (0, 1.55, 1.15), .52, reach=11, damage=16, push=3.).cancel(32, 46, 'any').cost(18, 2)
    return m.guard(46)


def stone_wall():
    """Knee up, stomp, both arms scoop from the knees and haul the wall out of the ground; the palms catch it and lean in."""
    m = earth('Earth_Stone_Wall', 49, 'Stone wall')
    m.aliases = ('Bend_E02_StoneWall_v01',)
    m.step('L', 2, 7, (.36, .20, 14), lift=.06, heel=12)
    m.step('R', 8, 14, (-.36, -.24, -32), lift=.42, heel=24, stamp=True)
    m.k(3, weight=.2).k(7.5, weight=.92, sink=.06)
    key(m, 11, sink=.03, pelvis=(-14, -2, 5), chest=(-18, -7, 5), both=(.46, .16, .20), pose=AXE, grip='fist', elbow=70)
    key(m, 14, sink=.24, both=(.44, .30, -.22), pitch=14, pose='fist', elbow=46)
    key(m, 17, weight=.5, sink=.44, pelvis=(-10, 26, 0), chest=(-10, 52, 0), look=(0, 2, .5), both=(.27, .24, -.50), pose=DIG, grip='claw',
        elbow=30)
    key(m, 19.7, both=(.27, .42, -.22), pose=LIFT, elbow=40, pitch=16)
    strike(m, 22.5, 1.8, stop=False, sink=.0, pelvis=(-8, -8, 0), chest=(-8, -13, 0), look=(0, 3, 1.6), both=(.29, .40, .14), pose=LIFT, grip='strain',
           elbow=50)
    strike(m, 27.5, jolt=.8, weight=.66, sink=.23, pelvis=(-13, 7, 0), chest=(-17, 15, 0), look=(0, 4, 1.5), both=(.20, .50, .02), pose=BRACE,
           grip='splay', elbow=34)
    key(m, 35, weight=.62, sink=.21, chest=(-16, 13, 0), both=(.20, .49, .0), pose=BRACE, grip='splay')
    tremble(m, 28, 37, .7)
    key(m, 39, sink=.13, pelvis=(-15, 5, 0), chest=(-20, 9, 0), both=(.30, .38, -.34), pose='press', grip='soft', elbow=40)
    m.step('L', 37, 42, m.home('L'), lift=.05, heel=14).step('R', 42, 47, m.home('R'), lift=.05, heel=14)
    key(m, 44, sink=.04, chest=(-25, 7, 0), handL=(.40, .36, -.20), handR=(-.24, .32, -.26))
    m.event(14, 'stomp', foot='r').event(22, 'wall', at=(0, 1.25, 0)).event(38, 'release', at=(0, 1.25, 0))
    m.hit(20, 24, (0, 1.25, .5), .8, damage=10, push=1.5).window('block', 22, 38).cancel(40, 49, 'any').cost(22, 4)
    return m.guard(49)


def slab_quick():
    """The lead heel kicks a slab out of the ground, the rear fist is already loaded, and one long lunge shoots it away."""
    m = earth('Earth_Slab_Shot_Quick', 37, 'Slab shot')
    m.aliases = ('Bend_E03_SlabShot_v01',)
    m.step('L', 1, 6, (.18, .22, 6), lift=.30, heel=-30, stamp=True)
    m.k(6, heelL=-16).k(9, heelL=0).k(3, weight=.15)
    key(m, 5.5, sink=.18, pelvis=(-26, 8, 0), chest=(-34, 22, -3), look=(0, 2.4, .9), handL=(.32, .40, -.26), handR=(-.24, .26, -.44), pose=LIFT,
        grip='scoop')
    key(m, 10, handL=(.20, .48, .06), handR=(-.32, .18, -.12), pose=LIFT, elbowR=46, pitch=10)
    key(m, 13, weight=.10, sink=.21, pelvis=(-44, 5, -3), chest=(-70, 6, -7), look=(0, 4, 1.45), handL=(.07, .51, .08), handR=(-.34, -.06, -.24),
        poseL=BRACE, poseR=CHAMBER, gripL='splay', gripR='fist', elbowR=26, elbowL=36)
    m.step('L', 12, 18, (.19, .60, -4), lift=.07, heel=-14)
    m.pivot('R', 15, 20, -14)
    strike(m, 20, 2, jolt=.9, weight=.84, lean=(0, .03), sink=.30, pelvis=(10, 8, 0), chest=(26, 13, 3), handR=(-.21, .56, .02),
           handL=(.29, -.08, -.26), poseR=PUNCH, poseL=CHAMBER, grip='fist', elbowR=46, elbowL=24, heelR=24)
    key(m, 24.5, handR=(-.21, .53, .0), poseR=PUNCH, grip='fist', sink=.27, chest=(23, 12, 2), weight=.74, heelR=18)
    m.step('L', 26, 32, m.home('L'), lift=.05, heel=14).pivot('R', 26, 33, -34)
    key(m, 30, heelR=0, sink=.10, pelvis=(-10, 4, 0), chest=(-8, 9, 0), handR=(-.22, .40, -.14), handL=(.36, .22, -.22), grip='soft', pose='fist')
    m.event(6, 'slab', foot='l').event(20, 'launch', hand='r')
    m.hit(20, 26, 'hand_r', .62, reach=14, damage=32, push=4.).cancel(27, 37, 'any').cost(14, 1.5)
    return m.guard(37)


def slab_charged():
    """Like a weightlifter: stamp, clean the slab to the chest, press it overhead, then the whole body whips it away."""
    m = earth('Earth_Slab_Shot_Charged', 62, 'Slab shot, charged')
    T = .42
    m.step('R', 3, 9, (-.34, -.10, -24), lift=.42, heel=24, stamp=True)
    m.k(3, weight=.9)
    key(m, 6, sink=.02, pelvis=(-18, -2, 5), chest=(-22, -6, 4), both=(.48, .20, .18), pose=AXE, grip='fist', elbow=64)
    m.jolt(9, .8)
    key(m, 14, weight=.45, sink=.47, pelvis=(-14, 34, 0), chest=(-16, 70, 0), look=(0, 1.4, .1), both=(.24, .16, -.53), pose=DIG, grip='claw', elbow=26)
    key(m, 17.5, sink=.46, chest=(-16, 66, 0), both=(.23, .15, -.54), pose=DIG, grip='strain', elbow=26)
    strike(m, 25, 2.5, stop=False, sink=.20, pelvis=(-12, 2, 0), chest=(-14, 0, 0), look=(0, 3.5, 1.6), both=(.25, .22, .06), pose=RACK, grip='scoop',
           elbow=30)
    key(m, 27.5, sink=.27, pelvis=(-12, 4, 0), chest=(-14, 2, 0), both=(.25, .20, .02), pose=RACK, elbow=26)
    strike(m, 33, 2, jolt=.4, weight=.36, sink=.0, pelvis=(-14, -7, 0), chest=(-16, -12, 0), look=(0, 4, 1.8), both=(.25, .06, .52), pose=RACK, elbow=44)
    key(m, 38, weight=.06, sink=.12, pelvis=(-20, -8, 0), chest=(-26, -20, 0), both=(.24, -.10, .50), pose=RACK)
    tremble(m, 14, 38, 1.2)
    m.step('L', 37, 44, (.20, .76, -4), lift=.12, heel=-12)
    key(m, 42.3, both=(.22, .22, .40), chest=(-20, -4, 0))
    strike(m, 46, 2, jolt=1.3, weight=.86, lean=(0, .03), sink=.34, pelvis=(-8, 14, 0), chest=(-10, 28, 0), look=(0, 5, 1.4), both=(.19, .54, .04),
           pose=BRACE, grip='splay', elbow=36, heelR=32)
    key(m, 51, weight=.80, sink=.29, chest=(-10, 20, 0), both=(.20, .52, -.02), pose=BRACE)
    m.step('R', 51, 58, m.home('R', (0, T)), lift=.06, heel=30).step('L', 56, 61, m.home('L', (0, T)), lift=.03, heel=6)
    key(m, 56, heelR=0, sink=.10, chest=(-20, 9, 0), pelvis=(-16, 4, 0), grip='soft', both=(.32, .38, -.22), pose='guard')
    m.event(9, 'stomp', foot='r').event(17, 'slab', at=(0, .5, .3)).event(33, 'lift').event(46, 'launch', hand='r')
    m.hit(46, 52, 'hand_r', .8, reach=15, damage=48, push=7.).window('armor', 14, 46).cancel(53, 62, 'any').cost(24, 3.5)
    return m.guard(62, travel=T)


def equip():
    """Plunges both fists into the ground, heaves them out again wrapped in rock, and bangs them together."""
    m = earth('Stone_Gauntlets_Equip', 38, 'Stone gauntlets', drag=5)
    m.touch = True
    m.step('L', 2, 8, (.34, .16, 14), lift=.06, heel=10)
    key(m, 5, weight=.3, sink=.0, pelvis=(-20, -3, 0), chest=(-26, -8, 0), both=(.38, .18, .20), pose=AXE, grip='fist', elbow=64)
    strike(m, 11.5, 1, jolt=1., weight=.5, sink=.46, pelvis=(-14, 34, 0), chest=(-16, 66, 0), look=(0, 1.6, .2), both=(.25, .12, -.54), pose=DOWN,
           elbow=20)
    key(m, 17, sink=.45, chest=(-16, 60, 0), both=(.25, .10, -.53), pose=DOWN, elbow=30)
    tremble(m, 12, 21, 1.4)
    strike(m, 23, 2.4, stop=False, sink=.03, pelvis=(-14, -7, 0), chest=(-16, -17, 0), look=(0, 4, 1.6), both=(.66, .02, .06), pose=((.6, .2, .75), (-.5, .8, .1)),
           elbow=70)
    strike(m, 27, 1, jolt=.9, sink=.20, pelvis=(-16, 4, 0), chest=(-20, 9, 0), both=(.148, .34, -.10), pose=MEET, elbow=84, late=0)
    key(m, 30, both=(.155, .33, -.11), pose=MEET, elbow=80, late=0, pitch=9)
    m.step('L', 29, 35, m.home('L'), lift=.05, heel=12)
    m.event(11, 'plunge').event(14, 'gloves').event(27, 'clash').cancel(29, 38, 'any').cost(12, 2)
    return m.guard(38)


def uppercut():
    """Drops the right shoulder under the blow, then legs, hips and fist go up in one line until he stands on his toes."""
    m = earth('Stone_Gauntlets_Uppercut', 36, 'Gauntlet uppercut', drag=5)
    T = .24
    m.step('L', 3, 9, (.20, .42, -2), lift=.05, heel=-10)
    key(m, 4, weight=.25, grip='fist', poseL='fist')
    key(m, 9.3, weight=.36, sink=.32, pelvis=(-44, 10, -6), chest=(-64, 24, -18), handL=(.20, .38, .04), handR=(-.31, .02, -.45),
        poseR=((0, .75, -.65), (-.2, .65, .75)), poseL='fist', elbowR=16)
    strike(m, 14, 2, stop=False, weight=.88, lean=(0, .03), sink=.02, pelvis=(12, -4, 3), chest=(24, -9, 8), handR=(-.14, .44, .16), handL=(.28, .06, -.22),
           poseR=RISE, poseL=CHAMBER, elbowR=24, heelR=30)
    strike(m, 16.6, 1, sink=-.02, pelvis=(20, -7, 3), chest=(42, -16, 11), handR=(-.08, .28, .45), handL=(.29, .0, -.23), poseR=RISE, heelR=40, shrugR=8)
    key(m, 20, heelR=34, handR=(-.10, .32, .36), poseR=RISE, chest=(36, -10, 8))
    key(m, 23.5, weight=.68, sink=.16, pelvis=(2, 5, 0), chest=(6, 10, 0), handR=(-.18, .34, -.02), handL=(.30, .28, -.08), shrugR=0, pose='fist')
    m.jolt(22.5, .6)
    m.step('R', 22, 29, m.home('R', (0, T)), lift=.05).step('L', 28, 33, m.home('L', (0, T)), lift=.025, heel=6)
    m.k(24, heelR=0)
    m.event(14, 'uppercut', hand='r').hit(12, 16, 'hand_r', .34, reach=2., damage=18, push=1.2).cancel(20, 36, 'any')
    return m.combo('Stone_Gauntlets_Hook', 16, 30).cost(10, .4).guard(36, travel=T)


def hook():
    """Steps wide, coils to the left, and the hip throws a short, flat left hook round the front foot."""
    m = earth('Stone_Gauntlets_Hook', 34, 'Gauntlet hook', drag=5)
    m.step('L', 2, 7, (.30, .24, 14), lift=.05, heel=-6)
    m.k(3, weight=.3)
    key(m, 7.5, weight=.82, sink=.24, pelvis=(4, 7, 5), chest=(30, 13, 12), handL=(.52, .02, -.02), handR=(-.16, .30, .02),
        grip='fist', poseL=((.1, .95, .25), (-.75, .1, -.65)), poseR='fist', elbowL=78)
    m.pivot('L', 7, 12, -56)
    strike(m, 11, 1.6, stop=False, weight=.42, sink=.25, pelvis=(-50, 5, -3), chest=(-46, 9, -4), handL=(.22, .49, .04), handR=(-.17, .25, .04),
           poseL=((-.90, .45, .05), (-.25, -.45, -.85)), poseR='fist', elbowL=94, heelL=24)
    strike(m, 14, 1, pelvis=(-64, 5, -3), chest=(-92, 9, -6), handL=(.02, .42, .0), poseL=((-.90, .45, .05), (-.25, -.45, -.85)), heelL=34)
    m.jolt(11.5, .8)
    key(m, 18, chest=(-80, 8, -3), handL=(.12, .38, -.05), grip='fist', elbowL=80)
    m.step('L', 18, 25, m.home('L'), lift=.04, heel=20)
    key(m, 25, weight=.5, heelL=0, sink=.06, pelvis=(-28, 3, 0), chest=(-38, 8, 0), handL=(.34, .32, -.12), grip='soft', elbowL=40)
    m.event(11, 'hook', hand='l').hit(10, 13, 'hand_l', .34, reach=1.9, damage=18, push=1.5).cancel(19, 34, 'any')
    return m.combo('Stone_Gauntlets_Double_Hammer', 14, 28).cost(10, .4).guard(34)


def double_hammer():
    """Swings both fists back, leaps, and the whole body falls behind them into the ground."""
    m = earth('Stone_Gauntlets_Double_Hammer', 48, 'Gauntlet double hammer', drag=5)
    T = .40
    key(m, 7.5, chest=(-22, 32, 0), pelvis=(-18, 14, 0), both=(.38, -.16, -.40), pose='fist', grip='fist', elbow=30)
    m.leap(13, 22, L=(.34, .54, 14), R=(-.32, .12, -28), crouch=.27, absorb=.46, give=4)
    key(m, 13, chest=(-18, -4, 0), pelvis=(-18, -4, 0), both=(.22, .34, .32), pose=AXE, elbow=50)
    key(m, 17.8, legL=(.10, .14, -.62), legR=(.10, -.20, -.60), chest=(-12, -26, 0), pelvis=(-14, -10, 0), look=(0, 3, 1.3), both=(.13, -.08, .52), pose=AXE,
        elbow=46)
    key(m, 22, chest=(-8, 10, 0), pelvis=(-10, 12, 0), both=(.11, .30, .42), pose=AXE)
    strike(m, 26, 1, jolt=1.7, weight=.55, chest=(-6, 68, 0), pelvis=(-8, 34, 0), look=(0, 2, .3), both=(.10, .30, -.46), pose=((0, .8, -.6), (-1., 0, 0)),
           grip='fist', elbow=30)
    key(m, 31, sink=.44, chest=(-8, 62, 0), both=(.11, .28, -.46), pose=((0, .8, -.6), (-1., 0, 0)), grip='fist')
    key(m, 37, sink=.16, pelvis=(-16, 8, 0), chest=(-20, 16, 0), look=(0, 4 + T, 1.55), grip='soft', both=(.32, .30, -.30), pose='guard', elbow=30)
    m.step('R', 32, 39, m.home('R', (0, T)), lift=.05).step('L', 38, 44, m.home('L', (0, T)), lift=.04, heel=8)
    m.event(26, 'hammer', at=(0, .95, 0)).hit(24, 28, (0, .95, .4), .7, reach=2.4, damage=34, push=3.5).window('armor', 8, 26).cancel(34, 48, 'any')
    return m.cost(18, 1.2).guard(48, travel=T)


def earth_block():
    """Throws a stone shield up with the lead forearm, soaks up the blow in the knees, then shoves it away."""
    m = earth('Earth_Block', 43, 'Earth block')
    m.aliases = ('Bend_S01_EarthBlock_v01',)
    m.touch = True
    m.step('L', 3, 9, (.28, .34, 8), lift=.07, heel=-6)
    key(m, 6, weight=.15, sink=.22, pelvis=(-30, 12, 0), chest=(-46, 30, -6), look=(0, 2.6, 1.2), grip='fist', handL=(.06, .30, -.44),
        handR=(-.26, .16, -.38), poseL=((-.2, .7, -.7), (-.3, -.6, -.6)), poseR=CHAMBER)
    strike(m, 12, 2, jolt=.8, weight=.56, sink=.25, pelvis=(-18, 2, 0), chest=(-20, 2, 0), look=(0, 4, 1.6), handL=(.17, .44, .16), handR=(.02, .37, -.06),
           poseL=((.02, .10, 1.), (-.45, -.88, .1)), poseR=BRACE, gripR='splay', elbowL=26, elbowR=44)
    key(m, 20, sink=.24, handL=(.17, .43, .15), handR=(.02, .36, -.07), chest=(-20, 4, 0), weight=.62)
    key(m, 24.5, weight=.08, sink=.31, pelvis=(-26, -3, 0), chest=(-34, -9, 0), nod=7, handL=(.16, .32, .12), handR=(.0, .26, -.08))
    m.jolt(22, 1.2)
    strike(m, 30, 2, jolt=.6, weight=.84, lean=(0, .03), sink=.27, pelvis=(-8, 10, 0), chest=(-10, 20, 0), nod=1, handL=(.21, .53, .04), handR=(-.19, .52, -.01),
           pose=BRACE, grip='splay', elbow=36, heelR=14)
    key(m, 33, sink=.24, handL=(.22, .50, .01), handR=(-.20, .49, -.04), pose=BRACE, heelR=10, pitch=18)
    m.step('L', 33, 39, m.home('L'), lift=.05, heel=12)
    key(m, 38, sink=.05, grip='soft', heelR=0)
    m.event(12, 'block', at=(0, .95, 0)).event(22, 'impact', at=(0, .95, 1.1)).event(30, 'push', at=(0, .95, 0)).event(36, 'off')
    m.window('block', 12, 30).hit(30, 33, (0, .95, 1.1), .7, reach=2.5, damage=6, push=2.).cancel(34, 43, 'any').cost(12, 2)
    return m.guard(43)


def twin_fist():
    """Both fists go up, the whole body falls behind them into the ground, rams once more with all it has, and tears them out."""
    m = earth('Stone_Mountain_Spikes_Twin_Fist', 50, 'Mountain spikes, twin fist', drag=5)
    m.aliases = ('Bend_S02_MountainSpikes_v01',)
    m.step('L', 2, 12, (.23, .80, 8), lift=.24, heel=-14).pivot('R', 5, 13, -14)
    m.k(4, aim=(-.03, .02, 0)).k(11, aim=(.0, .22, 250)).k(17, aim=(.06, .46, 500)).k(33, aim=(.05, .44, 400)).k(40, aim=(.0, .06, 0))
    m.k(4, sink=.04).k(8, sink=.14).k(12, sink=.31).k(15, sink=.47).k(17, sink=.57).k(20, sink=.59)
    key(m, 4, both=(.40, .28, -.02), pose='fist', grip='fist', elbow=50, weight=.1)
    key(m, 9, pelvis=(-10, -12, 0), chest=(-12, -28, 0), look=(0, 3, 1.2), both=(.18, -.06, .48), pose=AXE, grip='fist', elbow=54)
    key(m, 13, both=(.17, .22, .46), pose=AXE, chest=(-12, 12, 0))
    key(m, 15.6, both=(.19, .50, .10), pose=((-.1, .8, -.3), (-1., .1, 0)), pitch=50, elbow=40)
    strike(m, 17.6, 1, jolt=1.9, weight=.68, pelvis=(-8, 43, 0), chest=(-10, 91, 0), look=(0, 3.6, .5), both=(.21, .24, -.54), pose=DOWN, elbow=30, heelR=64)
    planted(m, 18, 20, .94, out=3)
    key(m, 21.8, both=(.34, .54, -.16), pose=((-.1, .9, -.3), (-1., .1, 0)), pitch=66, elbow=64)
    key(m, 25, weight=.62, sink=.47, pelvis=(-8, 26, 0), chest=(-10, 44, 0), both=(.27, .36, .20), pose=((-.2, .6, .7), (-.9, .1, -.1)), elbow=60, heelR=50)
    key(m, 26.6, both=(.25, .52, -.02), pitch=66, elbow=44)
    strike(m, 28.6, 1, jolt=1.7, weight=.74, sink=.56, pelvis=(-8, 45, 0), chest=(-10, 92, 0), both=(.22, .26, -.54), pose=DOWN, elbow=34, heelR=66)
    planted(m, 29, 34, 1.0, .25)
    key(m, 34, sink=.56, chest=(-10, 84, 0), pelvis=(-8, 38, 0), both=(.22, .24, -.54), pose=DOWN, grip='fist', elbow=50)
    tremble(m, 29, 37, 1.6)
    key(m, 40, weight=.40, sink=.30, pelvis=(-14, -2, 0), chest=(-16, -16, 0), look=(0, 4, 1.6), both=(.56, .16, .26), pose=((.35, .1, 1.), (-.9, .4, .2)), grip='fist',
        elbow=78, heelR=24)
    m.step('L', 38, 46, m.home('L'), lift=.08, heel=14).pivot('R', 38, 45, -34)
    key(m, 45, sink=.05, chest=(-24, 8, 0), pelvis=(-18, 3, 0), grip='soft', heelR=0, both=(.40, .36, -.16), pose='guard', elbow=36)
    m.event(18, 'spikes', at=(0, 1.6, 0)).event(29, 'wave2', at=(0, 2.6, 0)).event(40, 'off')
    m.hit(18, 22, (0, 1.6, .7), .52, reach=9, damage=22, push=3.).hit(29, 33, (0, 2.6, .7), .52, reach=9, damage=22, push=4.)
    return m.window('armor', 10, 38).cancel(41, 50, 'any').cost(26, 4).guard(50)


def spikes_line():
    """Winds up to the right, spins once round on the front foot and drives the heel into the ground; the hand cuts the line."""
    m = earth('Stone_Mountain_Spikes_Line', 48, 'Mountain spikes, line')
    key(m, 5, weight=.35, sink=.20, pelvis=(-48, 8, -3), chest=(-74, 12, -6), handL=(.02, .46, -.10), handR=(-.46, .10, -.06), poseL='blade', poseR='balance',
        grip='spear', elbowL=60, elbowR=70)
    m.step('L', 2, 8, (.08, .26, 24), lift=.05, heel=8).pivot('L', 7, 21, 334)
    m.whirl(7, 21, 360, spot=(.18, .66))
    m.step('R', 8, 21, (-.06, .84, 356), lift=.36, heel=-24, around=360, tuck=.26)
    key(m, 13, weight=.98, sink=.10, pelvis=(-10, 2, 4), chest=(0, 4, 6), handL=(.18, .30, .02), handR=(-.16, .30, .06), pose='blade', elbow=60, look=(0, 5, 1.2))
    key(m, 17.5, handR=(-.30, .10, .46), poseR=AXE, handL=(.34, .26, .0), elbowR=60, chest=(-26, -6, 6), pelvis=(-14, -4, 2))
    strike(m, 21.6, 1, jolt=1.5, weight=.55, sink=.42, pelvis=(24, 22, 4), chest=(40, 52, 6), look=(0, 5, .4), handR=(-.06, .50, -.26), handL=(.46, -.22, .04),
           poseR=((0, .85, -.5), (1., 0, 0)), poseL=((.8, -.5, .3), (.1, -.2, -1.)), elbowR=36, elbowL=60)
    m.k(20, heelR=-26).k(24, heelR=-20).k(28, heelR=0)
    key(m, 28, sink=.40, chest=(36, 46, 5), handR=(-.06, .50, -.24), poseR=((0, .85, -.5), (1., 0, 0)))
    m.step('R', 29, 37, m.home('R', turn=360), lift=.08, heel=16).step('L', 37, 43, m.home('L', turn=360), lift=.04, heel=8)
    key(m, 37, sink=.10, pelvis=(-14, 6, 0), chest=(-18, 14, 0), handR=(-.24, .36, -.16), handL=(.42, .26, -.14), pose='guard', grip='soft', elbow=36)
    m.event(21, 'spikes', foot='r').hit(21, 30, (0, 1.2, .6), .6, reach=10, damage=26, push=3.5).cancel(32, 48, 'any').cost(22, 3)
    return m.guard(48)


# The slab of the ride: its top is .35 m up, he stands on it sideways, the left foot in front.
SLAB = .35
DECK = (.07, .40, -38), (-.09, -.40, -82)
SURF = dict(root=(0, 0, SLAB, 0, 0, 0), feet=DECK, weight=.50, sink=.33, pelvis=(-66, 12, 0), chest=(-50, 17, 2), look=(0, 5, 1.2), handL=(.60, .20, -.07),
            handR=(-.52, -.04, .04), elbowL=74, elbowR=84, poseL='balance', poseR='balance')


def ride(name, frames, title, **kw):
    """A clip on the slab. Everything is seen from the slab, and `root` is where the slab is."""
    m = earth(name, frames, title, drag=14, **kw)
    m.platform = True
    return m


def surf():
    """Rides side on: the knees soak up the ground that rushes by, the arms keep him over the slab, the eyes stay ahead."""
    m = ride('Stone_Ride_Surf', 49, 'Stone ride, surfing', loop=True, start=SURF)
    m.k(1, gripL='balance', gripR='balance').k(49, gripL='balance', gripR='balance')
    bump = lambda u: np.sin(2 * np.pi * u) * (1 - np.cos(2 * np.pi * u)) * .77                        # starts and ends at rest
    m.wave('root', (.04, 0, 0, 0, 0, 6), 1, 0, bump).wave('root', (0, 0, .025, 0, 3, 0), 3, 0, bump)
    key(m, 13, weight=.60, sink=.41, pelvis=(-60, 18, -5), chest=(-38, 29, -7), handL=(.55, .30, -.10), handR=(-.55, .08, .16))
    key(m, 25, weight=.46, sink=.30, pelvis=(-68, 9, 2), chest=(-58, 13, 4), handL=(.58, .10, .12), handR=(-.50, .02, -.06), poseR=((.9, .35, .30), (.0, .25, -.95)))
    key(m, 37, weight=.40, sink=.38, pelvis=(-62, 15, 7), chest=(-44, 21, 11), handL=(.62, .16, .06), handR=(-.54, -.02, -.02), poseR='balance')
    return m.wave('sink', .022, 4, .1).wave('handL', (0, .015, .035), 2, .2).wave('handR', (0, .02, .04), 2, .55)


def mount():
    """A stamp breaks the slab loose; it heaves him up, he rides the jerk in his knees and hops side on into the surf stance."""
    N = 33
    m = ride('Stone_Ride_Mount', N, 'Stone ride, mount')
    feet = arrive(m, N, 'Stone_Ride_Surf', 1)
    m.k(1, root=(0, 0, 0, 0, 0, 0)).k(9, root=(0, 0, 0, 0, 0, 0)).k(11, root=(0, 0, .04, 0, -2, 1)).k(17, root=(0, 0, SLAB + .03, 0, -5, -2))
    m.k(21, root=(0, 0, SLAB, 0, 1, 1)).k(N, root=(0, 0, SLAB, 0, 0, 0))
    m.step('L', 2, 9, (.21, .30, -6), lift=.40, heel=22, stamp=True)
    m.k(3, weight=.10)
    key(m, 6, sink=.00, pelvis=(-22, -2, -4), chest=(-26, -6, -4), both=(.44, .20, .16), pose=AXE, grip='fist', elbow=68)
    m.jolt(9, 1.2)
    key(m, 11, weight=.5, sink=.24, pelvis=(-24, 12, 0), chest=(-26, 26, 0), look=(0, 3, .9), both=(.40, .28, -.32), pose='press', grip='splay', elbow=46)
    key(m, 16.5, sink=.36, pelvis=(-34, 16, 0), chest=(-34, 32, 0), both=(.46, .10, -.34), pose='press', elbow=50)
    m.air(19, 26)
    m.free('L', 19, 26, feet['L'], out=2, into=3).free('R', 19, 27, feet['R'], out=2, into=3)
    m.k(19, sink=.04, heelL=40, heelR=44, legL=(.12, .16, -.80), legR=(.16, -.10, -.78)).k(23, legL=(.20, .22, -.66), legR=(.22, -.06, -.62)).k(26, heelL=10, heelR=10)
    m.k(29, heelL=0, heelR=0)
    key(m, 22, pelvis=(-56, 2, 0), chest=(-44, 2, 2), look=(0, 5, 1.3), handL=(.56, .20, .16), handR=(-.54, .04, .20), pose='balance', grip='balance', elbow=80)
    key(m, 29, weight=.5, sink=.42, chest=(-50, 26, 2), pelvis=(-66, 16, 0), handL=(.58, .24, -.14), handR=(-.52, .02, -.06))
    return m.event(9, 'stomp', foot='l').event(11, 'ride', at=(0, 0, 0)).hit(9, 12, (0, .6, .2), .8, damage=8, push=1.5).cost(12, 2)


def lean(name, title, side):
    """Goes deep into a carve and comes out of it again. side: 1 = left, over the heels; -1 = right, over the toes."""
    N = 37
    m = ride(name, N, title, start=pose('Stone_Ride_Surf', 1))
    m.starts, m.finishes, m.still, m.grounded = ('Stone_Ride_Surf', 1), ('Stone_Ride_Surf', 1), [False, False], False
    arrive(m, N, 'Stone_Ride_Surf', 1)
    m.k(1, root=(0, 0, SLAB, 0, 0, 0)).k(5, root=(-.02 * side, 0, SLAB, -2 * side, 0, -3 * side)).k(18, root=(.16 * side, .04, SLAB, 24 * side, 0, 24 * side))
    m.k(23, root=(.18 * side, .04, SLAB, 22 * side, 0, 22 * side)).k(N, root=(0, 0, SLAB, 0, 0, 0))
    lean = m.keys['lean'][1.]                                     # into the turn: here the slab pushes him round, not only up
    return m.k(6, lean=lean).k(17, lean=lean + (.30 * side, 0)).k(23, lean=lean + (.26 * side, 0)).k(33, lean=lean)


def lean_left():
    m = lean('Stone_Ride_Lean_Left', 'Stone ride, carving left', 1)
    key(m, 5, sink=.27, chest=(-58, 12, -2), pelvis=(-68, 9, -2))
    key(m, 18, sink=.46, weight=.55, pelvis=(-60, 4, 10), chest=(-22, 6, 14), look=(2.6, 4, .8), handL=(.50, .10, -.38), handR=(-.44, .28, .28),
        poseL='press', gripL='splay', poseR='wide', elbowL=60, elbowR=80)
    key(m, 24, sink=.44, chest=(-24, 8, 14), look=(2.2, 4.4, .9), handL=(.50, .12, -.36), handR=(-.46, .24, .30))
    key(m, 31, sink=.28, chest=(-46, 14, 0), handL=(.58, .22, -.02), handR=(-.54, .02, .10), poseL='balance', poseR='balance', gripL='balance')
    return m


def lean_right():
    m = lean('Stone_Ride_Lean_Right', 'Stone ride, carving right', -1)
    key(m, 5, sink=.27, chest=(-42, 12, 2), pelvis=(-62, 9, 2))
    key(m, 18, sink=.46, weight=.45, pelvis=(-72, 30, -4), chest=(-86, 44, -6), look=(-2.8, 3.6, .7), handL=(.40, .34, .22), handR=(-.40, .22, -.46),
        poseL='wide', poseR='press', gripR='splay', elbowL=80, elbowR=56)
    key(m, 24, sink=.44, chest=(-84, 42, -5), look=(-2.4, 4, .8), handL=(.42, .32, .24), handR=(-.40, .22, -.44))
    key(m, 31, sink=.29, chest=(-60, 20, 2), handL=(.60, .20, .02), handR=(-.52, .0, .02), poseL='balance', poseR='balance', gripR='balance')
    return m


def dismount():
    """Crouches, pushes off the slab, turns once round in the air with the knees up, and drops into the guard."""
    N, T, A, B = 46, .95, 15, 32
    m = earth('Stone_Ride_Dismount', N, 'Stone ride, dismount', drag=12, start={**pose('Stone_Ride_Surf', 1), 'root': (0, 0, SLAB, 0, 0, 0)})
    m.starts, m.still, m.auto_root = ('Stone_Ride_Surf', 1), [False, True], False
    on = lambda f: SLAB * (f < (A + B) / 2)                       # the feet stand on the slab until they have left it
    m.add('footL', lambda f: (0, 0, on(f), 0, 0, 0)).add('footR', lambda f: (0, 0, on(f), 0, 0, 0))
    m.add('sink', lambda f: -SLAB * (1 - ease((f - A) / 6)))
    m.k(A, root=(0, 0, SLAB, 0, 0, 0)).k(A + 6, root=(.0, .2, .20, 0, 0, 0)).k(B - 4, root=(0, .78, .02, 0, 0, 0)).k(B, root=(0, T - .05, 0, 0, 0, 0))
    m.step('R', 1, 7, (-.11, .06, -58), lift=.05, heel=8)
    m.leap(A, B, L=m.home('L', (0, T), 360), R=m.home('R', (0, T), 360), crouch=.46, absorb=.34, give=5, dip=7, into=4)
    m.whirl(A - 1, B - 1, 360, spot=(.12, .66))
    key(m, 7.5, pelvis=(-78, 24, 0), chest=(-88, 46, 0), look=(0, 4, .9), handL=(.20, .40, -.40), handR=(-.50, -.20, -.24), pose='press', grip='soft', elbow=50)
    m.k(9, weight=.72)
    key(m, 15, weight=.72, pelvis=(-50, -4, 0), chest=(-28, -10, 0), look=(0, 5, 1.7), handL=(.44, .16, .34), handR=(-.22, .34, .36), pose=RISE, grip='fist', elbow=60)
    key(m, 21, pelvis=(-34, 4, 0), chest=(-26, 14, 0), handL=(.16, .32, -.02), handR=(-.18, .28, -.06), pose='fist', elbow=44)
    m.k(18, legL=(.08, .10, -.74), legR=(.08, -.06, -.74)).k(23, legL=(.10, .36, -.42), legR=(.10, .26, -.44), kneeL=14, kneeR=14, flexL=20, flexR=20)
    m.k(29, legL=(.10, .20, -.80), legR=(.10, -.08, -.80), flexL=0, flexR=8)
    key(m, 29, chest=(-26, 20, 0), pelvis=(-20, 8, 0), handL=(.52, .24, .10), handR=(-.44, .20, .12), pose='balance', grip='balance', elbow=70, look=(0, 4 + T, 1.2))
    m.jolt(B, 1.2)
    key(m, 36, chest=(-22, 34, 0), pelvis=(-20, 16, 0), handL=(.44, .30, -.32), handR=(-.36, .28, -.34), pose='press', elbow=50)
    m.event(A, 'leap').event(B, 'land', at=(0, T, 0)).window('immune', A, B - 4).hit(B, B + 2, (0, T, .3), 1.1, damage=10, push=2.).cancel(B + 5, N, 'any')
    return m.cost(0, .5).guard(N, travel=T)


def seismic_stomp():
    """Knee to the chest, everything goes up and hangs; then foot, hips and both palms come down as one."""
    m = earth('Earth_Seismic_Stomp', 46, 'Seismic stomp')
    m.step('L', 2, 7, (.30, .10, 26), lift=.04, heel=8)
    key(m, 5, weight=.7, sink=.13, pelvis=(-26, 10, 0), chest=(-34, 22, 0), look=(0, 2.4, .8), handL=(.12, .34, -.40), handR=(-.12, .36, -.36), pose='scoop', grip='scoop',
        elbow=40)
    m.free('R', 5, 18, (-.38, .16, -30), out=5, into=3)
    m.k(9, legR=(.04, .22, -.56), flexR=10).k(13, legR=(.06, .40, -.20), kneeR=16, flexR=-8).k(15.5, legR=(.10, .40, -.30), kneeR=20, flexR=-14)
    key(m, 13, weight=1., sink=-.02, pelvis=(-14, -16, 6), chest=(-16, -20, 6), look=(0, 3, 1.2), both=(.40, .10, .42), pose=((.25, -.2, .95), (-.4, .75, .3)), grip='splay',
        elbow=70, heelL=26)
    m.k(18, heelL=0)
    strike(m, 18.4, 1.2, jolt=2., weight=.52, sink=.40, pelvis=(-8, 14, 0), chest=(-8, 30, 0), look=(0, 3, .9), both=(.46, .22, -.34), pose=((.45, .85, .15), (0, .1, -1.)),
           grip='splay', elbow=62)
    key(m, 23, sink=.36, chest=(-8, 22, 0), both=(.44, .24, -.24), pose=((.45, .85, .25), (0, .2, -1.)))
    key(m, 26, sink=.45, chest=(-8, 36, 0), pelvis=(-8, 18, 0), both=(.48, .22, -.40), pose=((.45, .85, .10), (0, .1, -1.)))
    m.jolt(26, .8)
    m.step('L', 31, 37, m.home('L'), lift=.05, heel=12).step('R', 35, 42, m.home('R'), lift=.05, heel=14)
    key(m, 38, sink=.08, pelvis=(-16, 4, 0), chest=(-22, 9, 0), both=(.36, .34, -.22), pose='guard', grip='soft', elbow=34, look=(0, 4, 1.6))
    m.event(18, 'stomp', foot='r').event(26, 'aftershock', at=(0, 0, 0)).hit(18, 23, (0, .1, .2), 3., damage=30, push=4., label='ring')
    return m.window('armor', 8, 20).cancel(30, 46, 'any').cost(26, 5).guard(46)


def boulder_hurl():
    """Digs a boulder out beside the back foot, heaves it up, swings it once round the body and puts it like a shot."""
    m = earth('Earth_Boulder_Hurl', 62, 'Boulder hurl')
    T = .55
    hold = lambda sep, fwd, up: dict(handL=(sep, fwd, up), handR=(-sep, fwd - .02, up))
    grab = ((-.25, .85, -.45), (-.80, .35, .45))
    m.step('R', 2, 8, (-.34, -.26, -52), lift=.07, heel=10)
    key(m, 11, weight=.18, sink=.52, pelvis=(-52, 38, 0), chest=(-74, 76, 0), look=(-1.4, 1., .1), handL=(.18, .22, -.52), handR=(-.24, .18, -.54), pose=grab, grip='claw', elbow=36)
    key(m, 15.5, sink=.52, chest=(-74, 72, 0), handL=(.20, .22, -.52), handR=(-.24, .20, -.54), pose=grab, grip='strain', elbow=44)
    tremble(m, 11, 22, 1.4)
    key(m, 22, weight=.12, sink=.24, pelvis=(-56, 10, 0), chest=(-84, 14, -8), look=(0, 4, 1.4), handL=(.16, .40, -.22), handR=(-.30, .30, -.24), pose=((-.35, .92, -.1), (-.7, .1, .7)),
        elbow=50)
    m.pivot('L', 23, 36, 372).whirl(23, 36, 360, spot=(.16, .66))
    m.step('L', 17, 22, (.10, .22, 12), lift=.05, heel=8).step('R', 25, 36, (-.30, .10, 322), lift=.12, heel=14, around=360, tuck=.30)
    key(m, 28, weight=.9, sink=.18, pelvis=(-30, 0, 0), chest=(-44, -4, 4), handL=(.20, .50, -.12), handR=(-.24, .48, -.14), pose=((-.35, .92, .05), (-.8, .1, .5)), elbow=60)
    key(m, 35, weight=.40, sink=.22, pelvis=(-54, 2, -4), chest=(-78, -4, -12), handL=(.14, .38, .20), handR=(-.30, .12, .12), poseL=((-.3, .6, .7), (-.6, .4, -.5)), poseR=RACK, elbowL=70,
        elbowR=50)
    key(m, 39.5, weight=.14, sink=.32, pelvis=(-62, 6, -6), chest=(-92, 2, -16), look=(0, 5, 1.6), handL=(.10, .44, .22), handR=(-.32, .04, .08), poseR=RACK, gripL='splay')
    m.step('L', 38, 44, (.20, .74, 358), lift=.10, heel=-12).pivot('R', 40, 46, 350)
    strike(m, 46, 2.4, jolt=1.1, weight=.88, lean=(0, .03), sink=.22, pelvis=(14, 0, 4), chest=(38, 4, 10), look=(0, 6, 1.5), handR=(-.14, .52, .17), handL=(.32, -.06, -.16), elbowR=60,
           elbowL=34, poseR=((-.05, .35, .94), (.0, .95, -.25)), poseL=CHAMBER, gripR='splay', gripL='fist', heelR=44)
    key(m, 50, weight=.80, sink=.27, pelvis=(20, 8, 2), chest=(48, 18, 4), handR=(-.06, .52, .0), handL=(.34, -.06, -.12), poseR='push', heelR=36)
    m.step('R', 50, 57, m.home('R', (0, T), 360), lift=.06, heel=24).step('L', 55, 60, m.home('L', (0, T), 360), lift=.03, heel=6)
    key(m, 56, sink=.10, heelR=0, chest=(-10, 10, 0), pelvis=(-12, 5, 0), pose='guard', grip='soft', handL=(.38, .28, -.16), handR=(-.22, .36, -.14))
    m.event(12, 'boulder', at=(-.6, .1, .2)).event(24, 'swing').event(46, 'launch', hand='r')
    m.hit(26, 36, (0, 0, 1.), 1.3, damage=12, push=3., label='swing').hit(46, 52, 'hand_r', .7, reach=16, damage=40, push=6.)
    return m.window('armor', 14, 46).cancel(52, 62, 'any').cost(26, 5).guard(62, travel=T)


def ground_fissure():
    """Both hands go up like an axe, the body drops into a long lunge and one palm splits the ground."""
    m = earth('Earth_Ground_Fissure', 50, 'Ground fissure', drag=6)
    m.touch = True
    m.step('L', 3, 13, (.20, .78, 4), lift=.26, heel=-14).pivot('R', 7, 14, -16)
    m.k(5, aim=(-.03, .02, 0)).k(12, aim=(.0, .22, 250)).k(19, aim=(.06, .44, 500)).k(31, aim=(.05, .42, 500)).k(39, aim=(.0, .06, 0))
    m.k(5, sink=.02).k(9, sink=.11).k(13, sink=.29).k(16, sink=.45).k(18.5, sink=.55).k(21, sink=.58)
    key(m, 5, handL=(.24, .40, -.16), handR=(-.16, .40, -.20), pose='blade', grip='spear', weight=.1, elbow=44)
    key(m, 10.5, pelvis=(-12, -12, 0), chest=(-14, -30, 0), look=(0, 3, 1.2), both=(.055, -.08, .50), pose=((-.05, -.35, .95), (-1., .1, .0)), grip='spear', elbow=52)
    key(m, 14.6, both=(.055, .20, .48), pose=((-.05, .2, 1.), (-1., .1, .0)), chest=(-14, 10, 0), elbow=46)
    key(m, 17, handR=(-.08, .50, .10), poseR=((0, .9, .2), (-1., 0, 0)), pitch=52)
    key(m, 16, handL=(.34, .32, .44), elbowL=64, pitch=36)         # the free hand flies out to the side and back, as a counterweight
    key(m, 17.8, handL=(.57, .12, .30), poseL='wide', elbowL=80, pitch=66)
    strike(m, 19.6, 1, jolt=1.8, weight=.68, pelvis=(2, 42, 0), chest=(22, 84, 0), look=(0, 5, .3), handR=(-.12, .40, -.50), handL=(.56, -.06, .14), poseR=((0, 1., -.1), (0, -.1, -1.)),
           poseL=((.75, -.45, .45), (.2, -.3, -.9)), gripR='splay', gripL='claw', elbowR=40, elbowL=30, heelR=62)
    m.hold('R', 20, 32, (-.10, 1.12, .078), (.05, 1, 0), (0, 0, -1), 3, 4)
    key(m, 27, sink=.55, chest=(20, 78, 0), handL=(.52, -.06, .20))
    tremble(m, 20, 31, .8)
    key(m, 37.5, weight=.35, sink=.26, pelvis=(-10, 8, 0), chest=(-10, 14, 0), handR=(-.24, .38, -.10), handL=(.46, .22, -.06), pose='guard', grip='soft', elbow=44, heelR=24,
        look=(0, 4, 1.5))
    m.step('L', 36, 44, m.home('L'), lift=.07, heel=14).pivot('R', 36, 44, -34)
    m.k(44, heelR=0, sink=.05)
    m.event(20, 'fissure', hand='r').hit(20, 34, (0, 1.4, .2), .6, reach=12, damage=28, push=2.5).window('armor', 10, 22).cancel(35, 50, 'any')
    return m.cost(22, 3.5).guard(50)


def pillar_launch():
    """Stamps through, digs the shoulder under it, and legs, back and both arms drive a pillar straight up."""
    m = earth('Earth_Pillar_Launch', 50, 'Pillar launch')
    m.step('R', 2, 10, (-.24, .42, -12), lift=.36, heel=-14, stamp=True)
    key(m, 5.5, weight=.95, sink=.04, pelvis=(-6, -2, 4), chest=(-2, -4, 8), handL=(.44, .22, .06), handR=(-.40, .20, .18), grip='fist', pose='fist', elbow=60)
    m.jolt(10, 1.)
    key(m, 14, weight=.40, sink=.50, pelvis=(14, 34, -6), chest=(30, 66, -14), look=(0, 2, .5), handR=(-.14, .28, -.52), handL=(.26, .30, -.34), poseR=DIG, poseL=DIG, grip='scoop', elbowR=22,
        elbowL=40)
    key(m, 16.5, sink=.48, chest=(28, 60, -14), handR=(-.14, .30, -.50), handL=(.26, .30, -.34), poseR=DIG, poseL=DIG)
    key(m, 19, handR=(-.16, .46, -.10), handL=(.30, .42, -.10), pose=LIFT, pitch=24, elbow=44)
    strike(m, 21.6, 1.2, stop=False, jolt=.5, weight=.34, sink=-.03, pelvis=(10, -10, 4), chest=(26, -20, 10), look=(0, 3, 2.3), handR=(-.17, .22, .52), handL=(.30, .36, .26),
           poseR=((.05, -.45, .9), (0, .9, .45)), poseL=((-.1, .3, .95), (-.2, .5, .8)), grip='splay', elbowR=44, elbowL=60, heelL=34, heelR=22, shrugR=12)
    key(m, 28, sink=.0, chest=(24, -17, 9), handR=(-.17, .22, .51), handL=(.30, .36, .24), heelL=28, heelR=12)
    tremble(m, 21, 29, 1.)
    key(m, 34, weight=.6, sink=.17, pelvis=(-4, 6, 0), chest=(-6, 11, 0), look=(0, 4, 1.6), handR=(-.30, .32, .0), handL=(.40, .30, -.10), pose='press', grip='soft', heelL=0, heelR=0, shrugR=0,
        elbow=48)
    m.step('R', 32, 40, m.home('R'), lift=.07, heel=14)
    m.event(10, 'stomp', foot='r').event(20, 'pillar', at=(0, 1.7, 0)).hit(19, 25, (0, 1.7, 1.), .75, damage=30, push=2., label='launch').window('armor', 10, 22)
    return m.cancel(33, 50, 'any').cost(24, 4).guard(50)


def rock_shield_push():
    """Hides behind a stone shield, rams it forward with two driving steps, and throws it off with the palms."""
    m = earth('Earth_Rock_Shield_Push', 46, 'Rock shield push')
    m.touch = True
    T = .90
    key(m, 6, weight=.35, sink=.24, pelvis=(-34, 12, 0), chest=(-48, 28, -6), look=(0, 3, 1.3), grip='fist', handL=(.08, .36, -.30), handR=(-.24, .22, -.34), poseL='fist', poseR=CHAMBER,
        elbow=34)
    m.step('L', 4, 10, (.24, .54, 4), lift=.09, heel=-12, stamp=True).pivot('R', 5, 11, -24)
    strike(m, 9.6, 1.5, jolt=.7, weight=.62, sink=.30, pelvis=(-26, 8, 0), chest=(-34, 16, -4), look=(0, 4 + T, 1.5), handL=(.18, .42, .12), handR=(.02, .36, -.10),
           poseL=((.02, .10, 1.), (-.45, -.88, .1)), poseR=BRACE, gripR='splay', elbowL=30, elbowR=46)
    m.step('R', 11, 18, (-.24, .72, -14), lift=.12, heel=-10, stamp=True).pivot('L', 11, 18, 22)
    key(m, 14.5, sink=.24, pelvis=(-4, 12, 0), chest=(-10, 24, 0), handL=(.20, .32, .08), handR=(-.02, .28, -.12))
    key(m, 18, weight=.35, sink=.34, pelvis=(18, 14, 0), chest=(10, 28, 4), handL=(.20, .40, .10), handR=(-.04, .38, -.10))
    m.jolt(18, .9)
    m.step('L', 19, 26, (.22, 1.34, 2), lift=.10, heel=-14, stamp=True)
    key(m, 22, sink=.25, pelvis=(-24, 4, 0), chest=(-34, 4, 0), handL=(.24, .24, -.02), handR=(-.20, .20, -.08), pose=BRACE, grip='splay', elbow=40)
    strike(m, 27, 2, jolt=1.2, weight=.86, lean=(0, .03), sink=.34, pelvis=(-8, 14, 0), chest=(-8, 26, 0), handL=(.19, .53, .04), handR=(-.18, .52, .0), pose=BRACE, grip='splay',
           elbow=36, heelR=36)
    key(m, 31, weight=.80, sink=.31, chest=(-8, 21, 0), both=(.20, .50, -.01), pose=BRACE)
    m.step('R', 31, 38, m.home('R', (0, T)), lift=.05, heel=26).step('L', 35, 42, m.home('L', (0, T)), lift=.05, heel=10)
    key(m, 38, sink=.09, heelR=0, pelvis=(-16, 5, 0), chest=(-20, 11, 0), both=(.34, .36, -.20), pose='guard', grip='soft')
    m.event(9, 'shield', at=(0, 1.2, 0)).event(18, 'ram', foot='r').event(27, 'push', at=(0, 1.9, 0)).window('block', 9, 27)
    m.hit(10, 20, (0, 1.2, 1.1), .7, damage=8, push=1.5, label='ram').hit(27, 31, (0, 2., 1.1), .8, reach=5, damage=24, push=6.).cancel(33, 46, 'any')
    return m.cost(20, 3).guard(46, travel=T)


def finisher():
    """Three phases: a stamp and the slow heave that raises the rocks, one full turn that gathers them, and a leap that brings all down."""
    m = earth('Earth_Finisher', 96, 'Earth finisher', drag=7)
    m.touch = True
    T, A, B = 1., 57, 76
    m.step('L', 2, 8, (.36, .16, 18), lift=.06, heel=10).step('R', 5, 14, (-.38, -.10, -30), lift=.50, heel=24, stamp=True)
    key(m, 10, weight=.95, sink=.0, pelvis=(-14, -6, 5), chest=(-18, -12, 6), look=(0, 3, 1.3), both=(.46, .14, .28), pose=AXE, grip='fist', elbow=72)
    strike(m, 14.4, 1, jolt=1.9, weight=.5, sink=.40, pelvis=(-10, 18, 0), chest=(-12, 40, 0), look=(0, 2.6, .5), both=(.40, .22, -.42), pose=((.2, .7, -.7), (0, -.7, -.7)), elbow=44)
    key(m, 18, sink=.46, chest=(-12, 46, 0), both=(.38, .24, -.46), pose=LIFT, grip='strain', elbow=40)
    key(m, 25, sink=.36, pelvis=(-10, 8, 0), chest=(-12, 18, 0), both=(.44, .34, -.22), pose=LIFT, elbow=44)
    key(m, 32, sink=.12, pelvis=(-12, -4, 0), chest=(-14, -10, 0), look=(0, 4, 2.2), both=(.50, .26, .20), pose=((.35, .3, .9), (-.5, -.3, .8)), grip='strain', elbow=60)
    tremble(m, 17, 34, 1.7)
    key(m, 37, weight=.6, sink=.20, pelvis=(-40, 6, 0), chest=(-64, 10, -4), look=(0, 4, 1.6), handL=(.50, .28, .10), handR=(-.56, .10, .14), pose='wide', grip='splay', elbow=74)
    m.step('L', 32, 38, (.12, .30, 30), lift=.05, heel=8).pivot('L', 38, 51, 352).whirl(38, 51, 360, spot=(.16, .66))
    m.step('R', 39, 51, (-.24, .34, 330), lift=.18, heel=16, around=360, tuck=.28)
    key(m, 44, weight=.95, sink=.12, pelvis=(-18, 2, 2), chest=(-24, 0, 4), handL=(.42, .34, .12), handR=(-.44, .32, .12), pose='wide', elbow=70)
    key(m, 50, weight=.55, sink=.24, pelvis=(-14, 14, 0), chest=(-16, 30, 0), look=(0, 5, 1.2), both=(.24, .36, -.20), pose=((-.2, .8, .3), (-.95, .2, .1)), grip='claw', elbow=60)
    m.leap(A, B, L=(.26, 1.24, 368), R=(-.24, .72, 342), crouch=.44, up=-.08, land=.16, absorb=.52, give=4, dip=6)
    key(m, 57, chest=(-14, -14, 0), pelvis=(-14, -8, 0), look=(0, 5, 1.6), both=(.18, .32, .40), pose=((-.1, .1, 1.), (-.9, .4, .1)), grip='claw', elbow=54)
    m.k(61, legL=(.08, .16, -.70), legR=(.10, -.18, -.62)).k(67, legL=(.12, .36, -.52), legR=(.10, -.14, -.48), kneeL=10, flexR=44).k(74, legL=(.08, .30, -.74), legR=(.10, -.12, -.74), flexL=4, flexR=20)
    key(m, 66, chest=(-12, -34, 0), pelvis=(-12, -16, 0), look=(0, 4 + T, 1.), both=(.15, -.10, .51), pose=((-.1, -.4, .9), (-.9, .4, .1)), grip='claw', elbow=50)
    key(m, 73, chest=(-10, 10, 0), pelvis=(-10, 10, 0), both=(.15, .22, .48), pose=((-.1, .2, 1.), (-.9, .4, .1)), elbow=46)
    key(m, 76, both=(.17, .52, .04), pose=((0, 1., -.1), (-.3, -.1, -.95)), pitch=50, grip='splay')
    strike(m, 78.4, 1, jolt=2.4, weight=.66, chest=(-8, 86, 0), pelvis=(-8, 42, 0), look=(0, 5, .5), both=(.20, .34, -.52), pose=((.1, 1., -.1), (0, -.1, -1.)), grip='splay', elbow=44, heelR=58)
    for s, sg in (('L', 1), ('R', -1)):
        m.hold(s, 79, 85, (.21 * sg, 1.56 - .04 * (s == 'R'), .078), (.15 * sg, 1, 0), (0, 0, -1), 3, 4)
    key(m, 85, sink=.54, chest=(-8, 80, 0), pelvis=(-8, 38, 0), both=(.22, .34, -.50), pose=((.1, 1., -.1), (0, -.1, -1.)))
    m.step('L', 84, 92, m.home('L', (0, T), 360), lift=.05, heel=12).step('R', 82, 89, m.home('R', (0, T), 360), lift=.05, heel=20)
    key(m, 91, sink=.10, heelR=0, chest=(-24, 14, 0), pelvis=(-18, 6, 0), look=(0, 4 + T, 1.6), both=(.36, .34, -.24), pose='guard', grip='soft', elbow=34)
    m.event(14, 'stomp', foot='r').event(18, 'rise', at=(0, .6, 0)).event(40, 'gather').event(A, 'leap').event(78, 'slam', at=(0, 1.7, 0))
    m.hit(14, 18, (0, .1, .2), 2., damage=10, push=2., label='ring').hit(78, 84, (0, 1.9, .3), 3.2, damage=60, push=8., label='slam')
    return m.window('armor', 10, 80).cancel(88, 96, 'any').cost(40, 12).guard(96, travel=T)


CLIPS = dict(
    Earth_Splitstone=splitstone, Earth_Stone_Wall=stone_wall, Earth_Slab_Shot_Quick=slab_quick, Earth_Slab_Shot_Charged=slab_charged,
    Stone_Gauntlets_Equip=equip, Stone_Gauntlets_Uppercut=uppercut, Stone_Gauntlets_Hook=hook, Stone_Gauntlets_Double_Hammer=double_hammer,
    Earth_Block=earth_block, Stone_Mountain_Spikes_Twin_Fist=twin_fist, Stone_Mountain_Spikes_Line=spikes_line,
    Stone_Ride_Surf=surf, Stone_Ride_Mount=mount, Stone_Ride_Lean_Left=lean_left, Stone_Ride_Lean_Right=lean_right, Stone_Ride_Dismount=dismount,
    Earth_Seismic_Stomp=seismic_stomp, Earth_Boulder_Hurl=boulder_hurl, Earth_Ground_Fissure=ground_fissure, Earth_Pillar_Launch=pillar_launch,
    Earth_Rock_Shield_Push=rock_shield_push, Earth_Finisher=finisher)
