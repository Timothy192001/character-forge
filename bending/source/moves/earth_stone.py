"""Earth and stone bending: wide stances, straight lines and sudden stops that shake the body. Stone adds fists and weight.

Every move starts in the ground: sink, load the hips, drive, and only then the hands. The places of the feet are (lat, fwd, yaw).
In this file hands and their poses are written UPRIGHT, turned only with the chest's yaw: key() and strike() turn them into the axes of a
chest that leans, so (.2, .1, -.5) always hangs down and a fist that points forward is level, however deep the bend is.
"""
import numpy as np

from motion.chain import arrive, pose
from motion.impact import Grounded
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
VEE = (.42, .10, .90), (-.35, .85, .35)                           # arms thrown up in a V, palms to the front


def earth(name, frames, title, drag=8, **kw):
    """A clip with stiff wrists and quick fingers: earth does not wave."""
    m = Grounded(name, frames, title, **kw).flow(drag=drag, wrist=(7.5, .70), finger=(7., .65), ripple=.3, alive=.7)
    m.life = .9
    return m


def gather(m, f, both=(.40, .30, .05), yaw=0., lift=5., **k):
    """The breath before the effort: the body grows, the chest opens and turns a little away, the hands float up, and only then all of it drops."""
    k = {**dict(sink=.0, pelvis=(-20 + .5 * yaw, -.4 * lift, -1), chest=(-27 + yaw, -lift, -2), grip='soft', elbow=46, look=(0, 4, 1.62)), **k}
    return key(m, f, both=both, **k)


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


def strike(m, f, early=2., jolt=0., stop=True, both=None, pose=None, grip=None, elbow=None, late=.015, hold=3., snap=.5, **k):
    """A blow that lands exactly on frame f, from the ground up: legs and hips arrive `early` frames before, then the chest, the wrists
    set, and the hands last. (The solver lets hands trail their keys by .9 frames, which is made good here.) A blow that stops stands in its target for
    `hold` frames, and the arms wait `snap` frames behind the hips before they are thrown (motion/impact.py)."""
    k = upright(k, both, pose, grip, elbow, None, late)
    for ahead, names in ((early, ('weight', 'sink', 'pelvis', 'lean')), (early / 2, ('chest',)), (1.7, ('poseL', 'poseR', 'gripL', 'gripR'))):
        have = {n: k.pop(n) for n in names if n in k}
        if have:
            m.k(f - ahead, **have)
    hands = {n: k.pop(n) for n in ('handL', 'handR', 'elbowL', 'elbowR') if n in k}
    m.k(f - .9, **hands)
    if stop:
        m.stop(f - .9, *[n for n in hands if n.startswith('hand')])
        m.impact(f, hold, snap, hands=''.join(s for s in 'LR' if 'hand' + s in hands))
    if jolt:
        m.jolt(f, jolt)
    return m.k(f, **k)


def draw(m, f, **k):
    """The way back out of a blow: both fists are pulled to the hips while the stance still carries him, and the weight comes to rest between the
    feet. Only from there the hands rise into the guard."""
    return key(m, f, **{**dict(both=(.34, .08, -.25), pose=CHAMBER, grip='fist', elbow=32, weight=.5, sink=.17, pelvis=(-19, 5, 0), chest=(-25, 9, 0), heelR=0,
                               look=(0, 4, 1.58)), **k})


def drop(m, f0, f1, low, high=0., give=.05):
    """The hips fall freely from f0 and are caught on f1, `low` metres under standing; the knees then give a little more."""
    for u in (0, .35, .7, 1):
        m.k(f0 + (f1 - f0) * u, sink=high + (low - high) * u * u)
    return m.k(f1 + 2.5, sink=low + give)


def planted(m, f0, f1, fwd, lat=.22, up=.160, into=3, out=4):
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
    """Dives, heaves a boulder up to chest height, cocks both fists and steps through it: two fists shatter it, the shards fly on."""
    m = earth('Earth_Splitstone', 46, 'Splitstone')
    m.aliases = ('Bend_E01_Splitstone_v01',)
    m.touch = True
    m.step('L', 2, 8, (.33, .22, 16), lift=.10, heel=-6)
    gather(m, 3.6, (.47, .24, .10), -8, 7, weight=.2, sink=.03, elbow=60, grip='claw', pose='balance')
    key(m, 10.5, weight=.55, sink=.46, pelvis=(-12, 34, 0), chest=(-14, 60, 0), look=(0, 1.5, .2), both=(.22, .18, -.53), pose=DIG, grip='claw', elbow=28)
    key(m, 12.5, sink=.45, chest=(-14, 58, 0), both=(.21, .18, -.52), pose=DIG, grip='strain', elbow=30)
    key(m, 15, both=(.21, .42, -.20), pose=LIFT, elbow=44, pitch=22)
    strike(m, 17.6, 2, stop=False, weight=.42, sink=.05, pelvis=(-14, -3, 0), chest=(-18, -5, 0), look=(0, 4, 1.6), both=(.24, .40, .18), pose=LIFT,
           elbow=50)
    key(m, 20.6, weight=.16, sink=.14, pelvis=(-22, -8, 0), chest=(-28, -20, 0), both=(.30, .02, .16), pose=((-.1, .55, .8), (-.9, .2, -.2)), grip='fist', elbow=74)
    m.step('L', 18, 23, (.24, .53, 4), lift=.08, heel=-10, stamp=True)
    strike(m, 24, 1.4, jolt=1.4, weight=.80, sink=.32, pelvis=(-8, 14, 0), chest=(-10, 26, 0), look=(0, 5, 1.3), both=(.115, .53, .03), pose=PUNCH, grip='fist',
           elbow=48, heelR=26)
    key(m, 26.4, sink=.35, pelvis=(-4, 18, 0), chest=(-4, 33, 0), both=(.12, .55, .01), pose=PUNCH, grip='fist', elbow=50, heelR=30)      # the weight runs on through the stone
    key(m, 30, weight=.70, sink=.31, pelvis=(-9, 10, 0), chest=(-13, 18, 0), both=(.40, .36, -.06), pose=CUT, grip='splay', elbow=70, heelR=18)
    m.step('L', 31, 38, m.home('L'), lift=.06, heel=14)
    draw(m, 36, sink=.17)
    m.heave(10, 18.5, 1.)
    m.event(12, 'dig').event(20, 'wedge', at=(0, 1.05, 0)).event(24, 'split', at=(0, 1.05, 1.15))
    m.hit(24, 30, (0, 1.15, 1.15), .7, reach=11, damage=16, push=3.).cancel(32, 46).combo('Earth_Ground_Fissure', 25, 44).cost(18, 2)
    return m.guard(46)


def stone_wall():
    """Knee up, stomp, both arms haul a wide wall out of the ground; the right arm draws far back and an open palm drives it away."""
    m = earth('Earth_Stone_Wall', 49, 'Stone wall')
    m.aliases = ('Bend_E02_StoneWall_v01',)
    m.step('L', 2, 7, (.34, .18, 14), lift=.06, heel=12)
    m.step('R', 8, 14, (-.34, -.24, -40), lift=.42, heel=24, stamp=True)
    key(m, 3.6, weight=.2, sink=.075, pelvis=(-22, 9, -2), chest=(-31, 19, -4), both=(.36, .30, -.24), elbow=36, grip='fist')      # down first, then up
    m.k(7.5, weight=.92, sink=.06)
    key(m, 11, sink=.04, pelvis=(-14, -2, 5), chest=(-18, -7, 5), both=(.46, .16, .20), pose=AXE, grip='fist', elbow=70)
    key(m, 14, sink=.24, both=(.44, .30, -.22), pitch=14, pose='fist', elbow=46)
    key(m, 16.6, weight=.5, sink=.44, pelvis=(-10, 26, 0), chest=(-10, 52, 0), look=(0, 2, .5), both=(.32, .24, -.50), pose=DIG, grip='claw', elbow=30)
    key(m, 19.4, both=(.36, .42, -.22), pose=LIFT, elbow=40, pitch=16)
    strike(m, 22.4, 1.8, jolt=.5, stop=False, sink=.02, pelvis=(-10, -8, 0), chest=(-12, -13, 0), look=(0, 3, 1.7), both=(.38, .34, .26), pose=LIFT, grip='strain',
           elbow=54)
    m.heave(15.5, 23.5, .9)
    # the wind-up: hips and chest turn away, the open palm goes back behind the ribs, the left hand still points at the wall
    key(m, 31, weight=.12, sink=.22, pelvis=(-46, 4, -3), chest=(-82, 2, -6), look=(0, 4, 1.45), handL=(.10, .50, .06), handR=(-.40, -.14, -.16),
        poseL=BRACE, poseR=((.35, .45, .82), (-.1, .85, -.5)), grip='splay', elbowL=36, elbowR=62)
    tremble(m, 27, 34, .7)
    key(m, 33, weight=.10, sink=.24, pelvis=(-48, 5, -3), chest=(-86, 4, -7), handR=(-.41, -.17, -.17), handL=(.10, .49, .04))
    m.step('L', 30, 36, (.20, .60, -2), lift=.09, heel=-14, stamp=True).pivot('R', 33, 38, -12)
    strike(m, 38, 2, jolt=1.3, weight=.86, lean=(0, .03), sink=.33, pelvis=(12, 9, 0), chest=(30, 16, 3), look=(0, 5, 1.4), handR=(-.18, .55, .02),
           handL=(.30, -.06, -.24), poseR=((.02, .22, .97), (.0, .97, -.22)), poseL=CHAMBER, gripL='fist', gripR='splay', elbowR=44, elbowL=26, heelR=28)
    key(m, 39.8, pelvis=(17, 11, 0), chest=(38, 19, 4), handR=(-.16, .57, .02), handL=(.31, -.10, -.23), sink=.345)
    key(m, 42, weight=.78, sink=.30, pelvis=(10, 8, 0), chest=(25, 13, 2), handR=(-.18, .53, .0), poseR=((.02, .22, .97), (.0, .97, -.22)), heelR=20)
    m.step('L', 41, 46, m.home('L'), lift=.05, heel=12).step('R', 44, 48, m.home('R'), lift=.035, heel=12)
    key(m, 45.5, sink=.10, pelvis=(-13, 5, 0), chest=(-15, 10, 0), handL=(.36, .24, -.19), handR=(-.25, .27, -.20), grip='soft', pose='guard', heelR=0)
    m.event(14, 'stomp', foot='r').event(22, 'wall', at=(0, 1.25, 0)).event(38, 'release', at=(0, 1.25, 0)).event(38, 'launch', hand='r')
    m.hit(20, 24, (0, 1.25, .5), .8, damage=10, push=1.5).hit(38, 44, (0, 1.35, 1.), .9, reach=9, damage=20, push=6., label='launch')
    return m.window('block', 22, 38).cancel(42, 49).combo('Earth_Rock_Shield_Push', 23, 47).cost(22, 4).guard(49)


def slab_quick():
    """Scoops low, throws both arms up into a V so that a pyramid of stone stands before him, coils, and a right cross shoots it away."""
    m = earth('Earth_Slab_Shot_Quick', 37, 'Slab shot')
    m.aliases = ('Bend_E03_SlabShot_v01',)
    m.step('L', 1, 6, (.27, .20, 12), lift=.08, heel=-8, stamp=True)
    gather(m, 2.6, (.41, .29, .06), -7, 3, weight=.2, sink=.03)
    key(m, 5.8, weight=.45, sink=.35, pelvis=(-19, 24, 0), chest=(-21, 42, 0), look=(0, 2.4, .7), both=(.27, .24, -.48), pose=DIG, grip='claw', elbow=34)
    key(m, 8.2, both=(.42, .44, -.02), pose=LIFT, pitch=12, elbow=56)
    strike(m, 11, 1.8, stop=False, weight=.40, sink=.03, pelvis=(-18, -5, 0), chest=(-20, -7, 0), look=(0, 4, 1.8), both=(.54, .16, .42), pose=VEE, grip='strain',
           elbow=74)
    key(m, 15.4, weight=.12, sink=.22, pelvis=(-44, 5, -3), chest=(-72, 6, -7), look=(0, 4, 1.45), handL=(.09, .49, .04), handR=(-.35, -.08, -.20),
        poseL=BRACE, poseR=CHAMBER, gripL='splay', gripR='fist', elbowR=34, elbowL=36)
    m.step('L', 13, 18.5, (.19, .60, -4), lift=.07, heel=-14)
    m.pivot('R', 15, 20, -14)
    strike(m, 20, 2, jolt=1.2, weight=.86, lean=(0, .03), sink=.33, pelvis=(14, 9, 0), chest=(34, 15, 4), handR=(-.17, .56, .02),
           handL=(.29, -.06, -.22), poseR=PUNCH, poseL=CHAMBER, grip='fist', elbowR=50, elbowL=26, heelR=30, shrugR=5)
    key(m, 22, pelvis=(19, 11, 0), chest=(43, 18, 5), handR=(-.15, .57, .02), handL=(.30, -.10, -.21), poseR=PUNCH, grip='fist', sink=.345, heelR=36, shrugR=7)
    key(m, 25, handR=(-.18, .51, -.02), handL=(.31, .0, -.21), poseR=PUNCH, grip='fist', sink=.29, pelvis=(9, 7, 0), chest=(24, 12, 2), weight=.76, heelR=20, shrugR=2)
    m.step('L', 26, 32, m.home('L'), lift=.05, heel=14).pivot('R', 26, 33, -34)
    draw(m, 29.6, sink=.17, pelvis=(-14, 6, 0), chest=(-22, 10, 0), handR=(-.34, .06, -.25), handL=(.30, .30, -.10), poseR=CHAMBER, poseL='fist', both=None, pose=None, shrugR=0)
    m.heave(4.5, 11.5, .6)
    m.event(6, 'slab', foot='l').event(20, 'launch', hand='r')
    m.hit(20, 26, 'hand_r', .62, reach=14, damage=32, push=4.).cancel(27, 37).combo('Earth_Boulder_Hurl', 21, 36).cost(14, 1.5)
    return m.guard(37)


def slab_charged():
    """A stamp, a slow heave with everything he has until both arms stand in a V over the great pyramid, a deep coil, and the right cross."""
    m = earth('Earth_Slab_Shot_Charged', 62, 'Slab shot, charged')
    T = .42
    m.step('R', 3, 9, (-.36, -.10, -30), lift=.42, heel=24, stamp=True)
    key(m, 2.8, weight=.9, sink=.07, pelvis=(-23, 8, -1), chest=(-32, 17, -3), both=(.37, .30, -.24), elbow=36, grip='fist')
    key(m, 6.4, sink=.02, pelvis=(-18, -3, 5), chest=(-22, -6, 4), both=(.48, .20, .18), pose=AXE, grip='fist', elbow=64)
    m.jolt(9, .8)
    key(m, 14, weight=.45, sink=.47, pelvis=(-14, 34, 0), chest=(-16, 70, 0), look=(0, 1.4, .1), both=(.29, .17, -.53), pose=DIG, grip='claw', elbow=36)
    key(m, 17.5, sink=.46, chest=(-16, 66, 0), both=(.28, .16, -.54), pose=DIG, grip='strain', elbow=36)
    key(m, 24, sink=.30, pelvis=(-14, 12, 0), chest=(-16, 24, 0), look=(0, 3, 1.2), both=(.38, .42, -.16), pose=LIFT, elbow=52)
    strike(m, 33, 2.5, jolt=.5, weight=.42, sink=.03, pelvis=(-16, -8, 0), chest=(-18, -14, 0), look=(0, 4, 2.), both=(.54, .16, .42), pose=VEE, grip='strain',
           elbow=74)
    tremble(m, 14, 36, 1.3)
    key(m, 40.4, weight=.10, sink=.28, pelvis=(-50, 6, -4), chest=(-88, 7, -9), look=(0, 5, 1.45), handL=(.08, .49, .04), handR=(-.37, -.16, -.18), poseL=BRACE,
        poseR=CHAMBER, gripL='splay', gripR='fist', elbowR=38, elbowL=36)
    m.step('L', 37, 44, (.20, .78, -4), lift=.12, heel=-12, stamp=True).pivot('R', 40, 46, -10)
    strike(m, 46, 2.2, jolt=1.6, weight=.88, lean=(0, .03), sink=.37, pelvis=(16, 10, 0), chest=(38, 18, 5), look=(0, 5, 1.4), handR=(-.15, .56, .03),
           handL=(.29, -.06, -.22), poseR=PUNCH, poseL=CHAMBER, grip='fist', elbowR=50, elbowL=26, heelR=36, shrugR=6)
    key(m, 48.2, pelvis=(22, 12, 0), chest=(48, 21, 6), handR=(-.12, .57, .03), handL=(.30, -.10, -.21), poseR=PUNCH, sink=.39, heelR=42, shrugR=8)
    key(m, 52, weight=.80, sink=.32, pelvis=(11, 8, 0), chest=(28, 14, 3), handR=(-.17, .51, -.02), poseR=PUNCH, grip='fist', heelR=28)
    m.step('R', 51, 58, m.home('R', (0, T)), lift=.06, heel=30).step('L', 56, 61, m.home('L', (0, T)), lift=.03, heel=6)
    m.heave(16, 34, 2.6)
    draw(m, 55, sink=.18, chest=(-20, 12, 0), pelvis=(-14, 6, 0), handR=(-.34, .06, -.25), handL=(.30, .30, -.10), poseR=CHAMBER, poseL='fist', both=None, pose=None, shrugR=0)
    m.event(9, 'stomp', foot='r').event(17, 'slab', at=(0, .5, .3)).event(33, 'lift').event(46, 'launch', hand='r')
    m.hit(46, 52, 'hand_r', .8, reach=15, damage=48, push=7.).window('armor', 14, 46).cancel(53, 62).cost(24, 3.5)
    return m.guard(62, travel=T)


def equip():
    """Drags rock up with wide arms, claps the fists together so that it binds round them, grinds it tight, and tears them apart."""
    m = earth('Stone_Gauntlets_Equip', 38, 'Stone gauntlets', drag=5)
    m.touch = True
    m.step('L', 2, 8, (.36, .14, 20), lift=.06, heel=10)
    gather(m, 2.8, (.36, .33, .02), -5, 5)
    key(m, 6.7, weight=.5, sink=.31, pelvis=(-15, 15, 0), chest=(-16, 31, 0), look=(0, 3, 1.), both=(.50, .14, -.40), pose=DIG, grip='claw', elbow=44)
    key(m, 9.8, sink=.08, pelvis=(-16, -5, 0), chest=(-20, -13, 0), look=(0, 4, 1.6), both=(.74, .04, .06), pose=((.35, .9, .2), (-.9, .3, .1)), grip='fist', elbow=86)
    key(m, 12.2, both=(.48, .34, .0), pose=((-.3, .9, .1), (-.4, -.1, -.85)), pitch=0)
    strike(m, 14.4, 1.4, jolt=1.5, sink=.31, pelvis=(-14, 9, 0), chest=(-18, 20, 0), both=(.150, .36, -.06), pose=MEET, grip='fist', elbow=86, late=0)
    m.stop(13, 'sink', 'pelvis').k(17.5, sink=.33)
    key(m, 22, sink=.33, chest=(-18, 23, 0), both=(.150, .34, -.10), pose=MEET, grip='fist', elbow=82, late=0)
    tremble(m, 15, 23, 1.5)
    strike(m, 26.5, 1.6, jolt=.9, weight=.5, sink=.24, pelvis=(-16, 2, 0), chest=(-20, 2, 0), both=(.42, .20, -.20), pose=CHAMBER, grip='fist', elbow=52)
    key(m, 29, sink=.19, pelvis=(-17, -2, 0), chest=(-21, -6, 0), both=(.46, .15, -.18), pose=CHAMBER, grip='fist', elbow=58)      # the chest opens, a deep breath
    key(m, 32, sink=.13, pelvis=(-18, 3, 0), chest=(-23, 7, 0), both=(.40, .24, -.21), pose=CHAMBER, grip='fist')
    m.step('L', 29, 35, m.home('L'), lift=.05, heel=12)
    m.event(7, 'rise', at=(0, .3, 0)).event(14, 'gloves').event(14, 'clash').cancel(28, 38).combo('Stone_Gauntlets_Uppercut', 26, 38).cost(12, 2)
    return m.guard(38)


def uppercut():
    """Sinks under the blow on a hard step, then legs, hips and shoulder throw the right fist up and out: the boulder leaves with it."""
    m = earth('Stone_Gauntlets_Uppercut', 36, 'Gauntlet uppercut', drag=5)
    T = .24
    m.step('L', 2, 8, (.22, .46, -2), lift=.07, heel=-10, stamp=True)
    key(m, 3.4, weight=.22, sink=.0, pelvis=(-24, -2, -1), chest=(-34, -5, -4), handL=(.36, .36, .06), handR=(-.24, .30, .0), grip='fist', poseL='fist')
    key(m, 9.3, weight=.34, sink=.40, pelvis=(-48, 12, -6), chest=(-74, 26, -18), handL=(.20, .40, .04), handR=(-.33, -.02, -.44),
        poseR=((0, .75, -.65), (-.2, .65, .75)), poseL='fist', elbowR=20)
    strike(m, 14, 2, jolt=1.1, stop=False, weight=.90, lean=(0, .04), sink=.12, pelvis=(16, 0, 3), chest=(32, -2, 8), handR=(-.13, .52, .14), handL=(.29, .0, -.22),
           poseR=RISE, poseL=CHAMBER, elbowR=30, heelR=34, shrugR=6)
    strike(m, 16.8, 1, hold=2.5, snap=.4, sink=.05, pelvis=(22, -5, 3), chest=(42, -10, 10), handR=(-.10, .44, .32), handL=(.29, .0, -.23), poseR=RISE, heelR=40, shrugR=8)
    key(m, 20.4, sink=.09, heelR=34, handR=(-.11, .42, .27), poseR=RISE, chest=(36, -5, 8))
    key(m, 25.4, weight=.66, sink=.22, pelvis=(-4, 8, 0), chest=(-8, 14, 0), handR=(-.31, .12, -.22), handL=(.29, .32, -.04), shrugR=0, poseR=CHAMBER, poseL='fist')
    m.step('R', 22, 29, m.home('R', (0, T)), lift=.05).step('L', 28, 33, m.home('L', (0, T)), lift=.025, heel=6)
    m.k(24, heelR=0)
    m.impact(14, 0, .4, 5, hands='R')
    m.event(14, 'uppercut', hand='r').event(14, 'launch', hand='r').hit(12, 18, 'hand_r', .42, reach=10., damage=18, push=2.).cancel(20, 36)
    return m.combo('Stone_Gauntlets_Hook', 16, 30).cost(10, .4).guard(36, travel=T)


def hook():
    """Stamps wide, coils to the left, and the hips throw a flat left hook through the front: the boulder flies off the fist."""
    m = earth('Stone_Gauntlets_Hook', 34, 'Gauntlet hook', drag=5)
    m.step('L', 1, 6, (.34, .28, 14), lift=.08, heel=-6, stamp=True)
    key(m, 2.8, weight=.25, sink=.02, pelvis=(-26, -1, -2), chest=(-37, -2, -5), handL=(.36, .38, .02), handR=(-.20, .30, -.06), grip='fist')
    key(m, 7.2, weight=.84, sink=.31, pelvis=(8, 8, 5), chest=(40, 15, 12), handL=(.52, -.04, -.04), handR=(-.16, .30, .02),
        grip='fist', poseL=((.1, .95, .25), (-.75, .1, -.65)), poseR='fist', elbowL=78)
    m.pivot('L', 7, 12, -50)
    strike(m, 11, 2.8, stop=False, weight=.38, sink=.31, pelvis=(-50, 7, -3), chest=(-50, 13, -4), handL=(.20, .52, .04), handR=(-.17, .22, .02),
           poseL=((-.80, .60, .05), (-.25, -.35, -.90)), poseR='fist', elbowL=92, heelL=26, shrugL=5)
    strike(m, 14.2, 1.6, hold=3, snap=.2, pelvis=(-60, 6, -3), chest=(-80, 11, -6), handL=(.06, .46, .0), poseL=((-.88, .47, .05), (-.25, -.42, -.87)), heelL=34)
    m.jolt(11.5, 1.2)
    m.impact(11, 0, .3, 5, hands='L')
    key(m, 18, sink=.29, chest=(-76, 11, -4), handL=(.09, .44, -.02), grip='fist', elbowL=84)
    m.step('L', 18, 25, m.home('L'), lift=.04, heel=20)
    key(m, 24.5, weight=.5, heelL=0, sink=.16, pelvis=(-30, 5, 0), chest=(-42, 10, 0), handL=(.33, .12, -.22), handR=(-.17, .33, -.02), poseL=CHAMBER, poseR='fist', grip='fist',
        elbowL=36, shrugL=0)
    m.event(11, 'hook', hand='l').event(11, 'launch', hand='l').hit(10, 15, 'hand_l', .42, reach=10., damage=18, push=2.5).cancel(19, 34)
    return m.combo('Stone_Gauntlets_Double_Hammer', 14, 28).cost(10, .4).guard(34)


def double_hammer():
    """Swings both fists back, leaps, and the whole body falls behind them into the ground."""
    m = earth('Stone_Gauntlets_Double_Hammer', 48, 'Gauntlet double hammer', drag=5)
    T = .40
    gather(m, 3, (.32, .36, .06), 0, 5, grip='fist')
    key(m, 7.7, chest=(-22, 34, 0), pelvis=(-18, 15, 0), both=(.38, -.18, -.38), pose='fist', grip='fist', elbow=30)
    m.leap(13, 22, L=(.34, .54, 14), R=(-.32, .12, -28), crouch=.27, absorb=.46, give=4)
    key(m, 13, chest=(-18, -4, 0), pelvis=(-18, -4, 0), both=(.22, .34, .32), pose=AXE, elbow=50)
    key(m, 17.8, legL=(.10, .14, -.62), legR=(.10, -.20, -.60), chest=(-12, -26, 0), pelvis=(-14, -10, 0), look=(0, 3, 1.3), both=(.13, -.08, .52), pose=AXE,
        elbow=46)
    key(m, 22, chest=(-8, 10, 0), pelvis=(-10, 12, 0), both=(.11, .30, .42), pose=AXE)
    strike(m, 26, 1, jolt=1.7, weight=.55, chest=(-6, 68, 0), pelvis=(-8, 34, 0), look=(0, 2, .3), both=(.10, .30, -.46), pose=((0, .8, -.6), (-1., 0, 0)),
           grip='fist', elbow=30)
    key(m, 31, sink=.44, chest=(-8, 62, 0), both=(.11, .28, -.46), pose=((0, .8, -.6), (-1., 0, 0)), grip='fist')
    draw(m, 37.5, sink=.20, pelvis=(-17, 9, 0), chest=(-22, 17, 0), look=(0, 4 + T, 1.55))
    m.step('R', 32, 39, m.home('R', (0, T)), lift=.05).step('L', 38, 44, m.home('L', (0, T)), lift=.04, heel=8)
    m.event(26, 'hammer', at=(0, .95, 0)).event(36, 'off').hit(24, 28, (0, .95, .4), .7, reach=2.4, damage=34, push=3.5).window('armor', 8, 26).cancel(34, 48)
    return m.cost(18, 1.2).guard(48, travel=T)


def aerial_kick():
    """Coils low, leaps high, turns once round to the left in the air, and the right leg sweeps through level like a scythe."""
    N, T, A, B = 58, .55, 14, 38
    m = earth('Stone_Aerial_Kick', N, 'Aerial crescent kick', drag=10)
    m.step('L', 2, 8, (.10, .30, 26), lift=.06, heel=-6).pivot('R', 5, 13, 10)
    m.air(A, B).free('L', A, B, (.20, T + .10, 372), out=3, into=6).free('R', A - 1, B + 5, m.home('R', (0, T), 360), out=4, into=7)
    m.whirl(A - 1, 33, 360, spot=(.18, .60))
    key(m, 3, sink=.03, pelvis=(-15, 0, 1), chest=(-15, -1, 3), handL=(.42, .33, .02), handR=(-.17, .35, -.06), grip='soft')
    key(m, 8, weight=.62, sink=.36, pelvis=(-46, 16, -3), chest=(-74, 32, -6), look=(0, 4, 1.4), handL=(.10, .40, -.20), handR=(-.46, -.12, -.26), pose='fist', grip='fist',
        elbowL=50, elbowR=50)
    key(m, A, weight=.7, sink=-.06, pelvis=(-10, -4, 0), chest=(4, -8, 4), look=(0, 5, 1.8), handL=(.46, .20, .30), handR=(-.26, .34, .28), pose='fist', elbow=66, heelL=54,
        heelR=54)
    m.k(A, legL=(.03, -.06, -.88), legR=(.05, -.12, -.86), flexL=45, flexR=45)
    key(m, 20, pelvis=(-14, 2, 0), chest=(-8, 6, 0), handL=(.18, .30, .0), handR=(-.18, .28, -.06), pose='fist', elbow=50)
    m.k(20, legL=(.08, .34, -.48), legR=(.12, .10, -.60), flexL=30, flexR=20)
    m.k(24, legR=(.66, .16, -.32), flexR=10, legL=(.08, .34, -.46))
    key(m, 25.5, pelvis=(-30, -6, 6), chest=(-46, -8, 8), handL=(.30, .36, .06), handR=(-.40, .02, .0), pose='fist', elbow=60)
    m.k(27, legR=(.80, .38, .0), flexR=-6)
    m.k(29.5, legR=(.32, .85, .06), flexR=-10)
    m.k(32, legR=(-.24, .84, -.06), flexR=-6, legL=(.06, .26, -.60))
    key(m, 30, pelvis=(0, -12, 4), chest=(-10, -20, 4), look=(0, 5, 1.6), handL=(.54, .10, .08), handR=(-.50, .02, -.12), pose='fist', elbow=70)
    m.k(35, legR=(-.02, .50, -.56), legL=(.03, .10, -.84), flexL=14)
    key(m, 34, pelvis=(20, -2, 0), chest=(26, 2, 0))
    m.k(B, sink=.05, weight=.9, heelL=20, legR=(.08, .10, -.74)).k(B + 3, heelL=0).k(B + 6, sink=.36)
    m.jolt(B, 1.4)
    key(m, 44, weight=.55, pelvis=(-14, 14, 0), chest=(-18, 30, 0), look=(0, 4 + T, 1.4), handL=(.44, .32, -.22), handR=(-.36, .24, -.24), pose='fist', elbow=50, heelR=0)
    m.step('L', 47, 53, m.home('L', (0, T), 360), lift=.05, heel=12)
    key(m, 52, sink=.135, pelvis=(-18, 4, 0), chest=(-24, 9, 0), grip='soft', pose='guard')
    m.event(A, 'leap').event(29, 'kick', foot='r').event(B, 'land', foot='l').hit(26, 32, 'foot_r', .5, reach=1.8, damage=30, push=4.)
    return m.window('immune', A + 1, 24).cancel(47, N).cost(20, 2.5).guard(N, travel=T)


def earth_block():
    """Digs under a cube of rock, jerks it out of the ground with both arms, braces a foot back for the blow, and kicks the cube away with the heel."""
    m = earth('Earth_Block', 43, 'Earth block')
    m.aliases = ('Bend_S01_EarthBlock_v01',)
    m.touch = True
    m.step('L', 1, 6, m.home('L')[:2] + (16,), lift=.08, heel=6, stamp=True)
    gather(m, 3, (.42, .29, .08), -7, 6, weight=.2)
    key(m, 7.4, weight=.50, sink=.50, pelvis=(-20, 28, 0), chest=(-21, 50, 0), look=(0, 1.8, .4), both=(.22, .22, -.54), pose=DIG, grip='claw', elbow=32)
    key(m, 9.8, both=(.24, .44, -.16), pose=LIFT, pitch=20, elbow=46)
    m.heave(6, 12, .3)
    strike(m, 12, 1.2, jolt=1., weight=.55, sink=.24, pelvis=(-20, -4, 0), chest=(-22, -6, 0), look=(0, 4, 1.6), both=(.25, .36, .24), pose=RISE, grip='fist', elbow=52)
    m.step('R', 13, 19, (-.30, -.34, -46), lift=.07, heel=14, stamp=True)
    key(m, 19, weight=.52, sink=.27, pelvis=(-24, 8, 0), chest=(-28, 14, 0), both=(.21, .40, .10), pose=RISE, grip='fist', elbow=44)
    m.jolt(22, 1.2)
    key(m, 23.4, weight=.96, sink=.17, pelvis=(-34, 0, 0), chest=(-40, -2, 0), both=(.24, .32, .08), pose=RISE)
    m.free('R', 22, 38, m.home('R'), out=4, into=5)
    m.k(26.6, legR=(.06, .42, -.30), flexR=-10, kneeR=8, sink=.08)
    key(m, 26.6, pelvis=(-14, -4, 2), chest=(-26, 2, 3), handL=(.28, .34, .06), handR=(-.26, .28, -.02), pose='fist', elbow=44)
    m.k(29.8, legR=(.20, .84, -.20), flexR=-16, kneeR=4).k(31.4, legR=(.20, .83, -.23), flexR=-14)
    strike(m, 30, 1.2, jolt=1., weight=1., sink=.12, pelvis=(12, -16, 3), chest=(4, -18, 4), look=(0, 5, 1.4), handL=(.36, .26, -.02), handR=(-.42, -.02, -.22),
           poseL='fist', poseR=CHAMBER, grip='fist', elbow=44)
    key(m, 32, sink=.10, pelvis=(17, -18, 3), chest=(12, -21, 5), handL=(.38, .22, .0), handR=(-.44, -.05, -.20))      # the hips ride on behind the heel
    m.k(34.4, legR=(.08, .34, -.52), flexR=0)
    key(m, 35.5, sink=.15, pelvis=(-14, 4, 0), chest=(-18, 13, 0), handL=(.38, .32, -.08), handR=(-.30, .20, -.18), grip='fist')
    m.k(38, weight=.72, sink=.13, legR=(.06, -.08, -.80)).pivot('L', 37, 42, m.home('L')[2])
    key(m, 39.6, weight=.55, sink=.11, grip='soft', pose='guard')
    m.event(12, 'block', at=(0, .95, 0)).event(22, 'impact', at=(0, .95, 1.1)).event(30, 'push', at=(0, .95, 0)).event(30, 'kick', foot='r').event(36, 'off')
    m.window('block', 12, 30).hit(30, 34, 'foot_r', .55, reach=11, damage=16, push=4.).cancel(35, 43).combo('Earth_Pillar_Launch', 31, 42).cost(12, 2)
    return m.guard(43)


def twin_fist():
    """Drops into a wide, low horse stance and slams both fists into the ground; a second, heavier slam drives the row of spikes on."""
    m = earth('Stone_Mountain_Spikes_Twin_Fist', 50, 'Mountain spikes, twin fist', drag=5)
    m.aliases = ('Bend_S02_MountainSpikes_v01',)
    m.step('L', 1, 7, (.44, .06, 38), lift=.10, heel=10, stamp=True).step('R', 6, 12, (-.44, .02, -38), lift=.16, heel=10, stamp=True)
    key(m, 4.4, both=(.42, .28, -.22), pose='fist', grip='fist', elbow=50, weight=.12, sink=.12, pelvis=(-15, 8, -2), chest=(-19, 17, -4))
    m.k(8.5, weight=.86, sink=.13)
    key(m, 11.5, weight=.5, sink=.20, pelvis=(-6, -8, 0), chest=(-8, -20, 0), look=(0, 3, 1.2), both=(.20, -.04, .48), pose=AXE, grip='fist', elbow=56)
    drop(m, 12.5, 17.4, .56, .20, .03)
    key(m, 14.6, both=(.20, .30, .42), pose=AXE, pitch=14)
    key(m, 16.2, both=(.20, .50, .02), pose=((-.1, .7, -.6), (-1., .1, 0)), pitch=52, elbow=40)
    strike(m, 17.8, 1, jolt=1.9, pelvis=(-3, 46, 0), chest=(-4, 92, 0), look=(0, 3.6, .5), both=(.21, .22, -.54), pose=DOWN, elbow=34)
    planted(m, 18, 21, .52, .21, up=.170, out=3)
    key(m, 21, sink=.58, pelvis=(-3, 46, 0), chest=(-4, 90, 0))
    key(m, 25, sink=.36, pelvis=(-4, 20, 0), chest=(-6, 34, 0), look=(0, 3, 1.), both=(.26, .22, .36), pose=((-.15, .3, .9), (-.95, .1, -.1)), elbow=62)
    key(m, 22.4, both=(.32, .50, -.12), pose=((-.1, .9, -.3), (-1., .1, 0)), pitch=62, elbow=60)
    strike(m, 28.8, 1, jolt=1.9, sink=.60, pelvis=(-3, 46, 0), chest=(-4, 92, 0), look=(0, 4, .5), both=(.22, .22, -.54), pose=DOWN, elbow=36)
    m.stop(28.3, 'chest').stop(27.8, 'sink', 'pelvis')
    planted(m, 29, 35, .54, .23, up=.170)
    key(m, 31.5, sink=.60, pelvis=(-3, 46, 0), chest=(-4, 91, 0))
    key(m, 35, sink=.58, pelvis=(-3, 44, 0), chest=(-4, 88, 0), both=(.22, .22, -.54), pose=DOWN, grip='fist', elbow=46)
    tremble(m, 29, 37, 1.6)
    key(m, 40.5, weight=.5, sink=.27, pelvis=(-10, 3, 0), chest=(-12, 0, 0), look=(0, 4, 1.6), both=(.37, .08, -.22), pose=CHAMBER, grip='fist', elbow=44)
    m.step('L', 38, 44, m.home('L'), lift=.05, heel=12).step('R', 43, 48, m.home('R'), lift=.05, heel=12)
    key(m, 45, sink=.08, chest=(-22, 8, 0), pelvis=(-16, 3, 0), grip='soft', both=(.38, .34, -.16), pose='guard', elbow=36)
    m.event(18, 'spikes', at=(0, 1.6, 0)).event(29, 'wave2', at=(0, 2.6, 0)).event(40, 'off')
    for i in range(3):                                            # the row runs away from him, one spike after the other
        m.event(18 + 3 * i, 'spike', at=(0, 1.2 + .7 * i, 0)).event(29 + 2 * i, 'spike', at=(0, 3.3 + .9 * i, 0))
    m.hit(18, 22, (0, 1.6, .7), .52, reach=9, damage=22, push=3.).hit(29, 33, (0, 2.6, .7), .52, reach=9, damage=22, push=4.)
    return m.window('armor', 10, 38).cancel(41, 50).combo('Stone_Mountain_Spikes_Line', 30, 48).cost(26, 4).guard(50)


def spikes_line():
    """Winds up to the right, spins once round on the front foot and drives the heel into the ground; the hand cuts the line."""
    m = earth('Stone_Mountain_Spikes_Line', 48, 'Mountain spikes, line')
    key(m, 2.4, sink=.03, pelvis=(-14, 1, 1), chest=(-16, 3, 3), handL=(.42, .33, -.04), handR=(-.14, .37, -.12), elbow=40)
    key(m, 5.4, weight=.35, sink=.21, pelvis=(-48, 9, -3), chest=(-76, 13, -6), handL=(.02, .46, -.10), handR=(-.46, .10, -.06), poseL='blade', poseR='balance',
        grip='spear', elbowL=60, elbowR=70)
    m.step('L', 2, 8, (.08, .26, 24), lift=.05, heel=8).pivot('L', 7, 21, 334)
    m.whirl(7, 21, 360, spot=(.18, .66))
    m.step('R', 8, 21, (-.06, .84, 356), lift=.36, heel=-24, around=360, tuck=.26)
    key(m, 13, weight=.98, sink=.10, pelvis=(-10, 2, 4), chest=(0, 4, 4), handL=(.18, .30, .02), handR=(-.16, .30, .06), pose='blade', elbow=60, look=(0, 5, 1.2))
    key(m, 17.5, handR=(-.30, .10, .46), poseR=AXE, handL=(.34, .26, .0), elbowR=60, chest=(-26, 0, 4), pelvis=(-14, -4, 2))
    strike(m, 21.6, 1, jolt=1.5, weight=.55, sink=.42, pelvis=(24, 22, 4), chest=(40, 52, 6), look=(0, 5, .4), handR=(-.06, .50, -.26), handL=(.46, -.22, .04),
           poseR=((0, .85, -.5), (1., 0, 0)), poseL=((.8, -.5, .3), (.1, -.2, -1.)), elbowR=36, elbowL=60)
    m.k(20, heelR=-26).k(24, heelR=-20).k(28, heelR=0)
    key(m, 24, sink=.45, pelvis=(28, 24, 4), chest=(47, 56, 7), handR=(-.04, .51, -.27), handL=(.47, -.26, .06), poseR=((0, .85, -.5), (1., 0, 0)))
    key(m, 28, sink=.39, pelvis=(20, 18, 3), chest=(34, 43, 5), handR=(-.07, .49, -.24), poseR=((0, .85, -.5), (1., 0, 0)))
    m.step('R', 29, 37, m.home('R', turn=360), lift=.08, heel=16).step('L', 37, 43, m.home('L', turn=360), lift=.04, heel=8)
    key(m, 37, sink=.10, pelvis=(-14, 6, 0), chest=(-18, 14, 0), handR=(-.24, .36, -.16), handL=(.42, .26, -.14), pose='guard', grip='soft', elbow=36)
    m.event(21, 'spikes', foot='r').hit(21, 30, (0, 1.2, .6), .6, reach=10, damage=26, push=3.5).cancel(32, 48).cost(22, 3)
    return m.guard(48)


# The slab of the ride: its top is .35 m up, he stands on it sideways, the left foot in front.
SLAB = .35
DECK = (.07, .40, -38), (-.09, -.40, -82)
SURF = dict(root=(0, 0, SLAB, 0, 0, 0), feet=DECK, weight=.50, sink=.47, pelvis=(-66, 19, 0), chest=(-50, 33, 2), look=(0, 5, 1.1), handL=(.60, .20, -.07),
            handR=(-.52, -.04, .04), elbowL=74, elbowR=84, poseL='balance', poseR='balance')


def ride(name, frames, title, **kw):
    """A clip on the slab. Everything is seen from the slab, and `root` is where the slab is."""
    m = earth(name, frames, title, drag=14, **kw)
    m.platform = True
    return m


def bump(u):
    """The ground that rushes by under the slab: one wave that starts and ends at rest."""
    return np.sin(2 * np.pi * u) * (1 - np.cos(2 * np.pi * u)) * .77


def surf():
    """Glides side on in a low skateboarder's crouch: the knees soak up the ground, the arms keep him over the slab, the eyes stay ahead."""
    m = ride('Stone_Ride_Surf', 49, 'Stone ride, surfing', loop=True, start=SURF)
    m.k(1, gripL='balance', gripR='balance').k(49, gripL='balance', gripR='balance')
    m.wave('root', (.04, 0, 0, 0, 0, 6), 1, 0, bump).wave('root', (0, 0, .025, 0, 3, 0), 3, 0, bump)
    key(m, 13, weight=.60, sink=.53, pelvis=(-60, 23, -5), chest=(-40, 42, -7), handL=(.55, .30, -.10), handR=(-.55, .08, .16))
    key(m, 25, weight=.46, sink=.44, pelvis=(-68, 16, 2), chest=(-58, 28, 4), handL=(.58, .10, .12), handR=(-.50, .02, -.06), poseR=((.9, .35, .30), (.0, .25, -.95)))
    key(m, 37, weight=.40, sink=.50, pelvis=(-62, 21, 7), chest=(-46, 35, 11), handL=(.62, .16, .06), handR=(-.54, -.02, -.02), poseR='balance')
    # the slab rises and the knees take it, the hips lean into the carve, and the shoulders answer late: the weight is his, not the slab's
    m.wave('sink', .030, 3, -.04, bump).wave('lean', (.045, 0), 1, -.05, bump).wave('pelvis', (3, 0, 3), 1, -.06, bump).wave('chest', (-5, 0, -4), 1, -.12, bump)
    m.wave('chest', (0, 2.2, 0), 3, -.09, bump).wave('handL', (0, .006, .022), 3, -.12, bump).wave('handR', (0, .006, .022), 3, -.16, bump)
    return m.wave('sink', .012, 4, .1).wave('handL', (0, .015, .035), 2, .2).wave('handR', (0, .02, .04), 2, .55)


def mount():
    """A stamp breaks the slab loose in front of him; he sinks, leaps up onto it and lands side on, deep in the knees like a skateboarder."""
    N, T, A, B = 33, .60, 15, 26
    m = earth('Stone_Ride_Mount', N, 'Stone ride, mount', drag=14)
    feet = arrive(m, N, 'Stone_Ride_Surf', 1, at=(0, T))
    m.auto_root = False
    on = lambda f: SLAB * (f > (A + B) / 2)                       # from the middle of the leap on, the feet belong to the slab
    m.add('footL', lambda f: (0, 0, on(f), 0, 0, 0)).add('footR', lambda f: (0, 0, on(f), 0, 0, 0))
    m.add('sink', lambda f: -SLAB * ease((f - B + 6) / 6))
    m.k(1, root=(0, 0, 0, 0, 0, 0)).k(A, root=(0, 0, 0, 0, 0, 0)).k(A + 6, root=(0, T * .55, .20, 0, 0, 0)).k(B, root=(0, T, SLAB, 0, 0, 0)).k(N, root=(0, T, SLAB, 0, 0, 0))
    m.step('L', 2, 9, (.21, .24, -6), lift=.36, heel=22, stamp=True)
    key(m, 2.8, weight=.10, sink=.06, pelvis=(-23, 8, -1), chest=(-32, 16, -3), both=(.36, .31, -.22), elbow=36, grip='fist')
    m.k(9, sink=.14)
    key(m, 6, sink=.06, pelvis=(-22, -2, -4), chest=(-26, -6, -4), both=(.44, .20, .16), pose=AXE, grip='fist', elbow=68)
    m.jolt(9, 1.)
    m.leap(A, B, L=feet['L'], R=feet['R'], dip=3, crouch=.40, up=-.05, land=.12, absorb=.52, give=4, into=4)
    key(m, 11.5, weight=.55, pelvis=(-26, 20, 0), chest=(-30, 40, 0), look=(0, 3, .9), both=(.40, -.06, -.40), pose='press', grip='splay', elbow=40)
    key(m, 15.5, pelvis=(-34, 0, 0), chest=(-32, 2, 0), look=(0, 5, 1.4), both=(.40, .32, .26), pose='balance', elbow=66)
    m.k(A + 1, legL=(.12, .10, -.80), legR=(.12, -.10, -.78)).k(20.5, legL=(.18, .24, -.54), legR=(.20, .02, -.52), flexL=8, flexR=12).k(B, legL=(.16, .16, -.66), legR=(.18, -.10, -.66))
    key(m, 21, pelvis=(-56, 6, 0), chest=(-46, 12, 2), handL=(.56, .20, .16), handR=(-.54, .04, .20), pose='balance', grip='balance', elbow=80)
    key(m, 29.5, weight=.5, chest=(-50, 34, 2), pelvis=(-66, 20, 0), handL=(.56, .26, -.16), handR=(-.52, .06, -.10))
    m.jolt(B, .8)
    m.event(9, 'stomp', foot='l').event(11, 'ride', at=(0, T, 0)).event(28, 'go', at=(0, T, 0)).hit(9, 12, (0, .6, .2), .8, damage=8, push=1.5)
    return m.cancel(32, 33).cost(12, 2)


def lean(name, title, side, grips, **pose):
    """Holds a deep carve for as long as the ride turns: a loop as long as the surfing one and on the same bumps, so that the game can go
    over from one to the other on any beat. side: 1 = left, over the heels; -1 = right, over the toes."""
    m = ride(name, 49, title, loop=True, start={**SURF, **pose, 'root': (.16 * side, .03, SLAB, 0, 0, 23 * side), 'lean': (.25 * side, 0)})
    m.blend = .3
    for f in (1, 49):
        m.k(f, gripL=grips[0], gripR=grips[1])
    m.wave('root', (.03 * side, 0, 0, 0, 0, 3.5 * side), 1, 0, bump).wave('root', (0, 0, .025, 0, 3, 0), 3, 0, bump)
    m.wave('lean', (.035 * side, 0), 1, -.04, bump).wave('sink', .034, 3, -.04, bump).wave('sink', .025, 1, .0, bump).wave('weight', .13, 1, .1)
    m.wave('chest', (6, 4, 4 * side), 1, -.10).wave('pelvis', (3.5, 2, 1.5 * side), 1, -.02).wave('chest', (0, 2.4, 0), 3, -.06, bump)
    return m.wave('handL', (.012, .02, .030), 1, .15).wave('handR', (.012, .02, .030), 1, .55).wave('handL', (0, .006, .018), 3, -.10, bump).wave('handR', (0, .006, .018), 3, -.14, bump)


def lean_left():
    return lean('Stone_Ride_Lean_Left', 'Stone ride, carving left', 1, ('splay', 'balance'), sink=.52, weight=.55, pelvis=(-60, 9, 10), chest=(-23, 16, 14),
                look=(2.4, 4.2, .85), handL=(.50, .11, -.37), handR=(-.45, .26, .29), poseL='press', poseR='wide', elbowL=60, elbowR=80)


def lean_right():
    return lean('Stone_Ride_Lean_Right', 'Stone ride, carving right', -1, ('balance', 'splay'), sink=.52, weight=.45, pelvis=(-72, 30, -4), chest=(-85, 43, -6),
                look=(-2.6, 3.8, .75), handL=(.41, .33, .23), handR=(-.40, .22, -.45), poseL='wide', poseR='press', elbowL=80, elbowR=56)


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
    m.leap(A, B, L=m.home('L', (0, T), 360), R=m.home('R', (0, T), 360), crouch=.56, absorb=.36, give=5, dip=7, into=4)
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
    key(m, 41, weight=.56, sink=.13, pelvis=(-19, 6, 0), chest=(-25, 12, 0), handL=(.38, .24, -.27), handR=(-.31, .22, -.28), pose='press', elbow=40)      # he stays in his knees until the arms are up
    m.event(A, 'leap').event(B, 'land', at=(0, T, 0)).window('immune', A, B - 4).hit(B, B + 2, (0, T, .3), 1.1, damage=10, push=2.).cancel(B + 5, N)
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
    # foot, hips and hands fall together, so that all of him stands behind the heel when it hits; the knees take the rest
    m.k(18, heelL=0).k(14.6, sink=.0).k(16.4, sink=.09).k(18, sink=.23).k(20.4, sink=.43)
    strike(m, 18.4, 1.2, jolt=2., hold=4, weight=.52, pelvis=(-8, 14, 0), chest=(-8, 30, 0), look=(0, 3, .9), both=(.46, .22, -.34), pose=((.45, .85, .15), (0, .1, -1.)),
           grip='splay', elbow=62)
    key(m, 23.4, sink=.38, chest=(-8, 22, 0), both=(.44, .24, -.24), pose=((.45, .85, .25), (0, .2, -1.)))
    key(m, 26, sink=.45, chest=(-8, 36, 0), pelvis=(-8, 18, 0), both=(.48, .22, -.40), pose=((.45, .85, .10), (0, .1, -1.)))
    m.jolt(26, .8)
    m.step('L', 31, 37, m.home('L'), lift=.05, heel=12).step('R', 35, 42, m.home('R'), lift=.05, heel=14)
    draw(m, 35.5, sink=.22, pelvis=(-13, 7, 0), chest=(-17, 13, 0))
    m.event(18, 'stomp', foot='r').event(26, 'aftershock', at=(0, 0, 0)).hit(18, 23, (0, .1, .2), 3., damage=30, push=4., label='ring')
    return m.window('armor', 8, 20).cancel(30, 46).cost(26, 5).guard(46)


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
    m.heave(12, 24, 1.8)
    key(m, 22, weight=.12, sink=.24, pelvis=(-56, 10, 0), chest=(-84, 14, -8), look=(0, 4, 1.4), handL=(.16, .40, -.22), handR=(-.30, .30, -.24), pose=((-.35, .92, -.1), (-.7, .1, .7)),
        elbow=50)
    m.pivot('L', 23, 36, 372).whirl(23, 36, 360, spot=(.16, .66))
    m.step('L', 17, 22, (.10, .22, 12), lift=.05, heel=8).step('R', 25, 36, (-.30, .10, 322), lift=.12, heel=14, around=360, tuck=.30)
    key(m, 28, weight=.9, sink=.18, pelvis=(-30, 0, 0), chest=(-44, -4, 4), handL=(.20, .50, -.12), handR=(-.24, .48, -.14), pose=((-.35, .92, .05), (-.8, .1, .5)), elbow=60)
    key(m, 35, weight=.40, sink=.22, pelvis=(-54, 2, -4), chest=(-78, -4, -12), handL=(.14, .38, .20), handR=(-.30, .12, .12), poseL=((-.3, .6, .7), (-.6, .4, -.5)), poseR=RACK, elbowL=70,
        elbowR=50)
    key(m, 39.5, weight=.14, sink=.32, pelvis=(-62, 6, -6), chest=(-92, 2, -16), look=(0, 5, 1.6), handL=(.10, .44, .22), handR=(-.32, .04, .08), poseR=RACK, gripL='splay')
    m.step('L', 38, 44, (.20, .74, 358), lift=.10, heel=-12).pivot('R', 40, 46, 350)
    strike(m, 46, 2.4, jolt=1.1, hold=2.5, snap=.8, weight=.88, lean=(0, .03), sink=.22, pelvis=(14, 0, 4), chest=(38, 4, 10), look=(0, 6, 1.5), handR=(-.14, .52, .17), handL=(.32, -.06, -.16), elbowR=60,
           elbowL=34, poseR=((-.05, .35, .94), (.0, .95, -.25)), poseL=CHAMBER, gripR='splay', gripL='fist', heelR=44)
    key(m, 50, weight=.80, sink=.27, pelvis=(20, 8, 2), chest=(48, 18, 4), handR=(-.06, .52, .0), handL=(.34, -.06, -.12), poseR='push', heelR=36)
    m.step('R', 50, 57, m.home('R', (0, T), 360), lift=.06, heel=24).step('L', 55, 60, m.home('L', (0, T), 360), lift=.03, heel=6)
    key(m, 55.5, sink=.15, heelR=0, chest=(-14, 11, 0), pelvis=(-13, 6, 0), pose='guard', grip='soft', handL=(.36, .24, -.18), handR=(-.27, .24, -.22))
    m.event(12, 'rise', at=(-.6, .1, .2)).event(24, 'swing').event(46, 'launch', hand='r')
    m.hit(26, 36, (0, 0, 1.), 1.3, damage=12, push=3., label='swing').hit(46, 52, 'hand_r', .7, reach=16, damage=40, push=6.)
    return m.window('armor', 14, 46).cancel(52, 62).cost(26, 5).guard(62, travel=T)


def ground_fissure():
    """Both hands go up like an axe, the body drops into a long lunge and one palm splits the ground."""
    m = earth('Earth_Ground_Fissure', 50, 'Ground fissure', drag=6)
    m.touch = True
    m.step('L', 3, 13, (.20, .78, 4), lift=.26, heel=-14).pivot('R', 7, 14, -16)
    m.k(5, aim=(-.03, .02, 0)).k(12, aim=(.0, .22, 250)).k(19, aim=(.06, .44, 500)).k(31, aim=(.05, .42, 500)).k(39, aim=(.0, .06, 0))
    m.k(5, sink=.02).k(9, sink=.11).k(13, sink=.28).k(16, sink=.42).k(18.5, sink=.50).k(21, sink=.515)
    key(m, 5, handL=(.24, .40, -.16), handR=(-.16, .40, -.20), pose='blade', grip='spear', weight=.1, elbow=44)
    key(m, 10.5, pelvis=(-12, -12, 0), chest=(-14, -30, 0), look=(0, 3, 1.2), both=(.055, -.08, .50), pose=((-.05, -.35, .95), (-1., .1, .0)), grip='spear', elbow=52)
    key(m, 14.6, both=(.055, .20, .48), pose=((-.05, .2, 1.), (-1., .1, .0)), chest=(-14, 10, 0), elbow=46)
    key(m, 17, handR=(-.08, .50, .10), poseR=((0, .9, .2), (-1., 0, 0)), pitch=52)
    key(m, 16, handL=(.34, .32, .44), elbowL=64, pitch=36)         # the free hand flies out to the side and back, as a counterweight
    key(m, 17.8, handL=(.57, .12, .30), poseL='wide', elbowL=80, pitch=66)
    strike(m, 19.6, 1, jolt=1.8, weight=.68, pelvis=(2, 54, 0), chest=(22, 95, -8), look=(0, 5, .5), handR=(-.12, .40, -.50), handL=(.56, -.06, .14), poseR=((0, 1., -.1), (0, -.1, -1.)),
           poseL=((.75, -.45, .45), (.2, -.3, -.9)), gripR='splay', gripL='claw', elbowR=40, elbowL=30, heelR=62)
    m.hold('R', 20, 27, (-.10, 1.05, .093), (.05, 1, 0), (0, 0, -1), 3, 5)
    key(m, 28, sink=.49, pelvis=(2, 53, 0), chest=(20, 93, -8), handL=(.52, -.06, .20))
    tremble(m, 20, 31, .8)
    key(m, 37.5, weight=.35, sink=.27, pelvis=(-12, 9, 0), chest=(-15, 15, 0), handR=(-.32, .14, -.24), handL=(.40, .20, -.14), poseR=CHAMBER, poseL='guard', gripR='fist', gripL='soft', elbow=40, heelR=24,
        look=(0, 4, 1.5))
    m.step('L', 36, 44, m.home('L'), lift=.07, heel=14).pivot('R', 36, 44, -34)
    m.k(44, heelR=0, sink=.05)
    m.event(20, 'fissure', hand='r').hit(20, 34, (0, 1.4, .2), .6, reach=12, damage=28, push=2.5).window('armor', 10, 22).cancel(35, 50)
    return m.cost(22, 3.5).guard(50)


def pillar_launch():
    """Stamps through, digs the shoulder under it, and legs, back and both arms drive a pillar straight up."""
    m = earth('Earth_Pillar_Launch', 50, 'Pillar launch')
    m.step('R', 2, 10, (-.24, .40, -12), lift=.36, heel=-14, stamp=True)
    key(m, 5.5, weight=.95, sink=.04, pelvis=(-6, -2, 4), chest=(-2, -4, 8), handL=(.44, .22, .06), handR=(-.40, .20, .18), grip='fist', pose='fist', elbow=60)
    m.jolt(10, 1.)
    key(m, 14, weight=.40, sink=.50, pelvis=(14, 34, -6), chest=(30, 60, -14), look=(0, 2, .5), handR=(-.14, .28, -.52), handL=(.26, .30, -.34), poseR=DIG, poseL=DIG, grip='scoop', elbowR=22,
        elbowL=40)
    key(m, 16.5, sink=.48, chest=(28, 55, -14), handR=(-.14, .30, -.50), handL=(.26, .30, -.34), poseR=DIG, poseL=DIG)
    key(m, 19, handR=(-.16, .46, -.10), handL=(.30, .42, -.10), pose=LIFT, pitch=24, elbow=44)
    m.heave(14, 22.5, .7)
    strike(m, 21.6, 1.8, jolt=.5, hold=4, snap=0, weight=.34, sink=.0, pelvis=(10, -5, 4), chest=(26, -10, 10), look=(0, 3, 2.3), handR=(-.17, .22, .52), handL=(.30, .36, .26),
           poseR=((.05, -.45, .9), (0, .9, .45)), poseL=((-.1, .3, .95), (-.2, .5, .8)), grip='splay', elbowR=44, elbowL=60, heelL=34, heelR=22, shrugR=12)
    key(m, 28, sink=.01, chest=(24, -12, 9), handR=(-.17, .22, .51), handL=(.30, .36, .24), heelL=28, heelR=12)
    tremble(m, 21, 29, 1.)
    key(m, 34, weight=.6, sink=.17, pelvis=(-4, 6, 0), chest=(-6, 11, 0), look=(0, 4, 1.6), handR=(-.36, .30, -.02), handL=(.42, .28, -.10), pose='press', grip='soft', heelL=0, heelR=0, shrugR=0,
        elbow=48)
    draw(m, 39.5, sink=.19)
    m.step('R', 32, 40, m.home('R'), lift=.07, heel=14)
    m.event(10, 'stomp', foot='r').event(20, 'pillar', at=(0, 1.7, 0)).hit(19, 25, (0, 1.7, 1.), .75, damage=30, push=2., label='launch').window('armor', 10, 22)
    return m.cancel(33, 50).cost(24, 4).guard(50)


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
    draw(m, 37.5, sink=.18, pelvis=(-17, 7, 0), chest=(-22, 12, 0), look=(0, 4 + T, 1.55))
    m.event(9, 'shield', at=(0, 1.2, 0)).event(18, 'ram', foot='r').event(27, 'push', at=(0, 1.9, 0)).window('block', 9, 27)
    m.hit(10, 20, (0, 1.2, 1.1), .7, damage=8, push=1.5, label='ram').hit(27, 31, (0, 2., 1.1), .8, reach=5, damage=24, push=6.).cancel(33, 46)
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
    m.heave(17, 34, 2.8)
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
        m.hold(s, 79, 85, (.21 * sg, 1.56 - .04 * (s == 'R'), .094), (.15 * sg, 1, 0), (0, 0, -1), 3, 4)
    key(m, 85, sink=.54, chest=(-8, 80, 0), pelvis=(-8, 38, 0), both=(.22, .34, -.50), pose=((.1, 1., -.1), (0, -.1, -1.)))
    m.step('L', 84, 92, m.home('L', (0, T), 360), lift=.05, heel=12).step('R', 82, 89, m.home('R', (0, T), 360), lift=.05, heel=20)
    key(m, 91, sink=.10, heelR=0, chest=(-24, 14, 0), pelvis=(-18, 6, 0), look=(0, 4 + T, 1.6), both=(.36, .34, -.24), pose='guard', grip='soft', elbow=34)
    m.event(14, 'stomp', foot='r').event(18, 'rise', at=(0, .6, 0)).event(40, 'gather').event(A, 'leap').event(78, 'slam', at=(0, 1.7, 0))
    m.hit(14, 18, (0, .1, .2), 2., damage=10, push=2., label='ring').hit(78, 84, (0, 1.9, .3), 3.2, damage=60, push=8., label='slam')
    return m.window('armor', 10, 80).cancel(88, 96).cost(40, 12).guard(96, travel=T)


CLIPS = dict(
    Earth_Splitstone=splitstone, Earth_Stone_Wall=stone_wall, Earth_Slab_Shot_Quick=slab_quick, Earth_Slab_Shot_Charged=slab_charged,
    Stone_Gauntlets_Equip=equip, Stone_Gauntlets_Uppercut=uppercut, Stone_Gauntlets_Hook=hook, Stone_Gauntlets_Double_Hammer=double_hammer,
    Stone_Aerial_Kick=aerial_kick,
    Earth_Block=earth_block, Stone_Mountain_Spikes_Twin_Fist=twin_fist, Stone_Mountain_Spikes_Line=spikes_line,
    Stone_Ride_Surf=surf, Stone_Ride_Mount=mount, Stone_Ride_Lean_Left=lean_left, Stone_Ride_Lean_Right=lean_right, Stone_Ride_Dismount=dismount,
    Earth_Seismic_Stomp=seismic_stomp, Earth_Boulder_Hurl=boulder_hurl, Earth_Ground_Fissure=ground_fissure, Earth_Pillar_Launch=pillar_launch,
    Earth_Rock_Shield_Push=rock_shield_push, Earth_Finisher=finisher)
