"""Air bending: bagua footwork and wushu acrobatics. The palms lead, the body follows like cloth in the wind, nothing ever stops hard."""
import numpy as np

from motion.clip import Clip
from motion.vec import back, turn, unit, ypr
from ws_channels import coast, ease

STAGE = np.array([1., -1, 1])


class Air(Clip):
    """A clip in the style of the air benders: wrists and fingers trail far behind, and the body may spin round more than once."""
    whips = ()

    def __init__(self, *what, **more):
        super().__init__(*what, **more)
        self.flow(drag=26)

    def spiral(self, f0, f1, turns, whips, lag=1.2):
        """`turns` full turns to the left from f0 to f1, the chest `lag` frames behind the hips; keys stay relative to them. In each span of
        `whips` the head lets go of the opponent, whips round and finds him again."""
        for n, late in (('pelvis', 0.), ('chest', lag)):
            self.add(n, lambda f, late=late: (360 * turns * coast((f - f0 - late) / (f1 - f0)), 0, 0))
        self.spot, self.whips = (f0, f1, 360 * turns), whips
        return self

    def sample(self, f):
        c = super().sample(f)
        if self.whips:
            c['spot'][0] = np.sign(self.spot[2]) * 360 * sum(ease((f - a) / (b - a)) for a, b in self.whips)
        return c


def seen(chest, side, place=None, point=None, palm=None):
    """Hand controls from the stage's own axes (lat, fwd, up): the solver wants them the way the chest sees them. place: the wrist from
    the middle between the shoulders; point, palm: where the fingers point and the palm faces."""
    local = lambda v: turn(back(ypr(chest)), np.array(v, float) * STAGE) * STAGE
    out = {}
    if place is not None:
        out['hand' + side] = tuple(local(place))
    if point is not None:
        out['pose' + side] = tuple(tuple(local(v) * (1 if side == 'L' else -1, 1, 1)) for v in (point, palm))
    return out


def arm(side, way, palm, out=1.):
    """A long arm: from the shoulder along `way` (outward, fwd, up in the chest's axes), the hand carries the line on and the palm faces
    `palm` (or palm names a whole hand pose). out: 1 = just straight; an arm that is raised high needs a little more, because the shoulder
    goes up with it."""
    way, sg = unit(way), 1 if side == 'L' else -1
    return {'hand' + side: (sg * (.23 + .57 * out * way[0]), .57 * out * way[1], .57 * out * way[2]),
            'pose' + side: palm if isinstance(palm, str) else (tuple(way), palm)}


def gale_push():
    """A light step back while both arms wheel under, behind and over the rear shoulder; then the whole body pours out through two open palms."""
    m = Air('Air_Gale_Push', 46, 'Gale push')
    T = .45
    m.step('R', 3, 9, (-.25, -.44, -55), lift=.05).step('L', 14, 21, (.185, .15 + T, -4), lift=.08, heel=22)
    m.step('R', 31, 39, m.home('R', (0, T)), lift=.06)
    # gather: the hands fall, sweep under to the rear side and rise behind it, the weight sinks onto the rear leg
    m.k(4, lean=(0, .06)).k(8, lean=(0, .06)).k(11, weight=.1, lean=(0, 0)).k(14, weight=0)
    m.k(5, sink=.06, pelvis=(-16, 5, 0), chest=(-16, 14, 2), handL=(.40, .33, -.32), handR=(-.08, .42, -.34), gripL='water', gripR='water',
        poseL=((0, .86, -.5), (-.55, .3, .78)), poseR=((-.2, .86, -.46), (.5, .3, .8)))
    m.k(9, sink=.15, pelvis=(-38, 5, -3), chest=(-52, 9, -6), handL=(.16, .46, -.33), handR=(-.46, .20, -.40), elbowL=30, elbowR=30)
    m.k(13, sink=.20, pelvis=(-54, 0, -5), chest=(-82, -4, -10), handL=(-.06, .56, .02), handR=(-.76, -.04, .02), heelL=26, elbowL=45, elbowR=50,
        poseL=((-.55, .75, .35), (-.6, -.2, .75)), poseR=((.85, .1, .5), (-.2, .9, .3)))
    m.k(17, sink=.12, pelvis=(-50, -2, -4), chest=(-78, -10, -5), handL=(.06, .40, .46), handR=(-.46, .0, .52), heelR=14, elbowL=60, elbowR=70)
    m.k(21, weight=.12, sink=.19, pelvis=(-34, 5, 0), chest=(-54, 4, 0), handL=(.20, .26, .06), handR=(-.24, .18, .08), heelL=0, elbowL=40, elbowR=50,
        **{k: v for s in 'LR' for k, v in seen((-54, 4, 0), s, point=(0, .1, 1), palm=(0, 1, -.1)).items()})
    # the push: hips, chest, palms
    m.k(25, weight=.85, sink=.27, pelvis=(-2, 12, 0), heelR=30)
    m.k(25.5, chest=(4, 22, 0), handL=(.21, .60, .04), handR=(-.19, .60, .04), poseL='push', poseR='push', gripL='splay', gripR='splay', elbowL=30, elbowR=30)
    m.k(30, weight=.9, sink=.25, pelvis=(4, 10, 0), chest=(8, 16, 0), handL=(.30, .57, .12), handR=(-.27, .58, .10), heelR=44)
    # let go: the palms open outwards, sink, and float back up into the guard
    m.k(34, chest=(4, 10, 0), handL=(.52, .42, .10), handR=(-.44, .44, .04), poseL='wide', poseR='wide', gripL='water', gripR='water')
    m.k(39, sink=.08, pelvis=(-12, 4, 0), chest=(-14, 9, 0), handL=(.50, .28, -.22), handR=(-.36, .28, -.30), poseL='press', poseR='press')
    m.guard(46, travel=T)
    m.event(9, 'gather').event(26, 'gale', at=(0, 1.1, 1.35))
    return m.hit(26, 30, (0, 1.3, 1.3), 1.1, reach=8, damage=14, push=5).cancel(34, 46, 'any').cost(16, 2)


def cyclone_spin():
    """Winds up low, spins once on the ball of the left foot while the arms screw upwards, takes off and spins again in the air."""
    m = Air('Air_Cyclone_Spin', 60, 'Cyclone spin')
    T = .35
    m.spiral(6, 49, 2, whips=((13, 22), (30, 41)))
    m.step('L', 3, 8, (.12, .10, 40), lift=.05, heel=16).pivot('L', 10, 23, 235).free('L', 24, 46, (.175, .15 + T, 720), out=4, into=4)
    m.free('R', 9, 49, (-.30, -.34, 670), out=5, into=5).step('R', 52, 58, m.home('R', (0, T), 720), lift=.05)
    m.air(24, 46, gravity=.72)
    # wind up against the turn, low
    m.k(5, weight=0, sink=.16, pelvis=(-44, 8, -2), chest=(-74, 12, -6), handL=(.03, .50, -.16), poseL=((-.7, .7, -.1), (-.2, -.2, -1)), elbowL=48,
        **arm('R', (.55, -.35, -.75), (.2, -.6, -.7)), gripL='water', gripR='water')
    m.k(9, weight=1, heelL=6)
    # wide and low: the free leg sweeps round behind the arms ...
    m.k(12, sink=.27, heelL=20, pelvis=(-10, 12, 0), chest=(24, 18, 4), **arm('L', (.95, 0, -.15), (0, -.2, -1)), **arm('R', (.85, .3, -.4), (0, .2, -1)),
        legR=(.46, -.20, -.68), kneeR=10, flexR=30)
    m.k(18, sink=.18, pelvis=(0, 8, 0), chest=(22, 6, 6), **arm('L', (.75, .05, .65), (.4, .2, -.8)), **arm('R', (.9, .3, -.2), (0, .3, -1)), legR=(.48, -.10, -.62))
    # ... and everything screws together and up
    m.k(21, sink=.13, heelL=22, legR=(.16, .28, -.60), **arm('L', (.35, .05, .94), (-.5, .8, 0), 1.1), **arm('R', (.75, .5, .3), (-.1, .6, -.8)))
    m.k(24, sink=-.02, heelL=46, pelvis=(0, 0, 0), chest=(16, -4, 2), legR=(.04, .44, -.36), **arm('L', (-.05, 0, 1), (-.8, .5, 0), 1.2), **arm('R', (.1, .6, .8), (-.7, .4, -.5), 1.1))
    m.k(28, tumble=(0, 20, 0), legR=(.02, .24, -.56), legL=(.02, -.20, -.88), flexL=45, **arm('L', (-.22, -.02, 1), (-.8, .5, 0), 1.25), **arm('R', (-.22, .12, 1), (-.8, .5, 0), 1.25))
    # at the top it bursts open
    m.k(32, **arm('L', (.5, 0, .85), (.5, .7, -.4), 1.15), **arm('R', (.55, .05, .8), (.5, .7, -.4), 1.15))
    m.k(36, tumble=(0, 28, 0), chest=(10, 4, 0), legR=(.08, -.24, -.74), legL=(.04, -.46, -.50), **arm('L', (1, 0, .12), (0, .6, -.8)), **arm('R', (1, .05, 0), (0, .5, -.8)),
        gripL='burst', gripR='burst')
    m.k(42, tumble=(0, 8, 0), legL=(.04, .12, -.86), legR=(.24, -.42, -.70), flexL=10, **arm('L', (.95, .15, -.1), (0, .2, -1)), **arm('R', (.95, -.05, .3), (0, .3, -1)),
        gripL='balance', gripR='balance')
    m.k(46, sink=.10, heelL=16)
    m.k(51, weight=.7, sink=.33, heelL=0, pelvis=(-10, 14, 0), chest=(10, 26, 0), tumble=(0, 0, 0), look=(0, 4 + T, 1.4),
        **arm('L', (.7, .55, -.4), (-.1, .1, -1)), **arm('R', (.95, -.2, .15), (0, .3, -1)))
    m.guard(60, travel=T)
    m.event(34, 'cyclone', bone='pelvis')
    return m.hit(34, 50, 'pelvis', 2.2, damage=18, push=3).cancel(52, 60, 'any').cost(26, 4)


def scooter():
    """Sits cross-legged on a ball of spinning air: the hips give with every wobble, the shoulders answer the other way, one hand keeps the
    ball turning and the other arm balances like a tightrope walker's."""
    m = Air('Air_Scooter', 49, 'Air scooter', loop=True)
    m.blend = .25
    m.free('L', None, None).free('R', None, None).float(-99, 999)
    m.k(1, hips=(0, 0, .75), pelvis=(-6, 3, 0), chest=(-10, 16, 0), legL=(-.18, .20, -.15), legR=(-.18, .34, -.13), kneeL=57, kneeR=68, flexL=28, flexR=9,
        **arm('L', (.35, .22, -.93), (.1, .2, -1), .93), **arm('R', (.8, .38, -.12), (.1, .5, -.85), .86), gripL='balance', gripR='balance', elbowL=40, elbowR=30)
    # the ball rolls about under him, once round in a loop; the bob is twice as quick
    m.wave('hips', (.045, 0, 0), 1).wave('hips', (0, .025, 0), 1, .25).wave('hips', (0, 0, .018), 2, .1)
    m.wave('pelvis', (4, 0, 6.5), 1, .02).wave('pelvis', (0, 4, 0), 1, .3).wave('chest', (-4, 0, -7), 1, -.06).wave('chest', (0, 3, 0), 1, .15)
    # one hand stirs, the other rides up and down
    m.wave('handL', (.05, 0, 0), 2).wave('handL', (0, .07, .02), 2, .25).wave('handR', (0, .04, .09), 1, .52).wave('pointR', (0, 0, .3), 1, .37)
    return m.event(1, 'scooter').cancel(1, 49, 'any').cost(0, 0)


def wind_leap():
    """One long step, then a floating split: takes off from the left foot, lands on the right one and runs out into the guard."""
    m = Air('Air_Wind_Leap', 52, 'Wind leap')
    T = 3.
    m.step('L', 3, 9, (.10, .66, 2), lift=.06, heel=-10).free('L', 14, 45, m.home('L', (0, T)), out=4, into=5)
    m.free('R', 8, 40, (*m.home('R', (0, T))[:2], -14), out=4, into=5).pivot('R', 45, 51, -34)
    m.air(14, 40, gravity=.65)
    # a running step, both arms swing back and low through to the front
    m.k(6, weight=.2, sink=.13, pelvis=(-16, 14, 0), chest=(-20, 24, 0), **arm('L', (.3, -.2, -.9), (-1, 0, -.2), .9), **arm('R', (.35, -.6, -.7), (-1, 0, -.3)),
        elbowL=80, elbowR=100, gripL='water', gripR='water')
    m.k(9, **arm('L', (.25, -.55, -.8), (-1, 0, -.2)), **arm('R', (.45, -.4, -.8), (-1, 0, -.3)))
    m.k(10, weight=1, sink=.17, heelL=10, legR=(.02, -.40, -.70), flexR=35, pelvis=(-6, 14, 0), chest=(2, 22, 0))
    m.k(12, **arm('L', (.1, .3, -.95), (-1, 0, -.2)), **arm('R', (.55, .1, -.8), (-.8, 0, -.6)))
    # off the left foot: the right knee drives up, the arms fly open
    m.k(14, sink=-.05, heelL=54, pelvis=(6, 2, 0), chest=(-10, 0, 0), legR=(.03, .52, -.30), flexR=20)
    m.k(15, elbowL=60, elbowR=60, **arm('L', (.2, .95, .15), (-.6, .1, -.8)), **arm('R', (.9, .2, -.1), (0, .2, -1)))
    m.k(17, legL=(.02, -.34, -.84), flexL=50)
    m.k(21, pelvis=(14, 9, 0), chest=(-20, -4, 0), legR=(.02, .94, .04), legL=(.04, -.86, -.30), flexR=50, nod=-4, **arm('L', (.4, .75, .55), (0, .5, -.9), 1.1), **arm('R', (.95, -.4, .15), (0, .2, -1)),
        gripL='balance', gripR='balance')
    # it hangs there
    m.k(29, pelvis=(13, 13, 0), chest=(-16, 2, 0), legR=(.02, .93, .02), legL=(.05, -.92, -.14), **arm('L', (.7, .5, .45), (0, .3, -1), 1.05), **arm('R', (1, -.2, .3), (0, .1, -1)))
    m.k(35, pelvis=(0, 6, 0), legR=(.02, .46, -.80), legL=(.04, -.66, -.52), flexR=10, chest=(-6, 6, 0), nod=1, **arm('L', (.85, .15, .6), (.2, .1, -1), 1.1), **arm('R', (.9, 0, .6), (.2, .1, -1), 1.1))
    # one foot, then the other; the arms come down last
    m.k(40, sink=.06, heelR=14, legL=(.04, -.26, -.72), weight=0)
    m.k(44, sink=.21, heelR=0, pelvis=(-12, 11, 0), chest=(-18, 20, 0), legL=(.03, .32, -.74), flexL=5, **arm('L', (.8, .5, -.1), (-.1, .2, -1)), **arm('R', (.85, .2, -.1), (0, .2, -1)))
    m.k(48, sink=.10, handL=(.46, .34, -.28), handR=(-.36, .28, -.30), poseL='press', poseR='press')
    m.guard(52, travel=T)
    m.event(14, 'leap', foot='l').event(40, 'land', foot='r')
    return m.window('immune', 14, 40).cancel(44, 52, 'any').cost(18, 2.5)


def dive_slam():
    """Springs up, rolls over in a tight ball, opens like a hawk and dives onto one palm."""
    m = Air('Air_Dive_Slam', 60, 'Dive slam')
    T = 1.1
    m.leap(12, 38, L=(.20, .34 + T, 6), R=(-.22, -.28 + T, -28), crouch=.36, dip=4, land=.26, give=3, absorb=.565, into=4)
    m.airs[0] = (12, 38, .62, None)                               # floats up to the top ...
    m.air(28, 38, gravity=1.4)                                    # ... and the wind throws him down
    # deep into the knees, the arms swing back and pull him up
    m.k(4, **arm('L', (.2, .4, -.9), (-1, 0, 0), .85), **arm('R', (.25, .35, -.9), (-1, 0, 0), .85), elbowL=35, elbowR=40, gripL='water', gripR='water')
    m.k(8, pelvis=(-14, 24, 0), chest=(-14, 44, 0), **arm('L', (.25, -.6, -.75), (-1, 0, 0)), **arm('R', (.3, -.65, -.7), (-1, 0, 0)), elbowL=95, elbowR=95)
    m.k(10.5, chest=(-8, 16, 0), **arm('L', (.15, .45, -.88), (-1, 0, 0)), **arm('R', (.15, .35, -.9), (-1, 0, 0)))
    m.k(13.5, chest=(-4, -8, 0), pelvis=(-4, 0, 0), **arm('L', (.1, .4, .92), (-.6, .4, -.3), 1.12), **arm('R', (.1, .3, .92), (-.6, .4, -.3), 1.12), elbowL=50, elbowR=50,
        legL=(.02, -.06, -.90), legR=(.02, -.14, -.88), flexL=45, flexR=45)
    # a tight ball over the top
    for f, turned in ((13, 8), (16, 45), (21.5, 190), (27, 338), (32, 394), (35, 398), (38, 372), (42, 360)):
        m.k(f, tumble=(0, turned, 0))
    m.k(19, pelvis=(0, -14, 0), chest=(0, 44, 0), legL=(.07, .36, -.22), legR=(.07, .34, -.24), kneeL=14, kneeR=14, handL=(.29, .34, -.33), handR=(-.25, .34, -.36),
        elbowL=80, elbowR=65, poseL='clamp', poseR='clamp', headown=1, head=(0, 28, 0))
    m.k(25, pelvis=(0, -12, 0), chest=(0, 40, 0), legL=(.07, .38, -.22), legR=(.07, .34, -.26), handL=(.27, .34, -.35), handR=(-.24, .32, -.36))
    # opens like a hawk, one palm high
    m.k(30, headown=0, pelvis=(-14, 2, 0), chest=(-36, -4, 0), legL=(.05, -.24, -.80), legR=(.08, -.56, -.62), kneeL=4, kneeR=4, look=(0, 2. + T, .2),
        **arm('L', (.6, .75, -.05), (0, .3, -1)), **arm('R', (.35, -.3, .88), (.2, .9, -.2), 1.1), gripL='balance', gripR='splay')
    m.k(34, chest=(-32, 6, 0), **arm('R', (.3, .05, .95), (0, .95, -.2), 1.15))
    # legs under, and the palm comes down with everything behind it
    m.k(37, legL=(.08, .22, -.62), legR=(.08, -.24, -.60), pelvis=(0, 26, 0), chest=(14, 46, -10), **arm('R', (.05, .9, .35), (0, .5, -.9)))
    m.k(40, pelvis=(14, 48, -10), chest=(56, 54, -50), look=(0, 3. + T, .5), **arm('L', (.75, -.65, .1), (0, -.3, .95)), elbowL=60)
    m.hold('R', 40, 47, (-.06, .36 + T, .075), point=(.1, 1, 0), palm=(0, 0, -1), into=3, out=5)
    m.jolt(40, .6)
    m.k(46, sink=.55, pelvis=(12, 46, -8), chest=(52, 50, -44), look=(0, 4 + T, 1.2))
    # up again: the high arm sweeps round and folds into the guard like a wing
    m.k(52, chest=(4, 24, -8), **arm('L', (.9, .45, .1), (0, .4, -.9)), handR=(-.26, .44, -.26), poseR='press', elbowR=50)
    m.step('L', 49, 56, m.home('L', (0, T))).step('R', 53, 59, m.home('R', (0, T)))
    m.guard(60, travel=T).k(60, tumble=(0, 360, 0))               # upright again, one turn later
    m.event(41, 'slam', hand='r')
    return m.hit(41, 45, (0, T + .4, .3), 2.4, damage=28, push=3).cancel(51, 60, 'any').cost(28, 5)


def wind_blade():
    """Coils on the rear leg like a crane, then the whole body unwinds into a long lunge and the front hand cuts from the hip up through
    the enemy: one line from the rear heel to the fingertips."""
    m = Air('Air_Wind_Blade', 40, 'Wind blade')
    T = .55
    m.step('L', 4, 13, (.175, .15 + T, 26), lift=.20, heel=34).pivot('R', 13, 19, -10)
    m.step('R', 25, 33, m.home('R', (0, T)), lift=.05).pivot('L', 28, 36, 0)
    # the coil: the blade hand waits under the other elbow
    m.k(3, weight=.3, lean=(0, .04)).k(8, weight=0, lean=(0, .02))
    m.k(8, sink=.17, pelvis=(-52, 4, -3), chest=(-90, 8, -8), handL=(.07, .48, -.25), handR=(.07, .40, .11), gripL='spear', gripR='spear', elbowL=62, elbowR=70,
        poseL=((-.85, .5, -.15), (-.1, .1, 1)), poseR=((-.6, .75, .3), (-.6, -.6, -.5)))
    m.k(12.5, weight=.4, sink=.24, pelvis=(-24, 8, 0), chest=(-66, 14, -4), handL=(.05, .54, -.22), poseL=((-.45, .85, -.3), (0, .3, -1)), **arm('R', (-.35, .85, .2), (-.3, 0, -1), .9))
    # hips, chest, arm
    m.k(15.5, weight=.8, pelvis=(12, 7, 0), chest=(-8, 10, -2), **arm('L', (.0, 1, -.05), (.1, .2, -1), 1.05), **arm('R', (.7, .6, -.35), (0, .2, -1)), heelR=34, elbowL=60, elbowR=40)
    m.k(18.5, sink=.26, chest=(26, 4, -7), **arm('L', (.8, .5, .38), (.1, .4, -.9), 1.04), **arm('R', (.75, -.2, -.6), (0, -.3, -1)))
    m.k(23, weight=1, sink=.24, pelvis=(26, 4, -2), chest=(36, 0, -9), **arm('L', (.86, .22, .5), (.1, .4, -.9), 1.06), **arm('R', (.6, -.5, -.65), (-.3, -.7, -.5)), heelR=50)
    # what is left of the turn carries the arms on in two circles
    m.k(29, sink=.13, pelvis=(8, 4, 0), chest=(10, 2, 0), **arm('L', (.35, .4, .85), (-.2, .6, -.8), 1.08), **arm('R', (.45, .35, -.85), (-.5, .3, -.8), .95), gripL='water', gripR='water')
    m.k(34, chest=(-16, 6, 0), handL=(.36, .46, .14), handR=(-.24, .42, -.32), poseL='down', poseR='lift')
    m.guard(40, travel=T)
    m.event(16, 'wind_blade', hand='l')
    return m.hit(15, 18, 'hand_l', .45, reach=9, damage=16, push=1.2).cancel(25, 40, 'any').cost(12, 1.2)


def vacuum_pull():
    """Reaches far out over the front foot, closes both hands on the air, then sits back, turns and winds the catch in to the hip."""
    m = Air('Air_Vacuum_Pull', 52, 'Vacuum pull')
    m.step('L', 4, 12, (.16, .74, 2), lift=.10, heel=20).step('L', 22, 30, (.13, .20, 14), lift=.07, heel=26).step('L', 41, 48, m.home('L'), lift=.03)
    # the hands open past the hips and shoot forward together with the long step
    m.k(3, weight=.35).k(7, weight=0, aim=(0, 0, 0)).k(16, aim=(.03, .44, 300)).k(20, aim=(.03, .42, 300)).k(24, aim=(0, .1, 0))
    m.k(6, sink=.10, pelvis=(-34, 2, -2), chest=(-52, 0, -4), handL=(.34, .20, -.30), handR=(-.36, .02, -.26), poseL=((.1, .8, .6), (-.2, -.5, .8)), poseR=((.2, .8, .55), (-.2, -.5, .8)),
        gripL='water', gripR='water', elbowL=40, elbowR=60)
    m.k(14, weight=.85, sink=.27, pelvis=(-4, 20, 0), heelR=34)
    m.k(15, chest=(-6, 38, 0), **arm('L', (-.05, 1, .34), (-.2, .3, -1), 1.05), **arm('R', (-.1, 1, .28), (-.2, .3, -1), 1.05), gripL='burst', gripR='burst')
    m.k(19, weight=.95, chest=(6, 42, 0), **arm('L', (-.1, 1, .42), (-.2, .3, -1), 1.05), **arm('R', (-.12, 1, .34), (-.2, .3, -1), 1.08), heelR=52)
    # closes, and everything winds back into the right hip
    m.k(22, sink=.24, pelvis=(-10, 12, 0), chest=(-8, 28, -2), handL=(.17, .60, .10), handR=(-.12, .56, .02), poseL=((-.3, .9, .3), (-.8, -.2, -.5)), poseR=((-.2, .9, .3), (-.6, .1, .8)),
        gripL='strain', gripR='strain')
    m.k(26, weight=.1, chest=(-52, 10, -6), handL=(.12, .52, -.02), handR=(-.34, .28, -.18), elbowL=55, elbowR=40)
    m.k(31, weight=0, sink=.27, pelvis=(-56, 4, -5), chest=(-98, 2, -10), handL=(.08, .45, -.24), handR=(-.44, .02, -.30), heelR=0, heelL=30, elbowL=60, elbowR=50)
    m.k(36, sink=.28, pelvis=(-58, 4, -5), chest=(-102, 0, -11), handL=(.07, .45, -.27), handR=(-.45, -.04, -.32))
    # lets the catch go and unwinds
    m.k(43, sink=.12, weight=.25, pelvis=(-36, 3, 0), chest=(-50, 5, -2), handL=(.42, .44, -.06), handR=(-.40, .24, -.34), poseL='wide', poseR='lift', gripL='water', gripR='water', heelL=0, elbowL=40)
    m.guard(52)
    m.event(20, 'pull')
    return m.hit(20, 28, (0, 2, 1.3), 1., reach=8, damage=8, push=-4).cancel(40, 52, 'any').cost(16, 3)


def deflect_vortex():
    """Cloud hands: each hand draws a big circle on its own side, half a turn apart, and the waist goes with them. They catch the missile at
    the rear hip and one palm sends it back while the other arm rises."""
    m = Air('Air_Deflect_Vortex', 48, 'Vortex deflection')
    m.step('L', 3, 8, (.10, .08, 6), lift=.05, heel=24).step('L', 25, 30, (.17, .52, -2), lift=.05, heel=-8).step('L', 38, 45, m.home('L'), lift=.04)
    for i, f in enumerate(range(5, 22, 2)):
        for s, a in (('L', -100 - 45 * i), ('R', 80 - 45 * i)):    # inside up, outside down
            x, z = np.cos(np.radians(a)), np.sin(np.radians(a))
            m.k(f, **{'hand' + s: ((1 if s == 'L' else -1) * (.29 + .34 * x), .40 - .04 * z, .02 + .39 * z),
                      'pose' + s: ((.45 * x - .25, .75, .45 + .5 * z), (.3 + .4 * x, .1 + .8 * z + .3 * x, -.35 - .5 * x))})
    m.k(3, weight=.35, lean=(0, .03)).k(8, sink=.18, weight=.05, lean=(0, 0), heelL=30, pelvis=(-20, 2, 0), chest=(-26, 2, 3), gripL='balance', gripR='balance', elbowL=45, elbowR=45)
    m.k(12, pelvis=(-12, 2, 0), chest=(8, 2, 5))
    m.k(18, sink=.20, pelvis=(-34, 3, 0), chest=(-52, 2, -6))
    # the catch: the outer hand scoops down and under, the other one closes the ball from above
    m.k(23, **arm('R', (.95, .3, -.1), (0, .3, -1), .95))
    m.k(25, sink=.26, weight=0, pelvis=(-50, 5, -3), chest=(-84, 6, -6), handL=(.06, .44, .0), handR=(-.36, .14, -.36), poseL=((-.8, .5, .2), (-.1, .2, -1)), poseR=((-.2, .9, -.2), (-.1, .1, 1)),
        gripL='ball', gripR='ball', elbowL=70, elbowR=25, heelL=20)
    # and back it goes
    m.k(30, weight=.8, sink=.24, pelvis=(0, 9, 0), heelL=0, heelR=30)
    m.k(30.5, chest=(16, 14, 0), **arm('R', (-.05, 1, .0), 'push', 1.06), **arm('L', (.3, .3, .9), (0, .6, .8), 1.05), gripL='splay', gripR='splay', elbowL=85, elbowR=30)
    m.k(34, weight=.85, sink=.23, pelvis=(4, 8, 0), chest=(20, 12, 0), heelR=40)
    m.k(40, sink=.09, pelvis=(-12, 4, 0), chest=(-12, 8, 0), handL=(.56, .30, .12), handR=(-.30, .44, -.10), poseL='wide', poseR='down', gripL='water', gripR='water', heelR=0)
    m.guard(48)
    m.event(8, 'vortex').event(31, 'return', hand='r')
    return m.window('block', 5, 26).hit(31, 33, (0, .9, 1.3), .5, reach=9, damage=12, push=2).cancel(37, 48, 'any').cost(14, 2)


def duel_emote():
    """The salute before a duel: the rear foot draws a half circle on the ground while one arm opens, fist meets palm, a bow that never lets
    go of the opponent's eyes, and the hands float apart again."""
    m = Air('Air_Duel_Emote', 96, 'Duel salute')
    m.touch = True
    m.flow(drag=26, alive=.3)                                     # quiet hands: they touch for a second
    m.free('R', 5, 27, (.02, .15, -10), out=6, into=6).step('R', 69, 83, m.home('R'), lift=.04, heel=20)
    # the free leg draws the half circle, the arm on its side opens with it
    m.k(5, weight=.8, lean=(0, 0)).k(9, sink=.07, weight=1, legR=(.06, -.30, -.84), flexR=40, kneeR=14)
    m.k(9, pelvis=(-24, 2, 0), chest=(-34, 4, -2), handR=(-.32, .34, -.30), handL=(.30, .38, -.20), poseR='lift', poseL='down', gripL='water', gripR='water', elbowL=40, elbowR=35)
    m.k(15, sink=.12, legR=(.46, -.02, -.74), flexR=48, pelvis=(-30, 2, 3), chest=(-44, 0, 4), **arm('R', (.95, .25, .0), (.1, .3, 1)), handL=(.14, .38, -.22), look=(-1.2, 4, 1.6))
    m.k(21, sink=.09, legR=(.24, .36, -.76), flexR=42, pelvis=(-14, 1, 2), chest=(-20, -4, 3), **arm('R', (.75, .35, .6), (-.4, .2, .9), 1.08), handL=(.44, .36, -.12), poseL='wide', look=(-.6, 4, 1.62))
    m.k(27, sink=.03, weight=.6, pelvis=(0, 0, 0), chest=(0, -3, 0), handR=(-.42, .34, .10), handL=(.40, .36, .08), poseR=((-.6, .5, .6), (-.7, -.4, -.2)), poseL=((-.3, .5, .8), (-.8, .2, .3)),
        gripR='soft', gripL='spear', look=(0, 4, 1.62), elbowL=60, elbowR=70)
    # the right fist rests against the open left palm; from here to the end of the bow both hands move as one. He breathes in ...
    def joined(fwd, up):
        return dict(handR=(-.135, .35 + fwd, -.07 + up), handL=(.035, .394 + fwd, -.141 + up), poseR=((-.92, .38, 0), (-.1, -.25, -.96)),
                    poseL=((-.12, .29, .95), (-.92, -.38, 0)), gripR='fist', gripL='spear', elbowL=30, elbowR=72)
    m.k(34, sink=.0, weight=.5, chest=(0, -2, 0), **joined(0, 0)).k(41, sink=.0, pelvis=(0, -1, 0), chest=(0, -6, 0), **joined(.03, .04))
    # ... and bows
    m.k(52, sink=.02, pelvis=(0, 20, 0), chest=(0, 38, 0), nod=2, **joined(.02, .03)).k(57, pelvis=(0, 20, 0), chest=(0, 38, 0))
    m.k(67, sink=.0, weight=.5, pelvis=(0, 1, 0), chest=(0, 0, 0), nod=0, **joined(0, 0))
    m.stop(34, 'handL', 'handR', 'poseL', 'poseR').stop(67, 'handL', 'handR', 'poseL', 'poseR')
    # the hands float apart, the foot glides back
    m.k(69, weight=1)
    m.k(75, sink=.10, pelvis=(-10, 3, 0), chest=(-10, 6, 0), handL=(.34, .50, .10), handR=(-.30, .44, -.20), poseL='push', poseR='down', gripL='balance', gripR='water', elbowL=50, elbowR=45)
    m.k(81, sink=.14, weight=.35, pelvis=(-26, 3, 0), chest=(-34, 5, -2), handL=(.60, .30, .12), handR=(-.44, .16, -.32), poseL='wide', poseR='press')
    m.k(88, sink=.07, weight=.5, chest=(-32, 7, 0), handL=(.42, .36, -.22), handR=(-.32, .30, -.02), poseL='lift', poseR='guard_rear')
    m.guard(96)
    return m.event(34, 'salute').event(72, 'flourish').cancel(1, 96, 'any').cost(0, 0)


CLIPS = dict(Air_Gale_Push=gale_push, Air_Cyclone_Spin=cyclone_spin, Air_Scooter=scooter, Air_Wind_Leap=wind_leap, Air_Dive_Slam=dive_slam, Air_Wind_Blade=wind_blade,
             Air_Vacuum_Pull=vacuum_pull, Air_Deflect_Vortex=deflect_vortex, Air_Duel_Emote=duel_emote)
