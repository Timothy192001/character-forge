"""Air bending: bagua footwork and wushu acrobatics. The palms lead, the body follows like cloth in the wind, nothing ever stops hard."""
import numpy as np

from motion.strike import NEARLY, STRAIGHT, Striker, long
from motion.vec import back, turn, unit, ypr
from ws_channels import coast, ease

STAGE = np.array([1., -1, 1])


class Air(Striker):
    """A clip in the style of the air benders: wrists and fingers trail far behind, and the body may spin round more than once."""
    whips = ()
    life = .75                                                    # more give and follow-through than the others, but soft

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

    def head_whips(self, turns, *spans):
        """The head for a turn that is drawn with keys and not with `spiral`: turns < 0 goes round to the right. It lets go in each span."""
        self.spot, self.whips = (spans[0][0], spans[-1][1], 360 * turns), spans
        return self

    def aimed(self, f, part, way):
        """A direction of the world (lat, fwd, up) the way the pelvis or the chest sees it on frame f, with all turns in it."""
        c = self.sample(f)
        self._fine = None                                         # more keys may follow
        return turn(back(ypr(c['tumble']) @ ypr(c[part])), unit(way) * STAGE) * STAGE

    def kick(self, f, side, way, far=STRAIGHT, **more):
        """The leg points along `way`, a direction of the world, on frame f; far: from the hip to the ankle. Call it when the
        keys of the hips are all there."""
        v = self.aimed(f, 'pelvis', way) * far
        return self.k(f, **{'leg' + side: (v[0] * (1 if side == 'L' else -1), v[1], v[2])}, **{k + side: x for k, x in more.items()})

    def reach(self, f, side, way, palm, out=1., **more):
        """A long arm along `way` with the palm facing `palm`, both directions of the world, on frame f. Call it when the keys of the chest
        are all there."""
        sg = np.array([1 if side == 'L' else -1, 1, 1])
        palm = palm if isinstance(palm, str) else tuple(self.aimed(f, 'chest', palm) * sg)
        return self.k(f, **arm(side, self.aimed(f, 'chest', way) * sg, palm, out), **{k + side: x for k, x in more.items()})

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
    `palm` (or palm is a whole hand pose: its name, or both directions). out: 1 = just straight; an arm that is raised high needs a little more, because the shoulder
    goes up with it."""
    way, sg = unit(way), 1 if side == 'L' else -1
    return {'hand' + side: (sg * (.23 + .57 * out * way[0]), .57 * out * way[1], .57 * out * way[2]),
            'pose' + side: palm if isinstance(palm, str) or np.ndim(palm) == 2 else (tuple(way), palm)}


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
    return m.hit(26, 30, (0, 1.3, 1.3), 1.1, reach=8, damage=14, push=5).cancel(34, 46).cost(16, 2)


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
        legR=long((.50, -.20, -.68), NEARLY), kneeR=10, flexR=30)
    m.k(18, sink=.18, pelvis=(0, 8, 0), chest=(22, 6, 6), **arm('L', (.75, .05, .65), (.4, .2, -.8)), **arm('R', (.9, .3, -.2), (0, .3, -1)), legR=long((.52, -.08, -.66), .92))
    # ... and everything screws together and up
    m.k(21, sink=.13, heelL=22, legR=(.16, .28, -.60), **arm('L', (.35, .05, .94), (-.5, .8, 0), 1.1), **arm('R', (.75, .5, .3), (-.1, .6, -.8)))
    m.k(24, sink=-.02, heelL=46, legL=(.02, -.06, -.90), flexL=45, pelvis=(0, 0, 0), chest=(16, -4, 2), legR=(.04, .44, -.36), **arm('L', (-.05, 0, 1), (-.8, .5, 0), 1.2), **arm('R', (.1, .6, .8), (-.7, .4, -.5), 1.1))
    m.k(28, tumble=(0, 10, 0), legR=(.02, .24, -.56), legL=long((.02, .02, -.89), NEARLY), flexL=45, **arm('L', (-.22, -.02, 1), (-.8, .5, 0), 1.25), **arm('R', (-.22, .12, 1), (-.8, .5, 0), 1.25))
    # at the top it bursts open
    m.k(32, **arm('L', (.5, 0, .85), (.5, .7, -.4), 1.15), **arm('R', (.55, .05, .8), (.5, .7, -.4), 1.15))
    m.k(36, tumble=(0, 28, 0), chest=(10, 4, 0), legR=(.08, -.24, -.74), legL=(.04, -.46, -.50), **arm('L', (1, 0, .12), (0, .6, -.8)), **arm('R', (1, .05, 0), (0, .5, -.8)),
        gripL='burst', gripR='burst')
    m.k(42, tumble=(0, 8, 0), legL=(.04, .12, -.86), legR=long((.24, -.46, -.70), NEARLY), flexL=10, **arm('L', (.95, .15, -.1), (0, .2, -1)), **arm('R', (.95, -.05, .3), (0, .3, -1)),
        gripL='balance', gripR='balance')
    m.k(46, sink=.10, heelL=16)
    m.k(51, weight=.7, sink=.36, heelL=0, pelvis=(-10, 14, 0), chest=(10, 26, 0), tumble=(0, 0, 0), look=(0, 4 + T, 1.4),
        **arm('L', (.7, .55, -.4), (-.1, .1, -1)), **arm('R', (.95, -.2, .15), (0, .3, -1)))
    m.guard(60, travel=T)
    m.event(34, 'cyclone', bone='pelvis')
    return m.hit(34, 50, 'pelvis', 2.2, damage=18, push=3).cancel(52, 60).cost(26, 4)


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
    return m.event(1, 'scooter').cancel(1, 49).cost(0, 0)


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
    m.k(21, pelvis=(14, 9, 0), chest=(-20, -4, 0), legR=long((.02, .95, .02)), legL=long((.04, -.90, -.24), NEARLY), flexR=50, nod=-4, **arm('L', (.4, .75, .55), (0, .5, -.9), 1.1), **arm('R', (.95, -.4, .15), (0, .2, -1)),
        gripL='balance', gripR='balance')
    # it hangs there
    m.k(29, pelvis=(13, 13, 0), chest=(-16, 2, 0), legR=long((.02, .95, .06)), legL=long((.05, -.94, -.08)), **arm('L', (.7, .5, .45), (0, .3, -1), 1.05), **arm('R', (1, -.2, .3), (0, .1, -1)))
    m.k(35, pelvis=(0, 6, 0), legR=(.02, .46, -.80), legL=(.04, -.66, -.52), flexR=10, chest=(-6, 6, 0), nod=1, **arm('L', (.85, .15, .6), (.2, .1, -1), 1.1), **arm('R', (.9, 0, .6), (.2, .1, -1), 1.1))
    # one foot, then the other; the arms come down last
    m.k(40, sink=.06, heelR=14, legL=(.04, -.26, -.72), weight=0)
    m.k(44, sink=.26, heelR=0, pelvis=(-12, 11, 0), chest=(-18, 20, 0), legL=(.03, .32, -.74), flexL=5, **arm('L', (.8, .5, -.1), (-.1, .2, -1)), **arm('R', (.85, .2, -.1), (0, .2, -1)))
    m.k(48, sink=.10, handL=(.46, .34, -.28), handR=(-.36, .28, -.30), poseL='press', poseR='press')
    m.guard(52, travel=T)
    m.event(14, 'leap', foot='l').event(40, 'land', foot='r')
    return m.window('immune', 14, 40).cancel(44, 52).cost(18, 2.5)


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
    m.k(19, pelvis=(0, -14, 0), chest=(0, 44, 0), legL=(.07, .33, -.17), legR=(.07, .31, -.19), kneeL=14, kneeR=14, handL=(.325, .38, -.32), handR=(-.295, .38, -.34),
        elbowL=80, elbowR=65, poseL='clamp', poseR='clamp', headown=1, head=(0, 28, 0))
    m.k(25, pelvis=(0, -12, 0), chest=(0, 40, 0), legL=(.07, .35, -.19), legR=(.07, .32, -.22), handL=(.31, .38, -.34), handR=(-.285, .37, -.35))
    # opens like a hawk, one palm high
    m.k(30, headown=0, pelvis=(-14, 2, 0), chest=(-36, -4, 0), legL=(.05, -.30, -.84), legR=(.08, -.66, -.62), kneeL=4, kneeR=4, look=(0, 2. + T, .2),
        **arm('L', (.6, .75, -.05), (0, .3, -1)), **arm('R', (.35, -.3, .88), (.2, .9, -.2), 1.1), gripL='balance', gripR='splay')
    m.k(34, chest=(-32, 6, 0), **arm('R', (.3, .05, .95), (0, .95, -.2), 1.15))
    # legs under, and the palm comes down with everything behind it
    m.k(37, legL=(.08, .22, -.62), legR=(.08, -.24, -.60), pelvis=(0, 26, 0), chest=(14, 46, -10), **arm('R', (.05, .9, .35), (0, .5, -.9)))
    m.k(40, pelvis=(14, 48, -10), chest=(56, 54, -50), look=(0, 3. + T, .5), **arm('L', (.75, -.65, .1), (0, -.3, .95)), elbowL=60)
    m.hold('R', 40, 47, (-.06, .36 + T, .090), point=(.1, 1, 0), palm=(0, 0, -1), into=3, out=5)
    m.jolt(40, .6)
    m.k(46, sink=.55, pelvis=(12, 46, -8), chest=(52, 50, -44), look=(0, 4 + T, 1.2))
    # up again: the high arm sweeps round and folds into the guard like a wing
    m.k(52, chest=(4, 24, -8), **arm('L', (.9, .45, .1), (0, .4, -.9)), handR=(-.26, .44, -.26), poseR='press', elbowR=50)
    m.step('L', 49, 56, m.home('L', (0, T))).step('R', 53, 59, m.home('R', (0, T)))
    m.guard(60, travel=T).k(60, tumble=(0, 360, 0))               # upright again, one turn later
    m.event(41, 'slam', hand='r')
    return m.hit(41, 45, (0, T + .4, .3), 2.4, damage=28, push=3).cancel(51, 60).cost(28, 5)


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
    return m.hit(15, 18, 'hand_l', .45, reach=9, damage=16, push=1.2).cancel(25, 40).cost(12, 1.2)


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
    return m.hit(20, 28, (0, 2, 1.3), 1., reach=8, damage=8, push=-4).cancel(40, 52).cost(16, 3)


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
    m.k(12, pelvis=(-4, 2, 1), chest=(18, 2, 6))
    m.k(18, sink=.21, pelvis=(-38, 3, -1), chest=(-60, 2, -7))
    # the catch: the outer hand scoops down and under, the other one closes the ball from above
    m.k(23, **arm('R', (.95, .3, -.1), (0, .3, -1), .95))
    m.k(25, sink=.26, weight=0, pelvis=(-50, 5, -3), chest=(-84, 6, -6), handL=(.06, .44, .0), handR=(-.38, .17, -.35), poseL=((-.8, .5, .2), (-.1, .2, -1)), poseR=((-.2, .9, -.2), (-.1, .1, 1)),
        gripL='ball', gripR='ball', elbowL=70, elbowR=25, heelL=20)
    # and back it goes
    m.k(30, weight=.8, sink=.24, pelvis=(0, 9, 0), heelL=0, heelR=30)
    m.k(30.5, chest=(16, 14, 0), **arm('R', (-.05, 1, .0), 'push', 1.06), **arm('L', (.3, .3, .9), (0, .6, .8), 1.05), gripL='splay', gripR='splay', elbowL=85, elbowR=30)
    m.k(34, weight=.85, sink=.23, pelvis=(4, 8, 0), chest=(20, 12, 0), heelR=40)
    m.k(40, sink=.09, pelvis=(-12, 4, 0), chest=(-12, 8, 0), handL=(.56, .30, .12), handR=(-.30, .44, -.10), poseL='wide', poseR='down', gripL='water', gripR='water', heelR=0)
    m.guard(48)
    m.event(8, 'vortex').event(31, 'return', hand='r')
    return m.window('block', 5, 26).hit(31, 33, (0, .9, 1.3), .5, reach=9, damage=12, push=2).cancel(37, 48).cost(14, 2)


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
    return m.event(34, 'salute').event(72, 'flourish').cancel(1, 96).cost(0, 0)


# ------------------------------------------------------------------------------------------------------------------------- kicks
def crescent_kick():
    """Coils to the left over a turned-in front foot, spins round to the right, and the long rear leg opens like a gate: up from the left, over the
    top and down on the right, with the arms swinging against it."""
    m, T = Air('Air_Crescent_Kick', 54, 'Crescent wind kick'), .34
    m.step('L', 4, 10, m.home('L', (0, T))[:2] + (-52,), lift=.05, heel=18).pivot('L', 11, 32, -352).pivot('L', 41, 47, -360)
    m.free('R', 13, 37, (-.27, -.26 + T, -404), out=4, into=6).step('R', 43, 50, m.home('R', (0, T), -360), lift=.04)
    m.spiral(8, 33, -1, whips=((12, 21),))
    # the coil: everything goes left while the front foot turns in
    m.k(3, weight=.35).k(6, weight=.15, sink=.09, pelvis=(-14, 4, 0), chest=(2, 6, 2), handL=(.46, .30, .04), handR=(-.06, .40, -.20), gripL='water', gripR='water')
    m.k(11, weight=.9, sink=.19, pelvis=(12, 8, 2), chest=(42, 14, 4), **arm('L', (.8, -.1, -.25), (.1, .1, -1)), handR=(.10, .44, -.12),
        poseR=((-.7, .7, .1), (-.1, .2, -1)), elbowR=55, elbowL=40)
    # round: arms gathered, tall over the ball of the left foot
    m.k(17, weight=1, sink=.10, heelL=14, pelvis=(-6, 2, 0), chest=(-26, 2, 0), handL=(.14, .40, .06), handR=(-.22, .34, -.06), elbowL=60, elbowR=50,
        poseL=((-.6, .7, .3), (-.3, .2, -.9)), poseR='scoop')
    # the gate
    m.k(23, sink=.05, heelL=10, pelvis=(4, -8, -6), chest=(16, -14, -8)).k(28, sink=.06, heelL=8, pelvis=(4, -8, 4), chest=(12, -10, 6))
    m.k(16, legR=(.10, .02, -.80), flexR=30)
    m.kick(20.2, 'R', (.95, .30, -.30), .82, flex=38).kick(23.2, 'R', (.62, .85, .56), NEARLY, flex=24).kick(25.8, 'R', (-.10, 1., .74), flex=16)
    m.kick(28.5, 'R', (-.82, .75, .30), NEARLY, flex=30).kick(32, 'R', (-.75, -.10, -.72), .84, flex=34)
    m.k(23.5, **arm('L', (.7, .6, .35), (0, .3, -1)), **arm('R', (.85, .45, .25), (0, .3, -1)))
    m.k(29, **arm('L', (1, -.15, .2), (0, .2, -1)), **arm('R', (.35, .85, .35), (-.1, .4, -1)))
    m.k(22, gripL='balance', gripR='balance')
    # down into a low stance: the last of the turn runs out through the palms
    m.k(37, weight=.72, sink=.20, heelL=0, pelvis=(-18, 8, 0), chest=(-34, 14, -2)).k(40, sink=.27)
    m.reach(37, 'L', (.55, .85, .0), (-.2, .3, -1)).reach(37, 'R', (-.75, -.35, .30), (0, .2, -1))
    m.k(43, weight=.5, sink=.15, chest=(-46, 8, -2), handL=(.36, .46, .02), handR=(-.42, .10, -.18), poseL='down', poseR='lift', gripL='water', gripR='water')
    m.guard(54, travel=T)
    m.event(11, 'gather').event(25, 'wind_kick', foot='r')
    return m.hit(23, 29, 'foot_r', .5, reach=3.5, damage=16, push=2.5).cancel(40, 54).combo('Air_Back_Snap_Kick', 28, 48).cost(14, 1.4)


def butterfly_kick():
    """Swings low from one foot to the other, throws the chest level with the ground, and both legs fly round behind it in a wide fan, one after the
    other; the first leg over is the first one down."""
    m, T = Air('Air_Butterfly_Kick', 58, 'Butterfly kick'), .85
    m.step('R', 3, 9, (-.20, .30, -20), lift=.05, heel=16).step('L', 9, 14.5, (.18, .44, 60), lift=.04, heel=12).pivot('L', 14.5, 17, 92)
    m.free('R', 13, 34, (-.10, T + .06, 318), out=4, into=5).free('L', 17, 39, m.home('L', (0, T))[:2] + (370,), out=3, into=6)
    m.pivot('R', 35, 44, 326).step('R', 46, 52, m.home('R', (0, T), 360), lift=.03).pivot('L', 44, 51, 360)
    m.air(17, 34, gravity=.8)
    # the whole body turns once round upright; when it lies level the same turn becomes the fan of the legs
    for f, yaw, pitch in ((6, 0, 0), (10, 0, 2), (14, 38, 10), (17, 84, 30), (21, 150, 62), (25, 216, 70), (29, 274, 56), (32, 314, 30), (35, 340, 8), (40, 357, 0), (46, 360, 0)):
        m.k(f, tumble=(yaw, pitch, 0))
    # low swing to the right, then under and through to the left
    m.k(5, weight=.7, sink=.12, pelvis=(-34, 8, 0), chest=(-58, 14, -4), **arm('R', (.8, -.2, -.1), (0, .1, -1)), handL=(.08, .46, -.10), elbowL=50, poseL=((-.7, .7, .1), (0, .1, -1)),
        gripL='balance', gripR='balance')
    m.k(10, weight=.2, sink=.30, pelvis=(-22, 26, 0), chest=(-52, 40, -10), look=(0, 3, .9), **arm('R', (.75, -.3, .2), (0, .1, -1)), **arm('L', (-.1, .8, -.55), (0, .1, -1), .95))
    m.k(14, weight=1, sink=.27, pelvis=(-4, 24, 0), chest=(-6, 38, 6), **arm('L', (.9, .3, .0), (0, .2, -1)), **arm('R', (.3, .7, -.6), (-.2, .1, -1), .95))
    m.k(17, sink=.02, heelL=50, pelvis=(-4, 14, 0), chest=(24, 8, 10), **arm('L', (1, -.1, .3), (0, .2, -1)), **arm('R', (.7, .7, -.1), (0, .2, -1)), look=(0, 5, 1.4))
    m.k(13, legR=(.06, -.16, -.80), flexR=34).k(16, legR=(.22, -.46, -.64), flexR=44).k(18.5, legR=long((.32, -.74, -.42), NEARLY), flexR=46, legL=(.03, -.04, -.92), flexL=48)
    # the fan: the right leg high, the left one follows and passes it
    m.k(22, pelvis=(0, -8, 0), chest=(14, -26, 4), legR=long((.48, -.66, -.42)), flexR=46, legL=long((.22, -.26, -.82), NEARLY), flexL=48, **arm('L', (1, .1, .15), (0, .2, -1)), **arm('R', (1, .15, .1), (0, .2, -1)))
    m.k(26, chest=(8, -28, 0), legR=long((.44, -.28, -.72), NEARLY), legL=long((.42, -.72, -.36)), flexR=36, flexL=48, **arm('L', (.95, -.2, .1), (0, .2, -1)), **arm('R', (.9, .5, .1), (0, .3, -1)))
    m.k(30, pelvis=(0, -2, 0), chest=(6, -8, 0), legR=(.20, .16, -.80), legL=long((.48, -.64, -.42), NEARLY), flexR=14)
    m.k(34, sink=.08, weight=0, heelR=16, pelvis=(-6, 12, 0), chest=(2, 20, 0), legR=(.08, .10, -.84), legL=(.36, -.46, -.66), flexL=30, look=(0, 4 + T, 1.4),
        **arm('L', (.9, .3, .35), (0, .3, -1)), **arm('R', (.85, .4, -.1), (0, .3, -1)))
    # it sinks over the first foot, and the second one sweeps in and sets down softly
    m.k(39, sink=.33, heelR=0, weight=.2, pelvis=(-14, 16, 0), chest=(-10, 28, 0), **arm('L', (.8, .55, -.2), (0, .2, -1)), **arm('R', (.95, -.1, .15), (0, .3, -1)))
    m.k(43, sink=.29, weight=.5).k(48, sink=.12, chest=(-24, 10, 0), handL=(.42, .40, -.16), handR=(-.36, .28, -.22), poseL='press', poseR='press', gripL='water', gripR='water')
    m.guard(58, travel=T).k(58, tumble=(360, 0, 0))
    m.event(17, 'leap', foot='l').event(24, 'wind_kick', foot='r').event(28, 'wind_kick', foot='l').event(34, 'land', foot='r')
    m.hit(21, 25, 'foot_r', .5, reach=2., damage=14, push=1.5).hit(26, 30, 'foot_l', .5, reach=2., damage=14, push=3.)
    return m.window('immune', 17, 26).cancel(46, 58).cost(22, 2.8)


def tornado_sweep_kick():
    """Drops onto one bent leg and sweeps the other right round just above the floor, a hand on the ground as the pole of the turn; the circle does not
    stop there but winds upwards, legs together and arms overhead, and lifts the wind with it."""
    m, T = Air('Air_Tornado_Sweep_Kick', 62, 'Tornado sweep kick'), .0
    m.pivot('L', 9, 31, 400).step('R', 4, 9, (-.44, -.36, -30), lift=.04, heel=14)
    m.step('R', 11, 29, m.home('R', (0, T))[:2] + (436,), lift=.02, heel=0, around=378, tuck=.84)
    m.spiral(9, 47, 2, whips=((13, 23), (31, 40)))
    m.pivot('R', 29, 47, 686).free('L', 31, 48, m.home('L', (0, T), 720), out=4, into=6)
    m.k(31, legL=(.05, .05, -.80), flexL=25).k(36, legL=(.10, .26, -.52), kneeL=34, flexL=40).k(42, legL=(.10, .24, -.54), kneeL=30).k(47, legL=(.05, .12, -.84), kneeL=8, flexL=20)
    m.k(1, aim=(0, -.05, 0)).k(9, aim=(.06, .02, 200)).k(14, aim=(.16, .12, 700)).k(24, aim=(.17, .13, 700)).k(32, aim=(.06, .04, 200)).k(38, aim=(0, 0, 0))
    # against the turn first: high to the right
    m.k(6, weight=.35, sink=.10, pelvis=(-36, 6, 0), chest=(-70, 8, -6), **arm('R', (.75, -.2, .35), (0, .2, -1)), handL=(.02, .46, .02), elbowL=60,
        poseL=((-.8, .6, .1), (0, .2, -1)), gripL='water', gripR='water')
    # down: the left palm finds the floor, the long leg is already on its way
    m.k(12, weight=1, sink=.55, heelL=22, pelvis=(-6, 26, 6), chest=(26, 50, 14), look=(0, 3, .5), **arm('R', (.9, -.2, .3), (0, .1, -1)))
    m.k(20, sink=.52, heelL=24, pelvis=(-2, 12, 8), chest=(24, 40, 18), **arm('L', (.9, .3, -.15), (0, .1, -1)), **arm('R', (.85, .1, .5), (0, .2, -1)))
    m.k(26, sink=.34, heelL=20, pelvis=(0, 16, 4), chest=(26, 28, 8), look=(0, 4, 1.2), **arm('L', (.9, .1, .1), (0, .1, -1)), **arm('R', (.8, .5, .1), (0, .2, -1)))
    # the wind goes up: hips, chest, arms screw out of the ground
    m.k(31, sink=.13, weight=.35, heelL=8, heelR=10, pelvis=(8, 4, 0), chest=(20, 4, 0), **arm('L', (.45, .4, .7), (-.4, .6, -.4)), **arm('R', (.3, .8, .2), (-.4, .2, .8)))
    m.k(39, sink=.0, weight=.0, heelR=34, pelvis=(0, -3, 0), chest=(16, -12, 2), look=(0, 4, 2.3), **arm('L', (.0, .05, 1), (-.8, .5, 0), 1.18), **arm('R', (-.02, .2, 1), (-.8, .5, 0), 1.15), nod=-3)
    m.k(44, sink=.01, heelR=26, chest=(12, -10, 0), **arm('L', (.45, .1, .85), (.4, .5, -.6), 1.12), **arm('R', (.5, .1, .85), (.4, .5, -.6), 1.12), gripL='burst', gripR='burst')
    m.k(48, weight=.2).k(52, sink=.12, weight=.55, heelR=0, look=(0, 4, 1.62), nod=1, pelvis=(-12, 5, 0), chest=(-10, 10, 0), **arm('L', (.9, .4, .0), (0, .2, -1)), **arm('R', (.9, .3, -.1), (0, .2, -1)), gripL='water', gripR='water')
    m.guard(62, travel=T)
    m.event(13, 'plant', foot='l').event(16, 'wind_kick', foot='r').event(34, 'updraft').event(40, 'tornado', at=(0, .2, 1.))
    m.hit(14, 27, 'foot_r', .45, reach=2.6, damage=14, push=1.).hit(36, 42, (0, .3, 1.), 1.5, damage=8, push=2.)
    return m.cancel(49, 62).cost(20, 2.6)


def flying_double_kick():
    """Runs up two steps and jumps; the left foot snaps out first, the legs change over in the air and the right one flies through higher and longer.
    The feet come down one after the other, without a sound."""
    m, T = Air('Air_Flying_Double_Kick', 58, 'Flying double kick'), 1.6
    m.step('L', 2, 8, (.12, .40, 0), lift=.05, heel=-8).step('R', 6, 13.5, (-.09, .62, -8), lift=.07, heel=-8)
    m.k(1, aim=(0, -.05, 0)).k(8, aim=(.02, .30, 300)).k(13, aim=(-.03, .52, 500)).k(16, aim=(-.04, .68, 300)).k(20, aim=(0, .8, 0))
    m.free('L', 12, 37, (.15, T + .10, 2), out=4, into=5).free('R', 16, 41, (-.16, T - .22, -26), out=3, into=6)
    m.air(16, 37, gravity=.72)
    m.k(4, weight=.3, sink=.11, pelvis=(-18, 10, 0), chest=(-30, 18, 0), **arm('L', (.3, .5, -.6), (-.5, 0, -.8), .85), **arm('R', (.45, .0, -.85), (-.8, 0, -.4), .9), gripL='water', gripR='water')
    # deep into the right leg, arms far back, then everything goes up at once
    m.k(10, weight=.6, sink=.17, pelvis=(-10, 16, 0), chest=(-2, 26, 0), **arm('L', (.35, -.6, -.6), (-.6, 0, -.7)), **arm('R', (.35, -.7, -.6), (-.6, 0, -.7)), elbowL=80, elbowR=80)
    m.k(13, weight=0, sink=.23, pelvis=(-6, 14, 0), chest=(2, 24, 0), **arm('L', (.2, .45, -.85), (-1, 0, -.1), .92), **arm('R', (.25, .3, -.9), (-1, 0, -.1), .92), elbowL=60, elbowR=60)
    m.k(16, sink=-.05, heelR=54, pelvis=(-14, -4, 0), chest=(4, -4, 0), **arm('L', (.35, .85, .35), (-.2, .3, -1)), **arm('R', (.35, .8, .30), (-.2, .3, -1)), elbowL=50, elbowR=50)
    m.k(21, pelvis=(-20, -16, 0), chest=(8, -2, 0), **arm('L', (.95, .25, .15), (0, .3, -1)), **arm('R', (.55, .7, .30), (-.1, .3, -1)), gripL='balance', gripR='balance')
    m.k(27, pelvis=(20, -20, 0), chest=(-10, 6, 0), **arm('R', (.95, -.1, .15), (0, .3, -1)), **arm('L', (.35, .9, .1), (-.1, .3, -1)))
    m.k(33, pelvis=(4, 2, 0), chest=(-6, 12, 0), **arm('R', (.9, .2, .45), (0, .3, -1)), **arm('L', (.85, .4, .45), (0, .3, -1)))
    # left: knee, foot, back again
    m.k(14, legL=(.02, .22, -.68), flexL=10).k(16.5, legL=(.02, .44, -.16), flexL=6)
    m.kick(20.5, 'L', (0, 1, .16), flex=36).k(23.5, legL=(.03, .44, -.34), flexL=20)
    # right: trails, passes it, goes all the way through
    m.k(18.5, legR=(.03, -.16, -.86), flexR=45).k(21.5, legR=(.04, -.02, -.60), flexR=30).k(24, legR=(.03, .46, -.14), flexR=8)
    m.kick(27, 'R', (.04, 1, .52), flex=40).kick(28.8, 'R', (.02, 1, .44), NEARLY, flex=36).k(32, legR=(.04, .50, -.36), flexR=20)
    m.k(28, legL=(.04, .10, -.44), flexL=30).k(33, legL=(.03, .14, -.82), flexL=12).k(36, legR=(.05, .10, -.68), flexR=14)
    # one foot, the other, and the knees drink up the rest
    m.k(37, sink=.05, heelL=18, weight=1, pelvis=(-8, 8, 0), chest=(-10, 16, 0)).k(41, heelL=0, sink=.28).k(44, weight=.6, sink=.37, pelvis=(-16, 14, 0), chest=(-20, 30, 0), look=(0, 4 + T, 1.4),
        **arm('L', (.75, .6, -.35), (0, .1, -1)), **arm('R', (.8, .1, -.35), (0, .1, -1)), gripL='water', gripR='water')
    m.step('R', 47, 53, m.home('R', (0, T)), lift=.03).step('L', 50, 55, m.home('L', (0, T)), lift=.02)
    m.k(51, sink=.12, weight=.55, chest=(-24, 10, 0), handL=(.44, .36, -.24), handR=(-.32, .30, -.28), poseL='press', poseR='press')
    m.guard(58, travel=T)
    m.event(16, 'leap', foot='r').event(20, 'wind_kick', foot='l').event(27, 'wind_kick', foot='r').event(37, 'land', foot='l')
    m.hit(19, 22, 'foot_l', .4, reach=2., damage=12, push=.8).hit(26, 29, 'foot_r', .45, reach=4., damage=18, push=4.)
    return m.window('immune', 16, 24).cancel(46, 58).cost(20, 2.4)


def back_snap_kick():
    """Lets a blow pass by slipping back and away, shows the back for a moment, looks over the shoulder, and the right heel snaps straight out from under
    the coat; the leg folds again before the body turns home."""
    m, T = Air('Air_Back_Snap_Kick', 50, 'Spinning back kick'), .10
    m.step('L', 2, 8, (.10, -.02, -70), lift=.05, heel=16).pivot('L', 9, 17, -168).pivot('L', 24, 38, -352).pivot('L', 40, 45, -360)
    m.step('L', 38.5, 45, m.home('L', (0, T), -360), lift=.03)
    m.free('R', 11, 34, (-.24, -.24 + T, -398), out=4, into=6).step('R', 40, 47, m.home('R', (0, T), -360), lift=.03)
    m.head_whips(-1, (10, 17))
    m.k(1, tip_pelvis=(0, 0), tip_chest=(0, 0))
    # the slip: hips back, chest away to the right, one palm still brushes the blow aside
    m.k(4.5, weight=.3, sink=.10, pelvis=(-26, 0, 0), chest=(-22, -8, -4), handL=(.30, .50, -.06), handR=(-.22, .30, -.16), elbowL=36, poseL='push', gripL='water', gripR='water')
    m.k(9, weight=.65, sink=.20, pelvis=(-70, 4, 0), chest=(-84, 2, -8), handL=(.10, .46, .06), handR=(-.36, .16, -.22), elbowL=60, elbowR=40, poseL=((-.8, .6, .2), (-.2, .3, -.9)))
    # back to the enemy, leg folded under
    m.k(14, weight=1, sink=.13, pelvis=(-150, 14, 0), chest=(-182, 18, 0), handL=(.22, .34, -.06), handR=(-.24, .26, -.22), elbowR=20)
    m.k(18.5, sink=.09, heelL=8, pelvis=(-196, 14, 0), chest=(-222, 14, 0), tip_pelvis=(0, -36), tip_chest=(0, -44))
    m.k(21.5, pelvis=(-202, 14, 0), chest=(-226, 14, 0), tip_pelvis=(0, -36), tip_chest=(0, -46))
    m.k(14, legR=(.04, .22, -.52), flexR=-5, kneeR=2)
    m.kick(18.6, 'R', (-.04, 1, .26), flex=-14).kick(20, 'R', (-.04, 1, .26), NEARLY, flex=-14)
    m.k(25, sink=.12, pelvis=(-238, 8, 0), chest=(-262, 10, 0), tip_pelvis=(0, -10), tip_chest=(0, -14), legR=(.14, .16, -.44), flexR=12)
    m.k(18.6, **arm('L', (.45, .85, .15), (-.1, .3, -1)), **arm('R', (.55, -.25, -.75), (0, .1, -1), .92)).k(18, gripL='balance', gripR='balance')
    # round and home: the free leg draws a low half circle, the palms follow it
    m.k(30, sink=.14, pelvis=(-320, 6, 0), chest=(-336, 8, 0), tip_pelvis=(0, 0), tip_chest=(0, 0), legR=(.34, .02, -.76), flexR=30)
    m.reach(29, 'L', (.75, .55, .1), (0, .3, -1)).reach(29, 'R', (-.9, .2, .1), (0, .3, -1))
    m.k(36, weight=.75, sink=.25, heelL=0, pelvis=(-394, 6, 0), chest=(-418, 9, -3), handL=(.18, .52, .02), handR=(-.46, .08, -.10), poseL='push', poseR='balance', gripL='water', gripR='water')
    m.k(42, weight=.5, sink=.11, chest=(-404, 8, 0), handL=(.34, .44, -.06), handR=(-.34, .24, -.24), poseL='down', poseR='lift')
    m.guard(50, travel=T, pelvis=(-380, 1.5, 0), chest=(-387, 6.4, 0))
    m.event(5, 'slip', hand='l').event(19, 'wind_kick', foot='r')
    return m.window('immune', 4, 13).hit(18, 21, 'foot_r', .4, reach=5., damage=18, push=4.).cancel(34, 50).combo('Air_Tornado_Sweep_Kick', 24, 44).cost(12, 1.6)


# ------------------------------------------------------------------------------------------------------------------------- wind
def blade_volley():
    """Three cuts out of one stream: the rear hand sweeps across, the turn it leaves behind throws the front hand back the other way, and both
    cross low and tear apart on a long step."""
    m, T = Air('Air_Blade_Volley', 62, 'Wind blade volley'), .62
    m.step('R', 5, 12, (-.16, .02, -24), lift=.05, heel=16).step('L', 14, 21, (.20, .15 + .40, 8), lift=.06, heel=18)
    m.step('L', 27, 34, (.18, .15 + T, 4), lift=.07, heel=20).step('R', 45, 53, m.home('R', (0, T)), lift=.05).pivot('L', 46, 52, 0)
    # wind up over the rear hip
    m.k(5, weight=.6, sink=.09, pelvis=(-40, 4, -2), chest=(-66, 4, -5), **arm('R', (.85, -.3, .35), (0, .3, -1)), handL=(.12, .46, .0), elbowL=50, poseL='down', gripL='spear', gripR='spear')
    # first: right hand, from the outside across
    m.k(11, weight=.7, sink=.17, pelvis=(4, 8, 0), chest=(8, 10, 3), **arm('R', (.35, .95, .08), (-.4, .1, -.9)), handL=(.36, .22, -.24), poseL='press')
    m.k(14.5, weight=.55, sink=.18, pelvis=(20, 8, 2), chest=(46, 10, 5), **arm('R', (-.55, .8, -.2), (-.4, -.2, -.9), .95), handL=(.42, .10, -.12), elbowL=60)
    # second: the left one comes back over it
    m.k(17, weight=0, chest=(40, 6, 4), **arm('L', (.8, .1, .45), (0, .3, -1)))
    m.k(21, weight=.75, sink=.21, pelvis=(-10, 9, 0), chest=(-12, 12, -3), **arm('L', (.30, .95, .08), (-.4, .1, -.9)), handR=(-.32, .20, -.26), poseR='press', heelR=26)
    m.k(24.5, weight=.6, pelvis=(-28, 8, -3), chest=(-52, 10, -7), **arm('L', (-.45, .85, -.25), (-.4, -.2, -.9), .95), handR=(-.40, .06, -.20), elbowR=60)
    # third: both gather under the ribs ...
    m.k(29, weight=.1, sink=.24, pelvis=(-34, 12, 0), chest=(-44, 24, -3), handL=(.02, .40, -.26), handR=(.0, .33, -.16), elbowL=64, elbowR=60, heelR=0,
        poseL=((-.75, .6, .1), (-.2, .1, 1)), poseR=((-.75, .6, .1), (-.2, .1, -1)))
    # ... and fly apart
    m.k(34.5, weight=.85, sink=.27, pelvis=(-4, 4, 0), chest=(2, 2, 0), heelR=32, **arm('L', (.55, .85, .32), (.2, .4, -.9), 1.04), **arm('R', (.6, .8, .12), (.2, .4, -.9), 1.04))
    m.k(38, weight=.9, sink=.25, pelvis=(2, 1, 0), chest=(6, -6, 0), heelR=42, **arm('L', (.95, .15, .35), (.1, .5, -.8), 1.04), **arm('R', (1, .05, .0), (.1, .5, -.8), 1.02))
    m.k(46, sink=.12, weight=.75, pelvis=(-8, 4, 0), chest=(-8, 7, 0), **arm('L', (.8, .5, -.15), (0, .2, -1)), **arm('R', (.8, .5, -.3), (0, .2, -1)), gripL='water', gripR='water')
    m.guard(62, travel=T)
    m.event(11, 'wind_blade', hand='r').event(21, 'wind_blade', hand='l').event(34, 'wind_blade', at=(0, T + .6, 1.3))
    m.hit(10, 13, 'hand_r', .45, reach=8, damage=8, push=.6).hit(20, 23, 'hand_l', .45, reach=8, damage=8, push=.6)
    return m.hit(33, 37, (0, 1.5, 1.3), .9, reach=9, damage=12, push=2.).cancel(44, 62).combo('Air_Wind_Tunnel', 36, 54).cost(20, 2.4)


def wind_tunnel():
    """Winds a ball of air at the rear hip, drives it out along both arms and keeps it blowing: the hands turn round each other like the two ends of a
    rope while the body leans against the push. When it lets go, he rocks back."""
    m, T = Air('Air_Wind_Tunnel', 76, 'Wind tunnel'), .40
    m.step('L', 5, 11, (.18, .20, 10), lift=.08, heel=24).step('L', 15, 23, (.20, .28 + T, -4), lift=.06, heel=20).pivot('R', 16, 23, -58)
    m.step('L', 56, 63, m.home('L', (0, T)), lift=.04).step('R', 62, 70, m.home('R', (0, T)), lift=.05)
    ball = lambda f, a, r=.15: m.k(f, handL=(-.10 + r * np.cos(a), .38, -.20 + r * np.sin(a)), handR=(-.30 - r * np.cos(a), .24, -.20 - r * np.sin(a)))
    # the ball at the hip, hands circling
    m.k(4, weight=.35, sink=.07, pelvis=(-26, 4, 0), chest=(-34, 6, 0), handL=(.40, .40, .06), handR=(-.24, .34, -.24), gripL='ball', gripR='ball')
    ball(9, 1.3), ball(12.5, 0.), ball(16, -1.0, .13)
    m.k(9, weight=.15, sink=.16, pelvis=(-44, 5, -2), chest=(-68, 8, -5), poseL=((-.8, .5, -.2), (-.1, .1, -1)), poseR=((-.3, .9, .0), (-.1, .1, 1)), elbowL=66, elbowR=40)
    m.k(16, weight=0, sink=.24, pelvis=(-54, 5, -4), chest=(-88, 6, -8), elbowL=70, elbowR=50)
    # out: hips, chest, palms
    m.k(22, weight=.75, sink=.27, pelvis=(-6, 11, 0), heelR=16)
    m.k(23, chest=(4, 17, 0), **arm('L', (-.18, 1, .12), 'push', 1.02), **arm('R', (-.18, 1, -.10), 'push', 1.02), gripL='splay', gripR='splay', elbowL=48, elbowR=48)
    # it blows: two and a half turns of the hands, the body gives and pushes again
    for i, f in enumerate(range(26, 48, 3)):
        a = np.pi / 2 - np.pi * .66 * (i + 1)
        x, z = np.cos(a), np.sin(a)
        L, R = (-.20 + .24 * x, 1, .02 + .24 * z), (-.20 - .24 * x, 1, .02 - .24 * z)
        m.k(f, **arm('L', L, ((.5 * x, .45, .75 + .25 * z), (-.2, 1, -.2)), .98), **arm('R', R, ((-.5 * x, .45, .75 - .25 * z), (-.2, 1, -.2)), .98))
    m.k(29, weight=.82, sink=.28, pelvis=(-4, 14, 0), chest=(7, 21, 1)).k(34, weight=.74, sink=.265, pelvis=(-8, 11, 0), chest=(0, 16, -2))
    m.k(39, weight=.84, sink=.285, pelvis=(-3, 14, 0), chest=(8, 22, 2)).k(44, weight=.76, sink=.27, pelvis=(-7, 12, 0), chest=(1, 17, -1))
    m.k(48, weight=.88, sink=.29, pelvis=(0, 15, 0), chest=(10, 25, 0), heelR=26, **arm('L', (-.05, 1, .05), 'push', 1.05), **arm('R', (-.05, 1, .05), 'push', 1.05), gripL='burst', gripR='burst')
    # it is gone: he rocks back and lets the arms float down
    m.k(55, weight=.25, sink=.13, pelvis=(-20, 0, 0), chest=(-20, -5, 0), heelR=0, **arm('L', (.55, .75, .45), (.1, .5, -.8)), **arm('R', (.6, .75, .35), (.1, .5, -.8)), gripL='water', gripR='water')
    m.k(64, sink=.08, weight=.5, chest=(-28, 8, 0), handL=(.48, .34, -.18), handR=(-.38, .28, -.26), poseL='press', poseR='press')
    m.guard(76, travel=T)
    m.event(9, 'gather', hand='r').event(23, 'tunnel', at=(0, 1.3, 1.25)).event(49, 'off')
    return m.hit(24, 49, (0, 2.2, 1.25), .8, reach=9, damage=20, push=6.).cancel(56, 76).cost(26, 5)


def cyclone_shield():
    """Walks once round the smallest circle there is, toes in, toes out, one palm above and one below; the wall of wind closes behind the hands, and both
    palms hold it."""
    m = Air('Air_Cyclone_Shield', 70, 'Cyclone shield')
    m.step('L', 3, 9, (.14, .12, 62), lift=.05, heel=16).pivot('L', 11, 18, 118)
    m.step('R', 10, 18, (.03, .34, 158), lift=.06, heel=18).pivot('R', 20, 28, 214)
    m.step('L', 19, 27, (-.15, .08, 262), lift=.06, heel=18).pivot('L', 28, 35, 300)
    m.step('R', 27, 36, (-.22, -.20, 308), lift=.06, heel=18, around=100, tuck=.26).step('L', 35, 42, (.19, .19, 358), lift=.05, heel=16)
    m.step('R', 57, 63, m.home('R', turn=0)[:2] + (326,), lift=.04).step('L', 61, 66, m.home('L')[:2] + (360,), lift=.03)
    m.spiral(4, 41, 1, whips=((14, 24),))
    # the coil
    m.k(4, weight=.3, sink=.07, pelvis=(-26, 3, 0), chest=(-46, 5, -3), handL=(.10, .44, -.18), handR=(-.36, .22, .06), poseL='scoop', poseR='down', elbowL=40, elbowR=60, gripL='water', gripR='water')
    # the walk: the chest is always ahead of the hips, the inner arm high, the outer one low
    m.k(11, weight=.8, sink=.17, pelvis=(-10, 4, 2), chest=(18, 4, 5), **arm('L', (.7, .55, .45), (-.1, .6, -.6)), **arm('R', (-.2, .75, -.4), (-.2, .1, 1), .85))
    m.k(19, weight=.3, sink=.19, pelvis=(-8, 4, 2), chest=(22, 2, 6), **arm('L', (.9, .3, .3), (0, .7, -.6)), **arm('R', (.55, .8, -.25), (-.1, .2, 1), .95))
    m.k(28, weight=.7, sink=.17, pelvis=(-8, 3, 1), chest=(20, -2, 4), **arm('L', (.8, .35, -.35), (0, .3, 1)), **arm('R', (.8, .35, .5), (0, .7, -.6)))
    m.k(35, weight=.4, sink=.16, pelvis=(-12, 3, 0), chest=(6, 2, 0), **arm('L', (.2, .75, -.45), (-.2, .3, 1), .85), **arm('R', (.45, .55, .75), (0, .8, -.4)))
    # it stands: one palm up, one down, sunk into both knees
    m.k(42, weight=.5, sink=.25, pelvis=(-12, 5, 0), chest=(-8, 6, 0), handL=(.24, .46, .17), handR=(-.22, .45, -.22), poseL=((-.15, .35, .92), (.1, 1, -.3)), poseR=((.25, .55, -.70), (.0, .9, .3)),
        elbowL=66, elbowR=52, gripL='splay', gripR='splay')
    m.k(49, sink=.27, chest=(-12, 8, 0), handL=(.26, .49, .19), handR=(-.24, .48, -.24)).k(55, sink=.25, chest=(-10, 5, 0), handL=(.27, .47, .18), handR=(-.25, .46, -.23))
    # the wall opens like a curtain
    m.k(61, sink=.10, **arm('L', (.8, .55, .05), (0, .4, -1)), **arm('R', (.8, .55, -.1), (0, .4, -1)), elbowL=40, elbowR=40, gripL='water', gripR='water')
    m.guard(70)
    m.event(6, 'gather').event(20, 'cyclone_wall').event(42, 'shield').event(57, 'off')
    return m.window('block', 12, 57).cancel(56, 70).cost(20, 4)


def updraft_launch():
    """Sinks deep with both hands at the ground, then unrolls from the feet up onto one leg like a crane, and the palms throw the air, and whoever
    stands in it, at the sky."""
    m, T = Air('Air_Updraft_Launch', 56, 'Updraft launch'), .30
    m.step('L', 4, 11, (.20, .24 + T, 6), lift=.07, heel=20).free('R', 20, 40, m.home('R', (0, T)), out=4, into=7).step('L', 44, 50, m.home('L', (0, T)), lift=.03)
    # the hands circle out and down as the body sinks
    m.k(5, weight=.3, sink=.06, pelvis=(-24, 2, 0), chest=(-30, 0, 0), **arm('L', (.7, .5, .45), (0, .4, -1)), **arm('R', (.75, .4, .4), (0, .4, -1)), gripL='water', gripR='water')
    m.k(10, weight=.35, sink=.27, pelvis=(-26, 18, 0), chest=(-34, 34, -2), **arm('L', (.8, .2, -.5), (-.2, .2, -1)), **arm('R', (.85, .0, -.5), (-.2, .2, -1)))
    m.k(15.5, weight=.72, sink=.42, pelvis=(-16, 30, 0), chest=(-14, 56, 0), look=(0, 2.4, .7), handL=(.16, .28, -.50), handR=(-.10, .24, -.50), elbowL=36, elbowR=36,
        poseL=((-.5, .85, -.1), (-.2, .1, 1)), poseR=((-.5, .85, -.1), (-.2, .1, 1)), gripL='scoop', gripR='scoop')
    # feet, hips, chest, hands
    m.k(20, weight=1, sink=.16, pelvis=(-4, 8, 0), chest=(2, 20, 0), handL=(.18, .50, -.16), handR=(-.12, .46, -.24), look=(0, 3, 1.6))
    m.k(24, sink=-.03, heelL=30, pelvis=(4, -5, 0), chest=(10, -12, 0), look=(0, 3.4, 2.8), **arm('L', (.12, .55, .85), (-.2, -.5, .8), 1.08), **arm('R', (.05, .65, .75), (-.2, -.5, .8), 1.05))
    m.k(22, legR=(.03, .10, -.70), flexR=30).k(25, legR=(.04, .48, -.22), flexR=40, kneeR=6)
    m.k(29, sink=-.01, heelL=26, pelvis=(6, -6, 0), chest=(12, -16, 0), look=(0, 3.4, 3.2), legR=(.05, .46, -.25), flexR=42, **arm('L', (.25, .1, 1), (.5, .3, .7), 1.16), **arm('R', (.15, .25, 1), (.5, .3, .7), 1.14),
        gripL='burst', gripR='burst')
    # the arms fall open, the knee comes down last
    m.k(36, sink=.06, heelL=8, pelvis=(-6, 0, 0), chest=(-4, -2, 0), look=(0, 4 + T, 2.), legR=(.06, .20, -.62), kneeR=8, flexR=26, **arm('L', (.9, .25, .4), (0, .3, -1)), **arm('R', (.9, .2, .4), (0, .3, -1)), gripL='balance', gripR='balance')
    m.k(43, sink=.17, heelL=0, weight=.6, pelvis=(-18, 7, 0), chest=(-20, 13, 0), look=(0, 4 + T, 1.62), handL=(.50, .34, -.24), handR=(-.42, .26, -.28), poseL='press', poseR='press', gripL='water', gripR='water')
    m.guard(56, travel=T)
    m.event(15, 'gather', at=(0, .9, .1)).event(23, 'updraft', at=(0, 1.3, .0))
    return m.hit(22, 29, (0, 1.4, 1.1), .9, reach=3.5, damage=14, push=1.).cancel(41, 56).combo('Air_Butterfly_Kick', 28, 48).cost(18, 3)


def glider_hover():
    """Hangs on the wind: the body slants forward, the arms carry like wings and the legs trail; every gust lifts one wing, and hips and feet answer it a
    little later."""
    m = Air('Air_Glider_Hover', 73, 'Glider hover', loop=True)
    m.blend = .3
    m.free('L', None, None).free('R', None, None).float(-99, 999)
    m.k(1, hips=(0, 0, 1.52), pelvis=(0, 46, 0), chest=(0, 38, 0), look=(0, 5, 1.7), legL=(.06, -.20, -.86), legR=(.05, -.02, -.70), kneeL=6, kneeR=8, flexL=44, flexR=48,
        **arm('L', (1, .02, .16), (0, .12, -1), 1.02), **arm('R', (1, .02, .16), (0, .12, -1), 1.02), gripL='balance', gripR='balance', elbowL=70, elbowR=70)
    # one long bank to either side, two breaths of the wind under it
    m.wave('hips', (.10, 0, 0), 1).wave('hips', (0, .05, 0), 1, .3).wave('hips', (0, 0, .055), 2, .1)
    m.wave('chest', (3, 0, 11), 1, .06).wave('chest', (0, 5, 0), 2, .35).wave('pelvis', (2, 0, 8), 1, -.04).wave('pelvis', (0, 5, 0), 2, .22)
    m.wave('handL', (0, .03, .07), 2, .30).wave('handR', (0, .03, .07), 2, .24).wave('pointL', (0, 0, .22), 2, .16).wave('pointR', (0, 0, .22), 2, .10)
    m.wave('legL', (.03, .07, 0), 1, .55).wave('legL', (0, .06, .02), 2, .0).wave('legR', (.03, -.09, .03), 1, .5).wave('legR', (0, .06, 0), 2, .9)
    m.wave('flexL', (8,), 2, .8).wave('flexR', (8,), 2, .7)
    return m.event(1, 'hover').cancel(1, 73).cost(0, 0)


def spiral_counter():
    """Bagua's palm change: steps off the line, the front hand meets the blow and winds round it, the turn of the waist leads it past, and the rear palm drills
    up through the opening."""
    m, T = Air('Air_Spiral_Counter', 56, 'Spiral counter'), .36
    m.step('L', 3, 9, (.30, .16, -30), lift=.05, heel=16).pivot('R', 4, 11, -64)
    m.step('R', 18, 26, (.06, .52, 24), lift=.06, heel=18).pivot('L', 18, 27, 34)
    m.step('R', 38, 46, m.home('R', (0, T)), lift=.06, heel=20).step('L', 44, 51, m.home('L', (0, T)), lift=.05, heel=14)
    # it meets the blow outside
    m.k(4, weight=.4, sink=.06, pelvis=(-16, 3, 0), chest=(-12, 3, 0), handL=(.42, .40, .06), handR=(-.14, .34, -.24), elbowL=34, gripL='water', gripR='water', poseR='scoop')
    m.k(9, weight=.75, sink=.15, pelvis=(-30, 2, 3), chest=(-40, -4, 5), handL=(.16, .50, .16), handR=(-.08, .34, -.20), elbowL=52, poseL=((-.15, .5, .85), (-.85, .4, -.1)))
    # winds round it: over, outside, under
    m.k(13, weight=.65, sink=.19, pelvis=(-48, 3, 1), chest=(-72, -4, 2), handL=(-.02, .50, .06), elbowL=66, poseL=((-.55, .8, .1), (-.5, .1, -.85)), handR=(-.16, .30, -.20))
    m.k(17, weight=.75, sink=.23, pelvis=(-50, 5, -2), chest=(-80, 6, -6), handL=(.02, .44, -.24), handR=(-.34, .14, -.20), elbowL=58, elbowR=36, poseL=((-.55, .75, -.3), (-.2, -.1, 1)), poseR=((-.2, .9, .3), (-.1, .1, 1)))
    # through: the rear side becomes the front
    m.k(22, weight=1, sink=.22, pelvis=(-6, 6, 0), chest=(-18, 10, -3), handL=(.18, .36, -.26), handR=(-.12, .40, -.12), elbowR=30)
    m.k(26, weight=.45, sink=.21, pelvis=(38, 5, 0), heelL=20)
    m.k(27, chest=(68, 4, -4), **arm('R', (.70, .68, .16), ((-.1, .4, .9), (.4, .9, -.2)), 1.04), handL=(.40, .10, -.28), poseL='press', elbowL=50, elbowR=36, gripR='splay')
    m.k(31, weight=.30, sink=.23, pelvis=(44, 5, 0), chest=(74, 5, -5), heelL=30, **arm('R', (.78, .62, .22), ((.0, .4, .9), (.4, .9, -.2)), 1.05), handL=(.46, .02, -.22))
    # the last of the spiral runs out in a wide arc
    m.k(38, weight=.65, sink=.13, heelL=0, pelvis=(16, 4, 0), chest=(20, 6, 0), **arm('R', (.75, .5, .45), (0, .5, -.9)), **arm('L', (.85, .4, -.1), (0, .2, -1)), gripR='water')
    m.k(46, weight=.4, sink=.08, chest=(-22, 8, 0), handL=(.44, .38, -.14), handR=(-.30, .36, -.10), poseL='down', poseR='down')
    m.guard(56, travel=T)
    m.event(8, 'catch', hand='l').event(16, 'spiral').event(27, 'return', hand='r')
    return m.window('block', 5, 20).hit(26, 31, 'hand_r', .5, reach=6, damage=18, push=4.).cancel(36, 56).combo('Air_Crescent_Kick', 29, 48).cost(14, 2)


def hurricane_finisher():
    """The whole sky in three breaths: draws the wind in low, turns twice through it while the arms climb, leaps up into the eye of the storm and hangs there
    wide open, and brings all of it down through both palms."""
    m, T = Air('Air_Hurricane_Finisher', 124, 'Hurricane'), .60
    up, down, m.life = 60, 86, .6
    # one: draws it in
    m.step('L', 5, 13, (.34, .16, 14), lift=.06, heel=18)
    m.k(6, weight=.35, sink=.07, pelvis=(-18, 2, 0), chest=(-22, -2, 0), **arm('L', (.9, .35, .35), (0, .3, -1)), **arm('R', (.9, .3, .3), (0, .3, -1)), gripL='water', gripR='water')
    m.k(14, weight=.55, sink=.30, pelvis=(-12, 14, 0), chest=(-14, 26, 0), look=(0, 3.4, 1.2), **arm('L', (.8, .45, -.45), (-.4, .3, -.8)), **arm('R', (.8, .45, -.45), (-.4, .3, -.8)))
    m.k(21, weight=.35, sink=.34, pelvis=(-24, 14, 0), chest=(-40, 24, -3), handL=(.10, .42, -.12), handR=(-.14, .36, -.34), elbowL=66, elbowR=36, poseL=((-.8, .6, -.1), (0, .1, -1)), poseR=((-.6, .8, .0), (0, .1, 1)),
        gripL='ball', gripR='ball')
    m.k(26, weight=.7, sink=.30, pelvis=(-34, 8, 0), chest=(-68, 10, -4), handL=(.02, .46, -.02), handR=(-.38, .10, -.26), look=(0, 4, 1.6))
    # two: twice round on the left foot, the free leg first wide and low, then drawn in
    m.spiral(26, 57, 2, whips=((31, 39), (45, 52)))
    m.pivot('L', 27, 55, 726).free('R', 29, 54, (-.20, -.06, 698), out=4, into=6)
    m.k(30, weight=1, sink=.22, heelL=14, pelvis=(-8, 8, 0), chest=(20, 14, 4), **arm('L', (.95, .1, -.1), (0, .2, -1)), **arm('R', (.8, .4, -.35), (0, .2, -1)), legR=long((.56, -.22, -.62), NEARLY), flexR=30, gripL='balance', gripR='balance')
    m.k(37, sink=.14, heelL=20, pelvis=(0, 5, 0), chest=(20, 4, 4), **arm('L', (.9, .2, .35), (0, .3, -1)), **arm('R', (.95, .25, .0), (0, .3, -1)), legR=long((.52, -.06, -.66), .92))
    m.k(44, sink=.06, heelL=24, pelvis=(0, 1, 0), chest=(16, -4, 2), **arm('L', (.45, .3, .85), (-.3, .5, -.6), 1.1), **arm('R', (.6, .55, .55), (-.2, .5, -.7), 1.03), legR=(.14, .30, -.46), kneeR=30, flexR=40)
    m.k(50, **arm('L', (.75, .45, .45), (-.1, .3, -.9)), **arm('R', (.8, .4, .35), (-.1, .3, -.9))).k(51, sink=.08, heelL=10, chest=(4, -2, 0), legR=(.05, .02, -.82), kneeR=8, flexR=16)
    # three: down into the knees, and up
    m.leap(up, down, L=(.24, .20 + T, 726), R=(-.24, -.10 + T, 694), dip=4, crouch=.34, land=.16, give=4, absorb=.50, into=5)
    m.airs[0] = (up, down, .62, None)
    m.air(76, down, gravity=1.5)                                  # hangs in the eye, then the storm throws him down
    m.k(56, weight=.5, heelL=0, pelvis=(-10, 20, 0), chest=(-8, 34, 0), **arm('L', (.45, .1, -.85), (-.8, 0, -.4), .9), **arm('R', (.45, .1, -.85), (-.8, 0, -.4), .9), elbowL=40, elbowR=40)
    m.k(61, pelvis=(-4, -4, 0), chest=(-2, -10, 0), look=(0, 5, 2.6), **arm('L', (.15, .45, .9), (-.5, .4, -.3), 1.12), **arm('R', (.15, .4, .9), (-.5, .4, -.3), 1.12), elbowL=50, elbowR=50,
        legL=(.02, -.08, -.90), legR=(.02, -.16, -.87), flexL=45, flexR=45)
    m.k(68, pelvis=(-6, -10, 0), chest=(-4, -22, 0), **arm('L', (.7, -.1, .75), (.3, .7, -.4), 1.12), **arm('R', (.7, -.1, .75), (.3, .7, -.4), 1.12), legL=(.06, -.30, -.70), legR=(.08, -.48, -.48), flexL=46, flexR=46,
        gripL='burst', gripR='burst')
    m.k(75, pelvis=(-6, -10, 0), chest=(-4, -24, 0), look=(0, 3.4, 1.), **arm('L', (.5, -.15, .9), (.2, .8, -.4), 1.14), **arm('R', (.5, -.15, .9), (.2, .8, -.4), 1.14), legL=(.07, -.34, -.62), legR=(.09, -.50, -.42))
    m.k(81, pelvis=(-4, 12, 0), chest=(-2, 26, 0), look=(0, 2.6, .5), **arm('L', (.15, .75, .65), (0, .8, -.6), 1.06), **arm('R', (.15, .75, .65), (0, .8, -.6), 1.06), legL=(.08, .22, -.58), legR=(.09, .04, -.58), flexL=16, flexR=16)
    m.k(down + 2, weight=.55, pelvis=(-6, 32, 0), chest=(-8, 54, 0), handL=(.34, .46, -.34), handR=(-.32, .46, -.36), poseL=((.2, .7, .65), (.1, .5, -.85)), poseR=((.2, .7, .65), (.1, .5, -.85)), gripL='splay', gripR='splay')
    m.jolt(down, .9)
    m.k(96, sink=.46, pelvis=(-8, 28, 0), chest=(-10, 48, 0), look=(0, 4 + T, 1.2), handL=(.37, .44, -.34), handR=(-.36, .44, -.35))
    # he rises out of it and the last breeze leaves his sleeves
    m.k(106, sink=.14, weight=.5, pelvis=(-12, 6, 0), chest=(-14, 8, 0), look=(0, 4 + T, 1.62), **arm('L', (.9, .4, .0), (0, .4, -1)), **arm('R', (.9, .35, -.05), (0, .4, -1)), gripL='water', gripR='water')
    m.step('R', 103, 111, m.home('R', (0, T), 720), lift=.04).step('L', 109, 116, m.home('L', (0, T), 720), lift=.03)
    m.guard(124, travel=T)
    m.event(12, 'gather').event(30, 'cyclone').event(up, 'leap').event(72, 'hold', at=(0, .3, 3.)).event(down + 1, 'hurricane', at=(0, T + .5, .1)).event(98, 'off')
    m.hit(32, 50, (0, .1, 1.1), 2., damage=10, push=-1.).hit(down + 1, down + 7, (0, T + .6, .7), 3.6, damage=44, push=8.)
    return m.window('armor', 14, down + 6).cancel(108, 124).cost(40, 12)


CLIPS = dict(Air_Gale_Push=gale_push, Air_Cyclone_Spin=cyclone_spin, Air_Scooter=scooter, Air_Wind_Leap=wind_leap, Air_Dive_Slam=dive_slam, Air_Wind_Blade=wind_blade,
             Air_Vacuum_Pull=vacuum_pull, Air_Deflect_Vortex=deflect_vortex, Air_Duel_Emote=duel_emote,
             Air_Crescent_Kick=crescent_kick, Air_Butterfly_Kick=butterfly_kick, Air_Tornado_Sweep_Kick=tornado_sweep_kick,
             Air_Flying_Double_Kick=flying_double_kick, Air_Back_Snap_Kick=back_snap_kick,
             Air_Blade_Volley=blade_volley, Air_Wind_Tunnel=wind_tunnel, Air_Cyclone_Shield=cyclone_shield, Air_Updraft_Launch=updraft_launch,
             Air_Glider_Hover=glider_hover, Air_Spiral_Counter=spiral_counter, Air_Hurricane_Finisher=hurricane_finisher)
