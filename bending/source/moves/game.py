"""Three clips that only exist under the names of the game's first version (elemental-bastions, codex/v68-combat).

That game moves and turns the player by itself and throws the root's movement away, so these clips stay on the spot and end where they
began. What they show is written with the words of moves/earth_stone.py.
"""
import numpy as np

from moves.earth_stone import AXE, BRACE, CHAMBER, DOWN, RISE, SLAB, SURF, drop, earth, key, planted, ride, strike, tremble


def rock_gauntlets():
    """Both fists go into the ground and come out in rock; the right one goes on into an uppercut, the left one falls like a hammer."""
    m = earth('Bend_E04_RockGauntlets_v01', 58, 'Rock gauntlets', drag=5)
    m.step('L', 2, 9, (.30, .40, 10), lift=.10, heel=-10)
    key(m, 5.2, both=(.40, .20, .24), pelvis=(-22, -5, 0), chest=(-30, -12, 0), pose=AXE, grip='fist', elbow=66, weight=.3)
    drop(m, 3, 12, .52, .03, give=.02)
    strike(m, 13, 1, jolt=1.2, weight=.55, pelvis=(-12, 42, 0), chest=(-14, 82, 0), look=(0, 2.4, .4), both=(.262, .175, -.55), pose=DOWN, elbow=42)
    key(m, 17, sink=.50, chest=(-24, 74, -6), pelvis=(-24, 36, 0), handL=(.24, .20, -.48), handR=(-.24, .06, -.55), pose=DOWN, elbow=30, weight=.45)
    tremble(m, 13, 20, 1.4)
    key(m, 20.5, handR=(-.30, .16, -.44), poseR=((0, .75, -.65), (-.2, .65, .75)), handL=(.24, .36, -.06), poseL='fist', pitch=42, elbowR=18)
    strike(m, 25, 2, jolt=.6, stop=False, weight=.80, lean=(0, .03), sink=.03, pelvis=(14, -6, 3), chest=(32, -14, 9), look=(0, 4, 1.7), handR=(-.12, .40, .28), handL=(.30, .04, -.22),
           poseR=RISE, poseL=CHAMBER, elbowR=28, heelR=36)
    key(m, 28, handR=(-.08, .26, .47), poseR=RISE, chest=(42, -17, 10), sink=-.01, heelR=38, handL=(.44, -.04, -.10), elbowL=62)
    key(m, 33, weight=.30, sink=.10, pelvis=(-22, -4, 0), chest=(-34, -14, -6), handL=(.44, .08, .34), handR=(-.20, .38, .14), poseL=AXE, poseR='fist', elbowL=76, heelR=8)
    key(m, 36, handL=(.22, .02, .50), poseL=AXE, chest=(-36, -20, -6), elbowL=60)
    m.step('L', 33, 40, (.24, .66, 4), lift=.16, heel=-12, stamp=True)
    strike(m, 41, 1.5, jolt=1.6, weight=.82, lean=(0, .02), sink=.40, pelvis=(-2, 24, 0), chest=(-12, 48, 6), look=(0, 3, .8), handL=(.05, .50, -.16), handR=(-.32, -.08, -.24),
           poseL=((-.05, .85, -.55), (-1., .0, .1)), poseR=CHAMBER, grip='fist', elbowL=44, elbowR=26, heelR=34)
    key(m, 43, sink=.42, chest=(-16, 54, 5), pelvis=(-5, 26, 0), handL=(.05, .50, -.21), handR=(-.32, -.11, -.22))
    key(m, 46, sink=.35, chest=(-13, 39, 4), pelvis=(-6, 20, 0), handL=(.08, .46, -.20), handR=(-.32, -.02, -.24))
    m.step('L', 46, 53, (.175, .15, 0), lift=.06, heel=14)
    key(m, 49.5, weight=.35, sink=.16, pelvis=(-16, 6, 0), chest=(-22, 10, 0), look=(0, 4, 1.6), both=(.52, .26, -.26), pose=((.55, .55, -.6), (0, .5, -.85)), grip='splay', elbow=56, heelR=6)
    key(m, 53, sink=.05, both=(.42, .34, -.16), pose='guard', grip='soft', elbow=36, heelR=0)
    m.event(13, 'gloves').event(25, 'uppercut', hand='r').event(41, 'hammer', hand='l').event(49, 'off')
    m.hit(24, 27, 'hand_r', .4, reach=2., damage=18, push=1.2).hit(40, 43, 'hand_l', .45, reach=2., damage=30, push=3.5)
    return m.window('armor', 8, 41).cancel(46, 58).cost(22, 3).guard(58)


def stone_ride():
    """Stamps a slab loose, hops on side on, carves deep to the left and to the right, brakes on the back foot and hops down again."""
    m = ride('Bend_S03_StoneRide_v01', 73, 'Stone ride')
    m.grounded = False
    m.k(1, root=(0, 0, 0, 0, 0, 0)).k(9, root=(0, 0, 0, 0, 0, 0)).k(11, root=(0, .02, .05, 0, -3, 1)).k(17, root=(.0, .08, SLAB, 0, -5, -2)).k(24, root=(.02, .2, SLAB, 3, 0, 1))
    m.k(32, root=(.16, .32, SLAB, 26, 0, 22)).k(36, root=(.14, .38, SLAB, 23, 0, 19)).k(45, root=(-.16, .42, SLAB, -26, 0, -22)).k(49, root=(-.14, .38, SLAB, -22, 0, -18))
    m.k(56, root=(0, .16, .24, 0, -9, 0)).k(62, root=(0, .02, .0, 0, 0, 0)).k(73, root=(0, 0, 0, 0, 0, 0))
    m.step('L', 2, 9, (.21, .20, -6), lift=.40, heel=22, stamp=True)
    m.k(3, weight=.10).k(8, sink=.13)
    key(m, 6, sink=.0, pelvis=(-22, -2, -4), chest=(-26, -6, -4), both=(.44, .20, .16), pose=AXE, grip='fist', elbow=68)
    m.k(9, sink=.20).jolt(9, 1.4)
    key(m, 11.5, weight=.5, sink=.26, pelvis=(-26, 12, 0), chest=(-30, 28, 0), look=(0, 3, .9), both=(.42, .26, -.32), pose='press', grip='splay', elbow=48)
    key(m, 15.5, sink=.36, pelvis=(-34, 16, 0), chest=(-36, 32, 0), both=(.46, .10, -.34), pose='press', elbow=50)
    m.air(18, 24).free('L', 18, 24, SURF['feet'][0], out=2, into=3).free('R', 18, 25, SURF['feet'][1], out=2, into=3)
    m.k(18, sink=.05, heelL=36, heelR=40, legL=(.12, .16, -.80), legR=(.16, -.10, -.78)).k(21, legL=(.18, .22, -.68), legR=(.20, -.06, -.64)).k(24, heelL=8, heelR=8).k(27, heelL=0, heelR=0)
    key(m, 20.5, pelvis=(-54, 4, 0), chest=(-44, 4, 2), look=(0, 5, 1.3), handL=(.56, .20, .14), handR=(-.54, .04, .18), pose='balance', grip='balance', elbow=80)
    key(m, 27, sink=.40, pelvis=(-66, 12, -2), chest=(-54, 18, -1), handL=(.58, .24, -.08), handR=(-.52, .04, .04))
    key(m, 33, sink=.46, weight=.55, pelvis=(-60, 4, 10), chest=(-20, 6, 14), look=(2.6, 4, .8), handL=(.50, .10, -.38), handR=(-.44, .28, .28), poseL='press', poseR='wide', elbowL=60)
    key(m, 39.5, sink=.28, weight=.5, pelvis=(-66, 10, 0), chest=(-52, 14, 0), look=(0, 5, 1.2), handL=(.58, .24, .06), handR=(-.54, .06, .02), pose='balance', elbow=78)
    key(m, 46, sink=.46, weight=.45, pelvis=(-72, 30, -4), chest=(-86, 44, -6), look=(-2.6, 3.8, .7), handL=(.40, .34, .22), handR=(-.40, .22, -.46), poseL='wide', poseR='press', elbowR=56)
    key(m, 54, sink=.34, weight=.22, pelvis=(-52, 4, 0), chest=(-60, 4, -4), look=(0, 5, 1.3), handL=(.56, .28, .06), handR=(-.54, -.02, .10), pose='balance', elbow=76)
    m.k(26, lean=(0, 0)).k(32, lean=(.26, 0)).k(35, lean=(.22, 0)).k(45, lean=(-.26, 0)).k(48, lean=(-.22, 0)).k(55, lean=(0, 0))
    m.air(57, 63).free('L', 57, 63, m.home('L'), out=2, into=3).free('R', 57, 63, m.home('R'), out=2, into=3)
    m.k(57, sink=.16, heelL=34, heelR=34, legL=(.10, .14, -.80), legR=(.10, -.08, -.80)).k(60, legL=(.08, .16, -.76), legR=(.10, -.08, -.74)).k(63, heelL=12, heelR=12, sink=.10).k(66, heelL=0, heelR=0)
    key(m, 60, weight=.5, pelvis=(-30, 4, 0), chest=(-34, 8, 0), both=(.48, .20, .14), pose='balance', elbow=72)
    m.jolt(63, 1.1)
    key(m, 66.5, sink=.27, pelvis=(-22, 12, 0), chest=(-26, 26, 0), look=(0, 4, 1.4), both=(.42, .30, -.32), pose='press', grip='soft', elbow=46)
    m.event(9, 'stomp', foot='l').event(11, 'ride', at=(0, 0, 0)).event(63, 'land', at=(0, 0, 0)).cancel(66, 73)
    return m.window('armor', 11, 62).cost(24, 5).guard(73)


def dodge():
    """Only the body language: the game carries him 3.4 m to his left from frame 3 to 20 and turns him once round to the left meanwhile. He
    drops into the turn, wraps the arms in, patters on the balls of the feet, keeps the eyes on the other one and opens up to brake."""
    m = earth('Bend_S04_Dodge_v01', 31, 'Dodge', drag=16)
    turn = lambda f: np.radians(np.clip((f - 3) / 17, 0, 1) * 360)
    for f, a in ((3, 0), (5, turn(5)), (7.5, np.radians(74)), (9, np.radians(70)), (11.5, 0), (14, np.radians(-70)), (16, turn(16) - 2 * np.pi), (18, turn(18) - 2 * np.pi), (20.5, 0)):
        m.k(f, look=(-4 * np.sin(a), 4 * np.cos(a), 1.35))
    m.k(3, weight=.8)
    for s, a, b, to in (('R', 2, 7, (-.12, -.10, -30)), ('L', 6, 10, (.13, .10, -4)), ('R', 9, 13, (-.14, -.06, -26)), ('L', 12, 17, (.16, .10, 2)), ('R', 16, 21, (-.24, -.10, -34))):
        m.step(s, a, b, to, lift=.07, heel=18)
    key(m, 5.5, sink=.16, pelvis=(-10, 10, 9), chest=(-2, 18, 20), handL=(.42, .30, -.02), handR=(-.10, .40, -.10), pose='blade', grip='spear', elbow=54)
    key(m, 10, sink=.29, pelvis=(-8, 14, 7), chest=(12, 30, 15), handL=(-.06, .27, -.02), handR=(.05, .23, -.18), pose=((-.75, .55, .35), (-.4, -.9, .1)), grip='soft', elbow=52)
    key(m, 15, sink=.27, pelvis=(-14, 12, 2), chest=(4, 26, 4), handL=(-.02, .30, -.03), handR=(.02, .24, -.18))
    key(m, 20.5, sink=.23, weight=.40, pelvis=(-24, 6, -6), chest=(-32, 8, -12), handL=(.56, .26, .02), handR=(-.42, .28, -.04), pose='balance', grip='balance', elbow=70)
    m.step('L', 21, 26, m.home('L'), lift=.04, heel=8).step('R', 24, 29, m.home('R'), lift=.03, heel=8)
    key(m, 26, sink=.07, pelvis=(-20, 3, 0), chest=(-28, 8, 0), handL=(.42, .34, -.12), handR=(-.20, .34, -.16), pose='guard', grip='soft', elbow=34)
    m.event(4, 'slip').event(21, 'recover').window('immune', 4, 20).cancel(21, 31)
    return m.cost(12, 1.6).guard(31)


CLIPS = {'Bend_E04_RockGauntlets_v01': rock_gauntlets, 'Bend_S03_StoneRide_v01': stone_ride, 'Bend_S04_Dodge_v01': dodge}
