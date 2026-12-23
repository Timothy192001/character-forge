"""Dodges, guards, hits, falls and recoveries: everything a fighter does when the other one has the initiative."""
import numpy as np

from motion.breathing import breathe
from motion.chain import pose
from motion.clip import Clip
from motion.impact import Grounded

# Where the balls of the feet stand (lat, fwd, yaw) in the stances that are held: wide and planted for Earth and Stone, a hand narrower for
# Water and Fire. The shared guard, in which every move starts and ends, stands narrower; the fade into a move draws the feet in.
ROOTED = ((.285, .170, 10), (-.285, -.170, -42))
POISED = ((.235, .165, 5), (-.235, -.165, -38))
GUARD_HIPS = (.033, -.110)                                        # where the hips are over the root in the shared guard: lat, fwd


def at_once(m, speed=(0., 0.)):
    """The first step comes too early, or a blow lands too hard, for the body to rest over its feet first: it leaves the guard on frame 1,
    already moving at `speed` (lat, fwd) in m/s."""
    m.still[0], m.enter, m.root_seat = False, speed, (GUARD_HIPS, None)
    m.life = .3                                                   # no time to wind up: only the follow-through and the breath of a surprise
    return m


def track(m, *places, pull=800.):
    """The way the body's middle takes over the ground: (frame, lat, fwd) and so on. Quicker than shifting weight alone could move it."""
    m.k(1, aim=(*places[0][1:], 0))
    for f, lat, fwd in places:
        m.k(f, aim=(lat, fwd, pull))
    return m.k(min(places[-1][0] + 4, m.frames), aim=(*places[-1][1:], 0))


def dodge_torso_spin():
    """Slips off the line to the left, turns right round over the left foot with the torso laid away from the blow, and whips the arms open."""
    m = Clip('Dodge_Torso_Spin', 31, 'Torso-spin dodge').flow(drag=22, alive=.6)
    m.grounded, m.life = False, .9
    S, T = .55, -.15
    track(m, (2, .02, -.057), (4, .05, -.065), (6, .14, -.08), (8, .27, -.10), (11, .46, -.13), (14, .57, -.15), (18, .60, -.17), (22, .585, -.19), (27, .57, -.205))
    m.step('L', 2, 7.5, (.67, -.03, 100), lift=.05, heel=12).pivot('R', 2, 9, 40)
    m.step('R', 8.5, 20, m.home('R', (S, T), 360), lift=.12, heel=30, around=324, tuck=.22)
    m.pivot('L', 7.5, 21, 330).step('L', 22, 27, m.home('L', (S, T), 360), lift=.03, heel=8)
    m.whirl(2.5, 22, 360, spot=(.22, .66))
    m.k(1, tip_chest=(0, 0), tip_pelvis=(0, 0))
    m.k(2.5, weight=.2).k(9, weight=1.).k(19, weight=1.0).k(24, weight=.5)
    m.k(3.5, sink=.13, pelvis=(-26, 6, 0), chest=(-42, 16, 0), tip_chest=(8, 0), handL=(.26, .32, -.18), handR=(-.14, .30, -.22))
    m.k(9, sink=.29, pelvis=(-14, 4, 0), chest=(-10, 8, 0), tip_chest=(40, 4), tip_pelvis=(16, 0), handL=(.40, .20, -.30), handR=(.02, .36, -.24))
    m.k(8, heelL=0).k(11, heelL=9).k(19, heelL=9).k(23, heelL=0)
    m.k(12.5, handL=(.08, .32, -.12), handR=(-.04, .28, -.26), elbowL=54, elbowR=40, tip_chest=(54, -4), tip_pelvis=(22, 0))
    m.k(16.5, sink=.28, chest=(-6, 4, 0), tip_chest=(50, -10), tip_pelvis=(17, 0), handL=(.30, .36, .04), handR=(-.42, .14, -.06), elbowL=74, elbowR=66)
    m.k(19.5, handL=(.60, .34, -.02), handR=(-.66, -.12, .06), poseL='wide', poseR='wide', gripL='balance', gripR='balance')
    m.k(23, sink=.17, pelvis=(-14, 5, 0), chest=(-8, 14, 0), tip_chest=(0, 0), tip_pelvis=(0, 0), handL=(.58, .22, -.20), handR=(-.52, .08, -.14))
    m.event(4, 'slip', foot='r').event(21, 'recover', foot='r').window('immune', 4, 20).cancel(22, 31).cost(12, 1.6)
    return m.guard(31, side=S, travel=T)


def ball(m, f, turn, legs=(.36, -.30), **more):
    """The tight ball of a roll on frame f, turned over by `turn`: chin on the chest, knees to the ribs, the hands at the shins."""
    out, up = legs
    return m.k(f, **{**dict(tumble=turn, pelvis=(0, -26, 0), chest=(0, 38, 0), headown=1, head=(0, 40, 0), handL=(.33, .36, -.27), handR=(-.33, .35, -.29), elbowL=44, elbowR=46,
                            poseL='clamp', poseR='clamp', gripL='ball', gripR='ball', legL=(.09, out, up), legR=(.09, out - .03, up), kneeL=9, kneeR=9, flexL=12, flexR=14), **more})


def evade(name, title, frames, go, speed, way, down=(8, 11), first='R'):
    """A dodge that rolls. The body is on its way on frame 1, a ball by frame 8, and back on guard before the other one has turned. go: how
    far (lat, fwd). way: rows (frame, share of it that the body's middle has covered). down: first and last frame on the back. first: the foot that
    lets go on 5, the other one follows on 6; both slam down on 16."""
    m = at_once(Clip(name, frames, title).flow(drag=16, alive=.3), speed)
    m.grounded, m.blend = False, .05
    places = [(f, GUARD_HIPS[0] * (1 - u) + (go[0] + .02) * u, (GUARD_HIPS[1] + .053) * (1 - u) + (go[1] - .057) * u) for f, u in way]
    track(m, *places)
    for f, lat, fwd in places:                                    # what lies on the ground follows `hips`, so both say the same
        m.k(f, hips=(lat, fwd, .3))
    m.k(frames, hips=(*go, 1.03)).lie(*down, into=3, out=5)
    for s in 'LR':
        m.free(s, 5 if s == first else 6, 16, m.home(s, go), out=2, into=3)
    return m.event(4, 'evade', foot='r').event(16, 'land', foot='l').window('immune', 3, 16).cancel(17, frames).cost(10, .8)


def pop_up(m, go, **last):
    """Out of the ball: both feet slam down in a deep crouch on frame 16, the hands are up on 19, and the legs push him back on guard."""
    m.k(16, **{**dict(tumble=(0, -6, 0), sink=.60, pelvis=(-14, 20, 0), chest=(-20, 48, 0), headown=0, look=(go[0], 4 + go[1], 1.3), heelL=12, heelR=28, handL=(.44, .38, -.14),
                      handR=(-.34, .32, -.22), flexL=0, flexR=6), **last})
    m.k(18.5, tumble=(0, 0, 0), sink=.36, heelL=0, heelR=10, pelvis=(-18, 11, 0), chest=(-24, 26, 0), look=(go[0], 4 + go[1], 1.55), handL=(.40, .37, -.10), handR=(-.21, .33, -.17),
        elbowL=32, elbowR=38, poseL='guard', poseR='guard_rear', gripL='soft', gripR='soft')
    m.k(21, sink=.16, heelR=0, pelvis=(-20, 5, 0), chest=(-27, 13, 0))
    return m.guard(m.frames, travel=go[1], side=go[0])


DIVE = dict(elbowL=70, elbowR=60, gripL='splay', gripR='splay')


def evade_forward():
    """Dives in under the blow, rolls over the left shoulder as a tight ball and pops up on both feet, on guard."""
    go = 0, 2.3
    m = evade('Evade_Forward', 'Forward roll', 24, go, (0, 2.), ((2, .03), (4, .10), (6, .24), (8, .40), (10, .55), (12, .68), (14, .81), (16, .93), (19, 1.)))
    m.k(1, tumble=(0, -360, 0))
    m.k(3.5, sink=.30, tumble=(0, -350, 0), pelvis=(-14, 22, 0), chest=(-26, 50, 0), look=(0, 3, .6), heelL=16, heelR=40, handL=(.26, .46, .02), handR=(-.28, .44, .0), **DIVE)
    m.k(6, sink=.46, tumble=(0, -300, -8), pelvis=(-10, 2, 0), chest=(-26, 46, 0), headown=.6, head=(-14, 40, 0), handL=(.16, .44, .16), handR=(-.28, .42, .12), heelL=50, heelR=58,
        legL=(.06, .10, -.74), legR=(.06, -.06, -.78), flexL=40, flexR=44)
    ball(m, 8, (0, -225, -20))
    ball(m, 10.5, (0, -134, -16), elbowR=16)                      # the elbow stays in: a strap or sleeve would drag on the floor
    ball(m, 13, (0, -76, -6), headown=.5, legs=(.42, -.34), handL=(.38, .40, -.18), handR=(-.36, .38, -.22))
    return pop_up(m, go)


def evade_back():
    """Sits down out of the blow, rolls backwards over the right shoulder, pushes off with both hands and is on his feet again."""
    go = 0, -2.1
    m = evade('Evade_Back', 'Backward roll', 24, go, (0, -2.2), ((2, .05), (4, .16), (6, .32), (8, .45), (10, .58), (12, .70), (14, .83), (16, .95), (19, 1.)), (6, 9))
    m.k(3.5, sink=.42, tumble=(0, -14, 0), pelvis=(-14, 8, 0), chest=(-20, 40, 0), look=(0, 3, 1.2), heelL=0, heelR=20, handL=(.32, .48, -.10), handR=(-.28, .46, -.14), **DIVE)
    m.k(6, sink=.70, tumble=(0, -58, 4), pelvis=(-6, -14, 0), chest=(-8, 38, 0), headown=.8, head=(0, 34, 0), handL=(.34, .42, -.12), handR=(-.33, .40, -.14), heelL=-8, heelR=0,
        legL=(.08, .50, -.46), legR=(.08, .44, -.46), flexL=6, flexR=10)
    ball(m, 8.5, (0, -142, 14), handL=(.30, .28, .10), handR=(-.32, .26, .12), elbowL=80, elbowR=80, poseL='push', poseR='push', gripL='splay', gripR='splay')
    ball(m, 11, (0, -226, 16), handL=(.27, .26, .22), handR=(-.29, .24, .24), elbowL=84, elbowR=84, poseL='push', poseR='push', gripL='splay', gripR='splay', legs=(.34, -.34))
    m.k(13.5, tumble=(0, -306, 4), pelvis=(-6, 0, 0), chest=(-8, 40, 0), headown=.5, head=(0, 12, 0), handL=(.30, .46, .08), handR=(-.30, .44, .06), elbowL=60, elbowR=60, legL=(.08, .28, -.44),
        legR=(.09, .16, -.48), flexL=0, flexR=10)
    pop_up(m, go, tumble=(0, -350, 0))
    return m.k(18.5, tumble=(0, -360, 0)).k(24, tumble=(0, -360, 0))


def roll_aside(name, title, way):
    """Throws the shoulders round into the dodge (way = 1: left), rolls over the near shoulder as a ball and comes out facing the other one."""
    go = 2.2 * way, 0
    near, far = ('L', 'R') if way > 0 else ('R', 'L')
    m = evade(name, title, 24, go, (2. * way, 0), ((2, .04), (4, .12), (6, .27), (8, .43), (10, .57), (12, .69), (14, .81), (16, .93), (19, 1.)), first=near)
    sg = {'L': 1, 'R': -1}
    m.k(1, tumble=(0, -360, 0))
    m.k(3.5, sink=.32, tumble=(34 * way, -348, 6 * way), pelvis=(-10 + 12 * way, 18, 0), chest=(-16 + 22 * way, 46, 0), look=(2. * way, 2., .6), heelL=30, heelR=34,
        **{'hand' + near: (.22 * sg[near], .46, .02), 'hand' + far: (.28 * sg[far], .42, -.02)}, **DIVE)
    m.k(6, sink=.48, tumble=(74 * way, -296, -10 * way), pelvis=(0, 0, 0), chest=(-10 * way, 44, 0), headown=.7, head=(-14 * way, 40, 0), heelL=54, heelR=54,
        **{'hand' + near: (.14 * sg[near], .42, .16), 'hand' + far: (.28 * sg[far], .42, .12)}, legL=(.18, .06, -.62), legR=(.18, .02, -.64), kneeL=20, kneeR=20, flexL=40, flexR=42)
    ball(m, 8, (84 * way, -225, -22 * way), legL=(.15, .36, -.32), legR=(.15, .33, -.32), kneeL=18, kneeR=18)
    ball(m, 10.5, (76 * way, -134, -18 * way), elbowR=16)
    ball(m, 13, (42 * way, -76, -8 * way), headown=.5, legs=(.42, -.34), handL=(.38, .40, -.18), handR=(-.36, .38, -.22))
    return pop_up(m, go, tumble=(8 * way, -8, 0))


def evade_left():
    return roll_aside('Evade_Left', 'Roll to the left', 1)


def evade_right():
    return roll_aside('Evade_Right', 'Roll to the right', -1)


def duck():
    """Drops away under a head-high blow with the right hand to the floor, swings through low from right to left and comes up on the other side."""
    m = at_once(Clip('Duck', 28, 'Duck and weave').flow(drag=18, alive=.5))
    m.grounded = False
    track(m, (3, -.02, -.05), (6, -.12, -.03), (10, -.10, .0), (14, .10, .0), (18, .20, -.03), (23, .07, -.056))
    m.step('R', 1.5, 6, (-.44, -.18, -44), lift=.03, heel=10).step('R', 17, 23, m.home('R'), lift=.04, heel=16)
    m.k(2.5, weight=.3, chest=(-36, 26, -8), pelvis=(-24, 14, 0), handL=(.24, .32, .02), handR=(-.17, .30, -.26))
    m.k(5, weight=.2, sink=.30, pelvis=(-26, 28, -4), chest=(-46, 60, -20), look=(0, 4, 1.2), handL=(.13, .27, .10), handR=(-.34, .30, -.34), elbowL=42, elbowR=40,
        poseR='down', gripR='splay')
    m.k(9.5, weight=.4, sink=.50, heelR=24, heelL=8, pelvis=(-20, 32, 0), chest=(-36, 66, -12))
    m.k(11.5, handR=(-.50, .36, -.24))
    m.k(14, weight=.8, sink=.46, pelvis=(-14, 28, 4), chest=(-8, 56, 16), handL=(.16, .28, .08), handR=(-.30, .40, -.26))
    m.k(18.5, weight=.85, sink=.22, heelR=10, heelL=0, pelvis=(-14, 12, 2), chest=(-6, 26, 12), look=(0, 4, 1.5), handL=(.26, .32, .0), handR=(-.18, .32, -.14), poseR='guard_rear',
        gripR='soft')
    m.k(23, weight=.55, sink=.05, heelR=0)
    m.hold('R', 7, 9, (-.74, .10, .24), point=(-.35, .75, -.55), palm=(.1, -.3, -1), into=5, out=6)
    m.event(5, 'duck').window('immune', 6, 16).cancel(17, 28).cost(8, .6)
    return m.guard(28)


def backflip():
    """Draws the front foot back, sits deep, throws the arms and goes over backwards in a round tuck; both feet land, one steps back."""
    m, go = at_once(Clip('Backflip', 44, 'Backflip').flow(drag=16, alive=.4)), -1.4
    m.step('L', 1.5, 6, (.13, -.12, -4), lift=.03, heel=10).pivot('R', 1.5, 6, -8)
    m.leap(12, 32, L=m.home('L', (0, go)), R=(-.16, go + .05, -20), dip=5, crouch=.48, up=-.06, land=.12, give=5, absorb=.58, heel=58, out=3, into=4)
    m.step('R', 36, 42, m.home('R', (0, go)), lift=.03, heel=10)
    track(m, (4, .01, -.10), (8, .0, -.13), (12, .0, -.24), (32, .0, go + .12), (36, .0, go + .01), (40, .02, go - .055))
    ear, down = ((0, .3, .95), (-1, 0, 0)), ((0, -.35, -.94), (-1, 0, 0))
    m.k(5.5, weight=.5, pelvis=(-4, 26, 0), chest=(-6, 40, 0), handL=(.34, -.12, -.46), handR=(-.34, -.12, -.46), poseL=down, poseR=down, gripL='spear', gripR='spear',
        look=(0, 4, 1.3), elbowL=10, elbowR=10)
    m.k(8, pelvis=(0, 28, 0), chest=(0, 38, 0), handL=(.28, .18, -.48), handR=(-.28, .16, -.48), tumble=(0, 0, 0))
    m.k(10.5, pelvis=(0, 6, 0), chest=(0, 6, 0), handL=(.25, .52, -.04), handR=(-.25, .51, -.07), elbowL=30, elbowR=30, poseL='blade', poseR='blade')
    m.k(13, pelvis=(0, -8, 0), chest=(0, -20, 0), handL=(.24, .20, .46), handR=(-.24, .19, .46), tumble=(0, -20, 0), look=(0, 4, 2.8), poseL=ear, poseR=ear,
        legL=(.0, -.35, -.88), legR=(.05, -.37, -.87), flexL=45, flexR=45)
    m.k(14.5, legL=(.02, -.24, -.80), legR=(.05, -.27, -.79))     # the legs trail behind the hips before they fold
    m.k(16.8, tumble=(0, -94, 0), pelvis=(0, -4, 0), chest=(0, 12, 0), handL=(.27, .42, .06), handR=(-.27, .42, .06), headown=1, head=(0, -8, 0),
        legL=(.06, .20, -.52), legR=(.06, .17, -.53), kneeL=8, kneeR=8, flexL=34, flexR=34)
    m.k(20.2, tumble=(0, -186, 0), chest=(0, 36, 0), head=(0, 16, 0), handL=(.28, .38, -.30), handR=(-.28, .38, -.30), legL=(.07, .17, -.23), legR=(.07, .15, -.23),
        elbowL=50, elbowR=50, poseL='clamp', poseR='clamp', gripL='ball', gripR='ball')
    m.k(24, tumble=(0, -276, 0), chest=(0, 34, 0), head=(0, -4, 0), legL=(.07, .20, -.26), legR=(.07, .17, -.26), handL=(.28, .38, -.28), handR=(-.28, .38, -.28))
    m.k(28.3, tumble=(0, -332, 0), chest=(0, 18, 0), headown=0, look=(0, 4, .6), handL=(.42, .30, .02), handR=(-.42, .28, -.02), legL=(.05, .24, -.74), legR=(.05, .18, -.76),
        flexL=16, flexR=16)
    m.k(31, legL=(.07, .46, -.76), legR=(.0, .40, -.78))
    m.k(32, tumble=(0, -348, 0), pelvis=(-8, 14, 0), chest=(-10, 24, 0), handL=(.50, .30, -.04), handR=(-.48, .22, .02), look=(0, 4 + go, 1.3), poseL='balance', poseR='balance')
    m.k(37, tumble=(0, -360, 0), sink=.58, pelvis=(-14, 29, 0), chest=(-22, 50, 0), handL=(.48, .30, -.24), handR=(-.44, .10, -.34))
    m.k(40.5, sink=.18, look=(0, 4 + go, 1.6))
    m.event(12, 'leap', foot='r').event(32, 'land', foot='l').window('immune', 8, 31).cancel(37, 44).cost(16, 1.4)
    return m.guard(44, travel=go).k(44, tumble=(0, -360, 0))


# ------------------------------------------------------------------------------------------------------------ guards that are held
def held(name, frames, title, **stance):
    """A guard for as long as the button is down: a loop that stands on the feet of the idle of its element, so that the game can fade from
    one into the other at any moment. The parries further down answer a blow that lands on it."""
    m = Clip(name, frames, title, loop=True, start=stance)
    m.blend = .1
    return m.window('block', 1, frames).cancel(1, frames).cost(0, 0)


def guard_earth():
    """A wall: low over both feet, chin down behind crossed forearms, and a slow breath that only makes him heavier."""
    m = held('Guard_Earth', 91, 'Earth guard', feet=ROOTED, sink=.250, weight=.52, pelvis=(-12, 7, 0), chest=(-10, 17, 0), look=(0, 4, 1.42), nod=5, shrugL=7, shrugR=7,
             handL=(-.05, .35, .12), handR=(.05, .29, .08), elbowL=30, elbowR=30, gripL='fist', gripR='fist',
             poseL=((-.66, .34, .67), (-.36, -.92, .11)), poseR=((-.66, .34, .67), (-.36, -.92, .11))).flow(drag=8, alive=.6)
    m.touch = True
    breathe(m, 2, 1.1, .1, hands=.3)
    m.wave('sink', .012, 2, .55).wave('weight', .12, 1, .1).wave('pelvis', (2, 0, 1.2), 1, .05).wave('chest', (3, 0, -1.4), 1, .0)
    for s, sg in (('L', 1), ('R', -1)):                           # the forearms push against each other, and give again
        m.wave('hand' + s, (sg * .008, .012, .006), 2, .40).wave('elbow' + s, 3, 2, .35)
    return m


def guard_water():
    """Sits back on the rear leg and stirs: the front palm meets whatever comes, the rear one waits under the elbow to lead it past."""
    m = held('Guard_Water', 97, 'Water guard', feet=POISED, sink=.185, weight=.22, pelvis=(-30, 3, 0), chest=(-34, 6, 0), look=(0, 5, 1.55), heelL=8,
             handL=(.19, .49, .10), handR=(-.06, .36, -.15), elbowL=36, elbowR=40, gripL='water', gripR='water',
             poseL=((-.16, .50, .85), (-.42, .84, -.34)), poseR=((.06, .86, .50), (-.30, .34, .89))).flow(drag=26, alive=.8)
    breathe(m, 1, 1.2, .1, hands=.6)
    m.wave('weight', .16, 1, .0).wave('pelvis', (6, 0, 1.6), 1, -.03).wave('chest', (11, 0, -2), 1, -.09).wave('sink', .016, 2, .12)
    for s, sg, ph in (('L', 1, .0), ('R', -1, .5)):               # both palms on one slow circle, half a turn apart
        m.wave('hand' + s, (sg * .060, .016, 0), 1, ph - .12).wave('hand' + s, (0, .014, .052), 1, ph - .37).wave('elbow' + s, 7, 1, ph - .3)
    return m.wave('curlL', .07, 1, .55).wave('curlR', .07, 1, .05)


def guard_fire():
    """A tight shell on the balls of the feet: both forearms up, the eyes between the fists, never two beats in one place."""
    m = held('Guard_Fire', 61, 'Fire guard', feet=POISED, sink=.155, weight=.46, lean=(0, .015), pelvis=(-20, 7, 0), chest=(-24, 19, 0), look=(0, 4.5, 1.50), nod=5, shrugL=9, shrugR=9,
             handL=(.235, .330, .125), handR=(-.150, .265, .150), elbowL=22, elbowR=18, gripL='fist', gripR='fist',
             poseL=((-.14, .22, .96), (-.86, -.46, -.10)), poseR=((-.12, .22, .96), (-.88, -.42, -.10))).flow(drag=10, alive=.8)
    m.touch = True
    hop = lambda u: np.abs(np.sin(np.pi * u)) ** 1.4 - .45        # quick at the ground, a little hang at the top
    m.k(1, heelL=8, heelR=22).wave('heelL', 7, 5, -.02, hop).wave('heelR', 8, 5, .0, hop).wave('sink', -.022, 5, .0, hop)
    breathe(m, 2, .9, .15, hands=.3)
    m.wave('weight', .20, 1, .05).wave('pelvis', (5, 0, 2.2), 1, .0).wave('chest', (9, 0, 5.5), 1, -.05).wave('chest', (0, 1.6, 0), 2, .3)
    return m.wave('handL', (.004, .010, .012), 5, -.20, hop).wave('handR', (.004, .010, .010), 5, -.26, hop).wave('elbowL', 3, 1, .2).wave('elbowR', 3, 1, .7)


def guard_air():
    """Turned side on and tall, there is hardly anything to hit: the front palm floats far out, the rear one circles behind it."""
    m = held('Guard_Air', 91, 'Air guard', sink=.060, weight=.34, pelvis=(-40, -1, -1), chest=(-62, -4, -4), look=(0, 6, 1.66), nod=-1, heelL=22, heelR=8,
             handL=(.11, .50, .13), handR=(-.02, .37, -.06), elbowL=34, elbowR=50, gripL='balance', gripR='balance',
             poseL=((-.20, .42, .89), (-.62, .74, -.24)), poseR=((.10, .62, .78), (-.52, .70, -.48))).flow(drag=24, alive=.9)
    breathe(m, 1, .8, .1, hands=.6)
    m.wave('chest', (9, 0, 2.6), 1, -.05).wave('pelvis', (4, 0, -1.2), 1, .05).wave('weight', .10, 1, .2).wave('sink', .010, 2, .1).wave('heelL', 6, 1, .3)
    for s, sg, ph in (('L', 1, .0), ('R', -1, .45)):              # a spiral that never quite closes
        m.wave('hand' + s, (.045, 0, 0), 1, ph - .05).wave('hand' + s, (0, .020, .048), 1, ph - .30).wave('elbow' + s, 8, 1, ph + .1)
    return m.wave('curlL', .06, 1, .1).wave('curlR', .06, 1, .6)


# ------------------------------------------------------------------------------------------------------------ the answer to a blow on the guard
def parry_earth():
    """Stamps into a horse stance behind crossed forearms, lets the blow run into the ground, then shoves it away with both arms."""
    m = Grounded('Parry_Earth', 38, 'Rooted parry').flow(drag=8, alive=.6)
    m.touch = True
    track(m, (9, .04, -.045), (12.5, .03, -.04), (15, .02, -.095), (18, .02, -.09), (22, .04, -.005), (26, .0, -.04), pull=400)
    m.step('L', 3, 8, (.41, .13, 16), lift=.12, heel=4, stamp=True).step('R', 7, 11, (-.38, -.17, -40), lift=.04, heel=8)
    m.step('L', 25, 31, m.home('L'), lift=.05, heel=10).step('R', 30, 36, m.home('R'), lift=.04, heel=12)
    cross = ((-.66, .34, .67), (-.36, -.92, .11))
    shove = ((-.20, .40, .90), (-.10, .95, -.28))
    m.k(5, weight=.15, sink=.06, pelvis=(-26, 3, -2), chest=(-38, 2, -3), handL=(.34, .26, -.12), handR=(-.24, .20, -.24), gripL='fist', gripR='fist', poseL='fist', poseR='fist')
    m.k(9, weight=.55, sink=.24, pelvis=(-10, 6, 0), chest=(-8, 12, 0), handL=(-.05, .34, .10), handR=(.05, .28, .06), elbowL=30, elbowR=30, poseL=cross, poseR=cross)
    m.k(12, weight=.52, sink=.30, chest=(-8, 14, 0), handL=(-.06, .36, .14), handR=(.06, .30, .10), look=(0, 4, 1.35)).stop(12, 'handL', 'handR', 'chest')
    m.k(15.8, sink=.37, pelvis=(-12, 3, 0), chest=(-12, 6, 0), handL=(-.05, .28, .08), handR=(.05, .22, .04), nod=8)
    m.k(18.6, sink=.38, pelvis=(-20, 7, 0), chest=(-30, 18, 0), handL=(.02, .28, -.02), handR=(-.02, .22, -.05), nod=3, poseL=cross, poseR=cross, gripL='fist', gripR='fist')
    m.k(20.2, pelvis=(-2, 9, 0)).k(21, weight=.68, sink=.27, chest=(4, 16, 0), handL=(.24, .51, .06), handR=(-.19, .53, .03), elbowL=58, elbowR=54, poseL=shove, poseR=shove,
        gripL='claw', gripR='claw')
    m.k(25, weight=.45, sink=.25, handL=(.28, .47, .0), handR=(-.23, .49, -.04), nod=1.1)
    m.k(30.5, weight=.72, sink=.16, pelvis=(-17, 5, 0), chest=(-23, 11, 0), handL=(.35, .20, -.28), handR=(-.27, .17, -.31), elbowL=30, elbowR=35, poseL='down', poseR='down', gripL='soft', gripR='soft')
    m.impact(13, 2.5, 0, 5, 3).impact(22, 3, .5, 6)
    m.jolt(13, 1.6).jolt(22, .8).event(8, 'stamp', foot='l').event(13, 'block', at=(0, .45, 1.4)).event(22, 'push', hand='l')
    return m.window('block', 9, 24).window('armor', 9, 20).cancel(25, 38).cost(8, .6).guard(38)


def parry_water():
    """Meets the blow with a soft wrist, sinks back on the rear leg and pours it past the right hip with the turn of the waist."""
    m = Grounded('Parry_Water', 40, 'Flowing parry').flow(drag=26, alive=1.)
    m.step('L', 24, 32, m.home('L'), lift=.045, heel=10)
    m.k(5, weight=.60, sink=.05, pelvis=(-14, 2, 0), chest=(-10, 5, 0), handL=(.34, .36, -.24), handR=(-.12, .30, -.30), poseL='scoop', poseR='scoop', gripL='water', gripR='water')
    m.k(10, weight=.88, sink=.10, pelvis=(-18, 5, 0), chest=(-10, 11, 0), handL=(.20, .55, .06), handR=(-.02, .42, -.10), elbowL=38, elbowR=30,
        poseL=((-.30, .55, .78), (-.75, .55, -.20)), poseR=((.15, .85, .45), (-.20, .30, .92)))
    m.k(15, weight=.45, sink=.17, pelvis=(-44, 4, -2), chest=(-52, 7, -4), handL=(.12, .50, -.04), handR=(-.14, .38, -.16), heelL=0,
        poseL=((-.45, .80, .35), (-.55, .20, -.80)), poseR=((.20, .95, .10), (-.10, .10, .98)))
    m.k(19, pelvis=(-58, 5, -3)).k(20.5, weight=.12, sink=.25, chest=(-88, 10, -6), look=(-.3, 4, 1.5), handL=(.05, .43, -.30), handR=(-.38, .24, -.34), elbowL=50, elbowR=30, heelL=0,
        poseL=((-.55, .75, -.35), (-.35, .15, -.92)), poseR=((.35, .80, -.45), (-.15, .30, .90)))
    m.k(25, weight=.25, sink=.21, pelvis=(-54, 4, -2), chest=(-82, 6, -4), handL=(.12, .33, -.30), handR=(-.46, .16, -.16), elbowR=50, poseL='press', poseR=((.55, .75, .30), (-.30, .10, .95)))
    m.k(30, weight=.42, sink=.165, pelvis=(-30, 3, 0), chest=(-46, 6, -1), look=(0, 4, 1.62), handL=(.26, .34, -.22), handR=(-.34, .30, .06), elbowR=56,
        poseL='down', poseR=((.10, .60, .80), (-.55, .80, -.15)))
    m.k(34.4, weight=.60, sink=.125, pelvis=(-20, 5, 0), chest=(-29, 11, -2), handL=(.32, .29, -.28), handR=(-.27, .27, -.26), elbowL=36, elbowR=42, poseL='press', poseR='press')
    m.event(10, 'catch', hand='l').event(20, 'lead', hand='r').window('block', 7, 24).cancel(24, 40).cost(8, .6)
    return m.guard(40)


def parry_fire():
    """Fists cross low, then both forearms snap outward and split the blow; before it is over the left shoulder drives in."""
    m, go = Clip('Parry_Fire', 34, 'Splitting parry').flow(drag=12, alive=.6), .45
    m.touch = True
    m.step('L', 2, 7, (.24, .26, -2), lift=.06, heel=-8).step('L', 12, 17, m.home('L', (0, go)), lift=.05, heel=-8).step('R', 17, 24, m.home('R', (0, go)), lift=.05, heel=18)
    snap = ((.10, .28, .95), (-.35, -.90, .22))
    m.k(1, tip_chest=(0, 0), tip_pelvis=(0, 0))
    m.k(4, weight=.30, sink=.13, pelvis=(-28, 8, 0), chest=(-40, 24, 0), handL=(.02, .30, -.26), handR=(-.02, .24, -.22), gripL='fist', gripR='fist', poseL='fist', poseR='fist',
        elbowL=30, elbowR=30, nod=5)
    m.k(6.6, pelvis=(-4, 2, 0))                                   # the hips open first and throw the arms apart
    m.k(8, weight=.60, sink=.17, pelvis=(-6, 0, 0), chest=(0, -5, 0), handL=(.39, .32, .10), handR=(-.39, .31, .11), elbowL=20, elbowR=20, poseL=snap, poseR=snap, nod=0)
    m.stop(8, 'handL', 'handR').jolt(8, 1.2).k(9.8, chest=(2, -3, 0), sink=.19, handL=(.415, .30, .08), handR=(-.415, .29, .09)).k(10, tip_chest=(0, 0), tip_pelvis=(0, 0))
    m.k(12, weight=.22, sink=.21, pelvis=(-26, 5, 0), chest=(-38, 8, 0), handL=(.32, .30, .02), handR=(-.32, .28, .04), tip_chest=(0, -4))
    m.k(17, weight=.85, sink=.23, heelR=34, pelvis=(-50, 6, 0), chest=(-78, 10, 0), tip_chest=(0, 28), tip_pelvis=(0, 14), handL=(.10, .24, -.04), handR=(-.22, .22, -.02),
        elbowL=36, elbowR=30, shrugL=12, poseL='fist', poseR='fist', look=(0, 4, 1.5))
    m.stop(17, 'chest').jolt(17, .8)
    m.k(20.5, weight=.75, heelR=22, chest=(-66, 10, 0), sink=.19, tip_chest=(0, 18), tip_pelvis=(0, 9))
    m.k(26, weight=.5, sink=.07, heelR=0, shrugL=0, tip_chest=(0, 0), tip_pelvis=(0, 0), handL=(.34, .36, -.08), handR=(-.20, .32, -.14), gripL='soft', gripR='soft', poseL='guard',
        poseR='guard_rear')
    m.event(8, 'block', at=(0, .45, 1.45)).event(17, 'bump', bone='upperarm_l').hit(17, 19, 'upperarm_l', size=.4, damage=8, push=.6, label='shoulder')
    return m.window('block', 6, 16).window('armor', 6, 18).cancel(20, 34).cost(8, .6).guard(34, travel=go)


def parry_air():
    """Turns side-on over the balls of the feet and lets two open palms, one after the other, spiral the blow past the face."""
    m = Clip('Parry_Air', 34, 'Spiral parry').flow(drag=26, alive=1.)
    m.pivot('L', 4, 11, -38).pivot('L', 19, 28, 0).pivot('R', 4, 11, -62).pivot('R', 19, 28, -34)
    m.k(3.5, weight=.55, sink=.03, chest=(-20, 4, 0), pelvis=(-14, 2, 0), handL=(.44, .34, .02), handR=(-.16, .30, -.24), gripL='water', gripR='water')
    m.k(7.6, pelvis=(-56, 1, 0)).k(9, weight=.42, sink=.075, heelL=14, heelR=10, chest=(-68, -3, -4), handL=(.18, .46, .07), handR=(-.12, .30, -.20), elbowL=56, elbowR=30,
        poseL=((-.20, .45, .88), (-.92, .30, -.10)), poseR='scoop', look=(0, 4, 1.66))
    m.k(12, pelvis=(-68, 0, -2)).k(13.5, weight=.32, sink=.095, chest=(-94, -4, -7), handL=(-.04, .41, .02), handR=(-.04, .46, .0), elbowL=50, elbowR=48,
        poseL=((-.60, .55, .55), (-.60, -.10, -.80)), poseR=((.20, .60, .78), (-.40, .85, -.20)))
    m.k(18, weight=.36, sink=.08, pelvis=(-60, 0, -2), chest=(-84, -2, -5), handL=(.02, .31, -.24), handR=(-.20, .46, .11), elbowL=40, elbowR=54,
        poseL='down', poseR=((.25, .50, .83), (-.10, .97, -.10)))
    m.k(23, weight=.46, sink=.04, heelL=8, heelR=6, pelvis=(-36, 1, 0), chest=(-50, 2, -2), handL=(.24, .32, -.30), handR=(-.44, .34, .06), elbowL=30, elbowR=58,
        poseL='scoop', poseR=((.65, .55, .50), (.0, .75, -.60)))
    m.k(28, weight=.5, heelL=0, heelR=0, sink=.02, handL=(.38, .36, -.16), handR=(-.26, .32, -.12), elbowL=30, elbowR=38, poseL='guard', poseR='guard_rear')
    m.event(9, 'parry', hand='l').event(14, 'spiral', hand='r').window('block', 6, 20).cancel(20, 34).cost(8, .6)
    return m.guard(34)


def struck(name, title, frames, speed, cooldown=0.):
    """A hit reaction: no wind-up at all, the body already moves with the blow on frame 1 and the player gets control back late."""
    m = at_once(Clip(name, frames, title).flow(drag=24, alive=.4), speed)
    m.grounded, m.blend = False, .04
    return m.event(1, 'hurt').cancel(frames - 7, frames).cost(0, cooldown)


def hit_front():
    """Chest: it caves in, arms and head are left behind and whip after it, the rear foot catches the fall backwards."""
    m, go = struck('Hit_Front', 'Hit from the front', 24, (0, -1.5)), -.34
    track(m, (3, .02, -.15), (6, .01, -.29), (9, .0, -.39), (13, .0, -.41), (18, .02, go - .06), pull=300)
    m.step('R', 2, 7, (-.20, -.60, -42), lift=.05, heel=30).step('L', 11, 17, m.home('L', (0, go)), lift=.03, heel=-10).step('R', 17, 22, m.home('R', (0, go)), lift=.03, heel=10)
    m.k(3, chest=(-24, -7, 3), pelvis=(-21, 8, 0), sink=.04, headown=1, head=(0, 30, 0), handL=(.40, .46, .0), handR=(-.24, .47, -.04), gripL='splay', gripR='splay', elbowL=46, elbowR=50)
    m.k(6.5, weight=.10, sink=.16, chest=(-34, -15, 6), pelvis=(-24, 2, 0), head=(6, -14, -4), handL=(.47, .37, .10), handR=(-.42, .32, .07), heelL=-12, elbowL=60, elbowR=62,
        poseL='wide', poseR='wide', shrugL=8, shrugR=8)
    m.k(10.5, weight=.12, sink=.24, chest=(-36, 24, 5), pelvis=(-26, 14, 0), head=(4, 18, 0), handL=(.24, .30, -.20), handR=(-.06, .30, -.16), heelL=-4, elbowL=26, elbowR=30, poseL='guard',
        poseR=((-.45, .60, .65), (-.70, -.70, .10)), shrugL=0, shrugR=0, gripL='strain', gripR='strain')
    m.k(15, weight=.35, sink=.15, chest=(-32, 20, 2), pelvis=(-22, 8, 0), headown=0, look=(0, 4, 1.3), heelL=0, handL=(.32, .32, -.16), handR=(-.12, .30, -.18))
    m.k(19.5, sink=.05, weight=.5, handL=(.38, .35, -.12), handR=(-.17, .32, -.17), gripL='soft', gripR='soft', poseR='guard_rear')
    return m.guard(24, travel=go)


def hit_back():
    """Between the shoulder blades: the spine arches like a bow, head and arms fly back, and the rear leg has to run under the body."""
    m, go = struck('Hit_Back', 'Hit from behind', 25, (0, 1.7)), .42
    track(m, (3, .02, .05), (6, .02, .22), (9, .02, .36), (13, .02, .42), (19, .02, go - .06), pull=300)
    m.step('R', 2, 8, (-.13, .56, -16), lift=.09, heel=34).step('L', 11, 17, m.home('L', (0, go)), lift=.04, heel=14).step('R', 16, 22, m.home('R', (0, go)), lift=.04, heel=12)
    m.k(3, chest=(-24, -14, 0), pelvis=(-20, 12, 0), sink=.05, headown=1, head=(0, -32, 0), handL=(.50, .12, -.12), handR=(-.42, .10, -.16), gripL='splay', gripR='splay', elbowL=60, elbowR=56,
        poseL='wide', poseR='wide', shrugL=10, shrugR=10)
    m.k(6, weight=.85, chest=(-18, 2, -3), pelvis=(-14, 16, 0), sink=.13, heelL=24, head=(-4, -20, 0), handL=(.58, -.08, .02), handR=(-.56, -.06, .06))
    m.k(10, weight=.25, sink=.27, chest=(-8, 42, -5), pelvis=(-10, 22, 0), heelL=30, head=(0, 6, 0), handL=(.44, .32, -.14), handR=(-.36, .36, -.10), elbowL=44, elbowR=46, poseL='down',
        poseR='down', shrugL=0, shrugR=0)
    m.k(14.5, weight=.30, sink=.22, chest=(-16, 34, -2), pelvis=(-16, 14, 0), headown=0, look=(0, 4, 1.2), handL=(.36, .34, -.22), handR=(-.24, .30, -.26), heelL=8, gripL='soft', gripR='soft')
    m.k(20, weight=.5, sink=.06, heelL=0, look=(0, 4 + go, 1.6), handL=(.38, .35, -.13), handR=(-.18, .32, -.18), elbowL=28, elbowR=35, poseL='guard', poseR='guard_rear')
    return m.guard(25, travel=go)


def hit_left():
    """The left side of the head: the face is thrown to the right, neck, chest and hips follow one after the other, the right foot catches."""
    m, go = struck('Hit_Left', 'Hit on the left', 24, (-1.0, -.2)), -.26
    track(m, (3, -.06, -.07), (6, -.17, -.09), (9, -.25, -.10), (13, -.28, -.09), (18, go + .02, -.06), pull=300)
    m.step('R', 2, 7.5, (-.62, -.22, -58), lift=.05, heel=24).step('L', 11, 17, m.home('L', (go, 0)), lift=.04, heel=12).step('R', 16, 22, m.home('R', (go, 0)), lift=.04, heel=12)
    m.k(2.6, headown=1, head=(-30, 4, -26), chest=(-32, 6, -5), handL=(.42, .34, -.06), handR=(-.17, .34, -.14))
    m.k(5, weight=.45, sink=.07, head=(-52, 8, -30), chest=(-58, 9, -16), pelvis=(-30, 3, -4), handL=(.38, .42, .10), handR=(-.36, .28, -.20), gripL='splay', gripR='splay', elbowL=66,
        elbowR=48, poseL='wide', poseR='balance')
    m.k(8.5, weight=.12, sink=.20, head=(-30, 20, -12), chest=(-72, 22, -18), pelvis=(-48, 8, -6), handL=(.16, .46, -.04), handR=(-.52, .06, -.20), heelL=16)
    m.k(12.5, weight=.18, sink=.21, head=(8, 12, 4), chest=(-60, 24, -8), pelvis=(-40, 9, -2), handL=(.10, .36, .02), handR=(-.40, .20, -.26), poseL='guard', poseR='guard_rear', elbowL=36, elbowR=36)
    m.k(16, weight=.40, sink=.13, headown=0, heelL=0, chest=(-42, 16, -2), pelvis=(-28, 5, 0), handL=(.24, .32, .0), handR=(-.24, .28, -.20), gripL='soft', gripR='soft')
    m.k(20, weight=.5, sink=.04, handL=(.37, .35, -.09), handR=(-.18, .32, -.17))
    return m.guard(24, side=go)


def hit_right():
    """The ribs on the right: the body folds round the fist, the elbow clamps down on the spot, and the left foot steps out to catch it."""
    m, go = struck('Hit_Right', 'Hit on the right', 25, (1.1, 0.)), .28
    track(m, (3, .10, -.06), (6, .22, -.06), (9, .30, -.05), (13, .32, -.05), (19, go + .02, -.057), pull=300)
    m.step('L', 2, 7, (.60, .10, 22), lift=.05, heel=14).step('R', 11, 17, m.home('R', (go, 0)), lift=.04, heel=14).step('L', 16, 22, m.home('L', (go, 0)), lift=.04, heel=10)
    m.k(3, chest=(-20, 14, -17), pelvis=(-18, 2, 7), sink=.05, headown=1, head=(10, 12, -20), handL=(.44, .30, -.02), handR=(-.24, .24, -.22), elbowL=52, elbowR=14, gripL='splay', gripR='strain')
    m.k(6.5, weight=.75, sink=.18, chest=(-10, 30, -20), pelvis=(-10, 10, 4), head=(14, 20, -8), handL=(.52, .20, .02), handR=(-.145, .235, -.33), elbowL=62, elbowR=20, poseL='wide',
        poseR=((-.70, .60, -.10), (-.30, -.95, .0)), heelR=18, shrugR=-6)
    m.k(10.5, weight=.86, sink=.25, chest=(-4, 38, -10), pelvis=(-6, 14, 0), head=(4, 8, 4), handL=(.42, .30, -.14), handR=(-.14, .265, -.33), elbowL=40, elbowR=28, heelR=24)
    m.k(15, weight=.70, sink=.16, chest=(-14, 28, -8), pelvis=(-14, 8, 0), headown=0, look=(0, 4, 1.35), handL=(.36, .33, -.08), handR=(-.16, .285, -.28), elbowR=26, poseL='guard', gripL='soft', heelR=6)
    m.k(20.5, weight=.5, sink=.05, heelR=0, handL=(.39, .35, -.10), handR=(-.18, .31, -.19), elbowL=28, elbowR=33, poseR='guard_rear', gripR='soft', shrugR=0)
    return m.guard(25, side=go)


def knockback():
    """A blow that takes him off his feet: chest first, arms and legs left behind. The back slams down, the speed carries him over the right
    shoulder, both feet and a hand bite into the ground, and he scrambles up while he still slides away."""
    m, go = struck('Knockback', 'Knocked back', 42, (0, -4.2)), -3.1
    m.life = 0                                                    # the blow does everything, he does nothing
    way = ((2, -.21), (5, -.62), (9, -1.13), (13, -1.62), (16, -2.02), (19, -2.40), (22, -2.72), (25, -2.96), (29, -3.10), (35, go - .058))
    track(m, *((f, .02, y) for f, y in way))
    for f, y in way:
        m.k(f, hips=(.02, y, .3))
    m.free('L', 3, 23, (.21, go + .34, 8), out=3, into=3).free('R', 2, 22, (-.24, go - .16, -40), out=3, into=3)
    m.air(3, 13).lie(13, 17, into=2, out=4)
    m.step('L', 27, 33, m.home('L', (0, go)), lift=.05, heel=14).step('R', 32, 38, m.home('R', (0, go)), lift=.03, heel=10)
    m.k(3, chest=(-24, 10, 4), pelvis=(-20, -4, 0), sink=.06, headown=1, head=(0, 34, 0), handL=(.30, .52, .06), handR=(-.20, .52, .0), gripL='splay', gripR='splay', elbowL=52, elbowR=54,
        poseL='wide', poseR='wide', tumble=(0, -4, 0), legL=(.03, .20, -.80), legR=(.03, .12, -.79), flexL=28, flexR=34)
    m.k(7, tumble=(0, -38, 3), chest=(-16, 30, 0), pelvis=(-10, -14, 0), head=(4, 30, 0), handL=(.34, .50, .20), handR=(-.36, .44, .26), legL=(.08, .50, -.66), legR=(.06, .30, -.74),
        flexL=10, flexR=26)
    m.k(12, tumble=(0, -76, 8), chest=(-6, 32, 0), pelvis=(-4, -18, 0), head=(0, 40, 0), handL=(.52, .30, .20), handR=(-.54, .22, .14), legL=(.10, .56, -.44), legR=(.09, .40, -.52), flexL=0,
        flexR=14, elbowL=88, elbowR=92)
    m.k(16, tumble=(0, -148, 18), chest=(0, 34, 0), pelvis=(0, -26, 0), head=(-6, 42, 0), handL=(.44, .30, -.02), handR=(-.36, .28, .14), elbowL=80, elbowR=84, legL=(.10, .52, -.16),
        legR=(.10, .38, -.30), kneeL=14, kneeR=14)
    m.k(19, tumble=(0, -236, 20), head=(-6, 30, 0), chest=(-4, 38, 0), handL=(.32, .34, .16), handR=(-.30, .30, .20), elbowL=76, elbowR=80, poseL='push', poseR='push', legL=(.10, .34, -.38),
        legR=(.10, .22, -.42))
    m.k(21.5, tumble=(0, -318, 6), head=(0, 6, 0), chest=(-12, 46, 0), pelvis=(-10, 8, 0), handL=(.36, .46, .02), handR=(-.32, .44, .02), legL=(.10, .34, -.50), legR=(.10, -.02, -.56), flexL=0,
        flexR=20)
    m.k(24, tumble=(0, -360, 0), headown=0, look=(0, 4 + go, 1.1), sink=.54, weight=.60, pelvis=(-20, 34, 0), chest=(-24, 74, -4), heelL=0, heelR=46, handL=(.50, .22, .02), elbowL=74, poseL='balance',
        gripL='balance', handR=(-.20, .50, -.16), elbowR=50)
    m.k(27, sink=.50, handR=(-.20, .46, -.16), chest=(-36, 54, 0), pelvis=(-22, 24, 0), heelR=34)
    m.k(31, sink=.27, weight=.5, heelR=8, chest=(-30, 28, 0), pelvis=(-21, 12, 0), look=(0, 4 + go, 1.5), handL=(.42, .34, -.10), handR=(-.22, .32, -.22), elbowL=34, elbowR=38, poseL='guard',
        poseR='guard_rear', gripL='soft', gripR='soft')
    m.k(36, sink=.10, heelR=0, chest=(-27, 12, 0), pelvis=(-20, 5, 0))
    m.hold('R', 23, 25, (-.10, go + .64, .075), point=(-.20, .98, 0), palm=(0, 0, -1), into=3, out=4)
    m.event(13, 'slam', at=(0, -1.9, 0)).event(22, 'land', foot='r').event(23, 'hand', hand='r').cancel(30, 42).cost(0, 0)
    return m.guard(42, travel=go).k(42, tumble=(0, -360, 0))


def knockdown():
    """Blown off the feet: the chest goes first, arms and legs trail after it. Seat, back, shoulders, arms and at last the head reach the
    floor, the legs fly up, fall one after the other, and everything lies still."""
    m = at_once(Clip('Knockdown', 62, 'Knocked down').flow(drag=22, alive=.2), (0, -2.9))
    m.grounded, m.blend, m.finishes, m.travel = False, .04, None, (0, -1.5)
    m.free('L', 3, None, out=4).free('R', 2, None, out=4)
    m.air(3, 17).lie(17, 22, into=2, out=1).air(22, 27).lie(27, 62, into=1)
    slap = ((.95, .0, -.3), (.0, -1, .0))
    m.k(1, hips=(.03, -1.35, .5))
    m.k(3, chest=(-24, -4, 3), pelvis=(-20, 4, 0), headown=1, head=(0, 30, 0), handL=(.36, .50, .02), handR=(-.22, .50, -.02), elbowL=50, elbowR=52, gripL='splay', gripR='splay',
        tumble=(0, -6, 0), legL=(.02, .10, -.88), legR=(.02, .06, -.88))
    m.k(9, tumble=(4, -34, 0), chest=(-14, 16, 0), pelvis=(-14, -4, 0), head=(0, 22, 0), handL=(.34, .48, .20), handR=(-.32, .46, .26), legL=(.06, .34, -.76), legR=(.05, .20, -.80), flexL=5, flexR=20)
    m.k(16, tumble=(8, -66, 0), chest=(-4, 26, 0), pelvis=(-6, -6, 0), head=(0, 30, 0), handL=(.52, .28, .22), handR=(-.54, .20, .18), legL=(.10, .58, -.46), legR=(.08, .44, -.52), flexL=0, flexR=10,
        elbowL=90, elbowR=90)
    m.k(19.5, handR=(-.72, -.02, -.10), poseR=slap, elbowR=150)
    m.k(20.5, tumble=(9, -87, 0), chest=(0, 8, 0), pelvis=(0, 0, 0), head=(0, 22, 0), hips=(.03, -1.52, .1), handL=(.64, -.02, -.32), poseL=slap, elbowL=150, legL=(.10, .74, -.10),
        legR=(.08, .62, -.30))
    m.k(24, tumble=(9, -90, 0), chest=(0, 0, 0), head=(0, -8, 0), legL=(.10, .80, .0), legR=(.10, .70, -.28), handL=(.65, .06, -.30), handR=(-.72, .07, -.06))
    m.k(28, tumble=(9, -87.5, 0), head=(3, -20, 0), handL=(.63, .01, -.36), handR=(-.73, .01, .04))
    m.k(32, legL=(.12, .42, -.74), legR=(.16, .20, -.78), kneeR=14, hips=(.03, -1.58, .1))
    m.k(36, legR=(.24, .06, -.80), kneeR=48, flexR=30).k(38, legR=(.24, .10, -.80)).k(40.5, legR=(.25, .06, -.80), kneeR=54)
    m.k(46, gripL='soft', gripR='soft')
    m.k(39, legL=(.12, -.02, -.91), flexL=30).k(41, legL=(.12, .02, -.90)).k(43.5, legL=(.12, -.02, -.91), flexL=40)
    m.k(62, tumble=(9, -87.5, 0), hips=(.03, -1.58, .1), head=(12, -20, 3))
    m.event(1, 'hurt').event(17, 'fall', at=(0, -1.4, 0)).event(20, 'slam', at=(0, -1.8, 0)).window('immune', 1, 62).cancel(40, 62).cost(0, 0)
    return m


def kip_up():
    """Curls back onto the shoulders with the hands beside the head, whips the legs over and flies onto both feet, deep in the knees."""
    lying = pose('Knockdown', 62)
    lying['hips'] = lying['hips'] + (0, 1.5, 0)                   # seen from where the root lies now
    m = Clip('Kip_Up', 42, 'Kip-up', start=lying).flow(drag=16, alive=.3)
    m.starts = ('Knockdown', 62)
    m.free('L', None, 25, (.19, .06, 4)).free('R', None, 25, (-.20, -.14, -30))
    m.lie(1, 12.5, out=1.5).air(13, 25)
    floor = ((.15, .35, -.92), (.0, -1, -.1))
    m.k(2.4, handL=(.60, .20, .06))                               # the wide sleeve comes off the floor before the shoulders roll over it
    m.k(5.5, tumble=(4, -96, 0), head=(0, 18, 0), chest=(0, 12, 0), handL=(.36, .20, .10), handR=(-.36, .22, .14), legL=(.08, .50, -.44), legR=(.10, .46, -.40), kneeR=20, hips=(.02, -.11, .1),
        gripL='splay', gripR='splay', poseL=floor, poseR=floor, elbowL=120, elbowR=120)
    m.k(10, tumble=(0, -142, 0), head=(0, 34, 0), chest=(0, 22, 0), hips=(.01, -.30, .3), handL=(.27, .06, .20), handR=(-.27, .06, .20), legL=(.06, .64, .22), legR=(.07, .60, .20), kneeL=6, kneeR=8,
        flexL=20, flexR=20)
    m.k(13, tumble=(0, -128, 0), head=(0, 20, 0), pelvis=(0, -8, 0), chest=(0, 2, 0), hips=(.01, -.24, .6), handL=(.27, .10, .40), handR=(-.27, .10, .40), legL=(.05, .48, -.70), legR=(.05, .36, -.78),
        flexL=30, flexR=30)
    m.k(16.5, tumble=(0, -92, 0), head=(0, -6, 0), pelvis=(0, -18, 0), chest=(0, -28, 0), handL=(.36, .10, .44), handR=(-.38, .06, .42), legL=(.05, -.14, -.92), legR=(.05, -.26, -.89), poseL='balance',
        poseR='balance')
    m.k(20.5, tumble=(0, -48, 0), pelvis=(0, -16, 0), chest=(0, -16, 0), legL=(.07, -.26, -.66), legR=(.08, -.36, -.58), handL=(.46, .24, .32), handR=(-.48, .18, .30))
    m.k(25, tumble=(0, -10, 0), pelvis=(-4, 2, 0), chest=(-6, 14, 0), headown=0, look=(0, 4, 1.2), legL=(.08, .10, -.62), legR=(.08, -.08, -.60), handL=(.42, .44, .06), handR=(-.44, .38, .0), sink=.36)
    m.k(29, tumble=(0, 0, 0), sink=.57, weight=.52, pelvis=(-10, 30, 0), chest=(-14, 50, 0), handL=(.38, .44, -.12), handR=(-.36, .34, -.18), heelL=16, heelR=24)
    m.k(33.5, sink=.24, heelL=0, heelR=0, weight=.7, chest=(-22, 24, 0), pelvis=(-16, 10, 0), look=(0, 4, 1.5))
    m.step('R', 32, 37, m.home('R'), lift=.03, heel=10).step('L', 35, 40, m.home('L'), lift=.02, heel=8)
    m.event(13, 'leap', foot='l').event(25, 'land', foot='l').window('immune', 1, 27).cancel(32, 42).cost(10, 0)
    return m.guard(42)


def frozen(m, hurl=0.):
    """Frames 1 to 26 of breaking out of the ice. The shell shuts on frame 1 and nothing in him can move: he stands as rigid as the block,
    chin down behind his fists, and only trembles. Two cracks give him a finger's width each; on 22 he coils, on 26 the ice flies apart.
    hurl: how far he leans to his left as it bursts."""
    m.flow(drag=8, alive=0)
    m.life, m.quiet = .9, ((-9, 21),)
    pinned = ((-.30, .84, .45), (-.92, -.36, .12))
    locked = dict(pelvis=(-21, 1, 0), chest=(-30, 7, 0), look=(0, 2.4, 1.4), nod=6, shrugL=13, shrugR=13, handL=(.25, .30, -.04), handR=(-.17, .29, -.08), elbowL=20, elbowR=22)
    m.k(3, sink=.05, weight=.50, gripL='fist', gripR='fist', poseL=pinned, poseR=pinned, **locked).stop(3, 'handL', 'handR', 'chest', 'pelvis')
    m.k(6, **locked).k(7.5, chest=(-32, 9, -2), sink=.06).k(15.5, chest=(-32, 9, -2), sink=.06, weight=.46, handL=(.25, .30, -.04), handR=(-.17, .29, -.08))
    m.k(17, chest=(-26, 11, 3), pelvis=(-19, 3, 1), handL=(.27, .30, -.08), handR=(-.19, .30, -.11), sink=.08, nod=8, shrugL=13, shrugR=13)
    m.k(21.5, chest=(-27, 12, 3), pelvis=(-19, 3, 1), sink=.09, weight=.44, handL=(.27, .30, -.08), handR=(-.19, .30, -.11), nod=8, shrugL=13, shrugR=13)
    m.stop(21.5, 'chest', 'pelvis', 'handL', 'handR')
    m.k(24, sink=.34, weight=.40, pelvis=(-30, 20, -2), chest=(-52, 48, -6), look=(0, 2, .9), nod=12, shrugL=0, shrugR=0, handL=(.09, .34, -.20), handR=(-.13, .28, -.26), elbowL=34, elbowR=38)
    m.k(26, sink=.10, weight=.5 - hurl, heelR=14, pelvis=(-8, -4, hurl * 20), chest=(4, -14, hurl * 40), nod=-6, look=(0, 4, 1.9), handL=(.60, .14, .14), handR=(-.58, .18, .12), elbowL=58, elbowR=60,
        gripL='burst', gripR='burst', poseL='burst', poseR='burst')

    def shake(f, k):                                              # strain trembles, more with every crack, until the ice gives way
        a = (.25 + .75 * np.clip((f - 5) / 17, 0, 1) ** 1.5) * np.clip((f - 1) / 3, 0, 1) * np.clip((24.5 - f) / 2, 0, 1)
        return a * np.array([np.sin(f * 1.9 + k), np.sin(f * 2.3 + 1 + k), np.sin(f * 1.6 + 2 + k)])
    m.add('chest', lambda f: shake(f, 0) * (1.2, .8, .8)).add('nod', lambda f: shake(f, 3)[:1] * 1.4)
    m.add('handL', lambda f: shake(f, 1) * .005).add('handR', lambda f: shake(f, 2.4) * .005)
    m.event(1, 'shell').event(6, 'crack').event(16, 'crack').event(26, 'burst').hit(26, 28, (0, 0, 1.2), size=2., damage=12, push=1.5)
    return m.window('immune', 1, 26).cost(0, 0)


def break_free():
    """Locked in ice on frame 1, stiff as a statue, then out with everything he has. The game of today drops the travel of this move, so he
    bursts out on the spot and lands low and loaded: from frame 29 on any evade can take over. Break_Free_Dash has the dash in it."""
    m = frozen(Clip('Break_Free', 54, 'Breaks out of the ice'))
    m.aliases = ('Bend_R01_BreakFree_v01',)
    m.step('L', 25, 29, (.34, .22, 10), lift=.10, heel=6, stamp=True).step('L', 38, 45, m.home('L'), lift=.04, heel=10)
    m.k(28, sink=.11, heelR=22, pelvis=(-5, -6, 1), chest=(11, -19, 5), nod=-9, handL=(.62, .02, .18), handR=(-.60, .06, .20))
    m.k(31, sink=.30, weight=.55, heelR=10, pelvis=(-10, 8, 0), chest=(-4, 14, 2), nod=4, look=(0, 4, 1.4), handL=(.56, .16, -.12), handR=(-.52, .12, -.14), elbowL=44, elbowR=48, gripL='balance',
        gripR='balance', poseL='down', poseR='down')
    m.k(35, sink=.30, heelR=0, pelvis=(-15, 13, 0), chest=(-18, 28, 0), handL=(.44, .34, -.16), handR=(-.32, .28, -.24), elbowL=34, elbowR=40, poseL='guard', poseR='guard_rear', gripL='soft', gripR='soft')
    m.k(42, sink=.17, weight=.20, pelvis=(-19, 7, 0), chest=(-25, 15, 0), nod=1.1)
    m.jolt(6, .25).jolt(16, .4).jolt(29, 1.)
    return m.cancel(29, 54).guard(54)


def break_free_dash():
    """The same block of ice, but the burst throws him out of it: the right leg fires on the frame after the ice flies, a long low bound to
    the left carries him out of the shards, and the trailing leg swings through into the guard."""
    m, go = Clip('Break_Free_Dash', 47, 'Bursts out of the ice into a dash'), 2.2
    frozen(m, .3)
    m.grounded, m.legspace = False, dict(L='heading', R='heading')
    track(m, (20, .02, -.055), (24, .01, -.05), (26, .10, -.05), (28, .32, -.05), (29, .54, -.05), (35, 1.70, -.04), (38, 2.05, -.03), (42, go + .03, -.045), (45, go + .02, -.057))
    m.k(1, tip_chest=(0, 0), tip_pelvis=(0, 0), aim=(.02, -.055, 0)).k(18, aim=(.02, -.055, 0)).k(24, tip_chest=(0, 0), tip_pelvis=(0, 0))
    m.free('L', 25, 35, (go + .18, .13, 14), out=4, into=4).free('R', 29, 42, m.home('R', (go, 0)), out=4, into=5).air(29, 35).step('L', 41, 46, m.home('L', (go, 0)), lift=.02, heel=6)
    m.k(29, sink=.22, heelR=52, pelvis=(-4, 8, 0), chest=(-6, 14, 0), tip_chest=(34, 0), tip_pelvis=(18, 0), nod=0, look=(1, 4, 1.4), handL=(.58, .10, .04), handR=(-.46, .26, .02), poseL='balance',
        poseR='balance', gripL='balance', gripR='balance', legL=(.36, .14, -.64), flexL=6, legR=(.58, -.06, -.66), flexR=40)
    m.k(32, tip_chest=(32, 6), legL=(.48, .12, -.64), legR=(.72, -.14, -.46), flexR=46)
    m.k(35, sink=.34, weight=1., tip_chest=(26, 14), tip_pelvis=(8, 0), chest=(14, 28, 0), handL=(.52, -.18, .02), handR=(-.10, .46, -.26), legL=(.38, .06, -.60), legR=(.50, -.30, -.56), flexR=36,
        elbowL=60, elbowR=44)
    m.k(38, sink=.36, pelvis=(2, 18, 0), chest=(10, 34, 0), tip_chest=(8, 6), tip_pelvis=(-4, 0), handR=(-.12, .44, -.26), legR=(-.08, -.40, -.56), flexR=28)
    m.k(42, sink=.18, weight=.55, pelvis=(-14, 8, 0), chest=(-18, 16, 0), tip_chest=(0, 0), tip_pelvis=(0, 0), look=(go, 4, 1.6), handL=(.44, .30, -.14), handR=(-.21, .32, -.20), elbowL=32, elbowR=36,
        poseL='guard', poseR='guard_rear', gripL='soft', gripR='soft', nod=1.1)
    m.event(28, 'evade', foot='r').event(35, 'land', foot='l').window('immune', 27, 37).jolt(6, .25).jolt(16, .4).cancel(38, 47)
    return m.guard(47, side=go)


def stamina_recover():
    """Spent: the hands find the thighs, the back rounds, three breaths, each lighter than the last. Then he wipes his chin and stands up."""
    m = Clip('Stamina_Recover', 98, 'Catches breath').flow(drag=22, alive=1.)
    m.step('L', 2, 9, (.25, .12, 14), lift=.03, heel=8).step('R', 5, 13, (-.25, -.10, -30), lift=.03, heel=10)
    m.step('L', 78, 86, m.home('L'), lift=.03, heel=8).step('R', 84, 92, m.home('R'), lift=.03, heel=10)
    m.k(5, sink=.05, chest=(-24, 14, 0), nod=6, shrugL=6, shrugR=6, handL=(.40, .30, -.24), handR=(-.24, .28, -.30))
    m.k(14, sink=.20, weight=.5, pelvis=(-8, 32, 0), chest=(-6, 58, 0), nod=16, look=(0, 2, .6), handL=(.27, .30, -.34), handR=(-.27, .28, -.36), elbowL=56, elbowR=52, shrugL=0, shrugR=0)
    m.hold('L', 14, 67, (.276, .096, .853), point=(-.33, .77, -.55), palm=(-.14, -.61, -.78), into=6, out=8)
    m.hold('R', 14, 66, (-.284, -.042, .860), point=(.12, .77, -.63), palm=(.38, -.62, -.69), into=6, out=8)
    for f0, up in ((14, 13.), (32, 9.5), (50, 6.5)):              # breathe in through the back and the shoulders, let it all fall out
        m.k(f0 + 8, sink=.20 - up * .001, pelvis=(-8, 32 - up * .3, 0), chest=(-6, 58 - up, 0), shrugL=up * 1.1, shrugR=up * 1.1, nod=16 - up * .5)
        m.k(f0 + 18, sink=.205, pelvis=(-8, 32, 0), chest=(-6, 58, 0), shrugL=0, shrugR=0, nod=16)
    m.k(68, look=(0, 2, .6), weight=.5)
    m.k(73, sink=.13, weight=.62, pelvis=(-14, 16, 0), chest=(-18, 28, 0), look=(0, 4, 1.4), nod=4, handR=(-.10, .26, -.06), elbowR=60, handL=(.40, .28, -.32), elbowL=34)
    wipe = ((-.95, .20, .12), (.0, .60, -.80))
    m.k(77.5, handR=(.06, .22, .13), elbowR=84, poseR=wipe, gripR='soft', look=(.5, 4, 1.4))
    m.k(83, sink=.05, handR=(-.16, .20, .12), elbowR=92, poseR=wipe, chest=(-26, 10, 0), pelvis=(-18, 4, 0), nod=1.1, look=(-.3, 4, 1.6))
    m.k(87.5, handR=(-.36, .30, -.08), elbowR=50, poseR='guard_rear', look=(0, 4, 1.62))
    m.event(14, 'rest').event(22, 'breath').event(40, 'breath').event(58, 'breath').cost(-35, 0).cancel(20, 98)
    return m.guard(98)


CLIPS = {'Dodge_Torso_Spin': dodge_torso_spin, 'Evade_Forward': evade_forward, 'Evade_Back': evade_back, 'Evade_Left': evade_left, 'Evade_Right': evade_right,
         'Duck': duck, 'Backflip': backflip, 'Guard_Earth': guard_earth, 'Guard_Water': guard_water, 'Guard_Fire': guard_fire, 'Guard_Air': guard_air,
         'Hit_Front': hit_front, 'Hit_Back': hit_back, 'Hit_Left': hit_left, 'Hit_Right': hit_right, 'Knockback': knockback, 'Knockdown': knockdown,
         'Kip_Up': kip_up, 'Break_Free': break_free, 'Break_Free_Dash': break_free_dash, 'Stamina_Recover': stamina_recover,
         'Parry_Earth': parry_earth, 'Parry_Water': parry_water, 'Parry_Fire': parry_fire, 'Parry_Air': parry_air}
