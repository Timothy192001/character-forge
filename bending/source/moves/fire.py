"""Fire bending, 21 clips: northern shaolin and kickboxing. Long limbs, hips thrown into every blow, quick feet, real jumps.

Fire leaves the body at a fist or a foot, so blows are aimed in the world and not in the axes of a chest that turns: the line from
the hip to the knuckles is then straight whatever the spine does at that moment.
"""
import numpy as np

from motion.strike import FOLDED, NEARLY, STRAIGHT, Striker, cover, long
from motion.vec import back, between, ypr

STAGE = np.array([1., -1, 1])                                     # (lat, fwd, up) <-> the solver's axes
FLAT, UPRIGHT = (0, 0, -1), None                                  # how a fist is turned: palm down, or thumb up
TWO = ((.80, .02, .03, .03, .04, .95, 1, 1, 1), (-4, 0, 0, 0, 0))           # index and middle finger straight, the others folded


def seen(turned, v):
    """A direction of the world (lat, fwd, up) in the axes of a chest or pelvis that is turned by (yaw, pitch, roll)."""
    return ypr(turned).T @ (np.asarray(v, float) * STAGE) * STAGE


def arm(side, chest, to=(0, 1, 0), palm=FLAT, reach=.56, point=None, **more):
    """Keys for a straight arm that points along `to`, a direction of the world, from a chest turned by `chest`. The hand goes on in the
    line of the arm unless `point` says where the fingers point."""
    sg = 1 if side == 'L' else -1
    d = seen(chest, np.array(to, float) / np.linalg.norm(to))
    p = d if point is None else seen(chest, point)
    n = seen(chest, (-sg, 0, 0) if palm is None else palm)
    keys = {'hand' + side: (sg * .23 + reach * d[0], reach * d[1], reach * d[2]),
            'pose' + side: ((sg * p[0], p[1], p[2]), (sg * n[0], n[1], n[2]))}
    return {**keys, **{k + side: v for k, v in more.items()}}


def jab_left():
    """The rear leg shoves the body in, the lead shoulder goes through, and fist and foot arrive together."""
    m, T = Striker('Fire_Jab_Left', 26, 'Lead jab').flow(drag=14, alive=.8), .42
    load, hit = (0, 6, 5), (-72, 9, -7)
    m.k(1, aim=(0, -.05, 0)).k(3, aim=(0, -.05, 400)).k(6, aim=(.01, .02, 800)).k(10, aim=(.03, .23, 1600)).k(13, aim=(.04, .35, 1200)).k(17, aim=(.01, .37, 0))
    m.k(3.6, weight=.32, sink=.085, pelvis=(2, 4, 0), chest=load, handL=(.21, .23, .02), handR=(-.12, .24, .03), elbowL=16, elbowR=20,
        gripL='fist', gripR='fist', poseL='fist', poseR='fist')
    m.step('L', 3, 9, m.home('L', (0, T)), lift=.05, heel=-12)
    m.k(7.6, pelvis=(-50, 2, 0), heelR=18)                        # the hips are through before the fist is
    m.k(9.4, weight=.70, sink=.085, chest=hit, handR=(-.10, .22, .05), elbowR=14, **arm('L', hit, (0, 1, .08), elbow=62))
    m.stop(9.4, 'handL', 'chest').jolt(10, .55)
    cover(m, 'L', 4, 9.4, 15)
    m.life = .9
    m.k(11.6, weight=.76, sink=.110, pelvis=(-49, 3, 0), chest=(-70, 11, -6), heelR=28, **arm('L', (-70, 11, -6), (0, 1, .06), elbow=62))
    m.k(15, weight=.60, sink=.09, pelvis=(-24, 4, 0), chest=(-26, 8, 0), handL=(.30, .28, .0), poseL='fist', elbowL=30)
    m.step('R', 13, 19, m.home('R', (0, T)), lift=.05, heel=14)
    m.k(20, weight=.45, sink=.05, gripL='soft', gripR='soft', poseL='guard', poseR='guard_rear', heelR=0)
    m.guard(26, travel=T)
    return (m.event(10, 'fire_jab', hand='l').hit(10, 12, 'hand_l', .28, reach=3., damage=8, push=.4)
            .cancel(15, 26).combo('Fire_Jab_Right', 11, 24).cost(6, .25))


def jab_right():
    """The cross: the lead hand measures, the back heel turns out, and hip, shoulder and fist go all the way through."""
    m, T = Striker('Fire_Jab_Right', 28, 'Cross').flow(drag=14, alive=.8), .34
    load, hit = (-60, 7, -4), (65, 14, 7)
    m.k(1, aim=(0, -.05, 0)).k(4, aim=(-.02, -.07, 400)).k(7, aim=(.01, .01, 800)).k(11, aim=(.05, .23, 1600)).k(14, aim=(.06, .30, 1200)).k(18, aim=(.02, .29, 0))
    m.k(4.6, weight=.25, sink=.085, pelvis=(-42, 4, 0), chest=load, handL=(.40, .36, .02), handR=(-.15, .20, -.02), elbowL=40, elbowR=30,
        gripL='fist', gripR='fist', poseL='fist', poseR='fist')
    m.step('L', 3, 9, m.home('L', (0, T)), lift=.045, heel=-12)
    m.pivot('R', 5, 10, 22)
    m.k(8.6, pelvis=(43, 4, 0), heelR=34)
    m.k(10.4, weight=.78, sink=.115, chest=hit, handL=(.11, .20, .07), elbowL=12, **arm('R', hit, (.02, 1, .08), elbow=62))
    m.stop(10.4, 'handR', 'chest').jolt(11, .7)
    cover(m, 'R', 5, 10.4, 16.5)
    m.life = .9
    m.k(12.6, weight=.82, sink=.13, pelvis=(43, 5, 0), chest=(67, 16, 7), heelR=42, **arm('R', (67, 16, 7), (.02, 1, .06), elbow=62))
    m.k(16.4, weight=.62, sink=.09, pelvis=(8, 4, 0), chest=(6, 9, 0), handR=(-.18, .27, .0), poseR='fist', elbowR=34)
    m.step('R', 14, 21, m.home('R', (0, T)), lift=.05, heel=12)
    m.k(22, weight=.45, sink=.05, gripL='soft', gripR='soft', poseL='guard', poseR='guard_rear', heelR=0)
    m.guard(28, travel=T)
    return (m.event(11, 'fire_jab', hand='r').hit(11, 13, 'hand_r', .3, reach=3., damage=10, push=.6)
            .cancel(17, 28).combo('Fire_Jab_Left', 13, 26).cost(6, .25))


def spin_kick():
    """Winds up low to the left, takes off turning right with the back leading; the head finds the target over the shoulder, then the
    right leg whips round at head height while the body leans away. Lands on the left foot in a long, low stance."""
    m, T = Striker('Fire_Spin_Kick', 48, 'Jumping spin kick').flow(drag=14, alive=.8), .45
    m.air(13, 32).free('L', 13, 32, m.home('L', (0, T)), out=3, into=6).free('R', 12, 36, (-.24, T - .50, -58), out=4, into=7)
    m.pivot('L', 7, 13, -48).pivot('R', 6, 12, -80)
    m.spot = (13, 23, -360)
    m.k(1, tip_pelvis=(0, 0), tip_chest=(0, 0))
    m.k(7, weight=.45, sink=.27, pelvis=(8, 12, 0), chest=(36, 24, 0), handL=(.40, .02, -.32), handR=(.0, .43, -.18), elbowL=34, elbowR=44,
        gripL='fist', gripR='fist', poseL='fist', poseR='fist', heelL=0, heelR=0)
    m.k(13, sink=-.05, pelvis=(-62, 0, 0), chest=(-95, 0, 0), handL=(.16, .36, .10), handR=(-.36, .20, -.04), heelL=55, heelR=50,
        legL=(.03, -.10, -.88), legR=(.05, -.10, -.88), flexL=45, flexR=45, tip_pelvis=(0, 0), tip_chest=(0, 0))
    m.k(15.4, legL=(.04, -.02, -.84), legR=(.08, .06, -.76))
    m.k(18, pelvis=(-185, 4, 0), chest=(-215, 8, 0), handL=(.12, .29, .04), handR=(-.24, .22, -.18), legL=(.08, .30, -.46), legR=(.16, .30, -.42),
        flexL=35, flexR=30, elbowR=20)
    m.k(21, pelvis=(-245, 0, 0), chest=(-268, 2, 0), handR=(-.36, .10, -.38), legR=long((.60, .46, -.33), .76), flexR=46)
    m.k(23, pelvis=(-280, 0, 0), chest=(-292, 0, 0), tip_pelvis=(0, -44), tip_chest=(0, -62), legR=long((.90, .02, -.20)), legL=(.06, .32, -.42),
        handL=(.52, .16, .04), elbowL=70)
    m.k(24.5, handR=(-.60, -.06, -.28), elbowR=45)
    m.k(19, nod=0).k(22, nod=-10).k(26, nod=0)                    # chin up, so that no hood covers the eyes
    m.k(26, pelvis=(-318, 0, 0), chest=(-322, 2, 0), legR=long((.72, -.48, -.28), .93), legL=(.05, .22, -.62))
    m.k(32, sink=.06, pelvis=(-366, 6, 0), chest=(-372, 14, 0), tip_pelvis=(0, 0), tip_chest=(0, 0), legR=(.24, -.42, -.70), legL=(.02, .10, -.89),
        flexR=15, flexL=20, heelL=20, handL=(.42, .32, -.08), handR=(-.46, .06, -.20), elbowL=36, elbowR=40)
    m.jolt(32, .6).k(37, weight=.55, sink=.31, pelvis=(-400, 12, 0), chest=(-412, 18, 0), heelL=0, handL=(.38, .36, -.12), handR=(-.40, .02, -.22))
    m.step('R', 38, 45, m.home('R', (0, T)), lift=.045, heel=16)
    m.k(43, sink=.10, pelvis=(-388, 4, 0), chest=(-394, 10, 0), gripL='soft', gripR='soft', poseL='guard', poseR='guard_rear')
    m.life = .9
    m.guard(48, travel=T, pelvis=(-380, 1.5, 0), chest=(-387, 6.4, 0))
    return (m.event(13, 'takeoff', foot='l').event(22, 'fire_kick', foot='r').event(32, 'land', foot='l')
            .hit(21, 25, 'foot_r', .5, reach=1.6, damage=30, push=3.).window('immune', 14, 20).cancel(39, 48).cost(22, 2.5))


def arc_sweep():
    """Winds up to the left, drops into a long low lunge with the fingertips on the ground, and whips the rear leg right round."""
    m = Striker('Fire_Arc_Sweep', 46, 'Ground sweep').flow(drag=14, alive=.8)
    m.life = .9
    m.pivot('L', 10, 29, -360).step('R', 3, 9, (-.32, -.50, -60), lift=.03, heel=20)
    m.step('R', 12, 29, (-.24, -.44, -410), lift=.02, heel=0, around=-360, tuck=.88)
    m.whirl(12, 29, -360, lag=-.6, spot=(.12, .62))
    m.k(1, aim=(0, -.05, 0)).k(6, aim=(.05, -.02, 300)).k(12, aim=(.07, .05, 600)).k(18, aim=(.19, .02, 700))
    m.k(27, aim=(.12, .04, 300)).k(33, aim=(.03, -.08, 0))
    m.k(5, weight=.8, sink=.20, pelvis=(4, 10, 0), chest=(34, 18, 2), handL=(.60, .16, -.02), handR=(.02, .50, .0), elbowL=60, elbowR=50,
        gripL='soft', gripR='fist', poseR='fist')
    m.k(9, handL=(.34, .44, -.12), poseL='down', elbowL=40)
    m.k(12.6, weight=1., sink=.66, pelvis=(-58, 38, 6), chest=(-92, 66, 14), handR=(-.60, -.06, .06), elbowR=60, heelL=16, gripL='claw')
    m.hold('L', 12, 14.5, (-.22, .24, .20), point=(-.35, .05, -.93), palm=(.1, -1, -.1), into=4, out=2)
    m.k(18, sink=.63, pelvis=(-50, 22, 8), chest=(-72, 44, 18), handL=(.42, .34, -.20), handR=(-.62, -.02, .04))
    m.k(23, sink=.55, pelvis=(-44, 16, 6), chest=(-56, 32, 14), handL=(.44, .36, -.06), handR=(-.60, .02, -.06), gripL='fist', poseL='fist')
    m.k(29, sink=.36, pelvis=(-40, 12, 0), chest=(-52, 22, 0), heelL=6, handL=(.38, .38, -.06), handR=(-.42, .04, -.22), elbowL=34, elbowR=40)
    m.k(33, weight=.55, sink=.29, pelvis=(-38, 10, 0), chest=(-50, 18, 0), heelL=0, handL=(.38, .38, -.10), handR=(-.38, .04, -.22))
    m.step('R', 33, 41, m.home('R')[:2] + (-394,), lift=.045, heel=16)
    m.k(40, sink=.10, pelvis=(-26, 4, 0), chest=(-34, 9, 0), gripL='soft', gripR='soft', poseL='guard', poseR='guard_rear')
    m.guard(46)
    return (m.event(13, 'plant', hand='l').event(16, 'fire_arc', foot='r').event(25, 'fire_arc_end', foot='r')
            .hit(17, 24, 'foot_r', .45, reach=2.4, damage=20, push=1.5).cancel(34, 46).cost(18, 2.))


def arc_rising():
    """Both arms in one long line over a deep lunge; then the rear hand swings down past the ground and up over the head, the front one
    back behind the body, and the stretch pulls the fighter off the ground."""
    m, T = Striker('Fire_Arc_Rising', 44, 'Rising arc').flow(drag=14, alive=.8), .78
    m.step('L', 2, 8, (.20, .66, 6), lift=.05, heel=-14).pivot('R', 3, 9, -62)
    m.air(18, 30).free('L', 18, 30, m.home('L', (0, T)), out=3, into=5).free('R', 16, 31, m.home('R', (0, T)), out=4, into=5)
    m.k(1, aim=(0, -.05, 0)).k(9, aim=(.02, .18, 600)).k(12, aim=(.06, .32, 600)).k(18, aim=(.08, .64, 0))
    m.k(4.6, weight=.42, sink=.16, pelvis=(-36, 12, 0), chest=(-52, 22, 0), handR=(-.30, .20, -.30), elbowR=40, gripL='spear', gripR='spear',
        **arm('L', (-52, 22, 0), (.10, 1, .20), reach=.44, elbow=60))
    for f, sink, pelvis, chest, right, left in (
            (8.6, .44, (-54, 26, 0), (-88, 44, 0), (-.12, -1, .02), (0, 1, .12)), (10.6, .52, (-48, 34, 0), (-78, 66, 0), (-.05, -.70, -.75), (.04, 1, -.10)),
            (12.4, .52, (-28, 34, 0), (-52, 74, 0), (.08, .05, -1), (.10, .75, -.65)), (14.4, .24, (-2, 12, 0), (-10, 38, 0), (.06, .95, -.35), (.22, -.05, -1)),
            (16, .02, (12, 4, 0), (17, 6, 2), (.06, .72, .70), (.32, -.60, -.75)), (18, -.10, (18, 8, 0), (32, -16, 6), (.02, .08, 1), (.38, -.80, -.55)),
            (24, -.05, (18, 10, 0), (34, -22, 8), (.0, -.14, 1), (.48, -.80, -.40))):
        m.k(f, sink=sink, pelvis=pelvis, chest=chest, **arm('R', chest, right, UPRIGHT, .57 if f < 16 else .67, elbow=30), **arm('L', chest, left, elbow=70))
    m.k(9, gripL='spear').k(15, gripL='fist')
    m.k(18, weight=.9, heelL=58, heelR=50, legL=(.02, -.10, -.89), legR=(.06, -.46, -.74), flexL=45, flexR=45)
    m.k(14, look=(0, 4, 1.6)).k(19, look=(0, 3, 3.0)).k(24, look=(0, 3, 2.8)).k(29, look=(0, 4, 1.62))
    m.k(23, legL=(.03, -.28, -.86), legR=(.08, -.60, -.56))
    m.k(30, sink=.10, weight=.6, pelvis=(-10, 6, 0), chest=(-2, 12, 0), legL=(.03, .10, -.87), legR=(.05, -.16, -.84), flexL=20, flexR=20, heelL=16, heelR=20,
        handR=(-.46, .34, .16), poseR='guard_rear', elbowR=60, handL=(.46, .16, -.20), elbowL=36)
    m.k(34, weight=.5, sink=.31, pelvis=(-22, 9, 0), chest=(-18, 20, 0), heelL=0, heelR=0, handR=(-.42, .28, -.20), poseL='guard', gripL='soft', gripR='soft')
    m.life = .9
    m.guard(44, travel=T)
    return (m.event(13, 'fire_arc', hand='r').event(19, 'fire_arc_end', hand='r').hit(13, 19, 'hand_r', .5, reach=3., damage=20, push=1.5)
            .cancel(35, 44).cost(18, 2.))


def jet_dash():
    """Fists sweep back, the jets catch the falling body and shoot it forward flat over the ground; the legs swing through under it into
    a low bow stance and a palm stops the flight."""
    m, T = Striker('Fire_Jet_Dash', 36, 'Jet dash').flow(drag=14, alive=.8), 2.6
    m.grounded = False                                            # the jets push, not only the soles
    m.air(12, 23).free('L', 12, 23, m.home('L', (0, T)), out=3, into=4).free('R', 10, 25, (-.17, T - .60, -40), out=4, into=4)
    m.k(1, aim=(0, -.06, 0))
    for f, fwd in ((3, -.07), (6, .0), (8, .12), (10, .30), (12, .545), (23, 2.02), (25, 2.27), (27, 2.43), (30, 2.54)):
        m.k(f, aim=(.01, fwd, 3000))
    m.k(33, aim=(.01, 2.54, 0))
    for f, sink, pelvis, chest, back in ((5.5, .32, (-14, 24, 0), (-8, 46, 0), (.32, -.70, -.60)), (8.5, .30, (-12, 32, 0), (-6, 52, 0), (.28, -1, -.25)),
                                         (12, .04, (-8, 42, 0), (-3, 56, 0), (.26, -1, -.10)), (16, .0, (-3, 72, 0), (0, 80, 0), (.24, -1, -.02))):
        m.k(f, sink=sink, pelvis=pelvis, chest=chest, **arm('L', chest, back, elbow=80), **arm('R', chest, (-back[0], *back[1:]), elbow=80))
    m.k(5, weight=.5, gripL='fist', gripR='fist', heelL=10, heelR=20)
    m.k(12, weight=.8, heelL=58, heelR=50, legL=(.02, -.10, -.89), legR=(.06, -.28, -.82), flexL=45, flexR=45)
    m.k(15, legL=long((.03, .02, -.89), .94), legR=long((.05, -.06, -.90), .955))
    m.k(17, legL=(.05, .26, -.66)).k(19, pelvis=(2, 52, 0), chest=(6, 64, 0), legL=(.06, .60, -.42), legR=(.05, -.14, -.93), flexL=20)
    m.k(22, handR=(-.30, .14, -.16), gripR='splay', poseR='push', elbowR=40)
    m.k(23, sink=.24, weight=.4, pelvis=(12, 18, 0), chest=(20, 34, 0), legL=(.05, .62, -.62), legR=(.05, -.46, -.70), flexL=-5, heelL=-14, heelR=44)
    m.k(25.5, weight=.70, sink=.42, pelvis=(20, 14, 0), chest=(54, 18, 0), heelL=0, heelR=38,
        **arm('R', (54, 18, 0), (.02, 1, .04), (0, 1, -.1), point=(0, .25, 1), elbow=40), **arm('L', (54, 18, 0), (.35, -.85, -.35), reach=.50, elbow=70))
    m.stop(25.5, 'handR', 'chest').jolt(24, .5)
    m.k(28, sink=.40, pelvis=(16, 12, 0), chest=(48, 18, 0), **arm('R', (48, 18, 0), (.02, 1, .02), (0, 1, -.1), point=(0, .25, 1), elbow=40))
    m.step('R', 28, 33, m.home('R', (0, T)), lift=.05, heel=16)
    m.k(31.5, sink=.12, weight=.5, heelR=0, pelvis=(-10, 5, 0), chest=(-8, 10, 0), gripL='soft', gripR='soft', poseL='guard', poseR='guard_rear')
    m.life = .9
    m.guard(36, travel=T)
    return (m.event(8, 'jet', hand='l').event(8, 'jet', hand='r').event(23, 'land', foot='l').event(26, 'fire_palm', hand='r')
            .window('immune', 8, 18).cancel(29, 36).cost(16, 1.8))


def fireball():
    """Wide arms gather a ball of fire at the rear hip while the body coils down over the back leg and the front knee comes up; then a
    long step, the hips turn in, and one line from the rear heel to both palms throws it."""
    m, T = Striker('Fire_Fireball', 50, 'Fireball').flow(drag=14, alive=.9), .60
    m.touch, m.grounded, m.life = True, False, .9
    coil, blow = (-94, 18, -14), (10, 24, 0)
    over, under = ((-.7, .6, -.1), (-.1, -.1, -1)), ((-.6, .8, -.1), (-.1, .1, 1))
    for f, fwd, pull in ((1, -.05, 0), (5, -.07, 600), (10, -.12, 1500), (15, -.14, 1500), (19, -.03, 1500), (23, .24, 1500), (26, .46, 1500),
                         (30, .60, 1500), (35, .60, 1000), (41, .55, 0)):
        m.k(f, aim=(-.03 if 5 < f < 20 else .02, fwd, pull))
    m.k(6.5, weight=.38, sink=.10, pelvis=(-24, 0, 0), chest=(-28, -4, 0), handL=(.66, .14, .16), handR=(-.54, .02, -.30), elbowL=70, elbowR=60,
        gripL='ball', gripR='ball', poseL='wide', poseR='wide')
    m.k(11.5, weight=.15, sink=.27, pelvis=(-50, 6, -4), chest=(-80, 12, -8), handL=(.03, .46, -.08), handR=(-.24, .38, -.46), elbowL=84, elbowR=40,
        poseL=over, poseR=under)
    m.pivot('R', 4, 11, -68)
    m.step('L', 13, 23, (.20, T + .27, 2), lift=.24, heel=-14)
    m.k(17, weight=.05, sink=.35, pelvis=(-60, 10, -8), chest=coil, handL=(.02, .45, -.08), handR=(-.20, .37, -.40), elbowL=88, poseL=over, poseR=under)
    m.k(20, poseL=over, poseR=under)
    m.k(22, pelvis=(-8, 10, 0), chest=(-60, 22, -5), sink=.30, handL=(.0, .42, -.08), handR=(-.15, .36, -.32), heelR=16)
    m.k(22.8, poseL=((-.1, 1, -.2), (-1, 0, .1)), poseR=((-.1, .8, .5), (-1, .3, 0)))
    m.k(25, weight=.72, sink=.31, pelvis=(24, 10, 0), chest=blow, heelR=34, **arm('R', blow, (.28, 1, -.14), (0, 1, 0), reach=.57, point=(-.15, .1, 1), elbow=40),
        **arm('L', blow, (-.28, 1, -.30), (0, 1, 0), reach=.57, point=(.15, .1, -1), elbow=30))
    m.stop(25, 'handL', 'handR', 'chest').jolt(26, .8).k(23, gripL='ball', gripR='ball').k(25.5, gripL='splay', gripR='splay')
    m.k(29, weight=.70, sink=.32, pelvis=(22, 8, 0), chest=(9, 20, 0), heelR=36, handL=(.09, .55, -.06), handR=(-.09, .55, .06))
    m.k(35, weight=.60, sink=.20, pelvis=(4, 4, 0), chest=(2, 7, 0), handL=(.42, .38, -.14), handR=(-.34, .36, -.18), poseL='guard', poseR='wide', elbowL=36, elbowR=40)
    m.step('R', 32, 39, m.home('R', (0, T)), lift=.05, heel=16)
    m.step('L', 39, 44, m.home('L', (0, T)), lift=.025, heel=8)
    m.k(41, weight=.48, sink=.07, heelR=0, gripL='soft', gripR='soft', poseL='guard', poseR='guard_rear')
    m.guard(50, travel=T)
    return (m.event(11, 'gather', hand='r').event(26, 'fireball', hand='r').hit(26, 28, 'hand_r', .45, reach=16., damage=26, push=2.)
            .cancel(37, 50).cost(20, 2.))


def lightning_draw():
    """Two fingers of each hand draw large opposite circles, the arms cross, then split the energy like a bow being drawn. Everything
    is still. One thrust through the drawn arm lets the lightning go, and it kicks the fighter back."""
    m, T = Striker('Fire_Lightning_Draw', 70, 'Lightning').flow(drag=16, alive=.7), .10
    m.grounded = False

    def ring(side, a):
        """A hand on its circle in front of the chest; a in degrees: 0 lowest, 90 crosses the middle, 180 highest."""
        s, c, sg = np.sin(np.radians(a)), np.cos(np.radians(a)), 1 if side == 'L' else -1
        return {'hand' + side: (sg * (.25 - .33 * s), .34 + .04 * s, -.02 - .42 * c), 'elbow' + side: 45 - 20 * c,
                'pose' + side: ((.05 - .35 * s, .75, -.65 * c), (-.65, -.6 * s, -.25 + .3 * c))}

    m.k(4, gripL=TWO, gripR=TWO)
    for i in range(9):
        a = 45. + 45 * i
        s = np.sin(np.radians(a))
        m.k(6 + 2.75 * i, weight=.48 + .20 * s, sink=.17 - .03 * np.cos(np.radians(2 * a)), pelvis=(-14 + 15 * s, 3, 2 * s),
            chest=(-9 + 30 * s, 7, 5 * s), **ring('R', a), **ring('L', a + 180))
    m.k(32, weight=.40, sink=.12, pelvis=(-20, 2, 0), chest=(-22, 2, 0), handR=(.13, .30, -.02), handL=(-.12, .40, -.01), elbowL=40, elbowR=40,
        poseL=((-.45, .25, .85), (-.7, -.7, 0)), poseR=((-.45, .25, .85), (-.7, -.7, 0)))
    aim, thrust = (-80, 4, 0), (68, 14, 5)
    m.step('L', 32, 39, (.18, .42, 2), lift=.05, heel=-10).pivot('R', 32, 40, -66)
    for f in (40, 45.5):
        m.k(f, weight=.20, sink=.25, pelvis=(-48, 3, 0), chest=aim, handR=(-.17, .22, .10), poseR=((-1, .1, 0), (0, 0, -1)), elbowR=92,
            **arm('L', aim, (.02, 1, .06), elbow=50))
        m.stop(f, 'handL', 'handR', 'chest', 'pelvis', 'poseL', 'poseR', 'sink')
    m.quiet = ((41, 45),)
    m.life = .9
    m.k(46.6, chest=(-84, 5, 0), handR=(-.19, .20, .10), elbowR=88)                         # the last of the draw, while the hips already go
    m.step('L', 45, 50, (.18, .74, 2), lift=.05, heel=-12).pivot('R', 45, 50, -26)             # the rear heel turns out as the hip drives
    for f, fwd, pull in ((41, -.01, 0), (45, -.01, 1500), (47, .06, 1500), (50, .33, 1500), (52, .41, 1500), (54, .37, 1500), (57, .17, 1500), (61, .03, 1000), (65, .03, 0)):
        m.k(f, aim=(.02, fwd, pull))
    m.k(48.4, pelvis=(38, 2, 0))
    cover(m, 'R', 47, 50.4, 56)
    m.k(50, weight=.75, sink=.27, chest=thrust, heelR=34, **arm('R', thrust, (.02, 1, .10), elbow=55), **arm('L', thrust, (.25, -1, -.12), elbow=70))
    m.stop(50, 'handR', 'chest').jolt(51, 1.)
    m.k(53, sink=.285, pelvis=(39, 3, 0), chest=thrust, **arm('R', thrust, (.02, 1, .10), elbow=55))
    m.k(56.6, weight=.22, sink=.16, pelvis=(10, -4, 0), chest=(26, -12, 4), heelR=0, handR=(-.20, .38, .36), poseR=((.1, .4, .9), (-.8, .5, 0)), elbowR=50,
        handL=(.52, .10, -.16), poseL='balance', elbowL=60)
    m.step('L', 53, 59, m.home('L', (0, T)), lift=.05, heel=14)
    m.step('R', 59, 65, m.home('R', (0, T)), lift=.04, heel=12)
    m.k(61, weight=.40, sink=.15, pelvis=(-14, 4, 0), chest=(-14, 9, 0), handR=(-.26, .34, .02), gripL='soft', gripR='soft', poseL='guard', poseR='guard_rear')
    m.guard(70, travel=T)
    return (m.event(8, 'charge', hand='l').event(8, 'charge', hand='r').event(51, 'lightning', hand='r').hit(51, 53, 'hand_r', .35, reach=20., damage=48, push=4.)
            .cancel(60, 70).cost(34, 6.))


def finisher():
    """Lead and rear fist with no breath between them; the cross pulls the back leg through into a tornado kick; and out of the landing one
    long, low leap into a deep stance that throws all he has left from both fists: the dragon's breath."""
    m, T = Striker('Fire_Finisher', 100, 'Dragon breath').flow(drag=14, alive=.8), 1.62
    m.grounded = False
    m.k(1, tip_pelvis=(0, 0), tip_chest=(0, 0))
    for f, lat, fwd, pull in ((1, 0, -.05, 0), (3, 0, -.05, 400), (6, .01, .03, 900), (10, .03, .24, 1600), (15, .03, .33, 1600), (20, .02, .60, 1600), (26, .05, .80, 1600),
                              (27, .05, .82, 0), (42, .07, 1.08, 0), (45, .07, 1.12, 900), (51, .06, 1.17, 1500), (56, .04, 1.30, 1500), (57, .04, 1.32, 0), (67, .02, 1.62, 0),
                              (70, .01, 1.70, 1500), (82, .0, 1.72, 1500), (92, .0, 1.62, 0)):
        m.k(f, aim=(lat, fwd, pull))
    # the fists
    load, one, two = (-4, 5, 5), (-68, 5, -7), (62, 10, 7)
    m.k(3.6, weight=.35, sink=.08, pelvis=(-4, 3, 0), chest=load, handL=(.21, .23, .02), handR=(-.12, .24, .03), elbowL=16, elbowR=20,
        gripL='fist', gripR='fist', poseL='fist', poseR='fist')
    m.step('L', 3, 9, (.175, .50, 0), lift=.05, heel=-12)
    m.k(8, pelvis=(-44, -2, 0), heelR=12)
    m.k(9, weight=.70, sink=.09, chest=one, handR=(-.10, .22, .05), elbowR=14, **arm('L', one, (0, 1, .08), elbow=62))
    m.pivot('R', 10, 15, 18)
    m.k(14, pelvis=(34, 0, 0), heelR=30)
    m.k(15, weight=.80, sink=.115, heelR=42, chest=two, handL=(.11, .20, .07), elbowL=14, poseL='fist', **arm('R', two, (.02, 1, .06), elbow=62))
    m.jolt(10, .4).jolt(16, .5)
    cover(m, 'L', 4, 9.4, 14)
    cover(m, 'R', 10, 15.4, 21)
    m.life = .9
    # the back leg comes through, the back turns to the enemy, the knee pulls him off the ground
    m.step('R', 15, 22, (-.05, .84, 92), lift=.06, heel=20).pivot('L', 17, 24, 80).pivot('R', 22, 27, 176)
    m.air(27, 43).free('L', 22, 43, (.13, 1.06, 436), out=4, into=4).free('R', 27, 46, (-.09, 1.52, 392), out=4, into=5)
    m.spot = (19, 31, 360)
    m.k(20, sink=.17, weight=.5, pelvis=(66, 6, 0), chest=(100, 16, 0), handL=(.36, .20, -.12), handR=(-.04, .43, -.20), elbowL=40, elbowR=44, poseR='fist', heelL=20)
    m.k(24, sink=.24, weight=0, pelvis=(134, 10, 0), chest=(168, 20, 0), handL=(.42, -.04, -.30), handR=(-.10, .38, -.24), legL=(.12, .10, -.62), flexL=30, heelR=6)
    m.k(27, sink=-.05, heelR=52, pelvis=(192, 0, 0), chest=(216, 2, 0), handL=(.34, .24, .16), handR=(-.36, .20, .02), legL=(.14, .44, -.34), legR=(.05, -.08, -.88), flexR=48)
    m.k(30, pelvis=(262, 0, 0), chest=(278, 2, 0), handL=(.20, .30, .06), handR=(-.40, .12, -.10), legL=(.10, .36, -.42), legR=(.34, .30, -.38), flexR=30,
        tip_pelvis=(0, -8), tip_chest=(0, -14))
    m.k(32.4, legR=long((.52, .66, -.10), .84), flexR=44)
    m.k(34, pelvis=(342, 0, 0), chest=(326, 0, 0), tip_pelvis=(0, -34), tip_chest=(0, -48), legR=long((.02, .89, .10)), legL=(.06, .30, -.44), handL=(.44, .22, .02), handR=(-.58, -.08, -.22),
        elbowL=60, elbowR=50)
    m.k(36.5, pelvis=(382, 0, 0), chest=(366, 2, 0), legR=long((-.24, .84, -.12), .93), handL=(.48, .10, -.12))
    m.k(40, tip_pelvis=(0, -8), tip_chest=(0, -10), legR=(.0, .56, -.40), legL=(.03, .06, -.90), flexL=16, flexR=12)
    m.k(43, sink=.05, weight=1, pelvis=(412, 4, 0), chest=(406, 12, 0), tip_pelvis=(0, 0), tip_chest=(0, 0), heelL=18, legR=(.06, .62, -.62), handL=(.50, .10, -.16), handR=(-.36, .28, -.12))
    # he sinks, coils both fists behind the hip ...
    m.k(47, heelL=0)
    m.k(52, sink=.38, weight=.62, pelvis=(424, 10, -2), chest=(456, 22, -4), handL=(.37, -.10, -.32), handR=(.13, .265, -.36), elbowL=52, elbowR=48, poseL='fist', poseR='fist',
        look=(0, 6, 1.5))
    # ... and goes through the enemy
    m.air(57, 68).free('L', 57, 69, (.17, T - .55, 408), out=4, into=4).free('R', 57, 68, (-.13, T + .30, 354), out=4, into=4)
    m.k(57, sink=.06, pelvis=(398, 16, 0), chest=(436, 24, 0), heelL=48, heelR=40, legL=(.05, -.24, -.84), legR=(.05, .10, -.86), flexL=45, flexR=40, handL=(.38, -.06, -.30), handR=(.10, .27, -.32))
    m.k(63, pelvis=(378, 16, 0), chest=(412, 20, 0), legL=(.08, -.44, -.70), legR=(.08, .56, -.52), flexL=40, flexR=5, handL=(.36, .0, -.26), handR=(.06, .30, -.26))
    blow = (358, 20, 0)
    m.k(68, sink=.20, heelL=30, heelR=-12, legL=(.10, -.52, -.68), legR=(.06, .56, -.66), pelvis=(366, 14, 0))
    m.k(70, weight=.36, sink=.33, heelR=0, heelL=26, chest=blow, look=(0, 8, 1.4), **arm('R', blow, (.24, 1, .06), UPRIGHT, elbow=34), **arm('L', blow, (-.24, 1, .06), UPRIGHT, elbow=34))
    m.stop(70, 'handL', 'handR', 'chest').jolt(70, 1.)
    m.k(80, weight=.34, sink=.35, pelvis=(364, 16, 0), chest=(359, 25, 0), **arm('R', (359, 25, 0), (.24, 1, .05), UPRIGHT, elbow=34), **arm('L', (359, 25, 0), (-.24, 1, .05), UPRIGHT, elbow=34))
    m.step('R', 82, 89, m.home('R', (0, T), 360), lift=.05, heel=16).step('L', 86, 93, m.home('L', (0, T), 360), lift=.05, heel=14)
    m.k(88, sink=.17, weight=.5, heelL=0, pelvis=(350, 7, 0), chest=(348, 14, 0), handL=(.40, .33, -.14), handR=(-.26, .30, -.20), elbowL=32, elbowR=38, gripL='soft', gripR='soft',
        poseL='guard', poseR='guard_rear', look=(0, 4 + T, 1.6))
    m.guard(100, travel=T, pelvis=(340, 1.5, 0), chest=(333, 6.4, 0))
    return (m.event(9, 'fire_jab', hand='l').event(15, 'fire_jab', hand='r').event(27, 'takeoff', foot='r').event(34, 'fire_kick', foot='r').event(43, 'land', foot='l')
            .event(52, 'gather', hand='l').event(70, 'dragon_breath', hand='r').event(82, 'off', hand='r')
            .hit(9, 11, 'hand_l', .3, reach=3., damage=6, push=.4, label='jab').hit(15, 17, 'hand_r', .3, reach=3., damage=6, push=.6, label='cross')
            .hit(33, 36, 'foot_r', .5, reach=1.6, damage=18, push=1.5, label='kick').hit(70, 80, (0, T + 2.2, 1.3), 1.2, reach=10., damage=40, push=5., label='breath')
            .window('armor', 18, 80).cancel(88, 100).cost(40, 12))


# ------------------------------------------------------------------------------------ the kicks, and more fire

def fire(name, frames, title, drag=14, **more):
    """A clip with the full wind-up and follow-through of alive.py, and with leans of the whole body (`tip`) at hand."""
    m = Striker(name, frames, title, **more).flow(drag=drag, alive=.8)
    m.life = .9
    return m.k(1, tip_pelvis=(0, 0), tip_chest=(0, 0))


def tilted(turned, tip):
    """What a (yaw, pitch, roll) is together with a lean of `tip` degrees to the (left, front) of the stage."""
    s, c = np.sin(np.radians(turned[0])), np.cos(np.radians(turned[0]))
    return turned[0], turned[1] + tip[0] * s + tip[1] * c, turned[2] + tip[0] * c - tip[1] * s


def leg(side, hips, to, reach=.90, tip=(0, 0), bow=None, **more):
    """Keys for hips and a free leg that points along `to`, a direction of the world, from hips turned by `hips` and leaned by `tip`.
    reach: ankle to hip joint, STRAIGHT at the blow, FOLDED in the chamber. bow: where in the world the knee points, if not the way the hips face."""
    sg = 1 if side == 'L' else -1
    whole = tilted(hips, tip)
    d = seen(whole, np.array(to, float) / np.linalg.norm(to))
    keys = {'pelvis': hips, 'tip_pelvis': tip, 'leg' + side: (sg * reach * d[0], reach * d[1], reach * d[2])}
    if bow is not None:
        k = back(between(np.array([0, 0, -1.]), d * STAGE)) @ (seen(whole, bow) * STAGE)
        keys['knee' + side] = sg * float(np.degrees(np.arctan2(k[0], -k[1])))
    return {**keys, **{k + side: v for k, v in more.items()}}


def roundhouse_kick():
    """Loads the rear leg, steps out with the lead toes open, and lets the hip fall round over the standing foot: knee first, then the shin
    whips through at head height while the body leans away and the right arm swings down against it. The leg folds before it comes home."""
    m, T = fire('Fire_Roundhouse_Kick', 46, 'Roundhouse kick'), .26
    m.k(1, aim=(0, -.05, 0)).k(5, aim=(-.03, -.09, 300)).k(12, aim=(.12, .26, 500)).k(18, aim=(.16, .30, 300)).k(26, aim=(.14, .30, 0))
    m.step('L', 4, 10, (.175, .15 + T, 46), lift=.06, heel=-8).pivot('L', 11, 17, 122).pivot('L', 23, 32, 0)
    m.free('R', 11, 33, m.home('R', (0, T)), out=3, into=6)
    m.k(5.5, weight=.18, sink=.15, pelvis=(-36, 0, 0), chest=(-56, -6, -4), handL=(.30, .44, .02), handR=(-.24, .16, -.10), elbowL=40, elbowR=40,
        gripL='fist', gripR='fist', poseL='fist', poseR='fist')
    m.k(10.5, weight=.92, sink=.15, pelvis=(4, 8, 0), tip_pelvis=(0, 0), chest=(-22, 14, 0), tip_chest=(0, 0), handL=(.26, .36, .06), handR=(-.32, .20, .02), heelR=46, heelL=0)
    m.k(14, sink=.08, heelL=10, chest=(36, 6, 0), tip_chest=(0, -14), handL=(.16, .30, .06), handR=(-.42, .24, -.10),
        **leg('R', (60, 0, 0), (-.62, .30, .06), FOLDED, (0, -14), bow=(.25, 1, .3), flex=34))         # the hip is round before the knee opens
    m.k(17, sink=.02, heelL=16, chest=(66, 0, 0), tip_chest=(0, -44), handL=(.15, .27, .05), handR=(-.46, -.18, -.30), elbowR=50,
        **leg('R', (100, 0, 0), (-.04, 1, .50), STRAIGHT, (0, -34), flex=48))
    m.k(19.5, heelL=14, chest=(92, 2, 0), tip_chest=(0, -40), handR=(-.40, -.24, -.34),
        **leg('R', (124, 0, 0), (.44, .90, .42), NEARLY, (0, -30), flex=46))
    m.k(23, sink=.05, heelL=6, chest=(74, 6, 0), tip_chest=(0, -16), handR=(-.36, .06, -.26),
        **leg('R', (104, 2, 0), (.10, .75, -.10), FOLDED, (0, -12), flex=30))
    m.k(29, sink=.10, heelL=0, chest=(14, 10, 0), tip_chest=(0, 0), handL=(.32, .34, -.04), handR=(-.30, .24, -.14),
        **leg('R', (30, 5, 0), (-.14, -.15, -.85), .80, flex=18))
    m.k(34, weight=.42, sink=.19, pelvis=(-22, 6, 0), chest=(-26, 13, 0), handL=(.38, .34, -.10), handR=(-.24, .30, -.16), elbowL=34, elbowR=38, heelR=8)
    m.k(39, sink=.06, weight=.5, heelR=0, gripL='soft', gripR='soft', poseL='guard', poseR='guard_rear')
    m.guard(46, travel=T, tip_pelvis=(0, 0), tip_chest=(0, 0))
    return (m.event(11, 'pivot', foot='l').event(17, 'fire_kick', foot='r').hit(15, 19, 'foot_r', .45, reach=2., damage=24, push=2.)
            .cancel(33, 46).combo('Fire_Spinning_Heel_Kick', 20, 36).cost(14, 1.2))


def spinning_heel_kick():
    """Winds up to the left, steps across with the lead toes turned in, and spins on that foot with the back to the enemy. The head finds him
    over the shoulder, and only then the straight right leg comes round, heel first, and carries on past him into a deep stance."""
    m, T = fire('Fire_Spinning_Heel_Kick', 54, 'Spinning heel kick'), .34
    m.k(1, aim=(0, -.05, 0)).k(5, aim=(-.02, -.09, 300)).k(13, aim=(.10, .34, 500)).k(20, aim=(.10, .36, 400)).k(28, aim=(.09, .34, 0))
    m.step('L', 4, 11, (.09, .15 + T, -62), lift=.06, heel=-6).pivot('L', 11, 27, -352)
    m.free('R', 13, 33, (-.24, T - .50, -418), out=4, into=6)
    m.spot = (12, 20, -360)
    m.k(6, weight=.22, sink=.19, pelvis=(4, 1, 0), chest=(32, -5, 2), handL=(.44, .08, -.16), handR=(-.02, .42, -.12), elbowL=46, elbowR=50,
        gripL='fist', gripR='fist', poseL='fist', poseR='fist')
    m.k(11, weight=.9, sink=.18, pelvis=(-62, 8, 0), tip_pelvis=(0, 0), chest=(-58, 16, 0), tip_chest=(0, 0), handL=(.20, .32, -.06), handR=(-.20, .30, -.06), heelR=40, heelL=6)
    m.k(15.5, sink=.09, heelL=20, chest=(-190, 6, 0), tip_chest=(0, -24), handL=(.16, .30, .0), handR=(-.32, .20, -.20), elbowR=30,
        **leg('R', (-166, 2, 0), (.42, -.10, -.45), .50, (0, -16), flex=5))
    m.k(18, chest=(-248, 0, 0), tip_chest=(0, -50), handR=(-.44, .04, -.26), **leg('R', (-226, 0, 0), (.78, .50, .06), .80, (0, -34), flex=-4))
    m.k(20.4, sink=.03, heelL=22, chest=(-286, 0, 0), tip_chest=(0, -62), handL=(.46, .16, .02), handR=(-.56, -.10, -.16), elbowL=66, elbowR=56,
        **leg('R', (-276, 0, 0), (.02, 1, .38), STRAIGHT, (0, -44), flex=-10))
    m.k(23, chest=(-322, 0, 0), tip_chest=(0, -46), handL=(.54, .10, .02), **leg('R', (-316, 0, 0), (-.86, .42, .22), .93, (0, -34), flex=6))
    m.k(27, sink=.08, heelL=10, chest=(-366, 6, 0), tip_chest=(0, -12), handL=(.50, .20, -.02), handR=(-.44, .04, -.26),
        **leg('R', (-352, 3, 0), (-.62, -.25, -.55), .76, (0, -10), flex=20))
    m.k(32, weight=.8, sink=.18, heelL=0, chest=(-408, 15, 0), tip_chest=(0, 0), **leg('R', (-386, 8, 0), (-.18, -.50, -.76), .88, flex=14))
    m.k(37.5, weight=.55, sink=.31, pelvis=(-402, 12, 0), chest=(-420, 18, 0), handL=(.40, .38, -.08), handR=(-.42, .0, -.20), elbowL=38, elbowR=44)
    m.step('R', 40, 48, m.home('R', (0, T), -360), lift=.045, heel=16)
    m.step('L', 47, 51, m.home('L', (0, T), -360), lift=.02, heel=6)
    m.k(46, sink=.10, pelvis=(-388, 4, 0), chest=(-396, 10, 0), gripL='soft', gripR='soft', poseL='guard', poseR='guard_rear')
    m.guard(54, travel=T, pelvis=(-380, 1.5, 0), chest=(-387, 6.4, 0), tip_pelvis=(0, 0), tip_chest=(0, 0))
    return (m.event(11, 'pivot', foot='l').event(20, 'fire_kick', foot='r').event(33, 'land', foot='r')
            .hit(18, 23, 'foot_r', .5, reach=1.8, damage=30, push=3.).cancel(41, 54).cost(18, 2.))


def axe_kick():
    """A step in, and the rear leg swings up in a crescent from the outside until the heel hangs over the enemy's head. There it stops for a
    breath, the standing heel off the ground. Then the hip drops and the whole leg comes down like an axe."""
    m, T = fire('Fire_Axe_Kick', 52, 'Axe kick'), .80
    m.k(1, aim=(0, -.05, 0)).k(5, aim=(-.03, -.10, 300)).k(12, aim=(.12, .40, 500)).k(19, aim=(.12, .44, 500)).k(26, aim=(.02, .88, 900)).k(31, aim=(.02, .92, 300)).k(42, aim=(.0, .74, 0))
    m.step('L', 4, 11, (.15, .65, 22), lift=.07, heel=-10)
    m.free('R', 10, 26, (-.10, 1.24, -6), out=4, into=3)
    m.k(6, weight=.18, sink=.19, pelvis=(-34, 1, 0), chest=(-52, -5, -3), handL=(.34, .40, .02), handR=(-.32, .02, -.28), elbowL=40, elbowR=44,
        gripL='fist', gripR='fist', poseL='fist', poseR='fist')
    m.k(11, weight=.95, sink=.12, pelvis=(-20, 4, 0), tip_pelvis=(0, 0), chest=(-34, 10, 0), tip_chest=(0, 0), heelR=48)
    m.k(11.6, legR=(.10, -.28, -.80), flexR=30)
    m.k(14.5, sink=.05, heelL=8, chest=(-22, -4, 0), handL=(.40, .30, .10), handR=(-.44, .10, -.12), elbowL=54, elbowR=56,
        **leg('R', (-6, -12, 0), (-.62, .78, .10), .88, bow=(.1, .5, .8), flex=20))
    m.k(18.2, sink=-.02, heelL=30, chest=(4, -12, 2), handL=(.50, .18, .16), handR=(-.50, .10, .16), elbowL=74, elbowR=74, look=(0, 3, 1.7),
        **leg('R', (14, -30, 0), (-.04, .44, .98), NEARLY, bow=(0, -.6, .6), flex=-6))
    m.k(20.5, heelL=30, sink=.02, chest=(6, -12, 2), **leg('R', (18, -30, 0), (.06, .46, .96), STRAIGHT, bow=(0, -.6, .6), flex=-12))
    m.k(23.4, sink=.14, heelL=26, chest=(20, 14, 2), handL=(.44, .10, -.16), handR=(-.40, .16, -.24), look=(0, 3, 1.2),
        **leg('R', (24, -2, 0), (.03, 1, .06), STRAIGHT, flex=0))
    m.k(26, sink=.28, weight=.42, heelL=46, heelR=0, chest=(20, 34, 0), handL=(.42, -.06, -.34), handR=(-.36, .20, -.36), look=(0, 3, .9), **leg('R', (20, 14, 0), (.02, .70, -.70), NEARLY, flex=0))
    m.jolt(26, 1.3)
    m.k(30, sink=.40, weight=.36, heelL=30, pelvis=(16, 16, 0), chest=(14, 38, 0), handL=(.44, .0, -.34), handR=(-.36, .24, -.34))
    m.step('R', 33, 41, m.home('R', (0, T)), lift=.05, heel=16).step('L', 40, 47, m.home('L', (0, T)), lift=.05, heel=-6)
    m.k(37, sink=.20, weight=.8, heelL=4, pelvis=(-4, 8, 0), chest=(-4, 18, 0), handL=(.40, .32, -.12), handR=(-.30, .26, -.20), elbowL=34, elbowR=38, look=(0, 4, 1.5))
    m.k(43, sink=.09, weight=.5, heelL=0, pelvis=(-18, 4, 0), chest=(-22, 10, 0), gripL='soft', gripR='soft', poseL='guard', poseR='guard_rear')
    m.guard(52, travel=T, tip_pelvis=(0, 0), tip_chest=(0, 0))
    return (m.event(18, 'raise', foot='r').event(23, 'fire_kick', foot='r').event(26, 'fire_slam', foot='r')
            .hit(21, 26, 'foot_r', .5, reach=1.8, damage=32, push=1.).cancel(37, 52).cost(18, 2.2))


def tornado_kick():
    """The rear leg walks through with a turn, the left knee is thrown up and pulls him off the ground with his back to the enemy; in the air the
    body keeps turning, the legs change, and the right one whips round at head height at the top of the flight. Lands left, then right."""
    m, T = fire('Fire_Tornado_Kick', 64, 'Tornado kick'), 1.05
    m.k(1, aim=(0, -.05, 0)).k(5, aim=(.02, -.03, 300)).k(12, aim=(.02, .34, 500)).k(19, aim=(-.02, .55, 0))
    m.step('R', 4, 12, (-.04, .55, 88), lift=.07, heel=18).pivot('L', 6, 13, 70).pivot('R', 13, 19, 186)
    m.air(19, 37).free('L', 12, 37, (.15, T + .02, 396), out=4, into=4).free('R', 19, 41, (-.22, T - .42, 326), out=4, into=5)
    m.spot = (11, 23, 360)
    m.k(5, weight=.62, sink=.17, pelvis=(-34, 1, 0), chest=(-60, -5, -3), handL=(.26, .42, -.04), handR=(-.38, .02, -.22), elbowL=46, elbowR=46,
        gripL='fist', gripR='fist', poseL='fist', poseR='fist')
    m.k(11, sink=.20, weight=.35, pelvis=(58, 8, 0), chest=(80, 18, 0), handL=(.42, .10, -.20), handR=(-.06, .42, -.20), heelL=26, tip_pelvis=(0, 0), tip_chest=(0, 0))
    m.k(15.5, sink=.27, weight=0, pelvis=(128, 12, 0), chest=(158, 24, 0), handL=(.42, -.08, -.32), handR=(-.12, .36, -.26), legL=(.12, .06, -.66), flexL=30, heelR=4)
    m.k(19, sink=-.06, heelR=54, pelvis=(190, -2, 0), chest=(206, -2, 0), handL=(.30, .28, .24), handR=(-.32, .26, .16), legL=(.12, .50, -.26), legR=(.05, -.08, -.88), flexR=48)
    m.k(23.5, pelvis=(290, 0, 0), chest=(300, 4, 0), handL=(.18, .30, .06), handR=(-.32, .20, -.06), legL=(.12, .42, -.34), legR=(.26, .20, -.66), flexR=36,
        tip_pelvis=(0, -8), tip_chest=(0, -14))
    m.k(26, chest=(352, 2, 0), tip_chest=(0, -30), handL=(.16, .30, .06), handR=(-.42, .16, -.16), legL=(.08, .36, -.38),
        **leg('R', (386, 0, 0), (-.66, .32, .12), FOLDED, (0, -22), bow=(.25, 1, .3), flex=36))
    m.k(28.6, chest=(410, 0, 0), tip_chest=(0, -50), handR=(-.52, -.14, -.26), handL=(.20, .28, .04), elbowR=54, legL=(.06, .30, -.46),
        **leg('R', (450, 0, 0), (-.02, 1, .40), STRAIGHT, (0, -40), flex=50))
    m.k(31, chest=(436, 2, 0), tip_chest=(0, -38), handL=(.40, .20, .04), elbowL=60, legL=(.05, .12, -.76), **leg('R', (474, 0, 0), (.56, .84, .20), NEARLY, (0, -28), flex=44))
    m.k(34.5, chest=(430, 6, 0), tip_chest=(0, -10), handL=(.50, .14, -.06), handR=(-.42, .10, -.24), legL=(.03, .06, -.88), flexL=18,
        **leg('R', (450, 2, 0), (.34, .52, -.46), .62, (0, -8), flex=24))
    m.k(37, sink=.05, weight=1, heelL=20, chest=(414, 12, 0), tip_chest=(0, 0), **leg('R', (424, 6, 0), (.0, .15, -.85), .80, flex=18))
    m.k(43, sink=.33, weight=.60, heelL=0, heelR=10, pelvis=(362, 12, 0), chest=(356, 24, 0), handL=(.42, .34, -.18), handR=(-.40, .12, -.26), elbowL=40, elbowR=44)
    m.jolt(37, .8)
    m.k(48, sink=.25, heelR=6, pelvis=(346, 9, 0), chest=(336, 18, 0))
    m.step('L', 47, 53, m.home('L', (0, T), 360), lift=.04, heel=10).step('R', 52, 59, m.home('R', (0, T), 360), lift=.04, heel=12)
    m.k(56, sink=.09, weight=.5, heelR=0, pelvis=(340, 4, 0), chest=(332, 10, 0), gripL='soft', gripR='soft', poseL='guard', poseR='guard_rear', handL=(.40, .35, -.10), handR=(-.22, .31, -.17))
    m.guard(64, travel=T, pelvis=(340, 1.5, 0), chest=(333, 6.4, 0), tip_pelvis=(0, 0), tip_chest=(0, 0))
    return (m.event(19, 'takeoff', foot='r').event(29, 'fire_kick', foot='r').event(37, 'land', foot='l')
            .hit(26, 32, 'foot_r', .55, reach=2., damage=34, push=3.5).window('immune', 20, 26).cancel(47, 64).cost(24, 2.8))


def low_sweep_kick():
    """Drops onto the left heel with the back upright, arms spread like wings, and draws a full circle over the ground with the straight right
    leg, from behind round the front. The turn winds him up out of the squat again."""
    m = fire('Fire_Low_Sweep_Kick', 50, 'Dragon sweep')
    m.pivot('L', 9, 29, 360).step('R', 3, 8, (-.38, -.42, -54), lift=.03, heel=14).step('R', 9, 29, (-.30, -.42, 312), lift=.02, heel=0, around=360, tuck=.88)
    m.whirl(9, 29, 360, lag=-.4, spot=(.30, .72))
    m.k(1, aim=(0, -.05, 0)).k(5, aim=(.0, -.08, 300)).k(11, aim=(.15, .08, 600)).k(18, aim=(.19, .06, 500)).k(26, aim=(.14, .06, 300)).k(33, aim=(.03, -.08, 0))
    m.k(5, weight=.42, sink=.13, pelvis=(-36, -1, 0), chest=(-62, -8, -3), handL=(.12, .44, .06), handR=(-.48, .02, .10), elbowL=60, elbowR=66,
        gripL='spear', gripR='spear', poseL='blade', poseR='blade')
    m.k(11, weight=1., sink=.60, pelvis=(-20, 22, 0), chest=(-34, 36, 4), heelL=15, handL=(.52, .24, -.12), handR=(-.46, .24, -.20), elbowL=60, elbowR=60,
        poseL='balance', poseR='balance', look=(0, 4, .9))
    m.k(16, sink=.62, pelvis=(0, 16, 2), chest=(-10, 26, 8), heelL=16, handL=(.60, .10, .02), handR=(-.54, .20, -.18))
    m.k(22, sink=.585, pelvis=(-4, 14, 2), chest=(8, 24, 8), heelL=15, handL=(.62, .04, .06), handR=(-.46, .30, -.16))
    m.k(29, weight=.72, sink=.42, pelvis=(-24, 12, 0), chest=(4, 20, 2), heelL=12, handL=(.50, .22, .0), handR=(-.22, .44, -.14))
    m.k(34, weight=.45, sink=.26, pelvis=(-34, 9, 0), chest=(-44, 16, 0), heelL=0, handL=(.36, .42, .02), handR=(-.44, .02, -.12), elbowL=40, elbowR=54, poseL='blade', poseR='fist', gripR='fist')
    m.k(38, look=(0, 4, 1.6))
    m.step('R', 36, 44, m.home('R')[:2] + (326,), lift=.045, heel=16)
    m.k(43, sink=.09, weight=.5, pelvis=(-24, 4, 0), chest=(-32, 9, 0), gripL='soft', gripR='soft', poseL='guard', poseR='guard_rear')
    m.guard(50, tip_pelvis=(0, 0), tip_chest=(0, 0))
    return (m.event(11, 'fire_arc', foot='r').event(19, 'fire_kick', foot='r').event(28, 'fire_arc_end', foot='r')
            .hit(13, 24, 'foot_r', .45, reach=2.2, damage=20, push=1.2).cancel(36, 50).cost(16, 1.8))


def wall():
    """Breathes in and sinks over the rear leg with both hands low; a stamp of the lead foot, the hips drive up, and the arms tear a wall of fire
    out of the ground, one just before the other. He leans into it and shoves it away."""
    m = fire('Fire_Wall', 62, 'Wall of fire')
    m.k(1, aim=(0, -.05, 0)).k(9, aim=(-.03, -.14, 400)).k(17, aim=(.0, -.12, 500)).k(23, aim=(.01, .06, 500)).k(32, aim=(.0, .04, 300)).k(38, aim=(.02, .16, 400)).k(46, aim=(.0, .02, 0))
    m.step('R', 3, 10, (-.27, -.36, -52), lift=.05, heel=16).step('L', 13, 20, (.20, .34, -2), lift=.13, heel=4, stamp=True)
    m.k(6, weight=.45, sink=.02, pelvis=(-26, -2, 0), chest=(-34, -7, -2), handL=(.46, .30, .12), handR=(-.40, .22, .10), elbowL=54, elbowR=54, poseL='wide', poseR='wide', gripL='ball', gripR='ball')
    m.k(12, weight=.16, sink=.24, pelvis=(-44, 12, -2), chest=(-66, 26, -4), handL=(.18, .34, -.40), handR=(-.34, .10, -.44), elbowL=40, elbowR=36,
        poseL=((-.1, .5, -.85), (.0, .85, .5)), poseR=((-.1, .4, -.9), (.0, .9, .4)), gripL='claw', gripR='claw')
    m.k(17, weight=.18, sink=.38, pelvis=(-44, 22, 0), chest=(-64, 50, 0), handL=(.14, .38, -.42), handR=(-.24, .30, -.46), look=(0, 3, .8))
    m.k(20, sink=.40, weight=.52, pelvis=(-18, 14, 0), chest=(-40, 36, 0), handL=(.20, .46, -.26), handR=(-.20, .40, -.40)).jolt(20, .9)
    m.k(23, sink=.19, weight=.60, pelvis=(-2, -2, 0), chest=(-8, 0, 0), handL=(.34, .42, .26), handR=(-.24, .48, .02), elbowL=56, elbowR=50, heelR=14, look=(0, 4, 1.7),
        poseL=((.1, .25, .95), (-.1, .95, -.2)), poseR=((.1, .4, .9), (-.1, .9, -.3)), gripL='burst', gripR='claw')
    m.k(26, sink=.13, weight=.55, pelvis=(-6, -5, 0), chest=(4, -16, 0), handL=(.48, .30, .44), handR=(-.42, .34, .40), elbowL=70, elbowR=66,
        poseL=((.35, .1, .95), (-.1, .98, -.1)), poseR=((.35, .1, .95), (-.1, .98, -.1)), gripR='burst')
    m.k(31, sink=.17, weight=.42, heelR=4, pelvis=(-14, 2, 0), chest=(-16, 0, 0), handL=(.40, .22, .20), handR=(-.36, .22, .18), poseL='push', poseR='push', gripL='claw', gripR='claw', elbowL=52, elbowR=52)
    m.k(33.5, sink=.24, weight=.28, pelvis=(-24, 4, 0), chest=(-32, 6, 0), handL=(.32, .20, .04), handR=(-.32, .16, .04))
    m.k(38, sink=.27, weight=.74, heelR=30, pelvis=(8, 10, 0), chest=(12, 18, 0), handL=(.24, .55, .06), handR=(-.22, .56, .02), gripL='splay', gripR='splay', elbowL=42, elbowR=42)
    m.stop(38, 'handL', 'handR').jolt(38, .8)
    m.k(43, sink=.23, weight=.66, heelR=22, pelvis=(4, 9, 0), chest=(5, 15, 0), handL=(.26, .52, .02), handR=(-.24, .53, -.02))
    m.k(50, sink=.12, weight=.45, heelR=0, pelvis=(-14, 4, 0), chest=(-18, 8, 0), handL=(.38, .38, -.12), handR=(-.26, .34, -.18), gripL='soft', gripR='soft', poseL='guard', poseR='guard_rear', elbowL=32, elbowR=36)
    m.step('R', 43, 51, m.home('R'), lift=.045, heel=14).step('L', 50, 56, m.home('L'), lift=.03, heel=8)
    m.guard(62, tip_pelvis=(0, 0), tip_chest=(0, 0))
    return (m.event(20, 'stomp', foot='l').event(23, 'fire_wall', at=(0, 1.7, 0)).event(38, 'push', hand='l').event(48, 'off', hand='l')
            .hit(23, 30, (0, 1.7, 1.), 1.3, damage=18, push=1.5, label='rise').hit(38, 44, (0, 2.6, 1.), 1.4, reach=6., damage=14, push=3., label='push')
            .window('block', 23, 46).cancel(47, 62).cost(24, 4.))


def whip_lash():
    """The rear hand draws the lash up behind him in a long circle, the back arches after it, and hip, chest, elbow and wrist crack it down across
    the enemy one after the other. The rest of the swing coils round the body and comes back level, as a backhand with a step."""
    m, T = fire('Fire_Whip_Lash', 58, 'Fire whip', drag=30), .52
    m.k(1, aim=(0, -.05, 0)).k(9, aim=(-.05, -.12, 300)).k(17, aim=(.05, .28, 500)).k(25, aim=(.09, .34, 400)).k(33, aim=(.0, .62, 500)).k(45, aim=(.0, .46, 0))
    whip = ((.05, 1, .05), (0, 0, -1))
    m.step('L', 9, 16, (.19, .60, 6), lift=.07, heel=-10).pivot('R', 13, 18, 8)
    m.k(5, weight=.40, sink=.10, pelvis=(-30, 4, 0), chest=(-44, 8, -2), handR=(-.40, .18, -.34), handL=(.34, .40, .02), elbowR=36, elbowL=40, gripR='spear', gripL='spear', poseR=whip, poseL='blade')
    m.k(9, weight=.14, sink=.21, pelvis=(-50, 0, -2), chest=(-80, -6, -8), handR=(-.68, -.12, -.02), elbowR=70, handL=(.20, .48, .10), poseR=((.8, -.5, .1), (.2, .3, -1)))
    m.k(12.6, weight=.18, sink=.16, pelvis=(-40, -6, 0), chest=(-72, -16, -6), handR=(-.52, -.10, .48), elbowR=110, handL=(.22, .50, .12), poseR=((.2, -.6, .8), (-.2, .7, .6)))
    m.k(15.6, weight=.6, sink=.21, pelvis=(14, 0, 0), chest=(-28, -9, 2), handR=(-.36, .16, .56), elbowR=100, handL=(.30, .34, .0), poseR=((.0, .3, .95), (-.1, .9, -.3)), heelR=20)
    m.k(18, weight=.82, sink=.29, pelvis=(30, 12, 0), chest=(38, 24, 6), heelR=36, handL=(.30, .10, -.12), **arm('R', (38, 24, 6), (.10, 1, .02), reach=.57, elbow=60))
    m.k(21, sink=.32, weight=.80, pelvis=(32, 16, 0), chest=(60, 36, 8), handR=(.18, .42, -.34), elbowR=60, handL=(.38, -.04, -.16), poseR=((-.4, .75, -.5), (-.6, -.3, -.7)), look=(0, 4, 1.4))
    m.k(26, sink=.27, weight=.70, pelvis=(36, 10, 0), chest=(76, 20, 6), handR=(.26, .34, -.04), elbowR=80, handL=(.40, -.06, -.22), poseR=((-.9, .4, .1), (-.2, .0, -1)), heelR=30, look=(0, 4, 1.6))
    m.step('R', 24, 32, (-.12, .98, -18), lift=.07, heel=20)
    m.k(30, sink=.22, weight=.4, heelR=0, pelvis=(0, 6, 0), chest=(46, 12, 2), handR=(.10, .42, .06), elbowR=86, handL=(.40, .04, -.20), heelL=16)
    m.k(33.4, sink=.27, weight=.28, pelvis=(-32, 8, 0), chest=(-20, 12, -2), heelL=30, handL=(.46, -.04, -.20), elbowL=56, **arm('R', (-20, 12, -2), (-.10, 1, .08), reach=.58, elbow=70))
    m.k(37, sink=.24, weight=.30, pelvis=(-42, 8, 0), chest=(-60, 14, -4), handR=(-.72, .24, .02), elbowR=70, poseR=((.7, .7, .05), (.0, .1, -1)), handL=(.38, .22, -.12), heelL=26)
    m.k(41, sink=.20, weight=.42, pelvis=(-38, 7, 0), chest=(-54, 12, -2), handR=(-.54, .10, -.28), elbowR=46, handL=(.36, .34, -.08), heelL=10, elbowL=38)
    m.step('R', 40, 49, m.home('R', (0, T)), lift=.06, heel=18).step('L', 48, 53, m.home('L', (0, T)), lift=.02, heel=6)
    m.k(49, sink=.09, weight=.5, heelL=0, pelvis=(-22, 4, 0), chest=(-30, 9, 0), gripL='soft', gripR='soft', poseL='guard', poseR='guard_rear', elbowR=36, handR=(-.22, .31, -.17))
    m.guard(58, travel=T, tip_pelvis=(0, 0), tip_chest=(0, 0))
    return (m.event(7, 'whip', hand='r').event(19, 'fire_whip', hand='r').event(33, 'fire_whip', hand='r')
            .hit(18, 21, 'hand_r', .5, reach=5., damage=14, push=.6, label='lash').hit(32, 36, 'hand_r', .5, reach=5., damage=16, push=1.5, label='backhand')
            .cancel(42, 58).cost(18, 2.))


def shield_disperse():
    """Gives ground before the attack while the arms wheel in front of him, one after the other, and spin a disc of fire. He takes the weight of the
    blow in the rear leg, gathers it at the chest, and throws both arms open: what came at him goes off to all sides."""
    m, T = fire('Fire_Shield_Disperse', 60, 'Shield and disperse', drag=20), -.28
    m.k(1, aim=(0, -.05, 0)).k(8, aim=(.0, -.22, 300)).k(24, aim=(.0, -.40, 400)).k(31, aim=(.0, -.42, 400)).k(35, aim=(.02, -.18, 500)).k(46, aim=(.0, -.32, 0))
    m.step('R', 2, 9, (-.27, -.62, -58), lift=.06, heel=20).step('L', 9, 16, (.18, .02, -4), lift=.05, heel=12)

    def wheel(side, a, size=.40):
        """A hand on a wide circle in front of the chest; a in degrees: 0 lowest, 90 outside, 180 highest, 270 across the middle."""
        s, c, sg = np.sin(np.radians(a)), np.cos(np.radians(a)), 1 if side == 'L' else -1
        return {'hand' + side: (sg * (.24 + .36 * s), .40 - .06 * abs(s), .02 - size * c), 'elbow' + side: 52 - 22 * c,
                'pose' + side: ((.6 * s, .35, -.8 * c), (-.1, .95, .15))}

    for i in range(7):                                            # the lead hand is a third of a circle ahead
        f, a = 4 + 3.6 * i, 70. + 78 * i
        s = np.sin(np.radians(a))
        m.k(f, weight=.42 - .05 * i + .06 * s, sink=.08 + .025 * i, pelvis=(-24 + 13 * s, 3, 1.5 * s), chest=(-26 + 27 * s, 6, 4 * s), gripL='splay', gripR='splay',
            **wheel('L', a), **wheel('R', a - 120))
    m.k(30.4, weight=.16, sink=.35, pelvis=(-42, 12, 0), chest=(-52, 30, 0), handL=(.06, .30, -.06), handR=(-.08, .24, -.10), elbowL=66, elbowR=60, gripL='claw', gripR='claw',
        poseL=((-.8, .3, .5), (.2, .9, .2)), poseR=((-.8, .3, .5), (.2, .9, .2)))
    m.k(35, weight=.66, sink=.20, pelvis=(-8, -3, 0), chest=(-6, -14, 0), heelR=22, handL=(.70, .22, .16), handR=(-.68, .20, .12), elbowL=70, elbowR=66, gripL='burst', gripR='burst',
        poseL=((.85, .45, .3), (.1, .95, .1)), poseR=((.85, .45, .3), (.1, .95, .1)))
    m.stop(35, 'handL').jolt(35, .9)
    m.k(40, weight=.58, sink=.21, pelvis=(-12, 0, 0), chest=(-8, -5, 0), heelR=16, handL=(.72, .14, .04), handR=(-.70, .12, .0))
    m.k(48, weight=.46, sink=.12, pelvis=(-20, 4, 0), chest=(-24, 9, 0), heelR=0, handL=(.46, .30, -.16), handR=(-.32, .28, -.22), elbowL=36, elbowR=40, gripL='soft', gripR='soft', poseL='guard', poseR='guard_rear')
    m.step('R', 42, 50, m.home('R', (0, T)), lift=.045, heel=14).step('L', 49, 54, m.home('L', (0, T)), lift=.025, heel=8)
    m.guard(60, travel=T, tip_pelvis=(0, 0), tip_chest=(0, 0))
    return (m.event(7, 'fire_shield', at=(0, .6, 1.25)).event(35, 'disperse', at=(0, .6, 1.25)).hit(35, 38, (0, .5, 1.2), 1.7, damage=12, push=3.)
            .window('block', 6, 38).cancel(44, 60).cost(18, 3.))


def combustion_blast():
    """Plants his feet and breathes in until the back arches; the palms rise with the breath, fingertips to fingertips. The head goes back last of all.
    Then the palms press down, the belly clenches, the neck snaps forward, and the blast leaves from the brow; it throws his head and shoulders back."""
    m = fire('Fire_Combustion_Blast', 66, 'Combustion blast')
    m.k(1, aim=(0, -.05, 0)).k(12, aim=(.0, -.08, 300)).k(24, aim=(.0, -.13, 500)).k(29, aim=(.0, .02, 500)).k(36, aim=(.0, -.12, 400)).k(48, aim=(.0, -.04, 0))
    m.step('L', 3, 9, (.23, .20, 6), lift=.05, heel=-8).step('R', 8, 15, (-.27, -.24, -44), lift=.05, heel=14)
    lift, press = ((-.85, .5, .05), (.0, -.1, 1.)), ((-.85, .5, .05), (.0, .1, -1.))
    m.k(7, weight=.35, sink=.06, pelvis=(-18, 1, 0), chest=(-20, 2, 0), handL=(.52, .28, .02), handR=(-.46, .24, -.04), elbowL=60, elbowR=60, gripL='balance', gripR='balance', poseL='wide', poseR='wide')
    m.k(14, weight=.5, sink=.20, pelvis=(-14, 4, 0), chest=(-12, 8, 0), handL=(.13, .30, -.40), handR=(-.13, .30, -.42), elbowL=40, elbowR=40, gripL='scoop', gripR='scoop', poseL=lift, poseR=lift, nod=4)
    m.k(20, weight=.42, sink=.17, pelvis=(-12, 0, 0), chest=(-10, -6, 0), handL=(.14, .31, -.20), handR=(-.14, .31, -.22), elbowL=60, elbowR=60, nod=2)
    m.k(24.6, weight=.26, sink=.14, pelvis=(-14, -7, 0), chest=(-12, -23, 0), handL=(.15, .32, -.08), handR=(-.15, .32, -.10), elbowL=80, elbowR=80, gripL='soft', gripR='soft', poseL=press, poseR=press, nod=-16, shrugL=8, shrugR=8, look=(0, 4, 1.7))
    m.k(26, nod=-18)
    m.k(28.6, weight=.72, sink=.31, pelvis=(-8, 14, 0), chest=(-6, 38, 0), handL=(.30, .20, -.40), handR=(-.30, .18, -.40), elbowL=62, elbowR=62, gripL='splay', gripR='splay', poseL=press, poseR=press,
        shrugL=0, shrugR=0, heelR=12, look=(0, 6, 1.5))
    m.k(29, nod=9).stop(29, 'chest', 'nod').jolt(29, 1.2)
    m.k(34, weight=.22, sink=.20, pelvis=(-16, -6, 0), chest=(-20, -20, 2), nod=-12, heelR=0, handL=(.52, .14, -.20), handR=(-.50, .12, -.22), gripL='burst', gripR='burst', poseL='balance', poseR='balance')
    m.k(41, weight=.42, sink=.18, pelvis=(-16, 4, 0), chest=(-20, 10, 0), nod=6, handL=(.46, .24, -.26), handR=(-.36, .22, -.28), elbowL=40, elbowR=42)
    m.k(48, nod=1)
    m.step('R', 44, 52, m.home('R'), lift=.045, heel=12).step('L', 51, 57, m.home('L'), lift=.03, heel=8)
    m.k(52, weight=.5, sink=.09, pelvis=(-20, 3, 0), chest=(-26, 8, 0), look=(0, 4, 1.62), gripL='soft', gripR='soft', poseL='guard', poseR='guard_rear', elbowL=30, elbowR=36)
    m.guard(66, tip_pelvis=(0, 0), tip_chest=(0, 0))
    return (m.event(10, 'charge', bone='Head').event(29, 'combustion', bone='Head').hit(29, 31, 'Head', .4, reach=18., damage=40, push=4.)
            .cancel(48, 66).cost(30, 5.))


def lightning_charged():
    """The long version: two slow, heavy circles from the hips; then both hands reach up into the sky, he rises on his toes and pulls the charge down
    into a deep stance, where it shakes him. The rear leg steps right through, and the thrust stays on as long as the lightning burns."""
    m, T = fire('Fire_Lightning_Charged', 104, 'Charged lightning', drag=16), .30
    m.grounded = False
    m.k(4, gripL=TWO, gripR=TWO)
    m.step('L', 3, 11, (.27, .12, 12), lift=.05, heel=6)
    for i in range(9):
        f, a = 7 + 3.6 * i, 30. + 80 * i
        s, c = np.sin(np.radians(a)), np.cos(np.radians(a))
        m.k(f, weight=.50 + .24 * s, sink=.20 - .05 * c * (i > 0), pelvis=(-15 + 20 * s, 5, 2 * s), chest=(-13 + 38 * s, 9 + 5 * c, 6 * s), elbowL=48 + 20 * s, elbowR=48 - 20 * s,
            handL=(.20 + .34 * s, .36, .02 - .34 * c), handR=(-.20 + .34 * s, .36, .02 + .34 * c),
            poseL=((.3 * s, .8, -.55 * c), (-.5, .1, -.8)), poseR=((-.3 * s, .8, .55 * c), (-.5, .1, -.8)))
    sky = ((-.1, .15, 1), (-.7, .6, .1))
    m.k(44, weight=.5, sink=-.02, heelL=16, heelR=20, pelvis=(-14, -5, 0), chest=(-12, -16, 0), handL=(.24, .14, .66), handR=(-.20, .16, .66), elbowL=70, elbowR=70, poseL=sky, poseR=sky, look=(0, 3, 2.6))
    m.k(47, sink=-.02, heelL=18, heelR=22, handL=(.22, .12, .68), handR=(-.18, .14, .68), look=(0, 3, 2.7), chest=(-12, -18, 0))
    aim = (-84, 12, -6)
    m.k(53, weight=.18, sink=.32, heelL=0, heelR=0, look=(0, 4, 1.6), pelvis=(-48, 8, 0), chest=aim, handR=(-.26, .20, -.02), poseR=((-.7, .7, .0), (0, 0, -1)), elbowR=78,
        **arm('L', aim, (.02, 1, .10), elbow=50))
    m.jolt(53, .7)
    m.step('L', 46.5, 53, (.20, .34, 4), lift=.05, heel=-6).pivot('R', 47, 54, -64)
    m.k(62, weight=.10, sink=.35, pelvis=(-52, 9, 0), chest=(-92, 13, -8), handR=(-.32, .16, -.04), poseR=((-.7, .7, .0), (0, 0, -1)), elbowR=76, **arm('L', (-92, 13, -8), (.02, 1, .10), elbow=50))
    for s in 'LR':                                                # the charge shakes him while he holds it
        m.add('hand' + s, lambda f, p=(s == 'L') * 1.7: .006 * np.array([np.sin(2.5 * f + p), np.cos(2.1 * f + p), np.sin(2.9 * f + p)]) * np.clip(min(f - 53, 63 - f) / 4, 0, 1))
        m.add('hand' + s, lambda f, p=(s == 'L') * .9: .005 * np.array([np.sin(2.3 * f + p), 0, np.cos(2.7 * f + p)]) * np.clip(min(f - 70, 81 - f) / 3, 0, 1))
    thrust = (52, 16, 4)
    m.k(1, aim=(0, -.05, 0)).k(53, aim=(-.02, -.02, 0)).k(62, aim=(-.03, -.06, 800)).k(66, aim=(.02, .36, 1200)).k(70, aim=(.0, .74, 1500)).k(80, aim=(.0, .74, 1200)).k(84, aim=(.0, .58, 700)).k(92, aim=(.0, .26, 0))
    m.step('R', 62, 70, (-.10, 1.02, -4), lift=.08, heel=24)
    m.k(66.8, weight=.8, sink=.26, pelvis=(2, 12, 0), chest=(-60, 18, -3), handR=(-.36, .24, -.05), elbowR=62, heelL=6)
    m.k(70, weight=.34, sink=.35, heelL=34, pelvis=(30, 12, 0), chest=thrust, **arm('R', thrust, (.02, 1, .08), elbow=55), **arm('L', thrust, (.30, -1, .20), elbow=80))
    m.k(68.4, pelvis=(30, 12, 0))
    m.stop(70, 'handR', 'chest').jolt(70, 1.)
    cover(m, 'R', 66, 70.4, 84)
    m.k(80, weight=.36, sink=.33, heelL=32, pelvis=(28, 10, 0), chest=(50, 13, 4), **arm('R', (50, 13, 4), (.02, 1, .10), elbow=55), **arm('L', (50, 13, 4), (.30, -1, .16), elbow=80))
    m.k(85, weight=.70, sink=.20, heelL=8, pelvis=(8, -2, 0), chest=(20, -8, 3), handR=(-.22, .36, .30), poseR=((.1, .4, .9), (-.8, .5, 0)), elbowR=54, handL=(.52, .08, -.14), poseL='balance', elbowL=60)
    m.step('R', 82, 91, m.home('R', (0, T)), lift=.06, heel=18).step('L', 91, 97, m.home('L', (0, T)), lift=.025, heel=8)
    m.k(94, weight=.5, sink=.11, heelL=0, pelvis=(-18, 4, 0), chest=(-22, 9, 0), handR=(-.24, .32, -.10), handL=(.42, .34, -.12), gripL='soft', gripR='soft', poseL='guard', poseR='guard_rear', elbowL=32, elbowR=38)
    m.guard(104, travel=T, tip_pelvis=(0, 0), tip_chest=(0, 0))
    return (m.event(10, 'charge', hand='l').event(10, 'charge', hand='r').event(46, 'gather', hand='r').event(53, 'charged', hand='r').event(70, 'lightning', hand='r').event(80, 'off', hand='r')
            .hit(70, 80, 'hand_r', .5, reach=24., damage=70, push=6.).window('armor', 46, 70).cancel(88, 104).cost(48, 10.))


def jet_hover():
    """Squats with the fists drawn up, throws both hands down and rides up on the two jets. In the air nothing is quite still: the hands steer, the
    legs hang and pedal for balance. Then the jets let go of him bit by bit and he settles into his knees."""
    m = fire('Fire_Jet_Hover', 96, 'Jet hover')
    m.grounded = False
    m.free('L', 14, 77, m.home('L'), out=5, into=5).free('R', 13, 79, m.home('R'), out=5, into=5).float(17, 74, into=5, out=5)
    m.k(6, weight=.45, sink=.10, pelvis=(-20, 2, 0), chest=(-24, -3, 0), handL=(.36, .22, .02), handR=(-.32, .20, .0), elbowL=60, elbowR=60, gripL='fist', gripR='fist', poseL='fist', poseR='fist')
    m.k(10.5, weight=.5, sink=.33, pelvis=(-16, 18, 0), chest=(-16, 36, 0), handL=(.32, .06, -.06), handR=(-.32, .04, -.08), elbowL=54, elbowR=54, look=(0, 4, 1.5))
    down = ((.25, .55, .1), (.1, -.1, -1))
    m.k(14, sink=-.04, heelL=52, heelR=54, pelvis=(-12, 2, 0), chest=(-12, 2, 0), handL=(.38, .08, -.50), handR=(-.38, .06, -.50), elbowL=44, elbowR=44, gripL='splay', gripR='splay', poseL=down, poseR=down,
        legL=(.03, -.06, -.88), legR=(.05, -.10, -.88), flexL=46, flexR=46, hips=(.0, -.02, 1.10))
    for f, lat, fwd, up in ((20, .0, .02, 1.42), (26, .01, .04, 1.72), (32, .03, .06, 1.80), (40, .02, .05, 1.72), (49, -.04, .02, 1.80), (57, -.01, -.01, 1.72), (63, .01, -.02, 1.66), (70, .0, -.02, 1.30), (75, .0, -.02, 1.04)):
        m.k(f, hips=(lat, fwd, up))
    m.k(21, legL=(.05, -.10, -.88), legR=(.06, -.16, -.86), pelvis=(-10, 8, 0), chest=(-10, 6, 0), handL=(.42, .02, -.48), handR=(-.40, .02, -.50))
    m.k(29, legL=(.08, .22, -.76), legR=(.08, -.18, -.80), flexL=38, flexR=44, pelvis=(-12, 4, 3), chest=(-14, 10, 5), handL=(.50, .06, -.42), handR=(-.40, .10, -.48), look=(0, 5, 1.4))
    m.k(38, legL=(.07, .30, -.66), legR=(.07, -.08, -.86), pelvis=(-8, 6, -2), chest=(-4, 14, -4), handL=(.42, .12, -.46), handR=(-.50, .04, -.42))
    m.k(48, legL=(.07, .10, -.82), legR=(.09, .16, -.74), pelvis=(-14, 4, -4), chest=(-18, 10, -6), handL=(.40, .06, -.50), handR=(-.54, .08, -.38), flexR=38)
    m.k(57, legL=(.07, -.08, -.85), legR=(.08, .24, -.70), pelvis=(-18, 5, 3), chest=(-22, 12, 4), handL=(.50, .08, -.42), handR=(-.42, .10, -.46))
    m.k(66, legL=(.05, .12, -.84), legR=(.06, -.02, -.86), flexL=30, flexR=34, pelvis=(-18, 4, 0), chest=(-20, 10, 0), handL=(.48, .10, -.42), handR=(-.44, .08, -.44), look=(0, 4, 1.4))
    m.k(77, sink=.06, heelL=22, heelR=26, legL=(.03, .10, -.86), legR=(.05, -.10, -.86), flexL=22, flexR=24, pelvis=(-18, 6, 0), chest=(-20, 13, 0), handL=(.52, .12, -.30), handR=(-.46, .10, -.32))
    m.k(82, weight=.52, sink=.27, heelL=0, heelR=4, pelvis=(-20, 13, 0), chest=(-24, 26, 0), handL=(.46, .24, -.28), handR=(-.36, .20, -.30), elbowL=40, elbowR=42, look=(0, 4, 1.5)).jolt(79, .5)
    m.k(89, weight=.5, sink=.08, heelR=0, pelvis=(-20, 4, 0), chest=(-26, 10, 0), gripL='soft', gripR='soft', poseL='guard', poseR='guard_rear', look=(0, 4, 1.62))
    m.guard(96, tip_pelvis=(0, 0), tip_chest=(0, 0))
    return (m.event(13, 'jet', hand='l').event(13, 'jet', hand='r').event(40, 'jet', hand='l').event(40, 'jet', hand='r').event(68, 'off', hand='l').event(77, 'land', foot='l')
            .hit(13, 18, (0, 0, .2), 1.1, damage=10, push=2., label='take-off').window('immune', 14, 24).cancel(83, 96).cost(28, 5.))


def combo_barrage():
    """No breath in between: jab, cross, a hook that rolls off the same hips, a front kick with the rear leg that shoves him into range, a
    backfist out of the landing, and both palms at once."""
    m, T = fire('Fire_Combo_Barrage', 92, 'Fire barrage'), 1.30
    m.grounded = False
    for f, lat, fwd, pull in ((1, 0, -.05, 0), (4, -.01, -.06, 400), (9, .02, .20, 1400), (15, .04, .32, 1400), (22, .05, .34, 1000), (28, .09, .42, 1000), (34, .08, .52, 900), (41, .02, .92, 900),
                              (50, .02, 1.02, 900), (57, .0, 1.02, 900), (63, .0, 1.38, 1400), (70, .0, 1.38, 900), (80, .0, 1.27, 0)):
        m.k(f, aim=(lat, fwd, pull))
    one, two, three = (-70, 5, -7), (62, 10, 7), (-58, 8, 4)
    m.k(4, weight=.28, sink=.12, pelvis=(-6, 0, 0), chest=(-2, -4, 4), handL=(.21, .22, .02), handR=(-.12, .24, .03), elbowL=18, elbowR=20, gripL='fist', gripR='fist', poseL='fist', poseR='fist')
    m.step('L', 3, 9, (.175, .46, 0), lift=.05, heel=-12)
    m.k(8, pelvis=(-44, -1, 0), heelR=12)
    m.k(9, weight=.70, sink=.11, chest=one, handR=(-.10, .22, .05), elbowR=14, **arm('L', one, (0, 1, .08), elbow=62)).jolt(10, .4)
    m.pivot('R', 10, 15, 16)
    m.k(14, pelvis=(34, 0, 0), heelR=30)
    m.k(15, weight=.82, sink=.13, heelR=40, chest=two, handL=(.13, .20, .06), elbowL=20, poseL='fist', **arm('R', two, (.02, 1, .06), elbow=62)).jolt(16, .5)
    cover(m, 'L', 5, 9.4, 13.5)
    cover(m, 'R', 10, 15.4, 18.5)
    m.k(18.5, weight=.80, sink=.18, pelvis=(38, 6, 2), chest=(56, 15, 8), handL=(.44, .14, -.04), elbowL=74, handR=(-.16, .28, .02), elbowR=20, poseR='fist')
    m.pivot('L', 18, 23, -38).k(21.4, pelvis=(-26, 4, 0), heelL=14)
    m.k(22.4, weight=.40, sink=.15, chest=three, heelR=10, handL=(.28, .42, .06), elbowL=94, poseL=((-1, .15, .05), (.0, -.3, -1)), handR=(-.12, .22, .04), elbowR=16).jolt(23, .4)
    m.k(27, weight=.86, sink=.17, pelvis=(-34, 6, 0), chest=(-50, 14, 0), heelL=0, heelR=36, handL=(.26, .30, .0), elbowL=40, poseL='fist', handR=(-.26, .20, -.10), elbowR=36)
    # the rear leg: knee up, hip behind it, and the ball of the foot goes straight through
    m.pivot('L', 25, 33, 34).free('R', 26, 41, (-.12, 1.04, -16), out=5, into=4)
    m.k(27.5, legR=(.05, -.22, -.80), flexR=24)
    m.k(31, sink=.08, chest=(-16, 6, 0), handL=(.30, .32, .02), handR=(-.36, .16, -.14), **leg('R', (-4, -6, 0), (-.08, .60, -.24), FOLDED, flex=0))
    m.k(34, sink=.04, heelL=14, chest=(2, -14, 0), handL=(.32, .30, .04), handR=(-.46, -.04, -.26), elbowR=50, **leg('R', (24, -20, 0), (.0, 1, .14), STRAIGHT, flex=6))
    m.k(37, chest=(4, -2, 0), sink=.10, **leg('R', (18, -4, 0), (-.02, .85, -.30), .56, flex=6))
    # the landing winds the chest up, and the back of the right fist flies out of it
    m.k(41, weight=.45, sink=.22, heelL=30, chest=(26, 16, 0), handL=(.12, .36, -.08), elbowL=50, handR=(-.10, .36, -.10), **leg('R', (10, 8, 0), (-.02, .45, -.80), .86, flex=4)).jolt(41, .5)
    m.k(45, weight=.36, sink=.26, heelL=20, pelvis=(24, 9, 0), chest=(56, 18, 2), handL=(.36, .06, -.12), elbowL=50, handR=(.20, .30, .02), elbowR=84, poseR=((-1, .1, .0), (0, -.1, -1)))
    m.k(48.6, pelvis=(-30, 5, 0), heelL=30)
    m.k(50.5, weight=.30, sink=.21, chest=(-14, 8, -4), heelL=34, handL=(.40, .10, -.16), **arm('R', (-14, 8, -4), (-.04, 1, .14), None, elbow=80)).stop(50.5, 'handR').jolt(51, .5)
    m.k(54, pelvis=(-36, 6, 0), chest=(-56, 10, -4), handR=(-.62, .34, .02), elbowR=70, poseR=((.6, .8, .0), (-.7, .3, .0)))
    m.k(57, weight=.55, sink=.29, heelL=8, pelvis=(-40, 11, 0), chest=(-52, 22, -3), handL=(.28, .10, -.22), handR=(-.34, .04, -.22), elbowL=50, elbowR=50, gripL='claw', gripR='claw', poseL='push', poseR='push')
    m.step('L', 53, 62, (.17, T + .38, 0), lift=.07, heel=-10).pivot('R', 53, 60, -58)
    last = (-4, 20, 0)
    m.k(61.5, pelvis=(2, 10, 0))
    m.k(63, weight=.68, sink=.31, heelR=32, chest=last, gripL='splay', gripR='splay', **arm('L', last, (-.12, 1, .10), (0, 1, 0), point=(.1, .15, 1), elbow=40), **arm('R', last, (.12, 1, -.08), (0, 1, 0), point=(-.1, .15, 1), elbow=40))
    m.stop(63, 'handL', 'handR', 'chest').jolt(63, 1.)
    m.k(69, weight=.66, sink=.32, heelR=32, pelvis=(2, 10, 0), chest=(-4, 19, 0), **arm('L', (-4, 19, 0), (-.12, 1, .08), (0, 1, 0), point=(.1, .15, 1), elbow=40), **arm('R', (-4, 19, 0), (.12, 1, -.10), (0, 1, 0), point=(-.1, .15, 1), elbow=40))
    m.step('R', 70, 78, m.home('R', (0, T)), lift=.05, heel=16).step('L', 77, 84, m.home('L', (0, T)), lift=.03, heel=8)
    m.k(79, weight=.5, sink=.11, heelR=0, pelvis=(-18, 5, 0), chest=(-22, 10, 0), handL=(.40, .36, -.12), handR=(-.24, .32, -.17), elbowL=32, elbowR=38, gripL='soft', gripR='soft', poseL='guard', poseR='guard_rear')
    m.guard(92, travel=T, tip_pelvis=(0, 0), tip_chest=(0, 0))
    hits = ((9, 'fire_jab', 'hand_l', 'jab', 6, .2), (15, 'fire_jab', 'hand_r', 'cross', 7, .3), (22, 'fire_jab', 'hand_l', 'hook', 8, .3), (34, 'fire_kick', 'foot_r', 'front kick', 10, .8), (50, 'fire_jab', 'hand_r', 'backfist', 8, .3))
    for f, what, bone, label, damage, push in hits:
        m.event(f, what, **{bone[:4]: bone[-1]}).hit(f, f + 2, bone, .32, reach=2.6, damage=damage, push=push, label=label)
    return (m.event(63, 'fire_blast', hand='r').hit(63, 66, (0, T + 1.1, 1.25), .8, reach=7., damage=20, push=4., label='blast')
            .window('armor', 9, 63).cancel(74, 92).cost(36, 7.))


CLIPS = {'Fire_Jab_Left': jab_left, 'Fire_Jab_Right': jab_right, 'Fire_Spin_Kick': spin_kick, 'Fire_Arc_Sweep': arc_sweep, 'Fire_Arc_Rising': arc_rising,
         'Fire_Jet_Dash': jet_dash, 'Fire_Fireball': fireball, 'Fire_Lightning_Draw': lightning_draw, 'Fire_Finisher': finisher,
         'Fire_Roundhouse_Kick': roundhouse_kick, 'Fire_Spinning_Heel_Kick': spinning_heel_kick, 'Fire_Axe_Kick': axe_kick, 'Fire_Tornado_Kick': tornado_kick,
         'Fire_Low_Sweep_Kick': low_sweep_kick, 'Fire_Wall': wall, 'Fire_Whip_Lash': whip_lash, 'Fire_Shield_Disperse': shield_disperse,
         'Fire_Combustion_Blast': combustion_blast, 'Fire_Lightning_Charged': lightning_charged, 'Fire_Jet_Hover': jet_hover, 'Fire_Combo_Barrage': combo_barrage}
