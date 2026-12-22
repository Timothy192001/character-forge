"""Fire bending, 9 clips: northern shaolin and kickboxing. Long limbs, hips thrown into every blow, quick feet, real jumps.

Fire leaves the body at a fist or a foot, so blows are aimed in the world and not in the axes of a chest that turns: the line from
the hip to the knuckles is then straight whatever the spine does at that moment.
"""
import numpy as np

from motion.clip import Clip
from motion.vec import ypr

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
    m, T = Clip('Fire_Jab_Left', 26, 'Lead jab').flow(drag=14, alive=.8), .42
    load, hit = (-4, 5, 5), (-70, 4, -7)
    m.k(1, aim=(0, -.05, 0)).k(3, aim=(0, -.05, 400)).k(6, aim=(.01, .02, 800)).k(10, aim=(.03, .23, 1600)).k(13, aim=(.04, .35, 1200)).k(17, aim=(.01, .37, 0))
    m.k(3.6, weight=.35, sink=.08, pelvis=(-4, 3, 0), chest=load, handL=(.21, .23, .02), handR=(-.12, .24, .03), elbowL=16, elbowR=20,
        gripL='fist', gripR='fist', poseL='fist', poseR='fist')
    m.step('L', 3, 9, m.home('L', (0, T)), lift=.05, heel=-12)
    m.k(8, pelvis=(-44, -2, 0), heelR=12)
    m.k(9, weight=.70, sink=.085, chest=hit, handR=(-.10, .22, .05), elbowR=14, **arm('L', hit, (0, 1, .08), elbow=62))
    m.stop(9, 'handL', 'chest').jolt(10, .45)
    m.k(12, weight=.74, sink=.105, pelvis=(-46, -1, 0), chest=(-67, 5, -6), heelR=24, **arm('L', (-67, 5, -6), (0, 1, .06), elbow=62))
    m.k(16, weight=.60, sink=.09, pelvis=(-26, 4, 0), chest=(-30, 8, 0), handL=(.33, .33, -.04), poseL='fist', elbowL=30)
    m.step('R', 13, 19, m.home('R', (0, T)), lift=.05, heel=14)
    m.k(20, weight=.45, sink=.05, gripL='soft', gripR='soft', poseL='guard', poseR='guard_rear', heelR=0)
    m.guard(26, travel=T)
    return (m.event(10, 'fire_jab', hand='l').hit(10, 12, 'hand_l', .28, reach=3., damage=8, push=.4)
            .cancel(15, 26).combo('Fire_Jab_Right', 11, 24).cost(6, .25))


def jab_right():
    """The cross: the lead hand measures, the back heel turns out, and hip, shoulder and fist go all the way through."""
    m, T = Clip('Fire_Jab_Right', 28, 'Cross').flow(drag=14, alive=.8), .34
    load, hit = (-58, 6, -4), (64, 9, 7)
    m.k(1, aim=(0, -.05, 0)).k(4, aim=(-.02, -.07, 400)).k(7, aim=(.01, .01, 800)).k(11, aim=(.05, .23, 1600)).k(14, aim=(.06, .30, 1200)).k(18, aim=(.02, .29, 0))
    m.k(4.6, weight=.25, sink=.085, pelvis=(-40, 3, 0), chest=load, handL=(.40, .36, .02), handR=(-.15, .20, -.02), elbowL=40, elbowR=30,
        gripL='fist', gripR='fist', poseL='fist', poseR='fist')
    m.step('L', 3, 9, m.home('L', (0, T)), lift=.045, heel=-12)
    m.pivot('R', 5, 10, 22)
    m.k(9, pelvis=(36, 0, 0), heelR=26)
    m.k(10, weight=.78, sink=.115, chest=hit, handL=(.11, .20, .07), elbowL=12, **arm('R', hit, (.02, 1, .08), elbow=62))
    m.stop(10, 'handR', 'chest').jolt(11, .6)
    m.k(13, weight=.80, sink=.125, pelvis=(37, 1, 0), chest=(62, 10, 7), heelR=36, **arm('R', (62, 10, 7), (.02, 1, .06), elbow=62))
    m.k(17.5, weight=.62, sink=.09, pelvis=(6, 4, 0), chest=(4, 9, 0), handR=(-.22, .33, -.06), poseR='fist', elbowR=34)
    m.step('R', 14, 21, m.home('R', (0, T)), lift=.05, heel=12)
    m.k(22, weight=.45, sink=.05, gripL='soft', gripR='soft', poseL='guard', poseR='guard_rear', heelR=0)
    m.guard(28, travel=T)
    return (m.event(11, 'fire_jab', hand='r').hit(11, 13, 'hand_r', .3, reach=3., damage=10, push=.6)
            .cancel(17, 28).combo('Fire_Jab_Left', 13, 26).cost(6, .25))


def spin_kick():
    """Winds up low to the left, takes off turning right with the back leading; the head finds the target over the shoulder, then the
    right leg whips round at head height while the body leans away. Lands on the left foot in a long, low stance."""
    m, T = Clip('Fire_Spin_Kick', 48, 'Jumping spin kick').flow(drag=14, alive=.8), .45
    m.air(13, 32).free('L', 13, 32, m.home('L', (0, T)), out=3, into=6).free('R', 12, 36, (-.24, T - .50, -58), out=4, into=7)
    m.pivot('L', 7, 13, -48).pivot('R', 6, 12, -80)
    m.spot = (13, 23, -360)
    m.k(1, tip_pelvis=(0, 0), tip_chest=(0, 0))
    m.k(7, weight=.45, sink=.27, pelvis=(8, 12, 0), chest=(36, 24, 0), handL=(.40, .02, -.32), handR=(.0, .43, -.18), elbowL=34, elbowR=44,
        gripL='fist', gripR='fist', poseL='fist', poseR='fist', heelL=0, heelR=0)
    m.k(13, sink=-.05, pelvis=(-62, 0, 0), chest=(-95, 0, 0), handL=(.16, .36, .10), handR=(-.36, .20, -.04), heelL=55, heelR=50,
        legL=(.03, -.10, -.88), legR=(.05, -.10, -.88), flexL=45, flexR=45, tip_pelvis=(0, 0), tip_chest=(0, 0))
    m.k(15.4, legL=(.04, -.02, -.84), legR=(.08, .06, -.76))
    m.k(18, pelvis=(-185, 4, 0), chest=(-215, 8, 0), handL=(.12, .29, .04), handR=(-.24, .22, -.18), legL=(.08, .26, -.56), legR=(.16, .30, -.52),
        flexL=35, flexR=30, elbowR=20)
    m.k(21, pelvis=(-245, 0, 0), chest=(-268, 2, 0), handR=(-.36, .10, -.38), legR=(.62, .42, -.35), flexR=50)
    m.k(23, pelvis=(-280, 0, 0), chest=(-292, 0, 0), tip_pelvis=(0, -44), tip_chest=(0, -62), legR=(.90, -.02, -.20), legL=(.06, .24, -.58),
        handL=(.52, .16, .04), elbowL=70)
    m.k(24.5, handR=(-.60, -.06, -.28), elbowR=45)
    m.k(19, nod=0).k(22, nod=-10).k(26, nod=0)                    # chin up, so that no hood covers the eyes
    m.k(26, pelvis=(-318, 0, 0), chest=(-322, 2, 0), legR=(.66, -.50, -.30), legL=(.05, .18, -.72))
    m.k(32, sink=.06, pelvis=(-366, 6, 0), chest=(-372, 14, 0), tip_pelvis=(0, 0), tip_chest=(0, 0), legR=(.24, -.42, -.70), legL=(.02, .10, -.89),
        flexR=15, flexL=20, heelL=20, handL=(.42, .32, -.08), handR=(-.46, .06, -.20), elbowL=36, elbowR=40)
    m.k(38, weight=.55, sink=.27, pelvis=(-400, 10, 0), chest=(-412, 18, 0), heelL=0, handL=(.38, .36, -.12), handR=(-.40, .02, -.22))
    m.step('R', 38, 45, m.home('R', (0, T)), lift=.045, heel=16)
    m.k(43, sink=.10, pelvis=(-388, 4, 0), chest=(-394, 10, 0), gripL='soft', gripR='soft', poseL='guard', poseR='guard_rear')
    m.guard(48, travel=T, pelvis=(-380, 1.5, 0), chest=(-387, 6.4, 0))
    return (m.event(13, 'takeoff', foot='l').event(22, 'fire_kick', foot='r').event(32, 'land', foot='l')
            .hit(21, 25, 'foot_r', .5, reach=1.6, damage=30, push=3.).window('immune', 14, 20).cancel(39, 48).cost(22, 2.5))


def arc_sweep():
    """Winds up to the left, drops into a long low lunge with the fingertips on the ground, and whips the rear leg right round."""
    m = Clip('Fire_Arc_Sweep', 46, 'Ground sweep').flow(drag=14, alive=.8)
    m.pivot('L', 10, 29, -360).step('R', 3, 9, (-.32, -.50, -60), lift=.03, heel=20)
    m.step('R', 12, 29, (-.24, -.44, -410), lift=.02, heel=0, around=-360, tuck=.87)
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
    m, T = Clip('Fire_Arc_Rising', 44, 'Rising arc').flow(drag=14, alive=.8), .78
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
    m.k(23, legL=(.03, -.26, -.82), legR=(.08, -.58, -.52))
    m.k(30, sink=.10, weight=.6, pelvis=(-10, 6, 0), chest=(-2, 12, 0), legL=(.03, .10, -.87), legR=(.05, -.16, -.84), flexL=20, flexR=20, heelL=16, heelR=20,
        handR=(-.46, .34, .16), poseR='guard_rear', elbowR=60, handL=(.46, .16, -.20), elbowL=36)
    m.k(34, weight=.5, sink=.26, pelvis=(-22, 9, 0), chest=(-18, 20, 0), heelL=0, heelR=0, handR=(-.42, .28, -.20), poseL='guard', gripL='soft', gripR='soft')
    m.guard(44, travel=T)
    return (m.event(13, 'fire_arc', hand='r').event(19, 'fire_arc_end', hand='r').hit(13, 19, 'hand_r', .5, reach=3., damage=20, push=1.5)
            .cancel(35, 44).cost(18, 2.))


def jet_dash():
    """Fists sweep back, the jets catch the falling body and shoot it forward flat over the ground; the legs swing through under it into
    a low bow stance and a palm stops the flight."""
    m, T = Clip('Fire_Jet_Dash', 36, 'Jet dash').flow(drag=14, alive=.8), 2.6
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
    m.k(15, legL=(.03, .02, -.89), legR=(.05, -.02, -.90))
    m.k(17, legL=(.05, .26, -.66)).k(19, pelvis=(2, 52, 0), chest=(6, 64, 0), legL=(.06, .60, -.42), legR=(.05, -.10, -.87), flexL=20)
    m.k(22, handR=(-.30, .14, -.16), gripR='splay', poseR='push', elbowR=40)
    m.k(23, sink=.24, weight=.4, pelvis=(12, 18, 0), chest=(20, 34, 0), legL=(.05, .62, -.62), legR=(.05, -.46, -.70), flexL=-5, heelL=-14, heelR=44)
    m.k(25.5, weight=.70, sink=.42, pelvis=(20, 14, 0), chest=(54, 18, 0), heelL=0, heelR=38,
        **arm('R', (54, 18, 0), (.02, 1, .04), (0, 1, -.1), point=(0, .25, 1), elbow=40), **arm('L', (54, 18, 0), (.35, -.85, -.35), reach=.50, elbow=70))
    m.stop(25.5, 'handR', 'chest').jolt(24, .5)
    m.k(28, sink=.40, pelvis=(16, 12, 0), chest=(48, 18, 0), **arm('R', (48, 18, 0), (.02, 1, .02), (0, 1, -.1), point=(0, .25, 1), elbow=40))
    m.step('R', 28, 33, m.home('R', (0, T)), lift=.05, heel=16)
    m.k(31.5, sink=.12, weight=.5, heelR=0, pelvis=(-10, 5, 0), chest=(-8, 10, 0), gripL='soft', gripR='soft', poseL='guard', poseR='guard_rear')
    m.guard(36, travel=T)
    return (m.event(8, 'jet', hand='l').event(8, 'jet', hand='r').event(23, 'land', foot='l').event(26, 'fire_palm', hand='r')
            .window('immune', 8, 18).cancel(29, 36).cost(16, 1.8))


def fireball():
    """Wide arms gather a ball of fire at the rear hip while the body coils down over the back leg and the front knee comes up; then a
    long step, the hips turn in, and one line from the rear heel to both palms throws it."""
    m, T = Clip('Fire_Fireball', 50, 'Fireball').flow(drag=14, alive=.9), .60
    m.touch, m.grounded = True, False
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
    m.k(22, pelvis=(-14, 10, 0), chest=(-54, 22, -4), sink=.30, handL=(.0, .42, -.08), handR=(-.15, .36, -.32), heelR=16)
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
    m, T = Clip('Fire_Lightning_Draw', 70, 'Lightning').flow(drag=16, alive=.7), .10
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
    m.step('L', 45, 50, (.18, .74, 2), lift=.05, heel=-12).pivot('R', 45, 50, -26)             # the rear heel turns out as the hip drives
    for f, fwd, pull in ((41, -.01, 0), (45, -.01, 1500), (47, .06, 1500), (50, .33, 1500), (52, .41, 1500), (54, .37, 1500), (57, .17, 1500), (61, .03, 1000), (65, .03, 0)):
        m.k(f, aim=(.02, fwd, pull))
    m.k(48.5, pelvis=(34, 2, 0))
    m.k(50, weight=.75, sink=.27, chest=thrust, heelR=34, **arm('R', thrust, (.02, 1, .10), elbow=55), **arm('L', thrust, (.25, -1, -.12), elbow=70))
    m.stop(50, 'handR', 'chest').jolt(51, 1.)
    m.k(52, sink=.28, pelvis=(35, 3, 0), chest=thrust, **arm('R', thrust, (.02, 1, .10), elbow=55))
    m.k(56, weight=.22, sink=.16, pelvis=(10, -4, 0), chest=(26, -12, 4), heelR=0, handR=(-.20, .38, .36), poseR=((.1, .4, .9), (-.8, .5, 0)), elbowR=50,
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
    m, T = Clip('Fire_Finisher', 100, 'Dragon breath').flow(drag=14, alive=.8), 1.62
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
    # the back leg comes through, the back turns to the enemy, the knee pulls him off the ground
    m.step('R', 15, 22, (-.05, .84, 92), lift=.06, heel=20).pivot('L', 17, 24, 80).pivot('R', 22, 27, 176)
    m.air(27, 43).free('L', 22, 43, (.13, 1.06, 436), out=4, into=4).free('R', 27, 46, (-.09, 1.52, 392), out=4, into=5)
    m.spot = (19, 31, 360)
    m.k(20, sink=.17, weight=.5, pelvis=(66, 6, 0), chest=(100, 16, 0), handL=(.36, .20, -.12), handR=(-.04, .43, -.20), elbowL=40, elbowR=44, poseR='fist', heelL=20)
    m.k(24, sink=.24, weight=0, pelvis=(134, 10, 0), chest=(168, 20, 0), handL=(.42, -.04, -.30), handR=(-.10, .38, -.24), legL=(.12, .10, -.62), flexL=30, heelR=6)
    m.k(27, sink=-.05, heelR=52, pelvis=(192, 0, 0), chest=(216, 2, 0), handL=(.34, .24, .16), handR=(-.36, .20, .02), legL=(.14, .44, -.34), legR=(.05, -.08, -.88), flexR=48)
    m.k(30, pelvis=(262, 0, 0), chest=(278, 2, 0), handL=(.20, .30, .06), handR=(-.40, .12, -.10), legL=(.10, .36, -.42), legR=(.34, .34, -.56), flexR=36,
        tip_pelvis=(0, -8), tip_chest=(0, -14))
    m.k(32.4, legR=(.52, .66, -.10), flexR=44)
    m.k(34, pelvis=(342, 0, 0), chest=(326, 0, 0), tip_pelvis=(0, -34), tip_chest=(0, -48), legR=(.02, .89, .10), legL=(.06, .20, -.62), handL=(.44, .22, .02), handR=(-.58, -.08, -.22),
        elbowL=60, elbowR=50)
    m.k(36.5, pelvis=(382, 0, 0), chest=(366, 2, 0), legR=(-.24, .84, -.12), handL=(.48, .10, -.12))
    m.k(40, tip_pelvis=(0, -8), tip_chest=(0, -10), legR=(.0, .70, -.46), legL=(.03, .06, -.88), flexL=16, flexR=12)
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


CLIPS = {'Fire_Jab_Left': jab_left, 'Fire_Jab_Right': jab_right, 'Fire_Spin_Kick': spin_kick, 'Fire_Arc_Sweep': arc_sweep, 'Fire_Arc_Rising': arc_rising,
         'Fire_Jet_Dash': jet_dash, 'Fire_Fireball': fireball, 'Fire_Lightning_Draw': lightning_draw, 'Fire_Finisher': finisher}
