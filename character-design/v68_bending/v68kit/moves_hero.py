"""The three hero chapters: Splitstone, Stone Wall + Rock Gauntlets, Water Jet + Tidal Rush.

How to read a key is explained at the top of moves.py."""
from .moves import ori, Move, PALM_UP, PALM_DOWN, PALM_THRUST, SCOOP, FIST_IN, FIST_UP, FIST_CHAMBER, OPEN, SOFT, FIST


# =====================================================================================================
# HERO 1
# =====================================================================================================
def e01():
    m = Move('E01_Splitstone', 'Splitstone Wedge', 46, 'earth', chapter='Hero 1').natural()
    claw, grab = (.36, .45, .12), (.52, .30, .22)
    heave = ori((.12, .88, .46), (-.2, -.36, .91))
    # breathe in and sink: the right leg takes the weight, the chest winds up to the right, both hands drop to scoop
    m.k(3, bend=14.5, breath=.35, wt=.42).k(6.5, breath=1).k(11, breath=.85).k(20, breath=-1).k(25, breath=-.7).k(35, breath=.5).k(41, breath=-.1)
    m.k(5, wt=.38, com=(0, -.02)).k(8.5, gaze=(0, 1.8, .45)).k(7, bend=53, wt=.36).k(8, wt=0, com=(0, -.05)).k(12.5, wt=.05, bend=50, com=(0, -.05))
    m.k(7.5, pelvis=(-33, 11, 0)).k(10.5, pelvis=(-34.5, 12, 0)).k(12, pelvis=(-32, 12, 0))
    m.k(8, chest=(-50, 22, -5)).k(12.5, chest=(-56, 25, -6), gaze=(0, 1.7, .4))
    m.k(2.8, handL=(.15, .37, -.06), handR=(-.04, .34, -.13))
    m.k(8, handL=(.09, .30, -.45), oriL=SCOOP, gripL=claw, clavL=(-6, 9), fanL=(-.08, 0, .04, .1), poleL=(.6, -1, -.2))
    m.k(9.5, handR=(.22, .02, -.46), oriR=SCOOP, gripR=claw, clavR=(-6, -12), fanR=(-.08, 0, .04, .1), poleR=(.45, -1, .1))
    m.step('L', 8, 12, .19, .47, -4, lift=.03, heel=18, land=1.5)
    # hips drive first, then the chest, then the left arm, then the right one on a lower, inner path
    m.k(15, wt=.45, com=(0, 0)).k(17, pelvis=(-10.5, 7, 0), wt=.80, bend=43).k(19.5, pelvis=(-6.5, -1, 0)).k(20, wt=.90, com=(0, .04), bend=26)
    m.k(18.5, chest=(-15, 8, 1)).k(20.7, chest=(-8, -4, 3), gaze=(0, 2.3, 1.1))
    m.k(12.5, handL=(.13, .24, -.48), flexL=(28, 0), rideL=0).k(14.5, flexL=(27, 1), rideL=1).k(15, handL=(.14, .25, -.475), oriL=SCOOP)
    m.k(17, handL=(.17, .43, -.35), clavL=(1, 9)).k(17.2, flexL=(31, 1)).k(18.3, handL=(.10, .525, -.16)).k(18.4, rideL=1)
    m.k(19.5, handL=(.03, .52, -.015), oriL=heave, gripL=grab).k(19.6, flexL=(60, 1)).k(20.4, rideL=0)
    m.k(20.8, handL=(.00, .505, .03), clavL=(7, 8), gripL=OPEN, fanL=(0,) * 4, poleL=(.8, -.4, -.9)).k(21.2, flexL=(66, 1))
    m.k(14, flexR=(26, 0), rideR=0).k(15, handR=(.25, -.04, -.46), flexR=(25, 1), rideR=1).k(16.8, handR=(.25, -.03, -.46), clavR=(-5, -7), oriR=SCOOP)
    m.k(18.4, handR=(.21, .25, -.455)).k(18.9, flexR=(28, 1)).k(19.9, handR=(.09, .50, -.31)).k(20.2, rideR=1)
    m.k(21.2, gripR=grab, oriR=ori((.02, .92, .39), (-.22, -.32, .92))).k(21.4, flexR=(58, 1)).k(21.6, handR=(-.05, .53, -.155)).k(22.3, rideR=0)
    m.k(22.6, clavR=(5, 12)).k(22.8, handR=(-.07, .51, -.115), gripR=OPEN, fanR=(0,) * 4, poleR=(.7, -.4, -.9)).k(23.2, flexR=(66, 1))
    m.heel('R', (13.5, 0), (17, 9, -27), (20.5, 17, -20), (23.5, 15, -21), (27, 0, -34))
    # brake on soft elbows, then the hands keep drifting while the chest settles
    m.k(24, bend=42, pelvis=(-9, 5, 0), wt=.85, com=(0, .02)).k(24.3, handL=(.03, .445, -.045), flexL=(76, 0)).k(24.5, chest=(-12, 7, 1), clavL=(1, 3))
    m.k(26.8, handR=(-.05, .43, -.18), clavR=(1, 4), flexR=(76, 0)).k(26, gripL=(.12, .55, .1), wt=.72).k(28, gripR=(.16, .5, .15), gaze=(0, 3.4, 1.5))
    m.k(28, wt=0, com=(0, 0), bend=34, handL=(.08, .39, -.10), oriL=ori((.1, .88, .45), (-.45, -.2, .8)), poleL=(.6, -.35, -1))
    # draw back over the right foot and gather: arms, chest, hips and feet arrive one after the other
    m.step('L', 28, 34, .175, .15, 0, lift=.035, heel=12)
    m.k(29.5, handR=(.01, .36, -.22), oriR=ori((-.05, .88, .45), (-.5, .1, .75)))
    m.k(33, wt=0, bend=30, pelvis=(-18, 6, 0), handL=(.20, .27, -.24), gripL=(.36, .2, .32), clavL=(-3, -2), oriL=ori((.1, .9, .35), (-.6, .3, -.6)))
    m.k(34.5, chest=(-31, 9, -2), handR=(.06, .21, -.30), gripR=(.42, .15, .4), clavR=(-3, -5), oriR=ori((0, .9, .4), (-.75, .3, -.4)))
    m.k(36, wt=.30, gaze=(0, 4, 1.62)).k(39, wt=.6).k(42, wt=.62, handL=(.155, .36, -.085)).k(40, bend=19, pelvis=(-20.5, 4, 0), chest=(-28.5, 5, 0))
    m.k(43.5, handR=(-.055, .33, -.16))
    m.guard(46)
    m.effect_frame = 20
    m.ev(7, 'LOAD', 'pose', weight_r=.60).ev(12, 'STEP_L_PLANT', 'contact', bone='ball_l')
    m.ev(20, 'EJECT_WEDGE', 'fx', bone='hand_l', target=(0, 1.55, 0), direction=(0, .55, .84), speed=9.0, cam_shake=.5)
    m.ev(24, 'BRAKE', 'pose')
    m.planted('R', 1, 46).planted('L', 1, 8).planted('L', 12, 28).planted('L', 34, 46)
    m.fx = [dict(kind='wedge', at=(0, 1.55, 0), on=20, off=40)]
    return m


# =====================================================================================================
# HERO 2
# =====================================================================================================
def e02():
    m = Move('E02_StoneWall', 'Stone Wall', 49, 'earth', chapter='Hero 2')
    m.k(3, wt=.26, com=(0, 0))
    m.step('L', 3, 8, .265, .15, 6)
    m.k(8, bend=49, wt=.60, pelvis=(-12, 6, 0), chest=(-14, 11, 0), gaze=(0, 2.4, 1.0), handL=(.17, .25, -.42),
        handR=(.17, .22, -.42), oriL=PALM_UP, oriR=PALM_UP, gripL=(.35, .3, .2), gripR=(.35, .3, .2), shrug=-3)
    m.k(9, wt=.76)
    m.step('R', 9, 14, -.265, -.12, -24)
    m.k(14, bend=46, wt=.50, pelvis=(-8, 7, 0), chest=(-8, 13, 0), handL=(.17, .27, -.43), handR=(.17, .25, -.43),
        gaze=(0, 1.9, .8), gripL=(.55, .1, .4), gripR=(.55, .1, .4))
    m.k(19, bend=25, pelvis=(-6, 3, 0), chest=(-6, 6, 0), handL=(.17, .33, -.30), handR=(.17, .31, -.32), gaze=(0, 2.0, 1.1))
    m.k(22, bend=22, pelvis=(-6, 2, 0), chest=(-6, 1, 0), handL=(.14, .37, -.11), handR=(.14, .35, -.13), gripL=OPEN,
        gripR=OPEN, shrug=4, gaze=(0, 2.4, 1.5))
    m.hold(22, 24, 'oriL', 'oriR') if 22. in m.tracks['oriL'] else m.k(23, oriL=PALM_UP, oriR=PALM_UP)
    m.k(30, bend=34, wt=.57, com=(0, .025), pelvis=(-14, 5, 0), chest=(-20, 9, 2), handL=(.10, .44, -.04),
        handR=(.10, .30, -.17), oriL=PALM_THRUST, oriR=PALM_THRUST, gripL=(.08, .6, .1), gripR=(.12, .4, .15), shrug=2)
    m.hold(30, 33, 'handL', 'oriL', 'wt', 'com')
    m.k(34, handR=(.10, .31, -.16), oriR=PALM_THRUST, wt=.22, bend=31, chest=(-20, 8, 2), com=(0, .01))
    m.step('L', 34, 39, .175, .15, 0, lift=.045)
    m.k(38, handL=(.17, .29, -.28), oriL=PALM_DOWN)
    m.k(39.5, wt=.74, com=(0, 0))
    m.step('R', 39.5, 44, -.175, -.15, -34, lift=.045)
    m.k(41, handR=(.12, .26, -.30), oriR=PALM_DOWN, gaze=(0, 4, 1.62))
    m.guard(49)
    m.effect_frame = 22
    m.ev(8, 'STANCE_L', 'contact', bone='ball_l').ev(14, 'HEELS_DOWN', 'contact', bone='ball_r')
    m.ev(22, 'WALL_RISE', 'fx', bone='hand_l', target=(0, 1.25, 0), size=(1.7, .28, 1.35), rise_frames=8, cam_shake=.4)
    m.ev(30, 'BRACE', 'pose').ev(38, 'WALL_RELEASE', 'fx')
    m.planted('L', 1, 3).planted('L', 8, 34).planted('L', 39, 49).planted('R', 1, 9).planted('R', 14, 39).planted('R', 44, 49)
    m.fx = [dict(kind='wall', at=(0, 1.25, 0), on=19, off=40)]
    return m


def e04(variant='Hook'):
    m = Move('E04_RockGauntlets' + ('' if variant == 'Hook' else '_' + variant), f'Rock Gauntlets ({variant})', 58, 'earth',
             chapter='Hero 2')
    m.k(7, bend=29, pelvis=(-16, 5, 0), chest=(-18, 9, 0), handL=(.09, .27, -.36), handR=(.09, .25, -.36),
        oriL=FIST_IN, oriR=FIST_IN, gripL=(.35, .4, .2), gripR=(.35, .4, .2), gaze=(0, 2.5, 1.15), shrug=-2)
    m.k(13, bend=34, pelvis=(-18, 4, 0), chest=(-22, 5, 0), handL=(.12, .30, -.12), handR=(.08, .27, -.15), oriL=FIST_UP,
        oriR=FIST_UP, gripL=FIST, gripR=FIST, shrug=3, gaze=(0, 3.5, 1.5))
    m.k(16, wt=.26, handL=(.13, .31, -.13))
    m.step('L', 16.5, 22, .185, .36, -4)
    m.k(20, bend=40, wt=.30, com=(0, 0), pelvis=(-36, 5, 0), chest=(-52, 7, -3), gaze=(0, 4, 1.55), handL=(.22, .33, -.10),
        oriL=FIST_IN)
    if variant == 'Hook':
        m.k(20, handR=(.17, .06, -.24), oriR=FIST_CHAMBER, poleR=(.7, -.7, -.6))
        m.k(22.5, handR=(.27, .27, -.14), oriR=FIST_IN, poleR=(1, -.3, -.15))
        m.k(25, handR=(-.04, .43, -.06), oriR=ori((-.75, .6, 0), (-.25, -.3, -.92)), poleR=(1, -.15, .05), pelvis=(9, 5, 0),
            chest=(24, 7, 3))
        m.k(27.5, handR=(-.05, .40, -.07), pelvis=(8, 4, 0), chest=(22, 6, 2))
        m.k(30, poleR=(.9, -.2, -.3))
    elif variant == 'Uppercut':
        m.k(20, handR=(.12, .10, -.38), oriR=FIST_CHAMBER, chest=(-50, 14, -7), bend=45)
        m.k(22.5, handR=(.08, .27, -.36), oriR=ori((-.05, .9, .3), (0, -.3, 1)))
        m.k(25, handR=(-.05, .37, .02), oriR=FIST_UP, pelvis=(8, 1, 0), chest=(19, -2, 4), bend=25, poleR=(.35, -.2, -1))
        m.k(27.5, handR=(-.03, .33, .00), pelvis=(7, 2, 0), chest=(17, 1, 3), bend=29)
    else:                                                      # Hammer: fist stays under the hood opening
        m.k(20.5, handR=(.20, .19, .09), oriR=ori((-.1, .5, .86), (-1, .1, 0)), poleR=(1, -.1, -.35), chest=(-48, -1, -4),
            bend=29)
        m.k(25, handR=(-.02, .41, -.21), oriR=ori((-.1, .97, -.2), (-1, -.1, 0)), pelvis=(6, 10, 0), chest=(16, 17, 2),
            bend=40, poleR=(.8, -.2, -.6))
        m.k(27.5, handR=(-.01, .38, -.20), pelvis=(5, 9, 0), chest=(14, 15, 2), bend=39)
    m.k(24, wt=.60).k(25, com=(0, .03), handL=(.12, .22, -.16)).k(26, wt=.63)
    m.heel('R', (20, 0), (25, 26, -14), (30, 24, -14))
    m.k(29, com=(0, .015), bend=37)
    # compact left lifting strike
    m.k(34, bend=43, wt=.66, pelvis=(15, 6, 0), chest=(30, 12, 5), handL=(.11, .14, -.36), oriL=FIST_CHAMBER,
        handR=(.02, .27, -.14), oriR=FIST_UP, poleR=(.6, -.3, -.9), poleL=(.5, -.5, -1))
    m.heel('R', (35, 14, -20), (40, 6, -26), (43, 0, -34))
    m.k(38, handL=(.09, .27, -.31), oriL=ori((0, .85, .45), (0, -.4, 1)))
    m.k(41, bend=28, wt=.55, com=(0, .01), pelvis=(-8, 2, 0), chest=(-15, -1, -3), handL=(.04, .38, .00), oriL=FIST_UP, shrug=3,
        handR=(-.02, .24, -.16))
    m.k(44, handL=(.05, .34, -.03), chest=(-14, 2, -2), bend=31, wt=.40)
    m.k(47, wt=.24, gripL=FIST, gripR=FIST, oriL=FIST_IN, oriR=FIST_IN)
    m.step('L', 47, 53, .175, .15, 0)
    m.k(49, handL=(.14, .31, -.18), handR=(-.02, .26, -.22), gripL=(.75, .1, .7), gripR=(.75, .1, .7), wt=.23)
    m.k(52, gripL=(.05, .7, 0), gripR=(.05, .7, 0))
    m.guard(58)
    m.effect_frame = 25
    m.ev(13, 'GAUNTLET_ON', 'fx', bones=('lowerarm_l', 'lowerarm_r')).ev(22, 'STEP_L_PLANT', 'contact', bone='ball_l')
    m.ev(25, 'STRIKE_R', 'hit', bone='hand_r', strike=variant.lower(), cam_shake=.7).ev(27, 'RECOIL', 'pose')
    m.ev(41, 'STRIKE_L', 'hit', bone='hand_l', strike='lifting', cam_shake=.5).ev(49, 'GAUNTLET_OFF', 'fx')
    m.planted('R', 1, 58).planted('L', 1, 16).planted('L', 22, 47).planted('L', 53, 58)
    m.fx = [dict(kind='gauntlets', on=13, off=49)]
    return m


# =====================================================================================================
# HERO 3
# =====================================================================================================
def w01():
    m = Move('W01_WaterJet', 'Water Jet', 43, 'water', chapter='Hero 3')
    m.k(8, bend=34, wt=.28, pelvis=(-30, 5, -2), chest=(-40, 12, -6), gaze=(-.3, 2.2, .9), handL=(.02, .27, -.40),
        handR=(.19, .13, -.40), oriL=SCOOP, oriR=SCOOP, gripL=(.35, .1, .25), gripR=(.35, .1, .25), shrug=-2)
    m.k(14, bend=31, wt=.24, pelvis=(-40, 3, -2), chest=(-62, 3, -3), gaze=(0, 4, 1.4), handL=(-.10, .34, -.13),
        handR=(.24, .16, -.07), oriL=ori((-.6, .75, .2), (-.1, -.1, 1)), oriR=ori((.1, .6, .8), (-.7, .6, .1)),
        gripL=(.25, .3, .1), gripR=(.25, .3, .1), poleL=(.8, -.1, -.8), poleR=(.9, -.4, -.6), shrug=2)
    m.step('L', 13, 19, .175, .36, -4, lift=.04)
    m.k(17, bend=34, wt=.42, pelvis=(-24, 4, -1), chest=(-44, 5, -1), handL=(.08, .35, -.19),
        oriL=ori((-.1, .95, .25), (-1, .1, -.1)))
    m.k(20, bend=31, wt=.62, com=(0, .05), pelvis=(-10, 4, 0), chest=(-19, 6, 1), handR=(.02, .27, -.13), gaze=(0, 5, 1.5))
    m.k(21, handL=(.12, .525, -.04), oriL=PALM_THRUST, gripL=(.03, .5, .05), oriR=PALM_THRUST, gripR=(.15, .3, .1),
        poleL=(.6, -.2, -1), poleR=(.6, -.3, -1), shrug=0)
    m.k(24, handL=(.12, .50, -.035), chest=(-17, 5, 1), bend=32)
    m.k(29, handL=(.12, .52, -.05), handR=(.01, .30, -.13), chest=(-15, 7, 1), wt=.63, com=(0, .055), oriL=PALM_THRUST,
        oriR=PALM_THRUST, gripL=(.04, .5, .05), bend=32, pelvis=(-9, 5, 0))
    m.k(32, gripL=(.3, .2, .2), oriL=ori((.05, .8, .5), (-.3, .3, -.9)), wt=.30)
    m.k(33.5, wt=.22, com=(0, 0), handL=(.14, .38, -.14))
    m.step('L', 32.5, 39, .175, .15, 0, lift=.04)
    m.guard(43)
    m.effect_frame = 23
    m.ev(8, 'WATER_GATHER', 'fx', bone='hand_r').ev(19, 'STEP_L_PLANT', 'contact', bone='ball_l')
    m.ev(21, 'JET_ON', 'fx', bone='hand_l', direction=(0, 1, .02), speed=14, radius=.07).ev(29, 'JET_OFF', 'fx')
    m.planted('R', 1, 43).planted('L', 1, 13).planted('L', 19, 32).planted('L', 39, 43)
    m.fx = [dict(kind='orb', on=9, off=21), dict(kind='jet', on=21, off=29)]
    return m


def w04():
    m = Move('W04_TidalRush', 'Tidal Rush', 61, 'water', chapter='Hero 3')
    adv = .46
    m.k(5, wt=.38, handL=(.20, .30, -.28), handR=(.08, .24, -.32), oriR=PALM_DOWN)
    m.k(10, bend=28, wt=.24, pelvis=(-34, 4, -2), chest=(-52, 6, -5), gaze=(0, 3, 1.2), handL=(-.02, .30, -.36),
        handR=(.25, .12, -.20), oriL=SCOOP, oriR=ori((.3, .8, .5), (-.6, .7, .1)), gripL=(.2, .4, .1), gripR=(.2, .4, .1))
    m.k(14, handL=(.00, .33, -.17), handR=(.26, .11, -.05), chest=(-58, 4, -4), poleL=(.8, -.1, -.8), poleR=(.9, -.4, -.6))
    m.step('L', 10, 17, .185, .55, -4, lift=.05)
    m.k(17, bend=30, wt=.52, pelvis=(-26, 6, -1), chest=(-55, 7, -2), handL=(.05, .32, -.16), handR=(.24, .12, -.07),
        oriL=ori((-.2, .8, .55), (-.3, .8, -.5)), oriR=ori((.1, .6, .8), (-.4, .85, -.2)), gaze=(0, 5, 1.4))
    m.heel('R', (12, 0), (17, 16, -28), (23, 36, -12), (31, 44, -8), (40, 54, -8))
    m.k(23, bend=26, wt=.68, com=(0, .04), pelvis=(8, 6, 0), chest=(-22, 8, 0), handL=(.08, .36, -.12), handR=(.12, .27, -.10))
    m.k(27, bend=24, wt=.70, com=(0, .07), pelvis=(12, 6, 0), chest=(13, 9, 1), handL=(.10, .45, -.05), handR=(.03, .46, -.05),
        oriL=PALM_THRUST, oriR=PALM_THRUST, gripL=(.03, .7, 0), gripR=(.03, .7, 0), poleL=(.7, -.2, -.9), poleR=(.7, -.2, -.9), shrug=2)
    m.k(31, handL=(.18, .43, -.05), handR=(-.04, .45, -.05))
    m.k(36, bend=26, wt=.70, com=(0, .06), pelvis=(17, 5, 0), chest=(37, 7, 3), handL=(.24, .37, -.08), handR=(-.06, .42, -.07),
        oriL=ori((.35, .85, .4), (-.3, .5, -.8)), oriR=ori((-.35, .85, .4), (-.1, .5, -.85)), gripL=(.1, .5, .1), gripR=(.1, .5, .1),
        gaze=(0, 5, 1.55))
    m.k(40, bend=32, wt=.78, com=(0, .03), pelvis=(8, 5, 0), chest=(20, 7, 2), handL=(.20, .33, -.17), handR=(-.02, .34, -.17))
    m.step('R', 40, 48, -.175, -.15 + adv, -34, lift=.05, heel=40)
    m.k(47, wt=.72, bend=24, com=(0, 0), pelvis=(-10, 4, 0), chest=(-12, 6, 0), handL=(.17, .31, -.20), handR=(-.02, .27, -.22),
        gripL=SOFT, gripR=SOFT)
    m.k(51, wt=.26, pelvis=(-17, 4, 0), chest=(-22, 6, 0))
    m.step('L', 51, 57, .175, .15 + adv, 0, lift=.03, heel=8)
    m.k(10, root=(0, 0, 0, 0, 0, 0))
    m.guard(61, off=(0, adv))
    m.hold(61, 57, 'root')
    m.effect_frame = 27
    m.ev(17, 'LUNGE_L_PLANT', 'contact', bone='ball_l').ev(27, 'TIDE_ON', 'fx', bones=('hand_l', 'hand_r'), direction=(0, 1, 0),
                                                           speed=7, width=2.4, cam_shake=.6)
    m.ev(40, 'TIDE_OFF', 'fx').ev(48, 'STEP_R_PLANT', 'contact', bone='ball_r')
    m.planted('L', 1, 10).planted('L', 17, 51).planted('L', 57, 61).planted('R', 1, 40).planted('R', 48, 61)
    m.fx = [dict(kind='orb', on=8, off=27), dict(kind='tide', on=27, off=40)]
    return m
