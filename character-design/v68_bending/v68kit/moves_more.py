"""The other moves: Stone Ride, Dodge, Ice Wall, Ice Spikes, Rising Water Column, Break Free.

How to read a key is explained at the top of moves.py."""
from .moves import ori, Move, PALM_UP, PALM_DOWN, PALM_FWD, SCOOP, FIST_IN, SIDE_IN, OPEN, FIST


def s03():
    m = Move('S03_StoneRide', 'Stone Ride', 73, 'earth', root_mode='carry')
    m.k(3, wt=.27)
    m.step('L', 3, 9, .20, .24, -14, lift=.045)
    m.k(9, bend=36, wt=.44, pelvis=(-30, 5, 0), chest=(-36, 9, 0), gaze=(0, 4, 1.2), handL=(.20, .28, -.37), handR=(.20, .16, -.37),
        oriL=PALM_UP, oriR=PALM_UP, gripL=(.4, .1, .3), gripR=(.4, .1, .3))
    m.k(15, bend=48, wt=.45, pelvis=(-36, 7, 0), chest=(-42, 13, 0), handL=(.22, .31, -.30), handR=(.24, .10, -.26), oriL=PALM_DOWN,
        oriR=PALM_DOWN, gripL=(.1, .6, .1), gripR=(.1, .6, .1), poleL=(.9, -.3, -.6), poleR=(.9, -.4, -.6), gaze=(0, 6, 1.4))
    m.k(24, bend=48, wt=.38, com=(0, .02), pelvis=(-36, 8, 3), chest=(-40, 14, 8), handL=(.24, .33, -.21), handR=(.25, .10, -.30))
    m.k(38, bend=48, wt=.52, pelvis=(-38, 7, -3), chest=(-45, 12, -9), handL=(.23, .31, -.31), handR=(.26, .12, -.19))
    m.k(50, bend=48, wt=.55, com=(0, 0), pelvis=(-34, 5, 1), chest=(-38, 7, 3), handL=(.23, .32, -.23), handR=(.24, .12, -.27))
    m.k(58, bend=48, wt=.40, com=(0, -.03), pelvis=(-32, 4, 0), chest=(-35, 6, 0), handL=(.20, .34, -.20), handR=(.20, .18, -.24))
    m.k(63.5, bend=39, wt=.28, com=(0, 0))
    m.step('L', 64, 69, .175, .15, 0, lift=.035)
    m.guard(73)
    m.tracks['root'] = {}
    # platform path: lateral, forward, up, yaw, pitch (nose down +), roll (left +)
    for f, *v in ((1, 0, 0, 0, 0, 0, 0), (11, 0, 0, 0, 0, 0, 0), (17, 0, .12, .10, 0, 3, 0), (24, .06, .70, .15, 3, 2, 4),
                  (31, .16, 1.38, .15, 0, 0, 0), (38, .14, 2.02, .15, -4, 0, -5), (45, .04, 2.55, .15, 0, -1, 0),
                  (52, 0, 2.90, .13, 0, -3, 1), (60, 0, 3.0, .02, 0, 0, 0), (63, 0, 3.0, 0, 0, 0, 0), (73, 0, 3.0, 0, 0, 0, 0)):
        m.k(f, root=v)
    m.effect_frame = 31
    m.ev(9, 'STANCE_SET', 'contact').ev(11, 'PLATFORM_ON', 'fx', size=(.95, 1.25, .16)).ev(24, 'BANK_L', 'pose').ev(38, 'BANK_R', 'pose')
    m.ev(63, 'PLATFORM_OFF', 'fx', cam_shake=.3)
    m.planted('R', 1, 73).planted('L', 1, 3).planted('L', 9, 64).planted('L', 69, 73)
    m.fx = [dict(kind='platform', on=11, off=63)]
    return m


def s04():
    """Slip to the left: the right leg pushes, the head leaves the line first, the shoulders turn edge-on, the feet follow."""
    m = Move('S04_Dodge', 'Dodge (left)', 31, 'neutral').natural(roll=.6)
    off = (.36, -.08)
    m.k(3.5, wt=.30, bend=27, chest=(-33, 9, -3), pelvis=(-24, 5, 0), breath=1, clavR=(-3, -5), handL=(.17, .33, -.11), handR=(-.03, .30, -.18))
    m.k(6, wt=.02)
    m.step('L', 5.5, 12.5, .175 + off[0], .15 + off[1], 0, lift=.045, heel=22, land=1.5, peel=2)
    m.k(9, wt=.02, bend=38, pelvis=(-4, 8, 6), chest=(6, 15, 15), head=(0, 0, 6), clavL=(-2, -6), clavR=(4, 9), handL=(.17, .27, -.15), handR=(-.02, .33, -.07))
    m.k(13.5, wt=.55, bend=41, pelvis=(34, 9, 5), chest=(60, 15, 12), head=(0, 0, 5), breath=-.8, clavR=(6, 14), clavL=(-3, -10),
        handL=(.20, .20, -.22), handR=(-.07, .36, -.02), oriR=ori((-.35, .45, .85), (-.4, .85, -.1)), gripR=(.12, .5, .1), gripL=(.45, .2, .4),
        gaze=(0, 4, 1.5))
    m.heel('R', (8, 0), (12, 16, -26))
    m.k(16.5, wt=.98, chest=(54, 13, 9), pelvis=(28, 7, 4), handR=(-.05, .33, -.05), clavR=(3, 8))
    m.step('R', 14, 22.5, -.175 + off[0], -.15 + off[1], -34, lift=.045, heel=30, land=1.4)
    m.k(22, wt=.72, bend=29, pelvis=(-12, 5, 1), chest=(-10, 9, 2), head=(0, 0, 0), breath=.6, handL=(.18, .30, -.16), handR=(-.02, .28, -.15), clavR=(0, 0), clavL=(0, 0))
    m.k(26, wt=.50, bend=21, chest=(-30, 6, -1), pelvis=(-22, 4, 0), handL=(.155, .355, -.09), handR=(-.045, .315, -.175))
    m.k(3, root=(0,) * 6)
    m.guard(31, off=off)
    m.hold(31, 28, 'root')
    m.effect_frame = 14
    m.ev(4, 'DODGE_START', 'state', invulnerable=True).ev(13, 'PUSH_L_PLANT', 'contact', bone='ball_l').ev(14, 'SLIP_APEX', 'pose')
    m.ev(23, 'STEP_R_PLANT', 'contact', bone='ball_r').ev(23, 'DODGE_END', 'state', invulnerable=False)
    m.planted('L', 1, 5).planted('L', 13, 31).planted('R', 1, 14).planted('R', 23, 31)
    m.fx = [dict(kind='threat', at=(0, 1.45), on=7, off=20, hit=14.5)]
    return m


def w02():
    m = Move('W02_IceWall', 'Ice Wall', 49, 'water')
    m.k(8, bend=36, wt=.36, pelvis=(-28, 6, -2), chest=(-38, 10, -4), handL=(.24, .20, -.38), handR=(.27, .06, -.36), oriL=PALM_DOWN,
        oriR=PALM_DOWN, gripL=(.15, .5, .1), gripR=(.15, .5, .1), gaze=(0, 2.2, 1.0))
    m.step('L', 9, 14, .185, .32, -4, lift=.045)
    m.k(9, wt=.26)
    m.k(15, bend=37, wt=.54, pelvis=(-16, 6, 0), chest=(-24, 9, 0), handL=(.25, .31, -.24), handR=(.26, .22, -.26), oriL=SIDE_IN, oriR=SIDE_IN)
    m.k(21.5, bend=28, wt=.60, com=(0, .03), pelvis=(-10, 3, 0), chest=(-13, 3, 0), handL=(.05, .40, -.02), handR=(.03, .37, -.08),
        oriL=PALM_FWD, oriR=PALM_FWD, gripL=(.02, .7, 0), gripR=(.02, .7, 0), shrug=3, gaze=(0, 3.5, 1.5))
    m.k(25, bend=32, chest=(-13, 6, 0), handL=(.06, .43, -.05), handR=(.04, .40, -.10))
    m.k(33, handL=(.07, .42, -.05), handR=(.05, .40, -.11), wt=.60, com=(0, .03), chest=(-14, 6, 0), oriL=PALM_FWD, oriR=PALM_FWD, bend=33)
    m.k(37, handL=(.24, .37, -.13), handR=(.19, .32, -.18), oriL=SIDE_IN, oriR=SIDE_IN, wt=.30, com=(0, 0), chest=(-18, 5, 0))
    m.step('L', 37, 43, .175, .15, 0, lift=.04)
    m.guard(49)
    m.effect_frame = 24
    m.ev(8, 'WATER_GATHER', 'fx').ev(14, 'STEP_L_PLANT', 'contact', bone='ball_l')
    m.ev(18, 'WALL_WATER_RISE', 'fx', target=(0, 1.3, 0), size=(1.8, .16, 1.45)).ev(23, 'FREEZE', 'fx', cam_shake=.2).ev(37, 'ICE_OFF', 'fx')
    m.planted('R', 1, 49).planted('L', 1, 9).planted('L', 14, 37).planted('L', 43, 49)
    m.fx = [dict(kind='icewall', at=(0, 1.3, 0), on=16, off=39)]
    return m


def w03():
    m = Move('W03_IceSpikes', 'Ice Spikes', 46, 'water')
    flick = ori((-.1, .95, .25), (-.3, .1, -.95))
    m.k(9, bend=34, wt=.30, pelvis=(-34, 4, -1), chest=(-50, 6, -3), handL=(.02, .30, -.16), handR=(.22, .08, -.10), oriL=SIDE_IN,
        oriR=ori((.1, .5, .85), (-.8, .5, 0)), gripL=(.45, .1, .3), gripR=(.5, .1, .4), gaze=(0, 5, 1.5), poleR=(.9, -.4, -.6))
    m.k(13, handR=(.23, .10, -.09), chest=(-48, 6, -3), wt=.36)
    m.k(16.5, bend=36, wt=.56, com=(0, .02), pelvis=(-8, 5, 0), chest=(8, 7, 2), handR=(-.01, .46, -.07), oriR=flick, gripR=(.02, .5, 0),
        handL=(.10, .19, -.17), gripL=(.5, .1, .4), poleR=(.7, -.2, -.8))
    m.k(19, handL=(.12, .17, -.15), handR=(.02, .41, -.11))
    m.k(22.5, wt=.58, pelvis=(-20, 5, 0), chest=(-34, 7, -1), handL=(.13, .48, -.07), oriL=flick, gripL=(.02, .5, 0), handR=(.16, .13, -.16),
        gripR=(.5, .1, .4), oriR=SIDE_IN, bend=34)
    m.k(25, handR=(.20, .13, -.11), handL=(.13, .42, -.11), chest=(-37, 7, -1))
    m.k(29.5, bend=39, wt=.63, com=(0, .03), pelvis=(-3, 6, 0), chest=(18, 9, 3), handR=(.01, .48, -.05), oriR=flick, gripR=(.02, .7, 0),
        handL=(.13, .21, -.20), gripL=(.3, .2, .2))
    m.heel('R', (13, 0), (16.5, 14, -20), (22.5, 5, -28), (29.5, 20, -14), (34, 14, -20), (40, 0, -34))
    m.k(33, handR=(.02, .44, -.08), chest=(16, 8, 2), wt=.60, com=(0, .02))
    m.guard(46, skip=('footR',))
    m.heel('L', (46, 0))
    m.effect_frame = 29
    m.ev(6, 'WATER_GATHER', 'fx', bone='hand_r')
    for i, (f, b) in enumerate(((16, 'hand_r'), (22, 'hand_l'), (29, 'hand_r'))):
        m.ev(f, f'SPIKE_{i+1}', 'fx', bone=b, direction=(0, 1, .02), speed=16)
    m.planted('L', 1, 46).planted('R', 1, 46)
    m.fx = [dict(kind='icespike', on=f, bone=b, off=f + 12) for f, b in ((16, 'hand_r'), (22, 'hand_l'), (29, 'hand_r'))]
    return m


def w05(lift=False):
    m = Move('W05_RisingColumn' + ('Lift' if lift else ''), 'Rising Water Column' + (' (elevated)' if lift else ''), 64 if lift else 56,
             'water', root_mode='carry' if lift else 'extract')
    end = m.frames
    m.k(4, wt=.27)
    m.step('L', 4, 10, .235, .14, 8, lift=.045)
    m.k(10, bend=40, wt=.52, pelvis=(-12, 7, 0), chest=(-20, 13, -4), handL=(.13, .27, -.42), handR=(.22, .16, -.40), oriL=SCOOP, oriR=SCOOP,
        gripL=(.35, .1, .2), gripR=(.35, .1, .2), gaze=(0, 1.8, .8))
    m.k(17, bend=37, wt=.44, pelvis=(-18, 5, -1), chest=(-30, 9, -3), handL=(.02, .34, -.32), handR=(.25, .19, -.22), oriL=PALM_UP,
        oriR=SIDE_IN, gaze=(0, 1.9, 1.1))
    m.k(24, bend=32, wt=.55, pelvis=(-6, 4, 1), chest=(4, 6, 2), handL=(.21, .33, -.26), handR=(.05, .35, -.25), oriL=PALM_UP, oriR=PALM_UP,
        gripL=(.15, .5, .1), gripR=(.15, .5, .1), gaze=(0, 2.0, 1.5))
    m.k(33, bend=15, wt=.52, pelvis=(-8, 0, 0), chest=(-8, -5, 0), handL=(.16, .38, .06), handR=(.16, .36, .04),
        oriL=ori((.1, .8, .55), (-.1, -.5, .85)), oriR=ori((.1, .8, .55), (-.1, -.5, .85)), gripL=(.03, .8, 0), gripR=(.03, .8, 0), shrug=7,
        gaze=(0, 2.2, 2.6) if not lift else (0, 4, 2.3), poleL=(.8, -.2, -.8), poleR=(.8, -.2, -.8))
    q = 44 if lift else 40
    m.hold(33, q, 'handL', 'handR', 'oriL', 'oriR', 'chest', 'gripL', 'gripR', 'shrug')
    m.k(q, bend=19, wt=.50)
    m.k(q + 6, handL=(.20, .32, -.26), handR=(.18, .30, -.28), oriL=PALM_DOWN, oriR=PALM_DOWN, chest=(-14, 8, 0), pelvis=(-13, 5, 0),
        bend=42 if lift else .10, wt=.29, shrug=0, gaze=(0, 3, 1.4))
    m.step('L', q + 6.5, q + 12, .175, .15, 0, lift=.035)
    m.guard(end)
    m.heel('R', (end, 0))
    if lift:
        m.tracks['root'] = {}
        for f, z, p in ((1, 0, 0), (24, 0, 0), (34, .85, 0), (39, .92, 0), (43, .90, 0), (52, 0, 0), (end, 0, 0)):
            m.k(f, root=(0, 0, z, 0, p, 0))
    m.effect_frame = 33
    m.ev(10, 'WATER_GATHER', 'fx').ev(24, 'COLUMN_ON', 'fx', target=(0, 0, 0) if lift else (0, 1.7, 0), radius=.5 if lift else .42,
                                      height=.9 if lift else 2.6)
    m.ev(33, 'COLUMN_PEAK', 'fx').ev(q + 2, 'COLUMN_OFF', 'fx')
    if lift:
        m.ev(52, 'LAND', 'contact', cam_shake=.2)
    m.planted('R', 1, end).planted('L', 1, 4).planted('L', 10, q + 6).planted('L', q + 12, end)
    m.fx = [dict(kind='column', at=(0, 0 if lift else 1.7, 0), on=24, off=q + 6 + (2 if lift else 0), lift=lift)]
    return m


def r01():
    m = Move('R01_BreakFree', 'Break Free (from ice)', 54, 'reaction')
    m.k(1, bend=22)
    m.k(6, chest=(-24, 9, 2), handL=(.13, .30, -.16), handR=(-.02, .26, -.20), shrug=4, head=(0, 5, 0), gripL=(.5, .1, .4), gripR=(.5, .1, .4))
    m.k(12, chest=(-33, 11, -4), pelvis=(-23, 6, -1), handL=(.13, .27, -.19), handR=(.00, .24, -.21), head=(-9, 6, -5), bend=28, wt=.45,
        gripL=(.8, 0, .8), gripR=(.8, 0, .8))
    m.k(18, chest=(-15, 13, 4), pelvis=(-16, 6, 1), head=(8, 8, 5), wt=.56, bend=32, shrug=6)
    m.k(23, bend=48, wt=.50, chest=(-22, 21, 0), pelvis=(-18, 9, 0), handL=(.05, .28, -.24), handR=(.01, .27, -.26), oriL=FIST_IN, oriR=FIST_IN,
        gripL=FIST, gripR=FIST, shrug=7, head=(0, 8, 0), gaze=(0, 2.0, 1.0))
    m.tremor = [(4, 25, 2.2)]
    m.k(27.5, bend=17, wt=.50, chest=(-16, -9, 0), pelvis=(-14, -1, 0), handL=(.33, .24, -.14), handR=(.35, .20, -.15),
        oriL=ori((.7, .6, .35), (-.3, .8, -.4)), oriR=ori((.7, .6, .35), (-.3, .8, -.4)), gripL=OPEN, gripR=OPEN, shrug=0, head=(0, -5, 0),
        gaze=(0, 4, 1.7), poleL=(.6, -.7, -.7), poleR=(.6, -.7, -.7))
    m.k(30, wt=.25, handL=(.32, .22, -.18), handR=(.34, .18, -.19), chest=(-17, -6, 0))
    m.step('L', 30.5, 36, .185, .30, -4)
    m.k(37, bend=39, wt=.60, com=(0, .02), chest=(-22, 14, 1), pelvis=(-16, 7, 0), handL=(.22, .30, -.30), handR=(.18, .24, -.31), head=(0, 5, 0),
        gaze=(0, 3, 1.35), gripL=(.3, .3, .2), gripR=(.3, .3, .2))
    m.k(43, wt=.27, com=(0, 0), chest=(-25, 7, 0), head=(0, 0, 0))
    m.step('L', 43, 49, .175, .15, 0, lift=.04)
    m.guard(54)
    m.heel('R', (54, 0))
    m.effect_frame = 27
    m.ev(1, 'ENCASED', 'state').ev(6, 'STRAIN_CRACK_1', 'fx').ev(16, 'STRAIN_CRACK_2', 'fx').ev(26, 'ICE_BURST', 'fx', cam_shake=.9, speed=6)
    m.ev(36, 'STUMBLE_PLANT', 'contact', bone='ball_l')
    m.planted('R', 1, 54).planted('L', 1, 30).planted('L', 36, 43).planted('L', 49, 54)
    m.fx = [dict(kind='shell', on=1, burst=26, off=44)]
    return m
