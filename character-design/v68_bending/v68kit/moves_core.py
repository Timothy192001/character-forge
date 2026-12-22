"""Earth and core moves: Slab Shot, Earth Block, Mountain Spikes.

How to read a key is explained at the top of moves.py."""
from .moves import Move, PALM_UP, PALM_DOWN, PALM_THRUST, FIST_IN, FIST_DOWN, FIST_UP, FIST_CHAMBER, FIST


def e03():
    m = Move('E03_SlabShot', 'Slab Shot', 37, 'earth')
    m.k(4, bend=34, wt=.42, pelvis=(-24, 7, 0), chest=(-32, 12, -2), handR=(.12, .20, -.42), gaze=(0, 1.8, .8),
        handL=(.18, .31, -.22), gripR=(.5, .1, .4))
    m.k(9, bend=23, wt=.36, pelvis=(-28, 3, 0), chest=(-37, 3, -2), handR=(.12, .32, -.19), oriR=PALM_UP, gaze=(0, 2.0, 1.3), shrug=2,
        gripR=(.1, .5, .1))
    m.k(13, bend=34, wt=.28, pelvis=(-37, 5, 0), chest=(-56, 6, -3), handR=(.17, .06, -.16), handL=(.24, .34, -.09),
        gaze=(0, 4, 1.45), poleR=(.7, -.7, -.6))
    m.step('L', 11.5, 17, .18, .38, -4, lift=.045)
    m.k(15, oriR=PALM_THRUST).k(16.5, wt=.46, pelvis=(-20, 6, 0), chest=(-44, 7, -1), handR=(.17, .13, -.17))
    m.k(19.5, bend=39, wt=.64, com=(0, .04), pelvis=(6, 6, 0), chest=(20, 9, 2), handR=(.02, .52, -.06), oriR=PALM_THRUST,
        gripR=(.02, .5, 0), handL=(.13, .16, -.26), oriL=FIST_CHAMBER, gripL=(.7, 0, .6), poleL=(.5, -.6, -.8), poleR=(.7, -.2, -.8))
    m.heel('R', (12, 0), (19.5, 24, -14), (24, 22, -14), (31, 0, -34))
    m.k(23, handR=(.02, .46, -.07), chest=(19, 8, 2), wt=.62, com=(0, .03))
    m.k(26, wt=.26, com=(0, 0), chest=(4, 6, 1), pelvis=(-4, 5, 0), handR=(.02, .36, -.13), handL=(.14, .24, -.22))
    m.step('L', 26, 32, .175, .15, 0, lift=.04)
    m.guard(37)
    m.effect_frame = 20
    m.ev(6, 'SLAB_RISE', 'fx', bone='hand_r', target=(0, 1.15, 0)).ev(17, 'STEP_L_PLANT', 'contact', bone='ball_l')
    m.ev(20, 'SLAB_LAUNCH', 'fx', bone='hand_r', direction=(0, 1, .03), speed=13, cam_shake=.5)
    m.planted('R', 1, 37).planted('L', 1, 11).planted('L', 17, 26).planted('L', 32, 37)
    m.fx = [dict(kind='slab', at=(0, 1.15, 0), on=5, hit=20, off=33)]
    return m


def s01():
    m = Move('S01_EarthBlock', 'Earth Block', 43, 'earth')
    m.k(7, bend=39, wt=.44, pelvis=(-24, 6, 0), chest=(-30, 11, -2), handL=(.05, .28, -.37), handR=(.05, .27, -.37), oriL=FIST_DOWN,
        oriR=FIST_DOWN, gripL=(.6, .1, .5), gripR=(.6, .1, .5), gaze=(0, 2.6, 1.2), shrug=-2)
    m.k(14, bend=32, wt=.50, pelvis=(-17, 3, 0), chest=(-18, 3, 0), handL=(.09, .32, .00), handR=(.05, .27, -.04), oriL=FIST_UP,
        oriR=FIST_UP, gripL=FIST, gripR=FIST, shrug=4, gaze=(0, 4, 1.6))
    m.hold(14, 20, 'handL', 'handR', 'chest', 'wt')
    m.k(20, bend=34, com=(0, .015), pelvis=(-18, 4, 0))
    m.k(23, bend=43, wt=.36, com=(0, -.01), pelvis=(-20, 1, 0), chest=(-23, -1, 0), handL=(.09, .28, -.02), handR=(.05, .23, -.06),
        head=(0, 7, 0))
    m.k(29, bend=31, wt=.58, com=(0, .03), pelvis=(-12, 5, 0), chest=(-13, 9, 0), handL=(.10, .41, -.05), handR=(.06, .38, -.08),
        oriL=PALM_THRUST, oriR=PALM_THRUST, gripL=(.05, .5, .05), gripR=(.05, .5, .05), head=(0, 0, 0))
    m.k(32, handL=(.11, .39, -.06), handR=(.05, .36, -.09))
    m.guard(43)
    m.heel('L', (1, 0), (43, 0)).heel('R', (1, 0), (43, 0))
    m.effect_frame = 14
    m.ev(12, 'BLOCK_ON', 'fx', target=(0, .95, 0), size=(.95, .3, 1.25)).ev(22, 'IMPACT', 'hit', cam_shake=.8)
    m.ev(30, 'BLOCK_PUSH', 'fx', direction=(0, 1, 0), speed=3).ev(36, 'BLOCK_OFF', 'fx')
    m.planted('L', 1, 43).planted('R', 1, 43)
    m.fx = [dict(kind='block', at=(0, .95, 0), on=11, off=36)]
    return m


def s02():
    m = Move('S02_MountainSpikes', 'Mountain Spikes', 50, 'earth')
    m.k(3, wt=.27)
    m.step('L', 3, 8.5, .30, .10, 18, lift=.07)
    m.k(8, bend=24, pelvis=(-10, 2, 0), chest=(-11, -2, 0), handL=(.17, .30, .00), handR=(.17, .28, -.02), oriL=FIST_IN, oriR=FIST_IN,
        gripL=FIST, gripR=FIST, shrug=5, poleL=(.9, -.3, -.6), poleR=(.9, -.3, -.6), gaze=(0, 3, 1.5))
    m.k(9, wt=.74)
    m.step('R', 8.5, 15, -.30, -.10, -26, lift=.055)
    m.k(13, handL=(.18, .30, .01), handR=(.18, .29, .00), bend=25)
    m.k(18, bend=48, wt=.50, com=(0, .01), pelvis=(-5, 9, 0), chest=(-5, 16, 0), handL=(.17, .27, -.43), handR=(.17, .27, -.43),
        oriL=PALM_DOWN, oriR=PALM_DOWN, gripL=(.05, .8, 0), gripR=(.05, .8, 0), shrug=-4, gaze=(0, 2.6, .9), knee=2.4)
    m.k(22, bend=48, chest=(-5, 14, 0), handL=(.18, .28, -.41), handR=(.18, .28, -.41), gaze=(0, 3.2, 1.1))
    m.k(29, bend=48, chest=(-7, 9, 0), pelvis=(-6, 7, 0), handL=(.17, .33, -.24), handR=(.17, .32, -.25), oriL=PALM_UP, oriR=PALM_UP,
        gripL=(.4, .3, .2), gripR=(.4, .3, .2), shrug=0, gaze=(0, 4, 1.3))
    m.hold(29, 34, 'bend', 'chest', 'handL', 'handR')
    m.k(35, wt=.50, knee=1.6)
    m.k(38, wt=.26, com=(0, 0), bend=36, handL=(.17, .31, -.25), handR=(.12, .29, -.27))
    m.step('L', 38, 42.5, .175, .15, 0)
    m.k(43, wt=.74, bend=26)
    m.step('R', 42.5, 48.5, -.175, -.15, -34, lift=.045)
    m.guard(50)
    m.effect_frame = 18
    m.ev(14, 'STANCE_SET', 'contact').ev(18, 'SPIKES_ON', 'fx', target=(0, 1.6, 0), rows=3, rise_frames=4, cam_shake=.9)
    m.ev(29, 'SPIKES_SECOND_WAVE', 'fx', target=(0, 2.6, 0), rows=2).ev(40, 'SPIKES_OFF', 'fx')
    m.planted('L', 1, 3).planted('L', 9, 38).planted('L', 43, 50).planted('R', 1, 9).planted('R', 15, 42).planted('R', 49, 50)
    m.fx = [dict(kind='spikes', at=(0, 1.35, 0), on=18, wave2=29, off=42, mat='rock')]
    return m
