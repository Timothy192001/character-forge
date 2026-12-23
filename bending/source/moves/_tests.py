"""Small clips that use every feature of the solver once. bending/tests/test_motion.py solves and checks them."""
import numpy as np

from motion.chain import arrive, pose
from motion.clip import Clip
from motion.gait import gait
from motion.take import Take


def turn_left():
    m = Clip('T_Turn', 30, 'Quarter turn')
    m.k(6, weight=.35, sink=.05, pelvis=(0, 3, 0), chest=(14, 7, 0), look=(3, 2.6, 1.6))
    m.step('L', 5, 13, m.home('L', turn=90)).step('R', 13, 22, m.home('R', turn=90))
    m.k(14, weight=.7, sink=.06, pelvis=(50, 3, 0), chest=(56, 7, 0), look=(4, 0, 1.6))
    return m.guard(30, turn=90)


def kip():
    """Lies on the back, rolls back onto the shoulders, kicks up and lands in a squat."""
    m = Clip('T_Kip', 40, 'Kip-up', start=dict(tumble=(0, -88, 0), pelvis=(0, 0, 0), chest=(0, 2, 0), hips=(0, 0, .1), headown=1, head=(0, 6, 0),
             handL=(.34, .05, -.38), handR=(-.34, .05, -.38), legL=(.06, .06, -.88), legR=(.06, .06, -.88), flexL=35, flexR=35, elbowL=60, elbowR=60))
    m.starts, m.still = None, [True, True]
    m.free('L', None, 26, m.home('L')).free('R', None, 26, m.home('R'))
    m.lie(1, 15, out=3).air(17, 26)
    m.k(10, tumble=(0, -140, 0), chest=(0, 18, 0), hips=(0, -.30, .3), legL=(.05, .62, .25), legR=(.05, .62, .25), kneeL=10, kneeR=10,
        handL=(.24, .22, .30), handR=(-.24, .22, .30))
    m.k(17, tumble=(0, -92, 0), pelvis=(0, -14, 0), chest=(0, -20, 0), hips=(0, -.1, .55), legL=(.05, -.10, -.86), legR=(.05, -.10, -.86))
    m.k(24, tumble=(0, 0, 0), pelvis=(0, 6, 0), chest=(0, 20, 0), headown=0, legL=(.06, .20, -.70), legR=(.06, .05, -.70), hips=(0, 0, .8), look=(0, 4, 1.5))
    m.k(30, sink=.22, tumble=(0, 0, 0))
    return m.guard(40)


def scooter():
    m = Clip('T_Scooter', 31, 'Sits on a ball of air', loop=True)
    m.free('L', None, None).free('R', None, None).float(-99, 999)
    m.k(1, hips=(0, 0, .72), pelvis=(-10, 4, 0), chest=(-6, 10, 0), legL=(.16, .40, -.30), legR=(.16, .38, -.32), kneeL=62, kneeR=62)
    return m.wave('hips', (0, 0, .03), 1).wave('chest', (3, 0, 2), 1, .3)


def jump():
    m = Clip('T_Jump', 18, 'Take-off')
    m.k(8, sink=.26, chest=(-10, 24, 0), handL=(.30, -.10, -.45), handR=(-.30, -.10, -.45))
    m.air(12, None, speed=3.6).free('L', 12, None).free('R', 12, None)
    m.k(12, sink=-.05, heelL=52, heelR=52, chest=(-8, 4, 0), handL=(.30, .40, .30), handR=(-.30, .40, .30))
    m.k(18, legL=(.05, .16, -.72), legR=(.05, -.05, -.80))
    m.finishes, m.still = None, [True, False]
    return m


def slap():
    m = Clip('T_Slap', 36, 'Hand on the ground')
    m.step('L', 4, 11, (.20, .55, -10))
    m.k(12, weight=.62, sink=.40, pelvis=(-10, 24, 0), chest=(-20, 52, 0), look=(0, 3, .2))
    m.hold('R', 13, 20, (-.05, .85, .075), point=(.1, 1, 0), palm=(0, 0, -1))
    m.step('L', 22, 30, m.home('L'))
    return m.guard(36)


def run():
    m = Clip('T_Run', 21, 'Run', loop=True)
    gait(m, (0, 5.), duty=.34, wide=.06, lift=.22, strike=-6, push=58, ahead=.40)
    m.k(1, sink=.07, pelvis=(0, 10, 0), chest=(0, 16, 0), look=(0, 8, 1.5), handL=(.24, .22, -.26), handR=(-.24, .22, -.26), gripL='spear', gripR='spear')
    m.wave('pelvis', (9, 0, 3), 1, .2).wave('chest', (-13, 0, -2), 1, .2).wave('handL', (0, -.24, 0), 1, .2)
    return m.wave('handR', (0, .24, 0), 1, .2)


def run_start():
    m = Clip('T_RunStart', 24, 'From the guard into the run')
    to = arrive(m, 24, 'T_Run', 1, at=(0, 1.9))
    m.k(6, weight=.35, sink=.10, pelvis=(-10, 14, 0), chest=(-10, 24, 0))
    m.step('R', 5, 12, (-.08, .62, -6), heel=30).step('L', 12, 24, to['L'], lift=.16, heel=50)
    m.free('R', 20, None)
    return m


def fall():

    m = Clip('T_Fall', 60, 'Falls on the back')
    m.follow(Take('Death01', 6, 66, frames=57), 4, 60, 5, 0)
    m.free('L', 21, None).free('R', 23, None).lie(27, 60, into=8)
    for s in 'LR':
        m.k(24, **{'leg' + s: (.05, .45, -.70)}).k(32, **{'leg' + s: (.08, .30, -.82)}).k(46, **{'leg' + s: (.10, .05, -.89)}).k(60, **{'leg' + s: (.10, .05, -.89)})
    m.finishes = None
    return m


CLIPS = dict(T_Turn=turn_left, T_Kip=kip, T_Scooter=scooter, T_Jump=jump, T_Slap=slap, T_Run=run, T_RunStart=run_start, T_Fall=fall)
