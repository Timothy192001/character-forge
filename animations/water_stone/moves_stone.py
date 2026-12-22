"""Stone Ride and Dodge. 30 fps, frames local to each action (first frame = 1).

Reading a key:  m.k(20, weight=.62, chest=(18, 6, 0), handL=(.10, .50, -.05))
  -> at frame 20, 62% of the weight is on the left foot, the chest is turned 18 degrees left and leans 6 degrees
     forward, and the left wrist is 10 cm left, 50 cm ahead and 5 cm below the middle of the shoulders.
Each control only moves between its own keys, so hips, chest, hands and fingers overlap instead of moving as one.
"""
import numpy as np

from ws_channels import FOOT_L, FOOT_R, Move


def stone_ride():
    m = Move('S03', 'StoneRide', 73, 'Stone Ride', 'Stamp a slab loose, surf it forward, brake and step down',
             hero=[13, 38], platform=True)
    Z, D = .22, 2.1
    # travel: speed up, cruise, brake, with the acceleration itself eased so the rider can lean into it
    t = np.arange(1, 74)
    a = np.interp(t, [14, 20, 27, 33, 40, 46, 53, 59], [0, 1, 1, 0, 0, -1, -1, 0])
    y = np.cumsum(np.cumsum(a))
    y *= D / y[-1]
    m.add('root', lambda f: np.array([0, np.interp(f, t, y), 0, 0, 0, 0]))
    m.step('L', 6, 13, (.190, .330, -20), lift=.13, heel=6)        # stamp, into a wider side-on stance
    m.step('L', 57, 64, FOOT_L, lift=.05, heel=16)
    m.k(6, weight=.14, sink=.060, pelvis=(-28, 1, 0), chest=(-26, 2, 0), root=(0, 0, 0, 0, 0, 0))
    m.k(9, weight=.08, sink=.055, handL=(.24, .36, -.12), handR=(-.24, .26, -.18), look=(0, 5, 1.3))
    m.k(14, heelR=0, weight=.56, sink=.165, pelvis=(-34, 7, 0), chest=(-30, 14, 0), poseL='down', poseR='down', curlL=.15, curlR=.15,
        handL=(.24, .40, -.32), handR=(-.27, .30, -.34), elbowL=36, elbowR=38, root=(0, 0, 0, 0, 0, 0))
    m.k(22, sink=.200, heelR=9)
    m.k(26, weight=.52, sink=.195, heelR=8, pelvis=(-44, 9, 0), chest=(-40, 9, -2), look=(0, 5, 1.4),
        handL=(.42, .32, -.20), handR=(-.42, .27, -.20), poseL='balance', poseR='balance', elbowL=46, elbowR=48,
        root=(0, 0, Z * .8, 0, -1, 2))
    m.k(35, weight=.46, sink=.205, heelR=6, chest=(-56, 17, -5), pelvis=(-44, 10, -2), root=(-.06, 0, Z, 0, 0, -4),
        handL=(.43, .30, -.12), handR=(-.40, .28, -.30))
    m.k(44, weight=.56, sink=.190, chest=(-29, 16, 5), pelvis=(-42, 9, 2), root=(.03, 0, Z, 0, 0, 3),
        handL=(.42, .32, -.30), handR=(-.43, .28, -.13))
    m.k(50, weight=.50, sink=.200, heelR=4, chest=(-42, 10, 0), pelvis=(-42, 5, 0), root=(.01, 0, Z, 0, 0, 1),
        handL=(.38, .38, -.22), handR=(-.40, .27, -.22))
    m.k(55, heelR=0, weight=.40, sink=.130, pelvis=(-34, 5, 0), chest=(-32, 8, 0))
    m.k(60, root=(0, 0, 0, 0, 0, 0), weight=0., sink=.085, handL=(.28, .38, -.24), handR=(-.27, .28, -.27),
        poseL='press', poseR='press', elbowL=32, elbowR=34)
    m.k(65, weight=.30, sink=.064, pelvis=(-24, 4, 0), chest=(-20, 6, 0))
    m.k(73, root=(0, 0, 0, 0, 0, 0))
    m.event(13, 'STOMP', foot='l').event(14, 'SLAB_BREAK').event(20, 'SLAB_GO').event(46, 'SLAB_BRAKE')
    m.event(60, 'SLAB_DOWN')
    return m.guard(73)


def dodge():
    m = Move('S04', 'Dodge', 31, 'Dodge', 'Turn the torso side-on, slip off the line, unwind to guard', hero=[15, 17])
    S = -.34                                                      # ends on guard, one short step off the line
    m.step('R', 3, 10, (FOOT_R[0] + S, FOOT_R[1], -56), lift=.045, heel=16)
    m.step('L', 17, 26, (FOOT_L[0] + S, FOOT_L[1], FOOT_L[2]), lift=.04, heel=9)
    m.pivot('L', 4, 13, -18).pivot('R', 19, 29, FOOT_R[2])
    m.k(2, weight=1.18).k(3, sink=.070, pelvis=(-14, 4, 0), chest=(-8, 7, 1), root=(0, 0, 0, 0, 0, 0))
    m.k(11, weight=1.12, sink=.125, heelL=8)                      # driving off the left foot
    m.k(16, weight=.10, sink=.145, pelvis=(-56, 12, 0), chest=(-90, 34, -6), heelL=5,
        handL=(.06, .34, -.17), handR=(-.24, .26, -.17), poseL='push', poseR='guard', elbowL=26, elbowR=26,
        curlL=.12, curlR=.35)
    m.k(19, weight=0., sink=.125, pelvis=(-47, 9, 0), chest=(-78, 27, -5))
    m.k(26, weight=.80, pelvis=(-17, 4, 0), sink=.066, heelL=0, chest=(-8, 7, 0), handL=(.18, .41, -.16),
        handR=(-.16, .28, -.24), root=(S, 0, 0, 0, 0, 0))
    m.event(3, 'DODGE_START').event(15, 'EVADE_ON').event(17, 'DODGE_APEX').event(19, 'EVADE_OFF')
    m.event(27, 'RECOVERED')
    return m.guard(31, side=S)
