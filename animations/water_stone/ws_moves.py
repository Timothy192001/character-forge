"""The eight Water & Stone moves. Frames are 30 fps and local to each action (first frame = 1).

Reading a key:  m.k(20, weight=.62, chest=(18, 6, 0), handL=(.10, .50, -.05))
  -> at frame 20, 62% of the weight is on the left foot, the chest is turned 18 degrees left and leans 6 degrees
     forward, and the left wrist is 10 cm left, 50 cm ahead and 5 cm below the middle of the shoulders.
Each control only moves between its own keys, so hips, chest, hands and fingers overlap instead of moving as one.
"""
import numpy as np

from ws_channels import FOOT_L, FOOT_R, Move


def water_jet():
    m = Move('W01', 'WaterJet', 43, 'Water Jet', 'Scoop, coil and send a tight stream from the lead hand',
             hero=[21, 29])
    m.k(8, weight=.02, sink=.105, pelvis=(-32, 6, 0), chest=(-38, 13, -3),
        handL=(.02, .42, -.38), handR=(-.34, .28, -.40), poseL='scoop', poseR='scoop', elbowL=30, elbowR=34,
        curlL=.30, curlR=.30, look=(0, 4, 1.35))
    m.k(14, weight=.30, sink=.110, pelvis=(-38, 5, 0), chest=(-58, 9, -3),
        handL=(-.06, .43, -.20), handR=(-.36, .31, -.20), elbowL=42, elbowR=48, poseL='lift', poseR='lift')
    m.k(20, weight=.90, sink=.085, pelvis=(2, 4, 0), look=(0, 4, 1.45), curlL=.05, spreadL=.2, heelR=16)
    m.k(21, chest=(16, 9, 2), handL=(.10, .515, -.07), handR=(-.22, .20, -.27), elbowL=30, elbowR=30,
        poseL='push', poseR='guard')
    m.k(25, weight=.94, sink=.082, chest=(20, 10, 2), handL=(.11, .525, -.05), pelvis=(5, 4, 0), curlR=.40)
    m.k(29, weight=.86, sink=.085, chest=(17, 9, 1), handL=(.11, .505, -.08), curlL=.07, heelR=13, poseL='push')
    m.k(34, weight=.36, chest=(-4, 6, 0), handL=(.17, .42, -.20), poseL='press', heelR=0, pelvis=(-10, 3, 0))
    m.event(8, 'WATER_GATHER', hand='r').event(21, 'JET_ON', hand='l').event(29, 'JET_OFF', hand='l')
    return m.guard(43)


def tidal_rush():
    m = Move('W04', 'TidalRush', 61, 'Tidal Rush', 'Circle, lunge, and throw a wave with the whole body', hero=[27, 36])
    T = .24
    m.step('L', 9, 17, (FOOT_L[0], FOOT_L[1] + T, FOOT_L[2]), lift=.075, heel=18)
    m.step('R', 40, 48, (FOOT_R[0], FOOT_R[1] + T, FOOT_R[2]), lift=.06, heel=26)
    m.k(5, weight=.30, handL=(.10, .40, -.32), handR=(-.27, .30, -.34), poseL='scoop', poseR='scoop')
    m.k(10, weight=.12, sink=.100, pelvis=(-34, 5, 0), chest=(-44, 8, -3), lean=(0, .01),
        handL=(-.03, .44, -.28), handR=(-.37, .30, -.26), elbowL=40, elbowR=46, root=(0, 0, 0, 0, 0, 0))
    m.k(17, weight=.42, sink=.135, pelvis=(-30, 7, 0), chest=(-58, 10, -2), heelR=14,
        handL=(-.05, .45, -.12), handR=(-.38, .31, -.12), elbowL=54, elbowR=58, poseL='lift', poseR='lift')
    m.k(23, weight=.66, sink=.145, pelvis=(4, 7, 0), chest=(-26, 12, 0), heelR=30)
    m.k(27, weight=.72, sink=.140, pelvis=(12, 6, 0), chest=(14, 13, 2), heelR=34,
        handL=(.16, .49, -.08), handR=(-.10, .50, -.10), elbowL=44, elbowR=44, poseL='push', poseR='push',
        curlL=.06, curlR=.06, spreadL=.6, spreadR=.6)
    m.k(36, weight=.74, sink=.130, pelvis=(17, 6, 0), chest=(34, 11, 3), heelR=36,
        handL=(.30, .42, -.10), handR=(.06, .50, -.08), elbowL=46, elbowR=48, look=(.2, 4, 1.45))
    m.k(40, weight=.86, sink=.105, pelvis=(10, 5, 0), chest=(26, 9, 2), heelR=30, curlL=.2, curlR=.2,
        handL=(.27, .38, -.22), handR=(-.02, .40, -.20), poseL='press', poseR='press')
    m.k(44, weight=.92, sink=.070, heelR=12)
    m.k(48, weight=.62, sink=.066, pelvis=(-12, 4, 0), chest=(0, 6, 0), heelR=0,
        root=(0, T, 0, 0, 0, 0))
    m.event(5, 'WATER_GATHER', hand='r').event(17, 'LUNGE_PLANT', foot='l').event(27, 'TIDE_ON')
    m.event(36, 'TIDE_CREST').event(40, 'TIDE_OFF')
    return m.guard(61, travel=T)


def ice_wall():
    m = Move('W02', 'IceWall', 49, 'Ice Wall', 'Draw water up from the ground and freeze it into a shield', hero=[22, 30])
    m.step('L', 9, 15, (.235, .150, 14), lift=.05, heel=14)
    m.step('L', 36, 43, FOOT_L, lift=.05, heel=16)
    m.k(8, weight=.10)
    m.k(10, sink=.095, pelvis=(-24, 6, 0), chest=(-37, 16, -2), look=(0, 4, 1.25),
        handL=(.13, .39, -.37), handR=(-.21, .37, -.38), elbowL=28, elbowR=28)
    m.k(12, poseL='scoop', poseR='scoop')
    m.k(15, weight=.42, sink=.130, pelvis=(-16, 7, 0), chest=(-14, 17, 0),
        handL=(.20, .42, -.37), handR=(-.21, .41, -.37), elbowL=34, elbowR=34, curlL=.18, curlR=.18)
    m.k(24, weight=.52, sink=.070, pelvis=(-8, 2, 0), chest=(-5, 1, 0), look=(0, 4, 1.5), poseL='lift', poseR='lift',
        handL=(.22, .42, -.10), handR=(-.22, .42, -.10), elbowL=46, elbowR=46)
    m.k(29, poseL='push', poseR='push', curlL=.04, curlR=.04, spreadL=.8, spreadR=.8)
    m.k(30, weight=.58, sink=.088, pelvis=(-9, 4, 0), chest=(3, 9, 0), handL=(.20, .50, -.10), handR=(-.18, .49, -.12),
        elbowL=42, elbowR=42)
    m.k(35, weight=.40, sink=.082, chest=(-6, 6, 0), handL=(.22, .46, -.13), handR=(-.18, .44, -.15))
    m.k(37, weight=.12)
    m.k(41, weight=.13, sink=.064, pelvis=(-17, 3, 0), handR=(-.17, .32, -.27), poseR='press', curlL=.2, curlR=.26)
    m.event(8, 'WATER_DRAW').event(15, 'STANCE_SET', foot='l').event(20, 'WALL_RISE').event(30, 'WALL_FREEZE')
    m.event(38, 'WALL_RELEASE')
    return m.guard(49)


def ice_spikes():
    m = Move('W03', 'IceSpikes', 46, 'Ice Spikes', 'Drop the weight, then drive a line of spikes up from the floor',
             hero=[16, 26])
    m.step('L', 9, 15, (.170, .270, 5), lift=.085, heel=10)
    m.step('L', 34, 41, FOOT_L, lift=.05, heel=16)
    m.k(8, weight=.14, sink=.050, pelvis=(-26, -2, 0), chest=(-30, -4, -1), look=(0, 4, 1.45),
        handL=(.15, .36, -.02), handR=(-.22, .28, -.04), poseL='down', poseR='down', elbowL=52, elbowR=56,
        curlL=.12, curlR=.12)
    m.k(16, weight=.56, sink=.150, pelvis=(-10, 9, 0), chest=(-12, 21, 0), look=(0, 3.2, .8),
        handL=(.19, .40, -.40), handR=(-.20, .38, -.42), poseL='press', poseR='press', elbowL=36, elbowR=36,
        spreadL=.9, spreadR=.9, curlL=.02, curlR=.02, heelR=0)
    m.k(18, weight=.57, sink=.148, handL=(.19, .40, -.41), handR=(-.20, .37, -.43), chest=(-14, 21, 0))
    m.k(26, weight=.66, sink=.095, pelvis=(4, 4, 0), chest=(17, 7, 1), look=(0, 4, 1.4), heelR=16,
        handL=(.27, .27, -.32), handR=(-.08, .52, -.11), poseL='down', poseR='lift', elbowL=30, elbowR=34,
        curlL=.35, curlR=.38)
    m.k(31, weight=.62, sink=.090, chest=(15, 7, 1), handR=(-.08, .50, -.13), heelR=12, pelvis=(2, 4, 0))
    m.k(35, weight=.18, heelR=0)
    m.k(39, weight=.16, sink=.062, pelvis=(-16, 3, 0), chest=(-8, 5, 0))
    m.event(16, 'SPIKES_ON', foot='l').event(20, 'SPIKES_TRAVEL').event(26, 'SPIKES_PEAK', hand='r')
    m.event(36, 'SPIKES_OFF')
    return m.guard(46)


def rising_column():
    m = Move('W05', 'RisingWaterColumn', 84, 'Rising Water Column', 'Ride a column of water up, hold, and settle back',
             hero=[20, 44], platform=True)
    H = 1.10
    m.k(10, weight=.44, sink=.130, pelvis=(-14, 8, 0), chest=(-10, 15, 0), look=(0, 4, 1.35),
        handL=(.20, .38, -.44), handR=(-.21, .36, -.45), poseL='scoop', poseR='scoop', elbowL=34, elbowR=34,
        curlL=.2, curlR=.2)
    m.k(12, root=(0, 0, 0, 0, 0, 0))
    m.k(18, sink=.150, chest=(-9, 12, 0))                          # knees soak up the launch
    m.k(30, weight=.50, sink=.050, pelvis=(-10, 1, 0), chest=(-6, -1, 0), look=(0, 4, 1.35),
        handL=(.40, .34, -.13), handR=(-.40, .32, -.15), poseL='lift', poseR='lift', elbowL=50, elbowR=50,
        curlL=.10, curlR=.10, spreadL=.6, spreadR=.6)
    m.k(36, root=(0, 0, H, 0, 0, 0), sink=.062)
    m.k(40, weight=.20, chest=(-14, 3, -3), pelvis=(-14, 3, -1), sink=.075, handL=(.40, .36, -.11))
    m.k(47, weight=.80, chest=(2, 4, 3), pelvis=(-8, 3, 1), handR=(-.36, .38, -.13), look=(0, 4, 1.2))
    m.k(52, root=(0, 0, H, 0, 0, 0), sink=.062, chest=(-8, 3, 0), pelvis=(-14, 2, 0), weight=.50,
        handL=(.36, .38, -.13), poseL='press', poseR='press')
    m.k(60, sink=.046, handL=(.36, .36, -.26), handR=(-.36, .34, -.28), elbowL=40, elbowR=40)
    m.k(70, root=(0, 0, 0, 0, 0, 0), weight=.50)
    m.k(71, sink=.120, chest=(-10, 11, 0), pelvis=(-15, 7, 0), handL=(.30, .36, -.36), handR=(-.31, .33, -.38),
        curlL=.12, curlR=.14, look=(0, 4, 1.45))
    m.k(84, root=(0, 0, 0, 0, 0, 0))
    m.event(10, 'WATER_GATHER').event(12, 'COLUMN_ON').event(36, 'COLUMN_TOP').event(52, 'COLUMN_FALL')
    m.event(70, 'COLUMN_OFF')
    return m.guard(84)


def break_free():
    m = Move('S05', 'BreakFree', 58, 'Break-Free', 'Strain against the ice, burst out, catch the balance', hero=[18, 27])
    m.step('R', 26, 32, (-.200, -.330, -38), lift=.05, heel=20)
    m.step('R', 44, 52, FOOT_R, lift=.05, heel=22)
    m.k(4, weight=.46, sink=.050, chest=(-17, 2, 0))
    m.k(8, weight=.50, sink=.085, pelvis=(-14, 4, 2), chest=(-10, 9, 3), nod=5,           # the ice grabs
        handL=(.16, .36, -.30), handR=(-.16, .33, -.33), poseL='clamp', poseR='clamp', elbowL=16, elbowR=16,
        curlL=.75, curlR=.75, spreadL=0, spreadR=0, look=(0, 3, 1.35))
    m.k(16, weight=.36, sink=.110, pelvis=(-17, 7, -2), chest=(-31, 17, -4), nod=8, look=(0, 2.4, 1.15),
        handL=(.15, .36, -.29), handR=(-.15, .34, -.32), curlL=.95, curlR=.95)
    m.k(23, weight=.54, sink=.145, pelvis=(-13, 11, 2), chest=(-9, 25, 3), nod=9, look=(0, 2.2, 1.10),
        handL=(.14, .36, -.27), handR=(-.14, .35, -.30), curlL=1., curlR=1., elbowL=22, elbowR=22,
        poseL='clamp', poseR='clamp')
    m.k(28, weight=.78, sink=.070, pelvis=(-12, -1, 0), chest=(-8, -7, 0), nod=-1, look=(0, 4, 1.50),   # burst
        handL=(.50, .28, -.15), handR=(-.50, .26, -.17), poseL='burst', poseR='burst', elbowL=52, elbowR=52,
        curlL=.02, curlR=.02, spreadL=1., spreadR=1.)
    m.k(33, weight=.46, sink=.098, pelvis=(-20, 3, 0), chest=(-20, 3, -1), handL=(.47, .30, -.21), handR=(-.47, .25, -.23),
        lean=(0, -.01))
    m.k(40, weight=.52, sink=.080, pelvis=(-22, 4, 0), chest=(-18, 9, 0), handL=(.30, .37, -.24), handR=(-.29, .30, -.29),
        nod=2, curlL=.18, curlR=.22, poseL='press', poseR='press', lean=(0, 0))
    m.k(45, weight=.86, sink=.070)
    m.k(49, weight=.84, sink=.062)

    def tremor(f):                                                # strain shakes, growing until the ice breaks
        a = np.clip((f - 9) / 14, 0, 1) * np.clip((26 - f) / 2, 0, 1)
        return a * np.array([1.5 * np.sin(f * 1.9), .9 * np.sin(f * 2.3 + 1), 1.0 * np.sin(f * 1.6 + 2)])
    m.add('chest', tremor)
    m.event(5, 'ICE_LOCK').event(16, 'ICE_CRACK').event(26, 'ICE_BURST').event(32, 'CATCH_STEP', foot='r')
    return m.guard(58)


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


def library(mirrors=True):
    out = [water_jet(), tidal_rush(), ice_wall(), ice_spikes(), rising_column(), break_free(), stone_ride(), dodge()]
    return out + ([out[-1].mirror()] if mirrors else [])
