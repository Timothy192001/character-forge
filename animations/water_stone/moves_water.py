"""Water moves, Rising Water Column and Break-Free. 30 fps, frames local to each action (first frame = 1).

Reading a key:  m.k(20, weight=.62, chest=(18, 6, 0), handL=(.10, .50, -.05))
  -> at frame 20, 62% of the weight is on the left foot, the chest is turned 18 degrees left and leans 6 degrees
     forward, and the left wrist is 10 cm left, 50 cm ahead and 5 cm below the middle of the shoulders.
Each control only moves between its own keys, so hips, chest, hands and fingers overlap instead of moving as one.
"""
import numpy as np

from ws_channels import FOOT_L, FOOT_R, Move


def water_jet():
    m = Move('W01', 'WaterJet', 43, 'Water Jet', 'Scoop, coil around a ball of water, and whip a jet from the lead hand',
             hero=[14, 23]).flow()
    m.pivot('R', 15, 21, -10).pivot('R', 30, 38, FOOT_R[2])         # the rear heel swings out behind the hips
    # gather: both palms sweep out, down and under towards the rear side
    m.k(5, sink=.055, handL=(.41, .37, -.27), handR=(-.31, .30, -.31), elbowL=34, elbowR=44)
    m.k(8, weight=.02, lean=(-.030, -.01), sink=.110, pelvis=(-34, 7, -2), chest=(-46, 21, -5), look=(-.5, 2.4, 1.15),
        nod=3, handL=(.215, .33, -.40), handR=(-.36, .25, -.42), elbowL=44, elbowR=44, gripL='scoop', gripR='scoop',
        poseL=((-.40, .88, -.20), (-.20, .20, 1.)), poseR=((-.05, .88, -.42), (-.45, .30, .85)))
    # coil away from the target: the rear hand rolls over the ball, the lead hand cradles it from below
    m.k(11.5, handL=(.13, .385, -.345), handR=(-.42, .32, -.12), elbowL=57, elbowR=66,
        poseR=((-.25, .80, .55), (-.90, .15, -.20)))
    m.k(14, weight=.05, lean=(-.030, -.01), sink=.165, pelvis=(-47, 5, -5), chest=(-76, 8, -13), nod=1,
        handL=(.08, .39, -.295), handR=(-.21, .40, .07), elbowL=66, elbowR=76, gripL='ball', gripR='ball',
        poseL=((-.62, .78, .02), (-.10, .05, 1.)), poseR=((-.62, .74, .22), (-.05, .25, -.97)))
    # whip: rear leg, hips, chest, elbow, wrist. The back of the lead hand leads, then it turns over and opens;
    # the rear hand is pulled down past the hip as a counterweight
    m.k(16.6, poseL=((-.74, .66, -.10), (-.55, -.45, .70)), gripL='soft')
    m.k(17, pelvis=(-20, 6, -1), handR=(-.33, .31, -.12), poseR=((-.30, .92, .25), (-.10, .25, -.96)))
    m.k(17.4, chest=(-52, 12, -5), handL=(.055, .37, -.175), elbowL=62)
    m.k(18.6, poseL=((-.38, .92, .10), (-.92, -.36, .10)))
    m.k(18.9, handL=(.07, .43, -.08))
    m.k(20, weight=.98, lean=(.02, .06), sink=.112, pelvis=(2, 7, 1), heelR=22, look=(0, 4, 1.5))
    m.k(20.2, chest=(-7, 17, -1), handL=(.15, .515, .01), handR=(-.40, .04, -.35), elbowL=28, elbowR=38,
        poseL=((.0, .84, .54), (-.62, .42, -.66)), poseR=((-.10, 1., -.10), (-.35, -.05, -.94)), gripL='splay', gripR='soft')
    m.k(25, weight=1., lean=(.02, .06), sink=.120, pelvis=(7, 7, 1), chest=(8, 19, -3), heelR=28, handL=(.18, .535, .06),
        handR=(-.41, -.01, -.34), gripL='water', poseL=((.08, .86, .50), (-.36, .50, -.79)))
    m.k(29, weight=.94, lean=(.01, .03), sink=.108, pelvis=(6, 5, 1), chest=(12, 16, -2), heelR=24, handL=(.20, .515, .05),
        handR=(-.41, .00, -.35), gripL='water')
    # let go: the wrist drops, both hands circle back up to guard and settle
    m.k(32, weight=.50, lean=(0, 0), sink=.074, pelvis=(-3, 3, 0), chest=(0, 11, 0), heelR=8, handL=(.29, .46, -.15),
        handR=(-.39, .12, -.36), elbowL=30, elbowR=40, poseL=((.05, .95, -.30), (-.25, -.30, -.92)), gripL='soft')
    m.k(35.5, sink=.036, pelvis=(-13, 2, 0), chest=(-15, 8, 0), heelR=0, handL=(.39, .40, -.20), handR=(-.29, .28, -.30),
        poseL=((.10, .92, .30), (-.50, .15, -.86)), poseR=((-.05, .88, .35), (-.60, .10, -.78)), gripR='soft')
    m.k(39, sink=.016, pelvis=(-19, 1.7, 0), chest=(-26, 6.4, 0), handL=(.412, .366, -.115), handR=(-.200, .325, -.195))
    m.add('handL', lambda f: .003 * np.clip(min(f - 21, 30 - f) / 2, 0, 1) * np.array(     # the jet pushes back
        [np.sin(f * 1.7), 1.3 * np.sin(f * 2.1 + 1), np.sin(f * 1.4 + 2)]))
    m.event(8, 'WATER_GATHER').event(21, 'JET_ON', hand='l', cue='reach', strike=15)
    m.event(29, 'JET_OFF', hand='l')
    return m.guard(43)


def tidal_rush():
    m = Move('W04', 'TidalRush', 61, 'Tidal Rush', 'Circle, lunge, and throw a wave with the whole body', hero=[17, 28]).flow()
    T = .34
    m.step('L', 10, 17, (FOOT_L[0], FOOT_L[1] + T, 4), lift=.085, heel=16)
    m.pivot('L', 44, 52, FOOT_L[2])
    m.pivot('R', 18, 26, -12)                                     # the rear heel swings out and the leg drives
    m.step('R', 40, 48, (FOOT_R[0], FOOT_R[1] + T, FOOT_R[2]), lift=.055, heel=8)
    m.k(1, root=(0, 0, 0, 0, 0, 0)).k(9, root=(0, 0, 0, 0, 0, 0))
    # gather: both hands swing down across the body to the rear side, like filling a bucket
    m.k(5, handL=(.29, .365, -.33), handR=(-.30, .27, -.35), poseL=((-.30, .85, -.42), (-.45, .20, .85)),
        poseR=((.05, .85, -.50), (.10, .35, .92)), gripL='scoop', gripR='scoop', elbowL=30, elbowR=26)
    m.k(3, weight=.95).k(5, weight=.80).k(8, weight=.0)            # push off the lead foot to free it
    m.k(10, weight=.0, sink=.120, pelvis=(-38, 7, -3), chest=(-55, 17, -6), look=(-.4, 3.0, 1.25), nod=2,
        handL=(.115, .405, -.275), handR=(-.42, .20, -.34), poseL=((-.55, .78, -.28), (-.55, .10, .82)),
        poseR=((.40, .80, -.42), (-.20, .55, .80)), elbowL=44, elbowR=44)
    # up and round behind the rear shoulder while the lead foot reaches out
    m.k(14, handL=(-.005, .435, -.075), handR=(-.52, .08, -.12), elbowL=52, elbowR=56,
        poseL=((-.70, .62, .35), (-.50, -.10, .86)), poseR=((.75, .60, .20), (-.40, .60, .65)), gripL='water', gripR='water')
    m.k(17.2, weight=.30, sink=.168, pelvis=(-44, 6, -3), chest=(-76, 7, -8), nod=0, look=(0, 4, 1.45), heelR=6,
        handL=(-.03, .43, .115), handR=(-.49, .12, .07), elbowL=45, elbowR=62,
        poseL=((-.42, .50, .76), (-.80, .20, .56)), poseR=((.55, .50, .66), (-.40, .86, -.30)))
    # throw: hips, chest, arms, and the wrists last
    m.k(21, pelvis=(-14, 8, -1), heelR=22)
    m.k(22.4, chest=(-42, 14, -4))
    m.k(23, weight=.78, sink=.192, handL=(.02, .47, .10), handR=(-.42, .30, .08), elbowL=42, elbowR=54)
    m.k(24, pelvis=(8, 9, 1), poseL=((-.28, .66, .70), (-.76, .46, -.46)), poseR=((.38, .68, .63), (-.46, .74, -.50)))
    m.k(25.8, chest=(6, 19, 1))
    m.k(27, weight=.92, sink=.188, heelR=34, handL=(.17, .51, .09), handR=(-.14, .49, .10), elbowL=44, elbowR=46)
    m.k(27.3, poseL=((.10, .90, .42), (-.35, .40, -.85)), poseR=((-.22, .92, .32), (-.45, .40, -.80)),
        gripL='splay', gripR='splay')
    # the wave runs on: both hands travel on to the left at shoulder height
    m.k(32, pelvis=(20, 8, 2), chest=(34, 15, 5), handL=(.31, .46, .065), handR=(-.06, .47, .105), gripL='water', gripR='water')
    m.k(36, weight=.96, sink=.172, pelvis=(22, 6, 2), chest=(47, 11, 6), heelR=42, look=(.5, 4, 1.45), nod=0,
        handL=(.39, .38, .05), handR=(0, .44, .04), elbowL=50, elbowR=54,
        poseL=((.45, .85, .25), (-.10, .35, -.93)), poseR=((-.38, .92, .12), (-.50, .25, -.82)))
    # calm it: hands sink one after the other, the rear foot steps in, and the circle closes into guard
    m.k(40, weight=1., sink=.160, heelR=56, handL=(.42, .30, -.16), poseL=((.25, .95, -.18), (-.20, -.05, -.98)), gripL='soft')
    m.k(42, pelvis=(12, 5, 1), chest=(27, 11, 3), handR=(-.06, .42, -.12), poseR=((-.25, .96, -.12), (-.30, .05, -.95)),
        gripR='soft', elbowL=36, elbowR=42)
    m.k(48, weight=.80, sink=.088, pelvis=(-8, 4, 0), chest=(-4, 9, 0), heelR=0, root=(0, T, 0, 0, 0, 0), look=(0, 4 + T, 1.55),
        handL=(.41, .31, -.32), handR=(-.20, .36, -.26), poseL=((.05, .95, .20), (-.35, .15, -.92)),
        poseR=((-.10, .95, .20), (-.45, .15, -.88)))
    m.k(55, sink=.035, pelvis=(-18, 2, 0), chest=(-22, 7, 0), handL=(.415, .35, -.18), handR=(-.21, .33, -.21))
    m.event(5, 'WATER_GATHER', hand='r').event(17, 'LUNGE_PLANT', foot='l', cue='plant')
    m.event(27, 'TIDE_ON', hand='r', cue='reach', strike=18).event(36, 'TIDE_CREST').event(40, 'TIDE_OFF')
    return m.guard(61, travel=T)


def ice_wall():
    m = Move('W02', 'IceWall', 49, 'Ice Wall', 'Draw water up from the ground and freeze it into a shield', hero=[22, 31]).flow()
    m.step('L', 9, 15, (.275, .165, 16), lift=.05, heel=14)
    m.step('L', 36, 42, FOOT_L, lift=.05, heel=16)
    # reach down: hands swing out and dig in low, the lead foot steps wide
    m.k(3, weight=.97).k(6, weight=.88).k(8, weight=0)
    m.k(4.5, handL=(.42, .33, -.24), handR=(-.32, .28, -.30), elbowL=36, elbowR=40, gripL='soft', gripR='soft')
    m.k(9, sink=.105, pelvis=(-26, 10, 0), chest=(-34, 23, -2), look=(0, 3.2, 1.0), nod=3,
        handL=(.30, .34, -.37), handR=(-.32, .30, -.38), elbowL=34, elbowR=38, gripL='scoop', gripR='scoop',
        poseL=((-.12, .80, -.58), (-.25, .50, .83)), poseR=((-.02, .80, -.60), (-.20, .52, .83)))
    m.k(15.5, weight=.30, sink=.182, pelvis=(-15, 12, 0), chest=(-20, 26, 0),
        handL=(.26, .40, -.35), handR=(-.24, .39, -.37), elbowL=38, elbowR=38,
        poseL=((-.20, .90, -.38), (-.10, .35, .93)), poseR=((-.20, .90, -.40), (-.10, .37, .92)))
    # heave: the legs drive, the back follows, the wrists lead and the fingers trail
    m.k(20, weight=.52, sink=.112, pelvis=(-15, 5, 0), chest=(-22, 11, 0), look=(0, 4, 1.45), nod=0,
        handL=(.32, .40, -.17), handR=(-.31, .38, -.23), elbowL=44, elbowR=46, gripL='water', gripR='water',
        poseL=((-.05, .90, -.42), (-.12, .42, .90)), poseR=((-.05, .90, -.44), (-.12, .43, .89)))
    # over the top: the palms roll inwards and the chest winds up behind them
    m.k(24, weight=.30, sink=.060, pelvis=(-27, 0, -1), chest=(-46, -3, -5),
        handL=(.36, .31, .00), handR=(-.36, .20, -.07), elbowL=36, elbowR=44,
        poseL=((-.18, .97, .18), (-.86, -.20, .46)), poseR=((-.05, .97, .25), (-.90, -.10, .42)))
    # freeze: hips, chest, palms, and the fingers snap up last and stay rigid
    m.k(26.2, poseL=((-.12, .98, .08), (-.55, .02, -.83)), poseR=((-.05, .97, .20), (-.62, .15, -.77)))
    m.k(26.7, pelvis=(-3, 6, 0))
    m.k(27.9, chest=(4, 12, 1))
    m.k(28.6, handL=(.25, .52, .05), handR=(-.20, .53, -.07), elbowL=34, elbowR=38)
    m.k(28.7, gripL='splay', gripR='splay',
        poseL=((.16, .52, .84), (.05, .85, -.52)), poseR=((.24, .58, .78), (.02, .81, -.58)))
    m.stop(28.6, 'handL', 'handR').stop(28.7, 'poseL', 'poseR')
    m.k(30.5, weight=.62, sink=.126)
    m.k(33, weight=.90, handL=(.26, .505, .045), handR=(-.21, .515, -.075))
    m.k(34.6, sink=.112, pelvis=(-4, 5, 0), chest=(1, 10, 1), weight=.60, gripL='splay', gripR='splay',
        poseL=((.17, .58, .80), (.03, .81, -.58)), poseR=((.24, .63, .74), (.0, .77, -.64)))
    # let it go: one hand after the other sinks, and the lead foot comes home
    m.k(36, weight=.0)
    m.k(38, handL=(.33, .43, -.14), poseL=((.05, .95, -.10), (-.30, .0, -.95)), gripL='soft', elbowL=34)
    m.k(40, sink=.058, pelvis=(-15, 3, 0), chest=(-13, 8, 0), handR=(-.24, .37, -.25), elbowR=36)
    m.k(41, poseR=((-.05, .97, .05), (-.40, .05, -.91)), gripR='soft')
    m.k(43, sink=.032, handL=(.41, .35, -.20), poseL=((.12, .85, .50), (-.62, .33, -.70)))
    m.k(42, weight=.0).k(43.6, weight=.95).k(46, weight=.80)       # and catches the body as it drifts back
    m.add('handL', lambda f: .0025 * np.clip(min(f - 30, 37 - f) / 2, 0, 1) * np.array(     # the wall pushes back
        [np.sin(f * 2.1), 1.4 * np.sin(f * 1.7 + 1), np.sin(f * 1.9 + 2)]))
    m.add('handR', lambda f: .0025 * np.clip(min(f - 30, 39 - f) / 2, 0, 1) * np.array(
        [np.sin(f * 1.8 + 1), 1.4 * np.sin(f * 2.2), np.sin(f * 1.6 + 3)]))
    m.event(8, 'WATER_DRAW').event(15, 'STANCE_SET', foot='l', cue='plant').event(20, 'WALL_RISE')
    m.event(30, 'WALL_FREEZE', cue='stop', strike=25).event(38, 'WALL_RELEASE')
    return m.guard(49)


def ice_spikes():
    m = Move('W03', 'IceSpikes', 46, 'Ice Spikes', 'Drop the weight, then rip a line of spikes up from the floor',
             hero=[11, 27]).flow()
    m.step('L', 8, 16, (.180, .290, 6), lift=.150, heel=14)
    m.step('L', 33, 39, FOOT_L, lift=.05, heel=16)
    # rise: the knee comes up, the arms open like wings and the chest arches; the weight is already starting to drop
    m.k(3, weight=.95).k(5.5, weight=.85).k(7, weight=0)
    m.k(4, handL=(.46, .31, -.21), handR=(-.31, .27, -.28), elbowL=36, elbowR=40, gripL='water', gripR='water',
        poseL=((.30, .90, -.10), (-.25, .10, -.96)), poseR=((.25, .92, -.15), (-.25, .10, -.96)))
    m.k(7.3, handL=(.59, .19, -.12), handR=(-.54, .13, -.13), elbowL=34, elbowR=38,
        poseL=((.70, .62, -.30), (-.05, -.20, -.97)), poseR=((.75, .55, -.30), (-.05, -.20, -.97)))
    m.k(8, sink=.018)
    m.k(9.8, pelvis=(-28, -4, 0), look=(0, 4, 1.45)).k(10.3, chest=(-36, -9, -3))
    m.k(10.6, handL=(.59, .11, .05), handR=(-.57, .06, .07), elbowL=42, elbowR=46, gripL='balance', gripR='balance',
        poseL=((.75, .50, .30), (.15, .40, -.90)), poseR=((.80, .45, .30), (.15, .40, -.90)))
    # drop: the foot stamps, the back folds, both palms slap down at the floor
    m.k(13.3, handL=(.45, .31, -.05), handR=(-.43, .28, -.05), pelvis=(-14, 9, 0),
        poseL=((.20, .75, .62), (.05, .64, -.77)), poseR=((.22, .75, .62), (.05, .64, -.77)))
    m.k(15, chest=(-13, 24, 0))
    m.k(16, look=(0, 3.0, .75), handL=(.27, .37, -.33), handR=(-.27, .36, -.34), elbowL=36, elbowR=38,
        gripL='splay', gripR='splay', poseL=((.12, .97, .14), (.0, .14, -.99)), poseR=((.14, .97, .14), (.0, .14, -.99)))
    m.k(18.7, weight=.50, sink=.150, chest=(-20, 27, 0), handL=(.27, .36, -.36), handR=(-.29, .34, -.36))
    # rip: hips, chest, and the rear hand drags the ice up by the wrist while the lead fist hauls back to the hip
    m.k(21, chest=(-31, 23, -3))
    m.k(20.6, sink=.160, pelvis=(-24, 11, 0), handR=(-.31, .33, -.36), handL=(.28, .39, -.35),
        poseR=((.0, .97, -.12), (.0, -.12, -1.)), poseL=((-.05, .97, -.10), (-.30, -.10, -.95)), gripL='claw', gripR='claw')
    m.k(22.6, handR=(-.28, .42, -.24), handL=(.34, .30, -.34), poseR=((-.02, .92, -.38), (-.05, -.38, -.92)),
        poseL=((-.15, .95, .05), (-.80, .05, -.55)), gripL='strain', elbowL=30, elbowR=46)
    m.k(23.4, pelvis=(0, 5, 1))
    m.k(24.8, chest=(17, 8, 2), gripL='fist')
    m.k(25.7, handR=(-.16, .53, .01), handL=(.41, .05, -.31), elbowR=42, elbowL=26)
    m.k(26, weight=.80, sink=.090, look=(0, 4, 1.45), heelR=20, gripR='splay',
        poseR=((.04, .58, .81), (-.02, .81, -.58)), poseL=((-.10, .92, -.35), (-.93, .0, .20)))
    # hold it up there, shaking with the effort
    m.k(30.5, weight=.92, sink=.100, pelvis=(10, 4, 1), chest=(24, 8, 3), handR=(-.18, .52, .00), handL=(.42, .04, -.30),
        gripR='claw', gripL='fist', heelR=16, poseR=((.04, .66, .75), (-.05, .75, -.66)))
    m.k(32.7, weight=.0, heelR=0)
    # let go: the hand falls open, the foot comes home
    m.k(36, sink=.070, pelvis=(-10, 3, 0), chest=(-2, 9, 0), handR=(-.18, .43, -.18), handL=(.43, .22, -.32),
        poseR=((.0, .97, -.05), (-.35, .0, -.94)), poseL=((.0, .97, .05), (-.65, .10, -.75)), gripR='soft', gripL='soft')
    m.k(39, weight=0).k(40.5, weight=.95).k(43, weight=.80)
    m.k(41, sink=.034, pelvis=(-18, 2, 0), chest=(-20, 7, 0), handR=(-.20, .34, -.23), handL=(.42, .33, -.17),
        poseR=((-.04, .80, .58), (-.80, .15, -.55)), poseL=((.12, .75, .65), (-.75, .45, -.45)))
    for h, ph in (('handR', 0.), ('handL', 1.7)):
        m.add(h, lambda f, ph=ph: .003 * np.clip(min(f - 25, 33 - f) / 2, 0, 1) * np.array(
            [np.sin(f * 2.0 + ph), 1.3 * np.sin(f * 1.7 + 1 + ph), 1.4 * np.sin(f * 2.3 + 2 + ph)]))
    m.event(16, 'SPIKES_ON', foot='l', cue='plant', strike=11).event(20, 'SPIKES_TRAVEL')
    m.event(26, 'SPIKES_PEAK', hand='r', cue='reach', strike=20).event(36, 'SPIKES_OFF')
    return m.guard(46)


def column_height(top, up, rest, down, N):
    """Height of the water column on each frame: it bursts up and floats to a stop, breathes, then drops and brakes.

    up, down: (first frame, frames speeding up, frames slowing down). The push is built from accelerations, so the
    rider never weighs less than nothing: his feet stay on the water by physics, not by glue.
    """
    n = 16                                                        # steps per frame
    t = np.arange((N - 1) * n + 1) / n + 1
    z = np.zeros_like(t)
    for (a, p, q), sg in ((up, 1.), (down, -1.)):
        v = np.interp(t, [a, a + p, a + p + q], [0, 1, 0])
        k = np.hanning(int(2.5 * n) + 2)
        v = np.convolve(np.pad(v, len(k), 'edge'), k / k.sum(), 'same')[len(k):-len(k)]      # no instant jerks
        z += sg * top * np.cumsum(v) / v.sum()
    calm = np.clip(np.minimum(t - sum(up), down[0] - t) / 6., 0, 1)
    z += rest * calm ** 2 * (3 - 2 * calm) * np.sin((t - sum(up)) * 2 * np.pi / 22.)          # the water breathes
    return lambda f: np.array([0, 0, np.interp(f, t, z), 0, 0, 0])


def rising_column():
    m = Move('W05', 'RisingWaterColumn', 92, 'Rising Water Column', 'Ride a column of water up, balance, and settle back',
             hero=[31, 45], platform=True).flow()
    m.add('root', column_height(1.10, (11.6, 9, 16), .010, (55.4, 15, 8), 92))
    # breathe in, then press both palms down: the water answers and lifts
    m.k(5, sink=.006, pelvis=(-20, -2, 0), chest=(-26, -4, 0), look=(0, 4, 1.62), gripL='water', gripR='water',
        handL=(.33, .29, -.06), handR=(-.24, .27, -.09), elbowL=42, elbowR=46,
        poseL=((-.35, .80, .48), (-.45, -.10, .88)), poseR=((-.35, .80, .48), (-.45, -.10, .88)))
    m.k(9.5, handL=(.36, .26, -.16), handR=(-.33, .22, -.18), elbowL=40, elbowR=44,
        poseL=((.10, .88, .46), (.05, .46, -.88)), poseR=((.10, .88, .46), (.05, .46, -.88)))
    m.k(14, sink=.128, pelvis=(-17, 9, 0), chest=(-20, 17, 0), look=(0, 4, 1.7), nod=0, gripL='splay', gripR='splay',
        handL=(.42, .15, -.40), handR=(-.42, .11, -.40), elbowL=30, elbowR=32,
        poseL=((.35, .92, .18), (.05, .15, -.99)), poseR=((.38, .92, .18), (.05, .15, -.99)))
    # the launch squeezes him down, arms dragged low; then the weight eases and he opens like wings
    m.k(18.5, sink=.160, chest=(-20, 19, 0), handL=(.45, .10, -.42), handR=(-.45, .06, -.42))
    m.k(22, heelL=0, heelR=0)
    m.k(25, handL=(.58, .17, -.24), handR=(-.57, .12, -.25), elbowL=42, elbowR=44, gripL='water', gripR='water',
        pelvis=(-17, 0, 0), chest=(-20, 2, 0), poseL=((.62, .62, -.48), (.0, -.50, -.87)),
        poseR=((.66, .58, -.48), (.0, -.50, -.87)))
    m.k(32, sink=.040, pelvis=(-17, -3, 0), chest=(-20, -7, 0), look=(0, 4.4, .95), heelL=9, heelR=15,
        handL=(.65, .10, -.01), handR=(-.62, .13, .04), elbowL=46, elbowR=48, gripL='balance', gripR='balance',
        poseL=((.80, .58, .10), (.05, .10, -.99)), poseR=((.82, .55, .10), (.05, .10, -.99)))
    # on top: rock back into a cat stance, then forward like a surfer, arms tilting like a balance pole
    m.k(36.5, weight=.42, heelL=0).k(38, heelR=0)
    m.k(43.5, sink=.098, weight=.10, heelL=24, pelvis=(-26, 5, -4), chest=(-29, 8, -9), look=(0, 4.4, 1.15),
        handL=(.67, .02, -.03), handR=(-.58, .22, -.17), poseL=((.95, .22, .20), (.08, .28, -.96)),
        poseR=((.72, .68, -.12), (.05, -.10, -.99)))
    m.k(47.5, sink=.078)
    m.k(51.5, weight=.86, heelL=0, heelR=24, sink=.088, pelvis=(-4, 6, 4), chest=(12, 10, 9), look=(0, 4.2, .85),
        handL=(.58, .22, -.17), handR=(-.64, .14, .02), poseL=((.72, .68, -.12), (.05, -.10, -.99)),
        poseR=((.85, .48, .22), (.08, .28, -.96)))
    m.k(57, weight=.50, sink=.066, heelR=0, pelvis=(-17, 2, 0), chest=(-20, 3, 0), handL=(.62, .14, -.04), handR=(-.58, .18, -.01),
        poseL=((.82, .56, .05), (.05, .05, -1.)), poseR=((.76, .64, .05), (.05, .05, -1.)))
    # the water drops away: he grows long, the arms float up behind the fall
    m.k(60, heelL=0, heelR=0)
    m.k(68, sink=.044, heelL=7, heelR=12)
    m.k(66.5, pelvis=(-18, -2, 0), chest=(-22, -5, 0), look=(0, 3.6, 1.0),
        handL=(.65, .07, .06), handR=(-.60, .13, .09), elbowL=50, elbowR=52, gripL='water', gripR='water',
        poseL=((.76, .42, .50), (.10, .52, -.85)), poseR=((.70, .50, .50), (.08, .52, -.85)))
    # and brakes under him: knees and palms soak it up together
    m.k(73.5, heelL=0, heelR=0, handL=(.50, .30, -.12), handR=(-.47, .26, -.12), elbowL=42, elbowR=44,
        poseL=((.25, .75, .60), (.05, .62, -.78)), poseR=((.28, .75, .60), (.05, .62, -.78)))
    m.k(79.5, sink=.150, pelvis=(-18, 9, 0), chest=(-21, 18, 0), look=(0, 4, 1.45), gripL='splay', gripR='splay',
        handL=(.37, .33, -.35), handR=(-.32, .29, -.36), elbowL=36, elbowR=38,
        poseL=((.15, .97, .16), (.0, .16, -.99)), poseR=((.18, .97, .16), (.0, .16, -.99)))
    m.k(85, sink=.070).k(88.2, sink=.020)
    m.k(86, pelvis=(-19, 4, 0), chest=(-24, 10, 0), handL=(.42, .35, -.22), handR=(-.24, .33, -.27),
        gripL='soft', gripR='soft', poseL=((.10, .88, .45), (-.55, .30, -.78)), poseR=((-.02, .88, .45), (-.60, .20, -.75)))
    m.event(10, 'WATER_GATHER').event(12, 'COLUMN_ON', cue='go').event(36, 'COLUMN_TOP', cue='arrive')
    m.event(56, 'COLUMN_FALL', cue='go').event(78, 'COLUMN_OFF', cue='arrive')
    return m.guard(92)


def break_free():
    m = Move('S05', 'BreakFree', 66, 'Break-Free', 'Locked in ice: fight it, coil, burst out, and catch the balance',
             hero=[28, 34]).flow()
    m.step('R', 32, 39, (-.205, -.310, -40), lift=.055, heel=14)
    m.step('R', 50, 58, FOOT_R, lift=.05, heel=14)
    # the ice slams shut: he flinches back, fists clench against the ribs
    m.k(4.5, sink=.045, pelvis=(-21, 0, 0), chest=(-33, -3, -2), look=(0, 2.4, 1.2), nod=4,
        handL=(.25, .32, -.14), handR=(-.19, .30, -.20), elbowL=24, elbowR=26, gripL='strain', gripR='strain',
        poseL=((-.25, .85, .46), (-.92, -.36, .12)), poseR=((-.25, .85, .46), (-.92, -.36, .12)))
    # first heave: the left shoulder drives forward, the right one hauls back, and nothing gives
    m.k(10, sink=.100, weight=.28, pelvis=(-28, 6, -3), chest=(-47, 13, -9), look=(-.5, 2.4, 1.1), nod=7,
        handL=(.12, .38, -.22), handR=(-.27, .25, -.31), elbowL=30, elbowR=20, gripL='fist', gripR='fist',
        poseL=((-.45, .82, .36), (-.80, -.55, .22)), poseR=((-.10, .92, .36), (-.94, -.20, .24)))
    m.k(13.8, sink=.090, weight=.50, chest=(-27, 7, 0))
    # second heave the other way: something cracks
    m.k(18.5, sink=.118, weight=.74, pelvis=(-8, 8, 3), chest=(7, 17, 9), look=(.5, 2.5, 1.1), handL=(.28, .25, -.31),
        handR=(-.115, .385, -.20), elbowL=20, elbowR=42, gripL='fist', gripR='fist',
        poseL=((-.10, .92, .36), (-.94, -.20, .24)), poseR=((-.45, .82, .36), (-.80, -.55, .22)))
    # one deep breath, then he curls up around his fists on the rear leg
    m.k(23, sink=.095, weight=.45, pelvis=(-16, 2, 0), chest=(-15, 1, 0), look=(0, 3, 1.45), nod=0, gripL='strain', gripR='strain',
        handL=(.20, .33, -.14), handR=(-.18, .31, -.16), elbowL=30, elbowR=38)
    m.k(28.3, sink=.150, weight=.10, pelvis=(-27, 13, -2), chest=(-44, 27, -7), look=(0, 2.2, 1.05), nod=8,
        handL=(.14, .40, -.15), handR=(-.19, .375, -.23), elbowL=40, elbowR=48, gripL='fist', gripR='fist',
        poseL=((-.48, .78, .40), (-.78, -.60, .20)), poseR=((-.48, .78, .40), (-.78, -.60, .20)))
    # burst: rear leg, hips, chest, arms, and the fingers fly open last
    m.k(29.6, gripL='strain', gripR='strain')
    m.k(30.7, weight=.98, pelvis=(1, -3, 2), heelR=24)
    m.k(32, weight=1., chest=(17, -13, 4), look=(0, 4, 1.75), nod=-3)
    m.k(32.2, handL=(.59, .15, -.06), handR=(-.56, .23, .05), elbowL=50, elbowR=54,
        poseL=((.72, .42, .55), (.35, .55, -.75)), poseR=((.78, .30, .55), (.30, .65, -.70)))
    m.k(33.2, gripL='burst', gripR='burst')
    m.k(35, sink=.070, chest=(20, -15, 5), handL=(.62, .09, -.03), handR=(-.59, .16, .08))
    # thrown off balance: the rear foot catches him, the arms ride down
    m.k(39, sink=.104, heelR=0, weight=1.)
    m.k(40.4, weight=.05, pelvis=(-20, 4, 1)).k(39.8, handL=(.60, .18, -.14), handR=(-.56, .16, -.10), gripL='balance', gripR='balance',
        poseL=((.72, .66, .22), (.10, .22, -.97)), poseR=((.76, .60, .22), (.10, .22, -.97)))
    m.k(42, sink=.128, chest=(4, 9, 2), look=(0, 4, 1.5), nod=2)
    # he flicks the last ice off his fingers
    m.k(43, handL=(.52, .28, -.23), handR=(-.49, .22, -.24), gripL='claw', gripR='claw',
        poseL=((.35, .90, .25), (-.05, .28, -.96)), poseR=((.40, .88, .25), (-.05, .28, -.96)))
    m.k(44, weight=.24)
    m.k(46, sink=.086, chest=(-17, 13, 0), handL=(.46, .27, -.35), handR=(-.43, .20, -.37), elbowL=36, elbowR=38,
        gripL='splay', gripR='splay', poseL=((.20, .86, -.46), (-.10, -.46, -.88)), poseR=((.25, .85, -.46), (-.10, -.46, -.88)))
    m.k(47.5, weight=.08).k(49.7, weight=1.).k(58, weight=1.).k(59.5, weight=.06).k(62, weight=.24)
    m.k(53, sink=.064, pelvis=(-22, 3, 0), chest=(-30, 10, 0), handL=(.42, .33, -.28), handR=(-.27, .30, -.32),
        gripL='soft', gripR='soft', poseL=((.02, .95, .30), (-.55, .20, -.80)), poseR=((-.05, .93, .35), (-.60, .15, -.78)))
    m.k(60, sink=.030, pelvis=(-20, 1.6, 0), chest=(-27, 6.6, 0), handL=(.40, .36, -.12), handR=(-.19, .335, -.19))

    def shake(f, k):                                              # strain trembles, growing until the ice breaks
        a = (np.clip((f - 5) / 23, 0, 1) ** 1.5) * np.clip((31 - f) / 2, 0, 1)
        return a * np.array([np.sin(f * 1.9 + k), np.sin(f * 2.3 + 1 + k), np.sin(f * 1.6 + 2 + k)])
    m.add('chest', lambda f: shake(f, 0) * (1.6, 1.0, 1.1))
    m.add('chest', lambda f: np.clip(f - 18.6, 0, 1) * np.exp(-max(f - 19.4, 0) / 1.6) * np.array([3., -3., 2.]))    # the crack
    m.add('handL', lambda f: shake(f, 1) * .006).add('handR', lambda f: shake(f, 2.4) * .006)
    m.event(5, 'ICE_LOCK').event(19, 'ICE_CRACK').event(32, 'ICE_BURST', cue='snap', strike=28)
    m.event(39, 'CATCH_STEP', foot='r', cue='plant')
    return m.guard(66)
