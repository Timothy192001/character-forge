"""Stone Ride, the dodges and the combat idle. 30 fps, frames local to each action (first frame = 1).

Reading a key:  m.k(20, weight=.62, chest=(18, 6, 0), handL=(.10, .50, -.05))
  -> at frame 20, 62% of the weight is on the left foot, the chest is turned 18 degrees left and leans 6 degrees
     forward, and the left wrist is 10 cm left, 50 cm ahead and 5 cm below the middle of the shoulders.
Each control only moves between its own keys, so hips, chest, hands and fingers overlap instead of moving as one.
On the slab everything is relative to the slab, which carries the rider.
"""
import numpy as np

from ws_channels import FOOT_L, FOOT_R, GUARD, Move, coast, ease

G = 9.81


def ride(frames, dist, carve, height, spin, bank, axis):
    """The slab's track per frame: (lat, fwd, up, yaw, 0, 0) and how far it tips to the (left, front) in degrees.

    It speeds up and brakes with an eased push, swings out by `carve` metres and back, turns `spin` degrees round the
    rider's own `axis` (lat, fwd), and tips into every push by the share `bank` of what a plumb line would.
    """
    t = np.arange(1., frames + 1)
    v = np.cumsum(np.interp(t, [18.6, 24, 30, 36, 41, 47, 54, 62], [0, 1, 1, 0, 0, -1, -1, 0]))
    fwd = np.cumsum(v - v[-1] * ease((t - 41) / 21))              # whatever rounding leaves, the brake takes out
    fwd *= dist / fwd[-1]
    lat = -carve * np.sin(np.pi * np.clip((t - 21) / 38, 0, 1)) ** 2
    up = height * (ease((t - 17) / 17) - ease((t - 45) / 17))
    yaw = spin * coast((t - 22) / 33, .30)
    push = np.gradient(np.gradient(np.column_stack([lat, fwd]), axis=0), axis=0) * 900 / G
    free = ease((t - 20) / 7) - ease((t - 52) / 8)                # only once it hovers, or a foot would dip into the ground
    tip = np.degrees(np.arctan(push)) * bank * free[:, None]
    c, s = np.cos(np.radians(yaw)), np.sin(np.radians(yaw))
    lat = lat + axis[0] - (axis[0] * c + axis[1] * s)
    fwd = fwd + axis[1] - (axis[1] * c - axis[0] * s)
    return np.column_stack([lat, fwd, up, yaw, 0 * t, 0 * t]), tip


def stone_ride():
    m = Move('S03', 'StoneRide', 73, 'Stone Ride', 'Stamp a slab loose, surf it through a full turn, brake and step down',
             hero=[13, 34, 50], platform=True)
    D = 2.1
    m.world_look = m.grounded = True
    m.flow(drag=18, alive=.8)
    track, tip = ride(73, D, .30, .20, 360, .38, (0, .10))
    m.k(1, tip_root=(0, 0))
    m.add('root', lambda f: track[int(round(f)) - 1]).add('tip_root', lambda f: tip[int(round(f)) - 1])
    m.spot = (34, 47, 360)
    m.step('L', 5, 13, (.180, .390, -22), lift=.165, heel=6, stamp=True)       # stamp, into a wide side-on stance
    m.pivot('R', 14, 20, -58).pivot('R', 57, 64, FOOT_R[2])
    m.step('L', 60, 66, FOOT_L, lift=.05, heel=12)
    m.k(2, weight=.8).k(5, weight=0).k(13, weight=0).k(16, weight=.6).k(24, weight=.42).k(34, weight=.5).k(46, weight=.55)
    m.k(53, weight=.42).k(58, weight=0).k(66, weight=0)
    m.k(6, pelvis=(-24, 1, 0), chest=(-34, 5, 0), handL=(.35, .37, -.02), handR=(-.22, .31, -.06))
    m.k(8, sink=.058)
    m.k(9, pelvis=(-24, 0, 0), chest=(-24, -2, 0), handL=(.31, .36, .08), handR=(-.27, .29, .04), look=(0, 5, 1.4),
        poseL='down', poseR='down', elbowL=48, elbowR=50, gripL='soft', gripR='soft')
    m.k(10.5, sink=.064).k(13, sink=.098).k(18, sink=.198)
    m.k(14, pelvis=(-34, 9, 0), chest=(-24, 18, 0))
    m.k(15, handL=(.29, .40, -.30), handR=(-.28, .34, -.32), elbowL=38, elbowR=40).stop(15, 'handL', 'handR')
    m.k(23, sink=.245, pelvis=(-58, 9, 0), chest=(-84, 14, 0), look=(0, 5, 1.4),                        # wind up right
        handL=(.22, .44, -.16), handR=(-.46, .14, -.14), poseL='balance', poseR='balance', elbowL=46, elbowR=52,
        gripL='balance', gripR='balance')
    m.k(32, sink=.236, pelvis=(-44, 9, 0), chest=(-20, 14, 0), handL=(.54, .18, -.08), handR=(-.20, .44, -.16))   # lead left
    m.k(39, sink=.240, pelvis=(-46, 9, 0), chest=(-38, 15, 0), handL=(.32, .34, -.16), handR=(-.30, .34, -.20))
    m.k(47, sink=.235, pelvis=(-52, 8, 0), chest=(-64, 9, 0), handL=(.50, .28, -.05), handR=(-.52, .16, -.06))
    m.k(54, sink=.255, pelvis=(-50, 6, 0), chest=(-68, 6, 0), handL=(.36, .44, -.12), handR=(-.50, .08, -.16))
    m.k(60, sink=.170, pelvis=(-38, 5, 0), chest=(-44, 9, 0), handL=(.40, .36, -.20), handR=(-.34, .28, -.24),
        poseL='press', poseR='press', elbowL=34, elbowR=38, gripL='soft', gripR='soft')
    m.k(67.5, sink=.035, pelvis=(-21, 2, 0), chest=(-28, 7, 0), handL=(.40, .35, -.11), handR=(-.19, .325, -.18))
    m.event(13, 'STOMP', foot='l', cue='plant').event(14, 'SLAB_BREAK').event(20, 'SLAB_GO', cue='go')
    m.event(47, 'SLAB_BRAKE').event(60, 'SLAB_DOWN', cue='arrive')
    return m.guard(73, travel=D)


def dodge():
    m = Move('S04', 'Dodge', 31, 'Dodge', 'Coil the torso half a turn off the line, then unwind to guard', hero=[14, 18])
    m.grounded = True
    m.spot = (1, 2, 0)
    m.flow(drag=16, wrist=(6.5, .75), alive=.6)
    S, T = -.37, -.20                                             # the front foot pushes the body sideways and back
    m.step('R', 3, 11, (FOOT_R[0] + S, FOOT_R[1] + T, -124), lift=.06, heel=14)
    m.add('footR', lambda f: (0, 0, .008 * np.sin(np.pi * np.clip((f - 8.5) / 2.5, 0, 1)), 0, 0, 0))    # it comes down steeply
    m.pivot('L', 2, 9, -70)
    m.step('L', 20, 27, (FOOT_L[0] + S, FOOT_L[1] + T, FOOT_L[2]), lift=.05, heel=14)
    m.pivot('R', 19, 28, FOOT_R[2])
    m.k(1, tip_chest=(0, 0), tip_pelvis=(0, 0), aim=(0, 0, 0)).k(3, root=(0, 0, 0, 0, 0, 0))
    m.k(2, weight=1.25).k(12, weight=1.25).k(17, weight=0.)
    m.k(8, aim=(S - .10, T, 0)).k(12, aim=(S - .10, T, 20)).k(19, aim=(S - .10, T, 20)).k(24, aim=(S, T, 0))
    m.k(4.5, chest=(18, 8, 0), pelvis=(-14, 3, 0), handL=(.30, .36, -.14), handR=(-.12, .36, -.16), tip_chest=(-8, 0))
    m.k(10, heelL=2)
    m.k(12, handL=(.20, .38, -.14), handR=(-.16, .33, -.12))
    m.k(13, tip_chest=(-40, 0), tip_pelvis=(-16, 0))
    m.k(17.5, sink=.245, pelvis=(-118, 6, 0), chest=(-164, 6, 0), heelL=26, tip_chest=(-42, -4), tip_pelvis=(-15, 0),
        handL=(.44, .27, -.20), handR=(-.13, .31, -.07), poseL='balance', poseR='guard', elbowL=46, elbowR=30,
        gripL='balance', gripR='soft')
    m.k(21.5, pelvis=(-83, 5, 0)).k(22.5, chest=(-103, 8, 0), tip_chest=(-8, 0), tip_pelvis=(-3, 0))       # hips lead home
    m.k(25, chest=(-58, 9, 0)).k(26.5, pelvis=(-19, 2, 0)).k(27, chest=(-36, 8, 0)).k(29, chest=(-28.2, 6.8, 0))
    m.k(27, weight=.55, sink=.030, heelL=0, root=(S, T, 0, 0, 0, 0), tip_chest=(0, 0), tip_pelvis=(0, 0),
        handL=(.415, .345, -.115), handR=(-.18, .33, -.165))
    m.stop(26.5, 'pelvis')
    m.event(3, 'DODGE_START', foot='r', cue='lift').event(13, 'EVADE_ON', cue='clear').event(18, 'DODGE_APEX', cue='apex')
    m.event(22, 'EVADE_OFF').event(28, 'RECOVERED')
    return m.guard(31, side=S, travel=T)


def dodge_spin():
    m = Move('S04', 'DodgeSpin', 38, 'Dodge (spin)', 'Slip side-on off the line, then spin right round on the ball of the foot',
             hero=[14, 22])
    m.grounded = True
    m.flow(drag=16, alive=.6)
    S, T = -.40, -.22
    post = np.array([-.44, -.295])
    m.step('R', 3, 10, (*post, -116), lift=.05, heel=14)          # a short step: the body spins right over this foot
    m.pivot('L', 2, 14, -104).pivot('R', 15, 28, -350)
    m.step('L', 16, 27, (FOOT_L[0] + S, FOOT_L[1] + T, FOOT_L[2] - 360), lift=.12, heel=24, around=-372, tuck=.19)

    def trail(f):                                                 # the free leg lets the hips go first and keeps its knee
        k = ease((f - 16) / 8.5) - ease((f - 24.5) / 2.5)         # open, so the thighs pass clear of each other
        a, (x, y) = np.radians(45 * k), m.foot('L', f)[:2] - post
        up = sum(h * np.sin(np.pi * np.clip((f - f0) / n, 0, 1)) for h, f0, n in ((.008, 16, 3), (.02, 24.5, 2.5)))
        return x * (np.cos(a) - 1) + y * np.sin(a), y * (np.cos(a) - 1) - x * np.sin(a), up, 55 * k, 0, 0        # up: no skimming
    m.add('footL', trail)
    m.step('R', 29, 33, (FOOT_R[0] + S, FOOT_R[1] + T, FOOT_R[2] - 360), lift=.025, heel=8)      # and widens the stance
    m.whirl(16, 30.4, -360, spot=(.02, .68))
    m.k(1, tip_chest=(0, 0), tip_pelvis=(0, 0), aim=(0, 0, 0)).k(3, root=(0, 0, 0, 0, 0, 0))
    m.k(2, weight=1.25).k(13.5, weight=1.25).k(15, weight=.0).k(27, weight=.0)
    m.k(7, aim=(-.52, -.31, 0)).k(11, aim=(-.52, -.31, 40)).k(22, aim=(-.47, -.28, 40)).k(28, aim=(S, T - .05, 0))
    m.k(5, chest=(2, 8, 0), pelvis=(-17, 3, 0), handL=(.34, .36, -.12), handR=(-.10, .36, -.16), tip_chest=(-6, 0))
    m.k(10, heelL=2)
    m.k(13, tip_chest=(-38, 0), tip_pelvis=(-13, 0))
    m.k(16, heelL=24, pelvis=(-98, 5, 0), chest=(-90, 8, 0), handL=(.20, .42, -.14), handR=(-.30, .30, -.20))
    m.k(19, sink=.17, heelR=14, handL=(.065, .37, -.10), handR=(-.21, .30, -.18), tip_pelvis=(-2, 0),
        poseL='guard', poseR='guard', elbowL=46, elbowR=22, gripL='soft', gripR='soft')
    m.k(21, tip_chest=(-32, 0))
    m.k(23, handL=(.065, .37, -.10), handR=(-.22, .30, -.18))
    m.k(26, tip_chest=(0, 0), tip_pelvis=(0, 0))
    m.k(28.5, pelvis=(-20, 4, 0), chest=(-30, 9, 0), sink=.11, heelR=8, heelL=0, handL=(.52, .25, -.12), handR=(-.46, .25, -.14))
    m.k(33.5, weight=.55, sink=.03, pelvis=(-19, 2, 0), chest=(-25, 7, 0), heelR=0, root=(S, T, 0, 0, 0, 0), tip_chest=(0, 0),
        tip_pelvis=(0, 0), handL=(.40, .350, -.10), handR=(-.19, .325, -.17))
    m.event(3, 'DODGE_START', foot='r', cue='lift').event(14, 'EVADE_ON', cue='clear').event(25, 'DODGE_APEX', cue='apex')
    m.event(27, 'SPIN_LAND', foot='l', cue='plant').event(28, 'EVADE_OFF').event(34, 'RECOVERED')
    return m.guard(38, side=S, travel=T)


def combat_idle():
    """A loop: one deep breath and one sway from foot to foot, at rest on the shared guard where it starts and ends."""
    m = Move('I00', 'CombatIdle', 81, 'Combat idle', 'Breathe and sway on guard, ready to go', hero=[29, 61])
    m.loop = True
    m.guard(81)
    at = lambda f, late=0.: np.clip((f - 1 - late * np.sin(np.pi * (f - 1) / 80)) / 80, 0, 1)    # later mid-loop, never at its ends
    breath = lambda f, late=0.: np.sin(np.pi * at(f, late) ** .8) ** 2                           # in by frame 34, slowly out
    sway = lambda f, late=0.: (lambda a: np.sin(a) * (1 - np.cos(a)) / 1.3)(2 * np.pi * at(f, late))       # left, then right
    dip = lambda f, late=0.: np.sin(2 * np.pi * at(f, late)) ** 2                                # the knees give twice
    m.add('weight', lambda f: .14 * sway(f))
    m.add('sink', lambda f: .018 * dip(f, 2))
    m.add('pelvis', lambda f: (3.0 * sway(f, 2), 1.4 * dip(f, 2), 1.2 * sway(f)))
    m.add('chest', lambda f: (2.2 * sway(f, 5), 1.6 * dip(f, 4) - 3.2 * breath(f, 3), -1.0 * sway(f, 4)))
    m.add('nod', lambda f: 1.4 * breath(f, 6))
    for s, sg, late in (('L', 1, 6), ('R', -1, 9)):
        m.add('hand' + s, lambda f, sg=sg, d=late: (.010 * sway(f, d) + sg * .008 * breath(f, d), .010 * dip(f, d),
                                                    .024 * breath(f, d) - .010 * dip(f, d)))
        m.add('elbow' + s, lambda f, d=late: 5 * breath(f, d - 3))
        m.add('curl' + s, lambda f, d=late: .09 * dip(f, d + 3) - .05 * breath(f, d + 4))
    m.event(1, 'IDLE_LOOP')
    return m
