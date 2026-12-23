"""The second jump and what comes out of it: flips to all four sides, and the dive that ends with a fist in the ground.

Every flip begins in the air (in the pose of Jump_Apex, HIGH metres up) and ends in the guard; the game plays it when jump is pressed again, by the
direction that is held. Attack during a flip goes on with GroundPound_Drop, which hangs, then falls, and holds its last frame until the ground is
near; GroundPound_Impact takes over from exactly that pose.

Nobody can push himself round in the air: once a body turns, it only turns faster by making itself small and slower by opening up. So the keys below
give the shape of the body and how far it turns in all, and `whirling` works out from the shape how the turn is spread over the frames.
"""
import numpy as np

import clips
import rig
from motion import chain
from motion.clip import Clip
from motion.solve import solve
from motion.solver import P0
from motion.vec import X, Y, dot
from ws_channels import hermite
from ws_solver import SEGMENTS

HIGH = 1.2                                                        # metres that the feet are up when jump is pressed again: the top of Jump_Start
G, FPS = 9.81, rig.FPS
AXIS = {1: X, 2: Y}                                               # what `tumble` turns about: pitch, roll
EAR = dict(poseL=((0, .3, .95), (-1, 0, 0)), poseR=((0, .3, .95), (-1, 0, 0)))
SHIN = dict(poseL='clamp', poseR='clamp', gripL='ball', gripR='ball')
OPEN = dict(poseL='balance', poseR='balance', gripL='balance', gripR='balance')


# ------------------------------------------------------------------------------------------------------------ in the air
def aloft(name, frames, title, land, side=0., fwd=0.):
    """A clip that takes over from Jump_Apex, is thrown up once more and touches the ground on frame `land`, (side, fwd) metres away."""
    m = Clip(name, frames, title, start=chain.pose('Jump_Apex', 1))
    t = (land - 1) / FPS
    m.starts, m.still, m.blend = ('Jump_Apex', 1), [False, True], .08
    m.root_seat = (chain.seat('Jump_Apex', 1), None)
    m.enter = (side / t, fwd / t)
    m.air(None, land, speed=HIGH / t + G * t / 2)
    return m.k(land, sink=.10)


def curve(rows, f):
    """A smooth line through (frame, value, change per frame)."""
    x, y, v = np.array(rows, float).T
    return hermite(x, y[:, None], v[:, None], f)[:, 0]


def turning(s, axis):
    """Of a solved clip: how fast it would turn if it were stiff (radians a second) and how hard its shape makes it to turn, per frame."""
    ends = [(s.P[a], s.P[b], w, k) for a, b, w, k in SEGMENTS]
    spots = [(a + (b - a) * u, w * share) for a, b, w, k in ends for u, share in ((min(k * 2, 1.4), .5), (0, .5))]
    speed = lambda p: np.gradient(p - s.com, axis=0) * FPS
    momentum = sum(w * np.cross(p - s.com, speed(p)) @ axis for p, w in spots)
    inertia = sum(w * (dot(p - s.com, p - s.com) - ((p - s.com) @ axis) ** 2) for p, w in spots) + .010
    return momentum / inertia, inertia


def whirling(m, which, begin, end, rounds=3):
    """Solve a clip whose `tumble` (1 = pitch, 2 = roll) is only keyed up to frame `begin` and from frame `end` on. In between it turns with one and
    the same momentum, fast while the body is small."""
    first, last = (float(m.keys['tumble'][f][which]) for f in (begin, end))
    sign = np.sign(last - first)
    f = np.arange(begin, end + 1)
    keep = {k: v.copy() for k, v in m.keys['tumble'].items()}
    angle = first + (last - first) * (f - begin) / (end - begin)
    for k in range(rounds + 1):
        m.keys['tumble'] = dict(keep)
        for i, a in zip(f, angle):
            other = [np.interp(i, sorted(keep), [keep[x][j] for x in sorted(keep)]) for j in range(3)]
            other[which] = a
            m.k(int(i), tumble=tuple(other))
        s = solve(m, passes=2 if k < rounds else 4)
        if k == rounds:
            return s
        real, inertia = turning(s, AXIS[which])
        own = np.degrees(real[f - 1]) - np.gradient(angle) * FPS     # arms and legs that swing carry a part of the momentum
        lo, hi = 0., 9e3
        for _ in range(50):                                       # the momentum that brings it round exactly in time
            level = (lo + hi) / 2
            rate = np.maximum(sign * level / inertia[f - 1] - own, 0) if sign > 0 else np.minimum(sign * level / inertia[f - 1] - own, 0)
            rate = np.convolve(np.pad(rate, 1, mode='edge'), (.25, .5, .25), 'valid')
            way = np.r_[0, np.cumsum((rate[1:] + rate[:-1]) / 2)] / FPS
            lo, hi = (level, hi) if abs(way[-1]) < abs(last - first) else (lo, level)
        angle = first + way * (last - first) / way[-1]


def seated(s, name, frame, land=None):
    """The root carries the height of a body in the air. Let it begin where the hips sit over it as in that other clip, so that the two join without a
    hitch; from frame `land` on it stands on the floor (None: it never lands, and the root goes up and down with the body). The body stays where it is."""
    o, up = clips.get(name), s.com[:, 2]
    begin = s.P['pelvis'][0, 2] - P0['root'][2] - (o.P['pelvis'] - o.P['root'])[frame - 1, 2]
    s.root[:, 2] = begin * np.where(np.arange(1, s.frames + 1) < land, (up - up[land - 1]) / (up[0] - up[land - 1]), 0) if land else begin + up - up[0]
    s.P['root'] = np.column_stack([s.P['root'][:, :2], P0['root'][2] + s.root[:, 2]])
    s.rot, s.loc = rig.solver_to_tracks(s.D, s.P)
    return s


# ------------------------------------------------------------------------------------------------------------ the four flips
def front_flip():
    """The arms throw the chest down, the hips go over it, shins to the hands; one quick turn, then he opens, finds the ground and sinks into it."""
    N, B, go = 48, 29, 1.25
    m = aloft('DoubleJump_FrontFlip', N, 'Double jump: front flip', B, fwd=go)
    m.free('L', None, B, (.19, go + .25, 4), into=7).free('R', None, B, (-.18, go - .02, -26), into=7)
    # long and hollow first: both legs kick down, the arms go up
    m.k(4, pelvis=(-6, -6, 0), chest=(-8, -14, 0), look=(0, 5, 1.9), handL=(.27, .22, .47), handR=(-.26, .16, .48), elbowL=46, elbowR=50, **EAR, legL=(.03, -.08, -.86), legR=(.03, -.20, -.83),
        flexL=48, flexR=52, tumble=(0, 0, 0))
    # arms, head and chest go down and forward, the hips up
    m.k(7, pelvis=(-3, 14, 0), chest=(-4, 38, 0), handL=(.25, .52, .04), handR=(-.24, .51, .02), headown=0, legL=(.04, -.10, -.78), legR=(.04, -.16, -.76), look=(0, 3, .6))
    m.k(10, pelvis=(0, 2, 0), chest=(0, 45, 0), handL=(.27, .44, -.24), handR=(-.26, .44, -.25), headown=1, head=(0, 30, 0), legL=(.07, .30, -.36), legR=(.06, .26, -.42), flexL=34, flexR=36, **SHIN)
    m.k(13, pelvis=(0, -6, 0), chest=(0, 41, 0), handL=(.285, .38, -.32), handR=(-.275, .38, -.33), head=(0, 32, 0), legL=(.08, .34, -.23), legR=(.07, .32, -.26), kneeL=12, kneeR=10, elbowL=62, elbowR=58)
    m.k(17, pelvis=(0, -6, 0), chest=(0, 38, 0), handL=(.29, .38, -.31), handR=(-.28, .37, -.32), head=(0, 24, 0), legL=(.08, .35, -.24), legR=(.07, .32, -.27))
    # the hands let go, the eyes find the ground, the legs reach for it one a little before the other
    m.k(21, pelvis=(-2, -4, 0), chest=(-4, 20, 0), handL=(.40, .36, -.08), handR=(-.38, .32, -.12), head=(0, 8, 0), legL=(.06, .36, -.58), legR=(.06, .26, -.56), flexL=8, flexR=16, **OPEN)
    m.k(24, headown=0, look=(0, go + 1.6, .2), chest=(-8, 12, 0), handL=(.52, .28, .10), handR=(-.52, .20, .10), elbowL=62, elbowR=66)
    m.k(25, legL=(.05, .30, -.75), legR=(.05, .15, -.75), flexL=2, flexR=14)
    m.k(B, tumble=(0, 354, 0), pelvis=(-9, 8, 0), chest=(-10, 16, 0), heelL=10, heelR=26, weight=.55)
    m.k(B + 3, tumble=(0, 360, 0), heelL=0, heelR=22).k(B + 5, sink=.50, pelvis=(-14, 26, 0), chest=(-20, 50, 0), look=(0, go + 3, 1.0), handL=(.46, .18, -.36), handR=(-.42, .10, -.40), elbowL=58, elbowR=60)
    m.k(B + 7, sink=.47, heelR=14).k(B + 12, sink=.20, heelR=0, pelvis=(-18, 11, 0), chest=(-25, 20, 0), look=(0, go + 4, 1.5), handL=(.42, .32, -.20), handR=(-.26, .28, -.26), elbowL=36, elbowR=42)
    m.step('R', B + 9, B + 15, m.home('R', (0, go)), lift=.03, heel=10).step('L', B + 12, B + 17, m.home('L', (0, go)), lift=.03, heel=8)
    m.event(4, 'leap', foot='r').event(B, 'land', foot='l').window('immune', 5, 23).cancel(B + 6, N).combo('GroundPound_Drop', 7, 25).cost(8, .3)
    m.guard(N, travel=go).k(N, tumble=(0, 360, 0))
    return seated(whirling(m, 1, 4, B), 'Jump_Apex', 1, B)


def back_flip():
    """Hips forward, chest and arms thrown back into a long bow; the knees whip up out of it and over. He lands low, one leg far behind, hands already up."""
    N, B, go = 50, 29, -1.15
    m = aloft('DoubleJump_BackFlip', N, 'Double jump: back flip', B, fwd=go)
    m.free('L', None, B, (.19, go + .22, 2), into=4).free('R', None, B, (-.21, go - .27, -38), into=4)
    # a short nod forward, then everything opens backwards from the hips up
    m.k(2.6, chest=(-6, 20, -2), handL=(.44, .34, -.22), handR=(-.52, .10, -.06), legL=(.08, .26, -.60), legR=(.05, -.02, -.70))
    m.k(4, tumble=(0, 0, 0)).k(5.5, pelvis=(-3, -14, 0), chest=(-4, -34, 0), look=(0, 3.4, 3.4), handL=(.25, .16, .50), handR=(-.24, .12, .50), elbowL=44, elbowR=48, **EAR, legL=(.03, -.20, -.85),
        legR=(.04, -.30, -.81), flexL=50, flexR=54)
    m.k(8, pelvis=(0, -16, 0), chest=(0, -32, 0), headown=1, head=(0, -26, 0), handL=(.26, .08, .50), handR=(-.25, .16, .46), legL=(.04, -.26, -.76), legR=(.05, -.34, -.72))
    m.k(11, pelvis=(0, -12, 0), chest=(0, 8, 0), head=(0, -10, 0), handL=(.29, .46, .12), handR=(-.28, .45, .10), legL=(.07, .24, -.50), legR=(.07, .14, -.56), flexL=34, flexR=40)
    # knees to the chest, hands on the shins
    m.k(14, pelvis=(0, -8, 0), chest=(0, 36, 0), head=(0, 14, 0), handL=(.285, .38, -.30), handR=(-.28, .38, -.30), legL=(.08, .32, -.23), legR=(.08, .29, -.25), kneeL=12, kneeR=14, elbowL=58, elbowR=60,
        **SHIN)
    m.k(18, chest=(0, 35, 0), head=(0, -4, 0), handL=(.29, .38, -.29), handR=(-.285, .37, -.29), legL=(.08, .33, -.25), legR=(.08, .28, -.27))
    # he sees the floor early, the rear leg opens first and further
    m.k(22, pelvis=(-6, 4, 0), chest=(-8, 26, 0), headown=0, look=(0, go + 1.0, .0), handL=(.42, .36, -.10), handR=(-.40, .26, -.12), legL=(.07, .34, -.52), legR=(.10, .02, -.62), flexL=14, flexR=22, **OPEN)
    m.k(25.5, pelvis=(-14, 8, 0), chest=(-18, 20, 0), handL=(.48, .36, .06), handR=(-.46, .14, .10), elbowL=58, elbowR=70, legL=(.06, .34, -.74), legR=(.10, -.16, -.78), flexL=6, flexR=24)
    m.k(B, tumble=(0, -350, 0), pelvis=(-18, 10, 0), chest=(-24, 20, 0), look=(0, go + 3.4, 1.0), heelL=8, heelR=30, weight=.42)
    m.k(B + 3, tumble=(0, -360, 0), heelL=0)
    # a deep bow stance that would hold a blow: lead palm out, rear fist at the ribs
    m.k(B + 5, sink=.47, weight=.52, heelR=20, pelvis=(-26, 18, 0), chest=(-38, 34, -3), look=(0, go + 4, 1.4), handL=(.36, .40, -.20), handR=(-.36, .02, -.30), poseL='push', poseR='fist', gripL='balance', gripR='fist',
        elbowL=40, elbowR=40)
    m.k(B + 9, sink=.37, heelR=10, pelvis=(-24, 9, 0), chest=(-34, 16, 0), handL=(.33, .46, -.02), handR=(-.27, .14, -.20), elbowL=34, elbowR=36)
    m.step('R', B + 11, B + 17, m.home('R', (0, go)), lift=.03, heel=10).step('L', B + 14, B + 19, m.home('L', (0, go)), lift=.03, heel=8)
    m.k(B + 14, sink=.16, heelR=0, pelvis=(-21, 5, 0), chest=(-29, 11, 0), handL=(.38, .38, -.06), handR=(-.20, .28, -.16), gripL='soft', gripR='soft', poseL='guard', poseR='guard_rear', look=(0, go + 4, 1.6))
    m.event(5, 'leap', foot='r').event(B, 'land', foot='r').window('immune', 5, 24).cancel(B + 6, N).combo('GroundPound_Drop', 8, 25).cost(8, .3)
    m.guard(N, travel=go).k(N, tumble=(0, -360, 0))
    return seated(whirling(m, 1, 4, B), 'Jump_Apex', 1, B)


def side_flip_left():
    """A cartwheel that never touches the ground: the left shoulder dips, the right leg is flung up and over, the left one follows it. They come down
    one after the other as well, right foot, then left, a long way out to the side."""
    N, B, go = 50, 28, 1.35
    m = aloft('DoubleJump_SideFlip_Left', N, 'Double jump: side flip to the left', B, side=go)
    m.free('R', None, B, (go - .30, -.10, -34), into=4).free('L', None, B + 3, (go + .27, .12, 12), into=5)
    # leans away to the right and winds up, then the left arm cuts down and the right leg goes
    m.k(4, pelvis=(-8, 2, -9), chest=(-20, 4, -18), look=(1.2, 4, 1.5), handL=(.42, .24, .36), handR=(-.46, .16, .20), elbowL=70, elbowR=74, legL=(.06, .05, -.80), legR=(.03, -.08, -.80), flexL=40, flexR=44,
        tumble=(0, 0, -3))
    m.k(7, pelvis=(2, 0, 4), chest=(18, 10, 30), look=(2.4, 2.4, .6), handL=(.50, .22, -.24), handR=(-.24, .30, .44), elbowL=76, elbowR=52, legL=(.05, -.06, -.84), legR=(.40, .02, -.72), flexL=52,
        flexR=30, **OPEN)
    m.k(10.5, pelvis=(6, -4, 2), chest=(26, 22, 18), headown=1, head=(16, 14, 6), handL=(.40, .38, -.26), handR=(-.10, .42, .16), legL=(.10, .10, -.66), legR=(.44, .26, -.48), kneeR=26, flexR=24)
    # small, but not even: the right knee is ahead of the left one all the way
    m.k(14, pelvis=(4, -8, 0), chest=(16, 34, 4), head=(6, 20, 0), handL=(.30, .38, -.30), handR=(-.14, .42, .02), legL=(.12, .30, -.32), legR=(.22, .38, -.30), kneeL=16, kneeR=24, flexL=30, flexR=24,
        elbowL=60, elbowR=60, poseL='clamp', gripL='ball')
    m.k(18, pelvis=(0, -4, -2), chest=(-4, 30, -8), head=(-6, 10, -4), handL=(.36, .36, -.20), handR=(-.32, .40, .06), poseL='balance', gripL='balance', legL=(.16, .34, -.30), legR=(.14, .24, -.44))
    # the right leg opens and looks for the floor, the left knee still hangs in the air
    m.k(22, headown=0, look=(go + .4, 2.0, .2), pelvis=(-8, 4, -4), chest=(-22, 18, -12), handL=(.50, .22, .16), handR=(-.52, .14, .04), elbowL=74, elbowR=78, **OPEN, legR=(.10, .04, -.74), flexR=18,
        legL=(.26, .30, -.44), kneeL=30)
    m.k(25.5, legR=(.08, .0, -.84), flexR=14, legL=(.34, .22, -.58), flexL=14)
    m.k(B, tumble=(0, 0, 352), pelvis=(-14, 6, -2), chest=(-26, 15, -6), look=(go * .8, 3.6, 1.0), heelR=16, weight=.05, sink=.12)
    m.k(B + 2, legL=(.30, .16, -.74), sink=.24).k(B + 3.5, tumble=(0, 0, 360), heelR=0, heelL=4)
    m.k(B + 7, sink=.45, weight=.66, heelL=0, pelvis=(-10, 18, 4), chest=(-6, 36, 10), look=(go, 4, 1.3), handL=(.52, .24, -.18), handR=(-.36, .28, -.24), elbowL=62, elbowR=58)
    m.k(B + 12, sink=.28, weight=.44, pelvis=(-18, 9, -1), chest=(-26, 18, -2), handL=(.44, .34, -.10), handR=(-.24, .30, -.18), elbowL=40, elbowR=42, look=(go, 4, 1.5))
    m.step('L', B + 9, B + 16, m.home('L', (go, 0)), lift=.04, heel=10).step('R', B + 14, B + 20, m.home('R', (go, 0)), lift=.03, heel=10)
    m.event(5, 'leap', foot='r').event(B, 'land', foot='r').window('immune', 5, 23).cancel(B + 8, N).combo('GroundPound_Drop', 7, 24).cost(8, .3)
    m.guard(N, side=go).k(N, tumble=(0, 0, 360))
    return seated(whirling(m, 2, 4, B), 'Jump_Apex', 1, B)


def side_flip_right():
    """The other way he goes over as a ball: the left arm is thrown across, both knees shut up together under the hands, and both feet hit the floor at
    once in a low wide stance that skids the weight onto the right leg."""
    N, B, go = 49, 29, -1.35
    m = aloft('DoubleJump_SideFlip_Right', N, 'Double jump: side flip to the right', B, side=go)
    m.free('L', None, B, (go + .27, .13, 6), into=6).free('R', None, B, (go - .29, -.08, -46), into=6)
    # both arms swing up over the left side, the hips are left behind
    m.k(4, pelvis=(-14, 0, 8), chest=(-4, -6, 16), look=(-.8, 4, 1.8), handL=(.36, .22, .46), handR=(-.27, .24, .47), elbowL=54, elbowR=50, **EAR, legL=(.03, -.02, -.84), legR=(.05, -.12, -.84), flexL=48,
        flexR=50, tumble=(0, 0, 2))
    m.k(7, pelvis=(-20, 6, -6), chest=(-42, 22, -26), look=(-2.4, 2.6, .8), handL=(.02, .48, .16), handR=(-.44, .24, -.20), elbowL=66, elbowR=50, legL=(.10, .06, -.74), legR=(.05, .12, -.66),
        flexL=44, flexR=36)
    # as small as he gets
    m.k(10.5, pelvis=(-14, -4, -2), chest=(-34, 42, -10), headown=1, head=(-14, 26, -4), handL=(.20, .42, -.22), handR=(-.32, .38, -.26), legL=(.07, .34, -.32), legR=(.08, .34, -.29), kneeL=8, kneeR=12, flexL=30,
        flexR=30, elbowL=60, elbowR=58, **SHIN)
    m.k(14, pelvis=(-8, -8, 0), chest=(-18, 44, 0), head=(-4, 30, 0), handL=(.27, .39, -.31), handR=(-.29, .37, -.32), legL=(.07, .35, -.22), legR=(.09, .33, -.22))
    m.k(17.5, pelvis=(-8, -6, 0), chest=(-8, 40, 4), head=(6, 20, 4), handL=(.28, .39, -.30), handR=(-.28, .37, -.31), legL=(.08, .35, -.24), legR=(.10, .32, -.25))
    # both legs open together, wide
    m.k(21.5, headown=0, look=(go - .3, 1.8, .1), pelvis=(-12, 2, 4), chest=(-10, 22, 10), handL=(.46, .30, .0), handR=(-.44, .24, .02), legL=(.18, .24, -.56), legR=(.22, .12, -.56), flexL=12, flexR=16, elbowL=64,
        elbowR=68, **OPEN)
    m.k(25.5, chest=(-16, 14, 6), handL=(.54, .22, .16), handR=(-.54, .10, .18), elbowL=76, elbowR=80, legL=(.20, .12, -.76), legR=(.24, .0, -.76))
    m.k(B, tumble=(0, 0, -353), pelvis=(-18, 9, 2), chest=(-20, 18, 4), look=(go, 3.4, 1.0), heelL=12, heelR=14, weight=.46)
    m.k(B + 3, tumble=(0, 0, -360), heelL=0, heelR=0)
    # the weight runs on into the right knee, the left leg brakes
    m.k(B + 6, sink=.50, weight=.24, pelvis=(-30, 22, -4), chest=(-46, 44, -10), look=(go, 4, 1.2), handL=(.34, .42, -.14), handR=(-.46, .06, -.26), poseL='push', poseR='press', elbowL=50, elbowR=54)
    m.k(B + 11, sink=.27, weight=.52, pelvis=(-22, 9, 0), chest=(-30, 18, 0), handL=(.40, .38, -.08), handR=(-.24, .28, -.20), elbowL=36, elbowR=42, look=(go, 4, 1.5), poseL='guard', poseR='guard_rear', gripL='soft',
        gripR='soft')
    m.step('R', B + 8, B + 14, m.home('R', (go, 0)), lift=.04, heel=12).step('L', B + 13, B + 18, m.home('L', (go, 0)), lift=.03, heel=8)
    m.event(4, 'leap', foot='l').event(B, 'land', foot='r').window('immune', 5, 23).cancel(B + 7, N).combo('GroundPound_Drop', 7, 25).cost(8, .3)
    m.guard(N, side=go).k(N, tumble=(0, 0, -360))
    return seated(whirling(m, 2, 4, B), 'Jump_Apex', 1, B)


# ------------------------------------------------------------------------------------------------------------ the ground pound
TUCK = 14                                                         # the frame of the front flip from which the dive starts: upside down, as small as can be
LOW = .32                                                         # height of the root when GroundPound_Impact takes over
FIST = ((.05, .30, -.95), (.10, -.95, -.30))                      # a right fist whose knuckles are on the floor


def drop():
    """Out of the tuck in half a turn, and for a breath he hangs there: fist behind the ear, right knee high, the open hand on the target. Then he falls
    like a stone, faster than a fall, the knee and the fist in front."""
    N = 22
    s = clips.get('DoubleJump_FrontFlip')
    m = Clip('GroundPound_Drop', N, 'Ground pound: dive', start=chain.pose('DoubleJump_FrontFlip', TUCK))
    m.starts, m.finishes, m.still, m.auto_root, m.blend, m.life = ('DoubleJump_FrontFlip', TUCK), None, [False, False], False, .10, .4
    m.free('L', None, None).free('R', None, None).float(-99, 999)
    m.k(1, hips=(0, 0, 2.4))
    # the spin of the flip goes on as fast as it was and is spent by opening up
    before = s.clip.sheet()['tumble'][:, 1]
    turned = lambda f: curve([(1, before[TUCK - 1], before[TUCK] - before[TUCK - 1]), (7, 343, 9), (10, 354, 1), (15, 360, 2), (N, 368, .5)], np.array([float(f)]))[0]
    m.k(1, tumble=(0, 0, 0)).add('tumble', lambda f: np.array([0, turned(f), 0]))
    m.k(3.4, headown=1)
    # opens: left hand to the ground, right fist behind the ear, the back a drawn bow
    m.k(6.5, pelvis=(-10, 0, 0), chest=(-26, 12, 0), headown=.3, head=(0, 6, 0), handL=(.34, .46, -.06), handR=(-.36, .16, .24), poseL='push', poseR='fist', gripL='splay', gripR='fist',
        elbowL=52, elbowR=92, legL=(.09, .16, -.42), legR=(.08, .42, -.30), flexL=34, flexR=24)
    m.k(9.5, pelvis=(-18, -8, 0), chest=(-52, -16, -6), headown=0, look=(0, 1.5, 0), handL=(.24, .52, -.14), handR=(-.32, -.02, .42), poseR=((.1, .1, .99), (-.6, .7, .2)),
        elbowL=48, elbowR=112, legL=(.08, -.12, -.52), legR=(.07, .48, -.22), flexL=44, flexR=26)
    m.k(12, pelvis=(-20, -10, 0), chest=(-58, -20, -7), handL=(.22, .53, -.16), handR=(-.32, -.06, .44), legL=(.08, -.16, -.50), legR=(.07, .50, -.20))
    # and down
    m.k(16, pelvis=(-14, 4, 0), chest=(-50, 0, -4), look=(0, 1.2, 0), handL=(.32, .47, -.18), handR=(-.32, -.02, .46), legL=(.09, .16, -.62), legR=(.09, .22, -.42), flexL=12, flexR=30)
    m.k(19, handL=(.40, .40, -.12), elbowL=52, legL=(.10, .30, -.62), legR=(.10, .02, -.48), flexL=2)
    m.k(N, pelvis=(-12, 8, 0), chest=(-46, 8, -4), look=(0, 1.2, 0), handL=(.48, .34, -.06), elbowL=58, handR=(-.32, .02, .48), legL=(.11, .34, -.60), legR=(.11, -.10, -.50), flexL=-2, flexR=30)
    m.event(9, 'gather', hand='r').event(13, 'plunge', hand='r').window('armor', 1, N).cost(14, 1.5)
    # it is the middle of the body that is caught, hangs and falls, and the body turns about it
    s, o = solve(m), s
    f = np.arange(1, N + 1)
    up = curve([(1, 0, (o.com[TUCK] - o.com[TUCK - 1])[2]), (4, -.03, .022), (8, .10, .025), (11, .145, 0), (13, .11, -.05), (16, -.16, -.14), (19, -.70, -.22), (N, -1.44, -.265)], f)
    way = np.column_stack([0 * f, 0 * f, up]) + s.com[0] + (o.com - o.P['root'])[TUCK - 1] * (1, 1, 0) - s.com[0] * (1, 1, 0)
    s.P.update({b: p + way - s.com for b, p in s.P.items() if b != 'root'})
    s.com = way
    s = seated(s, 'DoubleJump_FrontFlip', TUCK)
    down = np.outer(np.full(N, LOW - s.root[-1, 2]), (0, 0, 1.))    # all of it so high that the end is where the other clip begins
    s.P, s.com, s.root[:, 2] = {b: p + down for b, p in s.P.items()}, s.com + down, s.root[:, 2] + down[0, 2]
    s.rot, s.loc = rig.solver_to_tracks(s.D, s.P)
    return s


def impact():
    """Both feet catch him, wide, and four frames later the fist goes through all of it into the ground. The shock runs up through the hips into the
    shoulders and the head; he stays down in his own dust, lifts the eyes, and pushes himself up off the fist into the guard."""
    N, A, B, T = 61, 4, 8, .20                                    # A: the feet touch, B: the fist
    last = clips.get('GroundPound_Drop').frames
    start = chain.pose('GroundPound_Drop', last)
    start['tumble'] = start['tumble'] - (0, 360, 0)
    m = Clip('GroundPound_Impact', N, 'Ground pound: impact', start=start)
    m.starts, m.still, m.blend, m.life = ('GroundPound_Drop', last), [False, True], .05, .5
    m.root_seat, m.enter = (chain.seat('GroundPound_Drop', last), None), (0, .7)
    m.free('L', None, A, (.22, T + .34, 10), into=2).free('R', None, A, (-.20, T - .46, -8), into=2)
    m.air(None, A, speed=7.)
    m.hold('R', B, 29, (-.21, T + .345, .138), point=FIST[0], palm=FIST[1], into=3, out=7)
    # the feet take the first of it; hips and chest turn into the blow, the elbow leads, the fist comes last
    m.k(A, tumble=(0, 4, 0), sink=.16, weight=.58, lean=(0, .03), pelvis=(-4, 20, -2), chest=(-26, 30, -8), look=(0, T + 1.2, .1), heelL=0, heelR=40, handR=(-.30, .30, .34), elbowR=76, poseR='fist',
        handL=(.54, .22, .04), elbowL=62)
    m.k(B - .9, tumble=(0, 0, 0), sink=.50, weight=.60, pelvis=(1, 52, -7), chest=(18, 93, -18), heelR=56, handR=(-.16, .44, -.34), poseR=FIST, elbowR=30, handL=(.60, -.10, -.02), elbowL=44, gripL='splay', poseL='balance')
    # everything goes on down after the fist has stopped, and comes back up a little
    m.k(B + 2.5, sink=.55, pelvis=(2, 56, -8), chest=(16, 101, -20), nod=12, handL=(.57, -.26, -.10), elbowL=30, heelR=60)
    m.k(B + 6, sink=.59, pelvis=(4, 53, -5), chest=(12, 99, -21), nod=4, handL=(.57, -.24, -.20)).k(B + 10, sink=.585, pelvis=(0, 53, -8), chest=(10, 101, -21), nod=8, handL=(.56, -.24, -.23))
    m.k(B + 16, sink=.57, chest=(8, 99, -21), nod=7)
    # first the eyes, then the hips, then the fist
    m.k(B + 21, look=(0, 4 + T, 1.4), nod=0, chest=(6, 99, -21), pelvis=(0, 51, -8), sink=.55, weight=.62, lean=(0, .05), heelR=60, handL=(.54, -.12, -.26))
    m.k(B + 28, sink=.44, weight=.72, lean=(0, .02), chest=(-6, 52, -8), pelvis=(-10, 30, -4), handL=(.44, .24, -.22), elbowL=58, handR=(-.24, .34, -.38), elbowR=40, poseR='fist', gripR='fist', gripL='soft')
    m.step('R', B + 29, B + 38, m.home('R', (0, T)), lift=.05, heel=16).step('L', B + 38, B + 45, m.home('L', (0, T)), lift=.04, heel=8)
    m.k(B + 36, sink=.23, weight=.6, heelR=0, chest=(-26, 22, 0), pelvis=(-20, 11, 0), handL=(.40, .36, -.12), handR=(-.26, .26, -.22), elbowL=38, elbowR=42, poseL='guard', poseR='guard_rear')
    m.k(B + 44, sink=.09, weight=.5, chest=(-28, 8, 0), pelvis=(-21, 3, 0), gripR='soft', look=(0, 4 + T, 1.6))
    m.jolt(B, 1.)
    m.event(A, 'land', foot='l').event(B, 'impact', hand='r').event(B + 28, 'rise', hand='r')
    m.hit(B, B + 3, (0, T + .35, .2), 2.6, damage=32, push=4.)
    m.window('armor', 1, B + 12).cancel(B + 30, N).cost(0, 0)
    m.guard(N, travel=T)
    return seated(solve(m), 'GroundPound_Drop', last, A)


CLIPS = {'DoubleJump_FrontFlip': front_flip, 'DoubleJump_BackFlip': back_flip, 'DoubleJump_SideFlip_Left': side_flip_left, 'DoubleJump_SideFlip_Right': side_flip_right,
         'GroundPound_Drop': drop, 'GroundPound_Impact': impact}
