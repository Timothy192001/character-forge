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
from motion.strike import Striker, long
from motion.solve import solve
from motion.solver import P0, reach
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
def bent(knee, out, fwd, up):
    """A leg that points this way from the hip with so many degrees in the knee: for `legL` / `legR`."""
    return long((out, fwd, up), float(reach(knee)))


def aloft(name, frames, title, land, side=0., fwd=0.):
    """A clip that takes over from Jump_Apex, is thrown up once more and touches the ground on frame `land`, (side, fwd) metres away."""
    m = Striker(name, frames, title, start=chain.pose('Jump_Apex', 1))
    t = (land - 1) / FPS
    m.starts, m.still, m.blend = ('Jump_Apex', 1), [False, True], .08
    m.root_seat = (chain.seat('Jump_Apex', 1), None)
    m.enter = (side / t, fwd / t)
    m.soft_knees, m.billows = 24., True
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


def whirling(m, which, begin, land, rounds=3, stop=5):
    """Solve a clip whose `tumble` (1 = pitch, 2 = roll) is only keyed on frame `begin` and from frame `land + stop` on. In between it turns with one
    and the same momentum, fast while the body is small. Nothing starts or stops like a switch: arms and legs wind the turn up over the first frames,
    and it is not over when the feet touch but runs out through the bending knees."""
    end = land + stop
    first, last = (float(m.keys['tumble'][f][which]) for f in (begin, end))
    sign = np.sign(last - first)
    f = np.arange(begin, end + 1)
    ease = lambda u: (lambda u: u * u * (3 - 2 * u))(np.clip(u, 0, 1))
    share = ease((f - begin) / 7.) * ease((end - f) / (stop + 2.))  # of the momentum: what is there already, what the floor has not taken yet
    free = ease((f - begin - 2) / 8.) * ease((land - 1 - f) / 8.)   # where limbs that swing may speed the body up or slow it down: not at either end
    keep = {k: v.copy() for k, v in m.keys['tumble'].items()}
    angle = first + (last - first) * ease((f - begin) / (end - begin))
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
        own = (np.degrees(real[f - 1]) - np.gradient(angle) * FPS) * free       # arms and legs that swing carry a part of the momentum
        lo, hi = 0., 9e3
        for _ in range(50):                                       # the momentum that brings it round exactly in time
            level = (lo + hi) / 2
            rate = sign * np.maximum(level * share / inertia[f - 1] - own * sign, 0)
            for _ in range(4):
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
    """Open and long, a wheel with one spoke ahead. He draws a bow with hips and chest, then the chest dives and the hips go up over it; the back rolls
    in from the neck down, the rear leg whips over and draws the lead one, its knee softer, after it. Past the top it all unrolls the other way, hips
    first, into a slight arch: the eyes find the floor, one foot reaches for it, and he gives way over that foot."""
    N, B, go = 48, 29, 1.55
    m = aloft('DoubleJump_FrontFlip', N, 'Double jump: front flip', B, fwd=go)
    m.free('L', None, B, (.19, go + .25, 4), into=5).free('R', None, B, (-.18, go - .06, -26), into=5)
    # the bow: hips ahead, chest and arms back, the heels trail
    m.k(4, pelvis=(-10, -14, -3), legL=bent(56, .05, .10, -.90), legR=bent(64, .05, -.40, -.88), flexL=36, flexR=46, kneeL=12, kneeR=10)
    m.k(4.5, chest=(-14, -30, -5), look=(0, 5, 1.7), handL=(.36, .10, .47), handR=(-.35, .04, .46), elbowL=60, elbowR=66, **OPEN)
    # the chest dives, the arms sweep down past it one after the other, the hips come up behind
    m.k(7.5, pelvis=(-8, 8, -5), legL=bent(62, .06, .02, -.90), legR=bent(46, .07, -.52, -.80), flexL=46, flexR=54)
    m.k(8.5, chest=(-13, 34, -9), headown=.6, head=(4, 14, 0), look=(0, 3, .6), handL=(.46, .42, .04), handR=(-.44, .40, .14), elbowL=62, elbowR=70)
    m.k(12, pelvis=(-5, 8, -5), legL=bent(68, .08, .46, -.70), legR=bent(42, .08, -.44, -.82), flexL=38, flexR=56, kneeL=16)
    m.k(12.5, chest=(-6, 48, -6), headown=1, head=(2, 22, 0), handL=(.54, .18, -.22), handR=(-.53, .22, -.14))
    # unrolls: hips, back, arms, one after the other
    m.k(16, pelvis=(-2, -4, -1), legL=bent(60, .09, .60, -.58), legR=bent(52, .08, -.26, -.86), flexL=30, flexR=50)
    m.k(17, chest=(-2, 24, 1), head=(0, 6, 0), handL=(.57, .02, -.10), handR=(-.56, .10, -.16), elbowL=66, elbowR=66)
    m.k(20, pelvis=(-4, -14, 3), legL=bent(48, .08, .48, -.76), legR=bent(62, .08, -.18, -.88), flexL=22, flexR=44, kneeL=10)
    m.k(21, chest=(-7, -22, 6), headown=.5, head=(0, -14, 0), look=(0, go + 1.0, .0), handL=(.57, .08, .12), handR=(-.57, -.02, .02), elbowL=72, elbowR=74)
    # the floor is found, the lead leg goes to it, the rear one is still on its way
    m.k(24, pelvis=(-8, -12, 2), legL=bent(36, .07, .34, -.84), legR=bent(58, .08, -.10, -.88), flexL=8, flexR=34)
    m.k(24.5, headown=0, look=(0, go + 1.4, .1), chest=(-12, -22, 5), handL=(.55, .20, .20), handR=(-.56, .06, .16), elbowL=72, elbowR=78)
    m.k(B, pelvis=(-10, 8, 0), chest=(-14, 14, 1), heelL=10, heelR=28, weight=.58, handL=(.54, .26, .06), handR=(-.55, .10, .12))
    m.k(B + 5, tumble=(0, 360, 0), heelL=0, heelR=24, sink=.49, weight=.60, pelvis=(-15, 28, 0), chest=(-22, 54, 0), look=(0, go + 3, 1.0), handL=(.49, .16, -.32), handR=(-.46, .02, -.34), elbowL=58, elbowR=62)
    m.k(B + 7, sink=.47, heelR=14).k(B + 12, sink=.20, weight=.5, heelR=0, pelvis=(-18, 11, 0), chest=(-25, 20, 0), look=(0, go + 4, 1.5), handL=(.42, .32, -.20), handR=(-.26, .28, -.26), elbowL=36, elbowR=42)
    m.step('R', B + 9, B + 15, m.home('R', (0, go)), lift=.03, heel=10).step('L', B + 12, B + 17, m.home('L', (0, go)), lift=.03, heel=8)
    m.event(4, 'leap', foot='r').event(B, 'land', foot='l').window('immune', 5, 23).cancel(B + 6, N).combo('GroundPound_Drop', 7, 25).cost(8, .3)
    m.guard(N, travel=go).k(N, tumble=(0, 360, 0))
    return seated(whirling(m, 1, 1, B), 'Jump_Apex', 1, B)


def back_flip():
    """A layout with life in it: the hips are thrown forward and up, chest, head and arms fall back over them into a long bow whose heels trail. Out of
    the bow the legs whip over, lead leg first, the back rolls in after them; the eyes have the floor early, and he lands low, one leg far behind,
    hands already up."""
    N, B, go = 50, 29, -1.45
    m = aloft('DoubleJump_BackFlip', N, 'Double jump: back flip', B, fwd=go)
    m.free('L', None, B, (.19, go + .22, 2), into=5).free('R', None, B, (-.21, go - .27, -38), into=5)
    # everything opens backwards from the hips up, the arms last
    m.k(4, pelvis=(-6, -18, 2), legL=bent(52, .05, -.10, -.90), legR=bent(62, .06, -.26, -.88), flexL=40, flexR=48, kneeL=12, kneeR=12)
    m.k(4.8, chest=(-8, -28, 3), look=(0, 3.4, 2.8), handL=(.38, .28, .40), handR=(-.36, .16, .44), elbowL=56, elbowR=62, **OPEN)
    m.k(8, pelvis=(-3, -26, 4), legL=bent(54, .06, -.34, -.84), legR=bent(70, .07, -.44, -.80), flexL=52, flexR=56)
    m.k(8.8, chest=(-4, -56, 7), headown=1, head=(-3, -28, 0), handL=(.44, .02, .46), handR=(-.40, -.02, .46), elbowL=66, elbowR=66)
    # the whip: the legs pass the hips, the chest comes after them, the arms sweep out and down
    m.k(12, pelvis=(0, -10, 4), legL=bent(44, .08, .22, -.88), legR=bent(66, .08, -.10, -.90), flexL=54, flexR=56)
    m.k(12.8, chest=(2, -20, 6), head=(-2, -24, 0), handL=(.57, .02, .22), handR=(-.55, .06, .28), elbowL=74, elbowR=74)
    m.k(16, pelvis=(2, 0, 1), legL=bent(48, .10, .62, -.62), legR=bent(56, .09, .34, -.80), flexL=48, flexR=54, kneeR=16)
    m.k(16.8, chest=(5, 20, 1), head=(0, -14, 0), handL=(.56, .20, -.14), handR=(-.55, .16, -.04), elbowL=64, elbowR=68)
    m.k(19.5, pelvis=(-2, 4, -2), legL=bent(56, .10, .60, -.64), legR=bent(60, .11, .18, -.86), flexL=36, flexR=46)
    m.k(20.3, chest=(-1, 28, -4), head=(0, -20, 0), handL=(.56, .22, -.14), handR=(-.55, .12, -.14))
    # he sees the floor early, the rear leg opens first and further
    m.k(23, pelvis=(-8, 2, -2), legL=bent(50, .09, .44, -.76), legR=bent(46, .12, -.12, -.86), flexL=18, flexR=34, kneeR=10)
    m.k(23.5, chest=(-10, 16, -4), headown=0, look=(0, go + 1.0, .0), handL=(.56, .24, .06), handR=(-.55, .10, .06), elbowL=64, elbowR=74)
    m.k(26, pelvis=(-14, 4, -1), legL=bent(38, .07, .34, -.80), legR=bent(34, .11, -.24, -.84), flexL=6, flexR=26)
    m.k(26.4, chest=(-18, 14, -2), handL=(.52, .32, .10), handR=(-.52, .10, .16), elbowL=62, elbowR=74)
    m.k(B, pelvis=(-18, 11, 0), chest=(-24, 24, 0), look=(0, go + 3.4, 1.0), heelL=8, heelR=30, weight=.40)
    # a deep bow stance that would hold a blow: lead palm out, rear fist at the ribs
    m.k(B + 5, tumble=(0, -360, 0), heelL=0, sink=.47, weight=.50, heelR=20, pelvis=(-26, 20, 0), chest=(-38, 40, -3), look=(0, go + 4, 1.4), handL=(.36, .40, -.20), handR=(-.36, .02, -.30), poseL='push', poseR='fist',
        gripL='balance', gripR='fist', elbowL=40, elbowR=40)
    m.k(B + 9, sink=.37, heelR=10, pelvis=(-24, 9, 0), chest=(-34, 16, 0), handL=(.33, .46, -.02), handR=(-.27, .14, -.20), elbowL=34, elbowR=36)
    m.step('R', B + 11, B + 17, m.home('R', (0, go)), lift=.03, heel=10).step('L', B + 14, B + 19, m.home('L', (0, go)), lift=.03, heel=8)
    m.k(B + 14, sink=.16, heelR=0, pelvis=(-21, 5, 0), chest=(-29, 11, 0), handL=(.38, .38, -.06), handR=(-.20, .28, -.16), gripL='soft', gripR='soft', poseL='guard', poseR='guard_rear', look=(0, go + 4, 1.6))
    m.event(5, 'leap', foot='r').event(B, 'land', foot='r').window('immune', 5, 24).cancel(B + 6, N).combo('GroundPound_Drop', 8, 25).cost(8, .3)
    m.guard(N, travel=go).k(N, tumble=(0, -360, 0))
    return seated(whirling(m, 1, 1, B), 'Jump_Apex', 1, B)


def side_flip_left():
    """A cartwheel that never touches the ground: the hips push out to the right, then the left arm cuts down and the ribs fold after it, the right leg is
    flung up and over, the left one follows with a softer knee, and at the top he is a wide open star. The side of the body bends the other way to come
    out of it, and the legs come down one after the other, right foot, then left, a long way out to the side."""
    N, B, go = 50, 28, 1.65
    m = aloft('DoubleJump_SideFlip_Left', N, 'Double jump: side flip to the left', B, side=go)
    m.free('R', None, B, (go - .30, -.10, -34), into=5).free('L', None, B + 3, (go + .27, .12, 12), into=6)
    # leans away to the right with the arms high, then the left arm cuts down and the right leg goes
    m.k(3.6, pelvis=(-10, -4, -4), legL=bent(60, .08, .08, -.90), legR=bent(54, .16, -.14, -.89), flexL=38, flexR=46, kneeL=16, kneeR=14)
    m.k(4.3, chest=(-20, -8, -22), look=(1.2, 4, 1.5), handL=(.42, .16, .42), handR=(-.46, .10, .36), elbowL=66, elbowR=72, **OPEN)
    m.k(7.6, pelvis=(0, 2, 2), legL=bent(66, .12, .02, -.92), legR=bent(44, .58, -.06, -.72), flexL=50, flexR=54, kneeL=22)
    m.k(8.4, chest=(14, 12, 32), look=(2.4, 2.4, .6), handL=(.55, .20, -.14), handR=(-.40, .20, .44), elbowL=78, elbowR=66)
    m.k(12, pelvis=(6, 4, 5), legL=bent(68, .36, .22, -.82), legR=bent(42, .62, .24, -.64), flexR=54, flexL=52, kneeL=26, kneeR=14)
    m.k(12.6, chest=(22, 26, 27), headown=1, head=(12, 10, 8), handL=(.56, .12, -.12), handR=(-.52, .20, .30))
    # the star, soft in the hips and knees
    m.k(16, pelvis=(3, 2, 0), legL=bent(58, .54, .38, -.64), legR=bent(50, .48, .36, -.70), flexL=52, flexR=48, kneeL=24, kneeR=18)
    m.k(16.8, chest=(8, 24, 3), head=(4, 6, 0), handL=(.57, .16, .02), handR=(-.57, .16, .04), elbowL=74, elbowR=74)
    m.k(19.5, pelvis=(-4, 0, -4), legL=bent(50, .60, .28, -.66), legR=bent(58, .28, .24, -.84), flexL=50, flexR=30, kneeL=32, kneeR=24)
    m.k(20.3, chest=(-12, 12, -17), head=(-8, 0, -6), handL=(.53, .16, .26), handR=(-.57, .16, -.08), elbowL=70, elbowR=76)
    # the right leg looks for the floor, the left one still sails behind it
    m.k(23, pelvis=(-10, 2, -5), legR=bent(40, .13, .08, -.88), flexR=8, legL=bent(56, .54, .16, -.72), flexL=42, kneeL=34, kneeR=14)
    m.k(23.5, headown=0, look=(go + .4, 2.0, .2), chest=(-24, 10, -20), handL=(.50, .18, .30), handR=(-.57, .06, -.06), elbowL=74, elbowR=80)
    m.k(26, flexR=-4)
    m.k(B, pelvis=(-14, 8, -2), chest=(-26, 20, -9), look=(go * .8, 3.6, 1.0), heelR=16, weight=.05, sink=.12, legL=bent(48, .36, .16, -.78), flexL=16, kneeL=22, handL=(.56, .16, .14), handR=(-.53, .14, -.12))
    m.k(B + 2, sink=.24).k(B + 3.5, heelR=0, heelL=4).k(B + 5, tumble=(0, 0, 360))
    m.k(B + 7, sink=.45, weight=.66, heelL=0, pelvis=(-10, 20, 4), chest=(-6, 42, 11), look=(go, 4, 1.3), handL=(.52, .24, -.18), handR=(-.40, .24, -.24), elbowL=62, elbowR=60)
    m.k(B + 12, sink=.28, weight=.44, pelvis=(-18, 9, -1), chest=(-26, 18, -2), handL=(.44, .34, -.10), handR=(-.24, .30, -.18), elbowL=40, elbowR=42, look=(go, 4, 1.5))
    m.step('L', B + 9, B + 16, m.home('L', (go, 0)), lift=.04, heel=10).step('R', B + 14, B + 20, m.home('R', (go, 0)), lift=.03, heel=10)
    m.event(5, 'leap', foot='r').event(B, 'land', foot='r').window('immune', 5, 23).cancel(B + 8, N).combo('GroundPound_Drop', 7, 24).cost(8, .3)
    m.guard(N, side=go).k(N, tumble=(0, 0, 360))
    return seated(whirling(m, 2, 1, B), 'Jump_Apex', 1, B)


def side_flip_right():
    """The other way he sails over as a stag: the arms swing across and open, the ribs fold over the right side, the left leg sweeps round long with a
    soft knee, the right knee is drawn up in front of it. Both feet hit the floor at once in a low wide stance that skids the weight onto the right leg."""
    N, B, go = 49, 29, -1.65
    m = aloft('DoubleJump_SideFlip_Right', N, 'Double jump: side flip to the right', B, side=go)
    m.free('L', None, B, (go + .27, .13, 6), into=5).free('R', None, B, (go - .29, -.08, -46), into=5)
    # both arms swing up over the left side, the hips are left behind
    m.k(3.6, pelvis=(-16, -6, 4), legL=bent(54, .12, -.08, -.90), legR=bent(62, .08, .02, -.90), flexL=44, flexR=44, kneeL=14, kneeR=16)
    m.k(4.3, chest=(-6, -12, 22), look=(-.8, 4, 1.8), handL=(.44, .14, .42), handR=(-.36, .18, .46), elbowL=66, elbowR=60, **OPEN)
    m.k(7.6, pelvis=(-18, 3, -3), legL=bent(46, .52, -.12, -.77), legR=bent(74, .12, .26, -.78), flexL=54, flexR=50, kneeR=22)
    m.k(8.4, chest=(-36, 14, -32), look=(-2.4, 2.6, .8), handL=(.40, .28, .40), handR=(-.54, .20, -.16), elbowL=68, elbowR=72)
    m.k(12, pelvis=(-14, 4, -5), legL=bent(44, .58, .06, -.70), legR=bent(92, .18, .52, -.44), kneeR=26, flexL=56, flexR=48, kneeL=16)
    m.k(12.6, chest=(-30, 28, -25), headown=1, head=(-12, 12, -8), handL=(.53, .22, .28), handR=(-.55, .16, -.14))
    m.k(16, pelvis=(-10, 0, 0), legL=bent(50, .52, .20, -.74), legR=bent(98, .22, .54, -.36), kneeL=26, kneeR=28, flexL=54, flexR=46)
    m.k(16.8, chest=(-18, 22, -3), head=(-4, 4, 0), handL=(.57, .16, .08), handR=(-.56, .16, .0), elbowL=74, elbowR=74)
    # both legs open together, wide, and the side bends the other way
    m.k(20, pelvis=(-10, -2, 5), legL=bent(58, .38, .22, -.80), legR=bent(74, .34, .38, -.60), kneeL=28, kneeR=24, flexL=36, flexR=36)
    m.k(20.8, chest=(-8, 8, 18), headown=.8, head=(6, -4, 6), handL=(.57, .10, -.08), handR=(-.53, .16, .26))
    m.k(24, pelvis=(-12, 2, 5), legL=bent(44, .25, .18, -.84), legR=bent(38, .32, .14, -.80), flexL=12, flexR=18, kneeL=16, kneeR=14)
    m.k(24.5, headown=0, look=(go - .3, 1.8, .1), chest=(-12, 10, 19), handL=(.57, .10, -.02), handR=(-.52, .10, .30), elbowL=78, elbowR=78)
    m.k(B, pelvis=(-18, 11, 2), chest=(-20, 24, 6), look=(go, 3.4, 1.0), heelL=12, heelR=14, weight=.44, handL=(.55, .18, .04), handR=(-.54, .08, .14))
    m.k(B + 3, heelL=0, heelR=0).k(B + 5, tumble=(0, 0, -360))
    # the weight runs on into the right knee, the left leg brakes
    m.k(B + 6, sink=.50, weight=.24, pelvis=(-30, 23, -4), chest=(-46, 48, -11), look=(go, 4, 1.2), handL=(.36, .42, -.14), handR=(-.47, .04, -.26), poseL='push', poseR='press', elbowL=50, elbowR=56)
    m.k(B + 11, sink=.27, weight=.52, pelvis=(-22, 9, 0), chest=(-30, 18, 0), handL=(.40, .38, -.08), handR=(-.24, .28, -.20), elbowL=36, elbowR=42, look=(go, 4, 1.5), poseL='guard', poseR='guard_rear', gripL='soft',
        gripR='soft')
    m.step('R', B + 8, B + 14, m.home('R', (go, 0)), lift=.04, heel=12).step('L', B + 13, B + 18, m.home('L', (go, 0)), lift=.03, heel=8)
    m.event(4, 'leap', foot='l').event(B, 'land', foot='r').window('immune', 5, 23).cancel(B + 7, N).combo('GroundPound_Drop', 7, 25).cost(8, .3)
    m.guard(N, side=go).k(N, tumble=(0, 0, -360))
    return seated(whirling(m, 2, 1, B), 'Jump_Apex', 1, B)


# ------------------------------------------------------------------------------------------------------------ the ground pound
TUCK = 14                                                         # the frame of the front flip from which the dive starts: upside down, one leg ahead
LOW = .360                                                         # height of the root when GroundPound_Impact takes over
FIST = ((.05, .30, -.95), (.10, -.95, -.30))                      # a right fist whose knuckles are on the floor


def drop():
    """Out of the tuck in half a turn, and for a breath he hangs there: fist behind the ear, right knee high, the open hand on the target. Then he falls
    like a stone, faster than a fall, the knee and the fist in front."""
    N = 22
    s = clips.get('DoubleJump_FrontFlip')
    m = Striker('GroundPound_Drop', N, 'Ground pound: dive', start=chain.pose('DoubleJump_FrontFlip', TUCK))
    m.starts, m.finishes, m.still, m.auto_root, m.blend, m.life = ('DoubleJump_FrontFlip', TUCK), None, [False, False], False, .10, .4
    m.free('L', None, None).free('R', None, None).float(-99, 999)
    m.k(1, hips=(0, 0, 2.4))
    # the spin of the flip goes on as fast as it was and is spent by opening up
    before = s.clip.sheet()['tumble'][:, 1]
    turned = lambda f: curve([(1, before[TUCK - 1], before[TUCK] - before[TUCK - 1]), (8.5, 340, 8.5), (12, 356, 1.5), (15, 360, 2), (N, 368, .5)], np.array([float(f)]))[0]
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
    m = Striker('GroundPound_Impact', N, 'Ground pound: impact', start=start)
    m.starts, m.still, m.blend, m.life = ('GroundPound_Drop', last), [False, True], .05, .5
    m.root_seat, m.enter = (chain.seat('GroundPound_Drop', last), None), (0, .7)
    m.free('L', None, A, (.22, T + .34, 10), into=2).free('R', None, A, (-.20, T - .46, -8), into=2)
    m.air(None, A, speed=7.)
    m.hold('R', B, 29, (-.21, T + .345, .1405), point=FIST[0], palm=FIST[1], into=3, out=7)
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
