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
from motion.strike import Striker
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
    m = Striker(name, frames, title, start=chain.pose('Jump_Apex', 1))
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
    """Open and long, a wheel with one spoke ahead: the arms sweep down past the hips, the straight right leg whips over behind them and draws the left
    one after it. Upside down he is in a wide split; then the hips open, the back arches, the arms float out, and he comes down behind his front foot."""
    N, B, go = 48, 29, 1.55
    m = aloft('DoubleJump_FrontFlip', N, 'Double jump: front flip', B, fwd=go)
    m.free('L', None, B, (.19, go + .25, 4), into=7).free('R', None, B, (-.18, go - .06, -26), into=7)
    # reaches up and out, long from the hands to the toes
    m.k(4, pelvis=(-6, -8, 0), chest=(-8, -18, 0), look=(0, 5, 1.7), handL=(.34, .20, .46), handR=(-.33, .15, .47), elbowL=56, elbowR=60, **OPEN, legL=(.04, .04, -.90), legR=(.04, -.28, -.88),
        flexL=44, flexR=52)
    # the chest goes first, the arms sweep round in front of it, the right leg flies up behind
    m.k(8, pelvis=(-4, 12, 0), chest=(-6, 34, 0), handL=(.44, .42, .02), handR=(-.42, .42, -.02), headown=.6, head=(0, 14, 0), look=(0, 3, .6), legL=(.05, .06, -.88), legR=(.06, -.46, -.82), flexL=46, flexR=54)
    m.k(12, pelvis=(-3, 6, 0), chest=(-4, 42, 0), handL=(.52, .20, -.24), handR=(-.50, .18, -.26), headown=1, head=(0, 22, 0), legL=(.07, .44, -.76), legR=(.07, -.40, -.84), flexL=40, flexR=52)
    m.k(16, pelvis=(-3, 0, 0), chest=(-4, 30, 0), handL=(.56, .06, -.16), handR=(-.55, .04, -.18), head=(0, 12, 0), legL=(.08, .60, -.62), legR=(.08, -.20, -.88), elbowL=62, elbowR=64, flexL=34, flexR=48)
    # hips, back, arms: one after the other they open, and the eyes find the ground
    m.k(20, pelvis=(-4, -6, 0), chest=(-6, 8, 0), handL=(.57, .10, .06), handR=(-.57, .06, .06), head=(0, -4, 0), legL=(.07, .46, -.76), legR=(.07, -.12, -.89), flexL=26, flexR=40)
    m.k(24, headown=0, look=(0, go + 1.6, .2), pelvis=(-6, -4, 0), chest=(-8, 2, 0), handL=(.54, .20, .18), handR=(-.54, .12, .18), elbowL=70, elbowR=74, legL=(.06, .32, -.84), legR=(.06, -.04, -.89), flexL=10, flexR=26)
    m.k(B, pelvis=(-9, 6, 0), chest=(-10, 12, 0), heelL=10, heelR=26, weight=.55, handL=(.54, .22, .04), handR=(-.54, .12, .04))
    m.k(B + 5, tumble=(0, 360, 0), heelL=0, heelR=22, sink=.50, pelvis=(-14, 26, 0), chest=(-20, 48, 0), look=(0, go + 3, 1.0), handL=(.48, .16, -.34), handR=(-.46, .06, -.36), elbowL=58, elbowR=60)
    m.k(B + 7, sink=.48, heelR=14).k(B + 12, sink=.20, heelR=0, pelvis=(-18, 11, 0), chest=(-25, 20, 0), look=(0, go + 4, 1.5), handL=(.42, .32, -.20), handR=(-.26, .28, -.26), elbowL=36, elbowR=42)
    m.step('R', B + 9, B + 15, m.home('R', (0, go)), lift=.03, heel=10).step('L', B + 12, B + 17, m.home('L', (0, go)), lift=.03, heel=8)
    m.event(4, 'leap', foot='r').event(B, 'land', foot='l').window('immune', 5, 23).cancel(B + 6, N).combo('GroundPound_Drop', 7, 25).cost(8, .3)
    m.guard(N, travel=go).k(N, tumble=(0, 360, 0))
    return seated(whirling(m, 1, 1, B), 'Jump_Apex', 1, B)


def back_flip():
    """A layout: hips forward, chest and arms thrown back into a long bow, and out of the bow both straight legs whip over like the end of a rope while
    the arms sweep wide round the sides. He lands low, one leg far behind, hands already up."""
    N, B, go = 50, 29, -1.45
    m = aloft('DoubleJump_BackFlip', N, 'Double jump: back flip', B, fwd=go)
    m.free('L', None, B, (.19, go + .22, 2), into=5).free('R', None, B, (-.21, go - .27, -38), into=5)
    # everything opens backwards from the hips up, the arms last
    m.k(4.5, pelvis=(-3, -12, 0), chest=(-4, -26, 0), look=(0, 3.4, 2.8), handL=(.36, .26, .42), handR=(-.36, .22, .42), elbowL=54, elbowR=58, **OPEN, legL=(.04, -.08, -.91), legR=(.05, -.24, -.88), flexL=48, flexR=52)
    m.k(8, pelvis=(0, -18, 0), chest=(0, -40, 0), headown=1, head=(0, -26, 0), handL=(.38, .02, .48), handR=(-.37, .06, .47), legL=(.05, -.30, -.87), legR=(.06, -.40, -.83), flexL=54, flexR=56)
    # the whip: the legs pass the hips, the chest comes after them, the arms sweep out and down
    m.k(12, pelvis=(0, -8, 0), chest=(0, -14, 0), head=(0, -18, 0), handL=(.56, .08, .18), handR=(-.55, .10, .16), legL=(.07, .18, -.90), legR=(.07, .0, -.92), flexL=50, flexR=54, elbowL=70, elbowR=72)
    m.k(16, pelvis=(0, -2, 0), chest=(0, 18, 0), head=(0, -10, 0), handL=(.53, .24, -.18), handR=(-.52, .24, -.20), legL=(.09, .60, -.66), legR=(.09, .40, -.80), flexL=46, flexR=50, elbowL=62, elbowR=64)
    m.k(19.5, pelvis=(-3, 2, 0), chest=(-3, 20, 0), head=(0, -14, 0), handL=(.54, .24, -.12), handR=(-.53, .18, -.12), legL=(.09, .58, -.68), legR=(.10, .22, -.86), flexL=34, flexR=42)
    # he sees the floor early, the rear leg opens first and further
    m.k(23, pelvis=(-8, 2, 0), chest=(-10, 12, 0), headown=0, look=(0, go + 1.0, .0), handL=(.55, .24, .06), handR=(-.54, .14, .08), legL=(.08, .40, -.79), legR=(.11, -.08, -.86), flexL=16, flexR=28)
    m.k(26, pelvis=(-14, 6, 0), chest=(-18, 14, 0), handL=(.52, .30, .10), handR=(-.50, .14, .14), elbowL=62, elbowR=72, legL=(.06, .34, -.80), legR=(.10, -.20, -.84), flexL=6, flexR=24)
    m.k(B, pelvis=(-18, 10, 0), chest=(-24, 20, 0), look=(0, go + 3.4, 1.0), heelL=8, heelR=30, weight=.42)
    # a deep bow stance that would hold a blow: lead palm out, rear fist at the ribs
    m.k(B + 5, tumble=(0, -360, 0), heelL=0, sink=.47, weight=.52, heelR=20, pelvis=(-26, 18, 0), chest=(-38, 34, -3), look=(0, go + 4, 1.4), handL=(.36, .40, -.20), handR=(-.36, .02, -.30), poseL='push', poseR='fist',
        gripL='balance', gripR='fist', elbowL=40, elbowR=40)
    m.k(B + 9, sink=.37, heelR=10, pelvis=(-24, 9, 0), chest=(-34, 16, 0), handL=(.33, .46, -.02), handR=(-.27, .14, -.20), elbowL=34, elbowR=36)
    m.step('R', B + 11, B + 17, m.home('R', (0, go)), lift=.03, heel=10).step('L', B + 14, B + 19, m.home('L', (0, go)), lift=.03, heel=8)
    m.k(B + 14, sink=.16, heelR=0, pelvis=(-21, 5, 0), chest=(-29, 11, 0), handL=(.38, .38, -.06), handR=(-.20, .28, -.16), gripL='soft', gripR='soft', poseL='guard', poseR='guard_rear', look=(0, go + 4, 1.6))
    m.event(5, 'leap', foot='r').event(B, 'land', foot='r').window('immune', 5, 24).cancel(B + 6, N).combo('GroundPound_Drop', 8, 25).cost(8, .3)
    m.guard(N, travel=go).k(N, tumble=(0, -360, 0))
    return seated(whirling(m, 1, 1, B), 'Jump_Apex', 1, B)


def side_flip_left():
    """A cartwheel that never touches the ground: the left arm cuts down, the straight right leg is flung up and over, the left one follows it, and at
    the top he is a wide open star. The legs come down one after the other as well, right foot, then left, a long way out to the side."""
    N, B, go = 50, 28, 1.65
    m = aloft('DoubleJump_SideFlip_Left', N, 'Double jump: side flip to the left', B, side=go)
    m.free('R', None, B, (go - .30, -.10, -34), into=5).free('L', None, B + 3, (go + .27, .12, 12), into=6)
    # leans away to the right with the arms high, then the left arm cuts down and the right leg goes
    m.k(4, pelvis=(-8, 0, -8), chest=(-18, -4, -14), look=(1.2, 4, 1.5), handL=(.42, .20, .40), handR=(-.44, .16, .36), elbowL=66, elbowR=70, **OPEN, legL=(.05, .02, -.90), legR=(.14, -.10, -.89), flexL=44, flexR=48)
    m.k(8, pelvis=(0, 0, 4), chest=(14, 8, 28), look=(2.4, 2.4, .6), handL=(.55, .18, -.16), handR=(-.36, .24, .42), elbowL=78, elbowR=62, legL=(.10, -.04, -.92), legR=(.58, .02, -.72), flexL=52, flexR=48)
    m.k(12, pelvis=(4, 2, 4), chest=(20, 18, 20), headown=1, head=(12, 10, 6), handL=(.56, .16, -.12), handR=(-.48, .22, .28), legL=(.34, .18, -.84), legR=(.62, .30, -.62), flexR=50, flexL=52)
    # the star, a little bent at the hips
    m.k(16, pelvis=(2, 2, 0), chest=(8, 22, 2), head=(4, 8, 0), handL=(.56, .20, -.02), handR=(-.56, .20, .06), legL=(.52, .40, -.65), legR=(.46, .38, -.70), elbowL=74, elbowR=72, flexL=50, flexR=46)
    m.k(19.5, pelvis=(-3, 2, -3), chest=(-10, 16, -10), head=(-6, 4, -4), handL=(.52, .20, .22), handR=(-.57, .14, -.04), legL=(.58, .32, -.66), legR=(.26, .18, -.86), flexL=46, flexR=36)
    # the right leg looks for the floor, the left one still sails behind it
    m.k(23, headown=0, look=(go + .4, 2.0, .2), pelvis=(-8, 4, -4), chest=(-22, 12, -12), handL=(.50, .20, .26), handR=(-.56, .10, -.04), elbowL=74, elbowR=78, legR=(.12, .06, -.88), flexR=20, legL=(.54, .24, -.70), flexL=36)
    m.k(B, pelvis=(-14, 6, -2), chest=(-26, 15, -6), look=(go * .8, 3.6, 1.0), heelR=16, weight=.05, sink=.12, legL=(.36, .18, -.78), flexL=14, handL=(.55, .20, .10), handR=(-.52, .14, -.10))
    m.k(B + 2, sink=.24).k(B + 3.5, heelR=0, heelL=4).k(B + 5, tumble=(0, 0, 360))
    m.k(B + 7, sink=.45, weight=.66, heelL=0, pelvis=(-10, 18, 4), chest=(-6, 36, 10), look=(go, 4, 1.3), handL=(.52, .24, -.18), handR=(-.36, .28, -.24), elbowL=62, elbowR=58)
    m.k(B + 12, sink=.28, weight=.44, pelvis=(-18, 9, -1), chest=(-26, 18, -2), handL=(.44, .34, -.10), handR=(-.24, .30, -.18), elbowL=40, elbowR=42, look=(go, 4, 1.5))
    m.step('L', B + 9, B + 16, m.home('L', (go, 0)), lift=.04, heel=10).step('R', B + 14, B + 20, m.home('R', (go, 0)), lift=.03, heel=10)
    m.event(5, 'leap', foot='r').event(B, 'land', foot='r').window('immune', 5, 23).cancel(B + 8, N).combo('GroundPound_Drop', 7, 24).cost(8, .3)
    m.guard(N, side=go).k(N, tumble=(0, 0, 360))
    return seated(whirling(m, 2, 1, B), 'Jump_Apex', 1, B)


def side_flip_right():
    """The other way he sails over as a stag: the arms swing across and open, the left leg sweeps round long and straight, the right knee is drawn up in
    front of it. Both feet hit the floor at once in a low wide stance that skids the weight onto the right leg."""
    N, B, go = 49, 29, -1.65
    m = aloft('DoubleJump_SideFlip_Right', N, 'Double jump: side flip to the right', B, side=go)
    m.free('L', None, B, (go + .27, .13, 6), into=6).free('R', None, B, (go - .29, -.08, -46), into=6)
    # both arms swing up over the left side, the hips are left behind
    m.k(4, pelvis=(-14, -2, 8), chest=(-4, -8, 14), look=(-.8, 4, 1.8), handL=(.42, .20, .42), handR=(-.36, .22, .44), elbowL=62, elbowR=58, **OPEN, legL=(.10, -.04, -.90), legR=(.05, -.10, -.90), flexL=48, flexR=50)
    m.k(8, pelvis=(-16, 2, -5), chest=(-34, 10, -26), look=(-2.4, 2.6, .8), handL=(.36, .34, .34), handR=(-.54, .20, -.16), elbowL=66, elbowR=70, legL=(.52, -.06, -.77), legR=(.10, .20, -.80), flexL=52, flexR=48)
    m.k(12, pelvis=(-14, 0, -4), chest=(-30, 20, -18), headown=1, head=(-12, 12, -6), handL=(.50, .26, .22), handR=(-.54, .20, -.14), legL=(.58, .10, -.70), legR=(.16, .50, -.44), kneeR=16, flexL=54, flexR=48)
    m.k(16, pelvis=(-10, 0, 0), chest=(-18, 22, -2), head=(-4, 8, 0), handL=(.56, .20, .04), handR=(-.55, .18, .0), elbowL=74, elbowR=74, legL=(.50, .20, -.74), legR=(.20, .54, -.34), kneeR=22, flexL=52, flexR=46)
    # both legs open together, wide
    m.k(20, pelvis=(-10, 0, 4), chest=(-10, 14, 10), head=(4, 2, 4), handL=(.57, .14, -.04), handR=(-.52, .20, .22), legL=(.36, .18, -.82), legR=(.32, .38, -.58), kneeR=16, flexL=34, flexR=32)
    m.k(24, headown=0, look=(go - .3, 1.8, .1), pelvis=(-12, 4, 4), chest=(-14, 12, 10), handL=(.56, .16, .02), handR=(-.52, .14, .24), elbowL=76, elbowR=78, legL=(.24, .16, -.85), legR=(.32, .12, -.79), flexL=12, flexR=16)
    m.k(B, pelvis=(-18, 9, 2), chest=(-20, 18, 4), look=(go, 3.4, 1.0), heelL=12, heelR=14, weight=.46, handL=(.54, .22, .06), handR=(-.54, .10, .10))
    m.k(B + 3, heelL=0, heelR=0).k(B + 5, tumble=(0, 0, -360))
    # the weight runs on into the right knee, the left leg brakes
    m.k(B + 6, sink=.50, weight=.24, pelvis=(-30, 22, -4), chest=(-46, 44, -10), look=(go, 4, 1.2), handL=(.34, .42, -.14), handR=(-.46, .06, -.26), poseL='push', poseR='press', elbowL=50, elbowR=54)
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
