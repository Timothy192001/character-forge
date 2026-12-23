"""Locomotion clips: how a fighter stands, walks, runs, turns, jumps and lands."""
import clips
import numpy as np

from motion.breathing import breathe, settle
from motion.chain import arrive, pose
from motion.clip import HOME, Clip
from motion.gait import Foot, gait
from motion.solver import CALF, FORE, HEEL, OFF, P0, STAGE, THIGH, UPPER
from motion.take import Take
from motion.vec import between, two_bone, unit
from moves.defence import POISED, ROOTED
from ws_channels import ease, flow_slopes, hermite, pchip


# ------------------------------------------------------------------------------------------------------------ arms and legs that swing
def loose(hand, elbow, palm=25., bend=6.):
    """Pose of a hand that simply goes on from its forearm, as in a relaxed arm: palm = 0 faces the body, + turns it backwards / down.
    bend: the fingers hang that many degrees towards the palm."""
    hand, shoulder = np.array([abs(hand[0]), *hand[1:]]), np.array([.231, 0, 0])
    e, want = np.radians(elbow), unit(hand - shoulder)
    pole = np.array([np.sin(e), -.30 - .8 * max(-want[2], 0) ** 2, -np.cos(e)])      # bends the elbow the way the solver does
    fore = unit(hand - two_bone(shoulder, hand, UPPER, FORE, pole, 12., 142.)[0])
    inward = unit(np.array([-1., 0, 0]) + fore * fore[0])
    p, b = np.radians(palm), np.radians(bend)
    face = inward * np.cos(p) + np.cross(inward, fore) * np.sin(p)
    return tuple(fore * np.cos(b) + face * np.sin(b)), tuple(face)


def around(a, b, c, d):
    """A smooth closed path through four places a quarter of a cycle apart: a function of the phase 0..1."""
    a, b, c, d = (np.asarray(v, float) for v in (a, b, c, d))
    return lambda u: ((a + b + c + d) + 2 * (a - c) * np.cos(2 * np.pi * u) + 2 * (b - d) * np.sin(2 * np.pi * u)
                      + (a + c - b - d) * np.cos(4 * np.pi * u)) / 4


def swing_arms(m, front, down, back, up, elbow=(20, 24, 30, 22), phase=.25, palm=15., bend=6., even=.94):
    """Arms of a gait: each hand goes round front, down (on its way back), back, up (on its way forward again), half a cycle apart. phase:
    when the left hand is in front. even: how big the right arm's swing is against the left one's; nobody is the same on both sides."""
    T, path, bow = m.frames - 1, around(front, down, back, up), around(*elbow)
    middle = path(np.arange(4)[:, None] / 4).mean(0)
    for s, sg, late, big in (('L', 1, 0., 1.), ('R', -1, .5, even)):
        for i in range(8):
            u = i / 8 - phase - late
            at, e = middle + (path(u) - middle) * big, float(bow(u))
            m.k(1 + T * i / 8, **{'hand' + s: at * (sg, 1, 1), 'elbow' + s: e, 'pose' + s: loose(at, e, palm, bend)})
    return m


def tip(v, pitch):
    """A (fwd, up) arrow of a foot after it has rolled over its toes by pitch degrees."""
    c, s = np.cos(np.radians(pitch)), np.sin(np.radians(pitch))
    return np.array([v[0] * c + v[1] * s, v[1] * c - v[0] * s])


class Limb(Foot):
    """A foot of `gait` whose way through the air comes from the angles of hip and knee as they are measured on people: the knee leads, the
    heel folds up behind and the shin swings out by itself. hip: where the hip joint is, (fwd, up, how far it bobs, share of the cycle at which
    it is lowest). roll: rows (share of the stance, pitch of the foot). swing: rows (share of the swing, thigh, knee, foot against the shin);
    thigh + is forward, foot + is pointed. Where the foot leaves and meets the ground, the angles are those of the standing leg."""
    BALL, HEEL = OFF['ball_l'][1:] * (-1, 1), HEEL[1:] * (-1, 1)                    # (fwd, up): ankle to ball, ball to the edge of the heel

    def __init__(self, foot, hip, roll, swing):
        self.__dict__.update(vars(foot))
        self.hip, self.roll, d = hip, np.array(roll, float), self.duty
        near = np.array([0, .05, .10])
        self.keys = np.concatenate([d * (1 - near[::-1]), [d + (1 - d) * r[0] for r in swing], 1 + d * near])
        self.bends = np.array([self.bend(p) for p in self.keys[:3]] + [r[1:] for r in swing] + [self.bend(p - 1) for p in self.keys[-3:]], float)
        self.slopes = flow_slopes(self.keys, self.bends, ())

    def stand(self, p):
        """(fwd, pitch) of the standing foot."""
        return self.at[1] + self.run[1] * (self.ahead - p / self.duty), float(pchip(self.roll[:, 0], self.roll[:, 1:], p / self.duty)[0])

    def joint(self, p):
        fwd, up, bob, low = self.hip
        return np.array([fwd, up - bob * np.cos(4 * np.pi * (p - low))])

    def bend(self, p):
        """Thigh, knee and foot of the standing leg."""
        x, pitch = self.stand(p)
        ball = np.array([x, P0['ball_l'][2]])
        if pitch < 0:
            ball = ball + self.HEEL - tip(self.HEEL, pitch)
        way = ball - tip(self.BALL, pitch) - self.joint(p)
        r = min(np.hypot(*way), THIGH + CALF - 1e-4)
        knee = np.degrees(np.arccos((r * r - THIGH ** 2 - CALF ** 2) / (2 * THIGH * CALF)))
        thigh = np.degrees(np.arctan2(way[0], -way[1]) + np.arcsin(CALF * np.sin(np.radians(knee)) / r))
        return thigh, knee, pitch + thigh - knee

    def __call__(self, f):
        p = float(self.phase(f))
        if p <= self.duty:
            x, pitch = self.stand(p)
            return np.array([self.at[0], x, 0., self.yaw, pitch, 0.])
        u = (p - self.duty) / (1 - self.duty)
        thigh, knee, flex = hermite(self.keys, self.bends, self.slopes, np.array([p]))[0]
        a, b, pitch = np.radians(thigh), np.radians(thigh - knee), knee - thigh + flex
        ball = self.joint(p) + THIGH * np.array([np.sin(a), -np.cos(a)]) + CALF * np.array([np.sin(b), -np.cos(b)]) + tip(self.BALL, pitch)
        if pitch < 0:
            ball = ball - self.HEEL + tip(self.HEEL, pitch)
        return np.array([self.at[0] + np.sign(self.at[0]) * self.out * np.sin(np.pi * u) ** 2, ball[0], ball[1] - P0['ball_l'][2], self.yaw, pitch,
                         pitch * float(ease(u / .3))])


def stride(m, speed, hip=None, roll=None, swing=None, **how):
    """gait() with the natural leg swing of Limb and an event for every footfall."""
    gait(m, speed, **how)
    T = m.frames - 1
    for f0, f1, *_ in list(m.airs):                               # a flight near the seam also counts for the frames on its other side
        m.air(f0 - T, f1 - T).air(f0 + T, f1 + T)
    for s, foot in m.paths.items():
        if swing:
            m.paths[s] = Limb(foot, hip, roll, swing)
        for f in range(1, m.frames):
            if foot.phase(f) < 1 / T - 1e-9:
                m.event(f, 'step', foot=s.lower())
    return m


def twice(m, speed, **how):
    """The feet of a loop that holds two quick cycles instead of one."""
    half = stride(Clip('half', m.frames // 2 + 1, loop=True), speed, **how)
    T, t = half.frames - 1, np.arange(1, m.frames + 1)
    m.paths, m.belt, m.loads, m.free_heels, m.auto_root = half.paths, half.belt, half.loads, half.free_heels, False
    for f0, f1, *_ in half.airs:
        m.air(f0 + T, f1 + T)
    m.airs = [*half.airs, *(a for a in m.airs if a not in half.airs)]
    for foot in m.paths.values():
        on = t[foot.phase(t) <= foot.duty + 1e-9]
        foot.stands = [[int(r[0]), int(r[-1])] for r in np.split(on, np.flatnonzero(np.diff(on) > 1) + 1)]
    for e in half.events:
        m.event(e['frame'], e['name'], foot=e['foot']).event(e['frame'] + T, e['name'], foot=e['foot'])
    return m


def roll_on(m, back=-.08, front=.06):
    """The pressure under a walking foot travels from the heel to the toes, which is what keeps the body going at an even pace."""
    both = 2 * m.paths['L'].duty - 1                              # share of a step in which both feet stand
    return m.wave('lean', (0, 1), 2, 0, lambda u: np.interp(u, (0, both, 1), (front, back, front)))


# ------------------------------------------------------------------------------------------------------------ forward gaits
HALF_OPEN = ((.36, .30, .42, .36, .47, .42, .52, .46, .55), (3, 2, 0, -2, -4))         # the hand of a relaxed arm


def steady(m, turn, phase, nod, bob):
    """The head of a walker or runner stays on its target although the shoulders under it turn by `turn` degrees (with that phase): the neck
    takes back the last tenth, and the face tips down by `nod` as the body rises (bob: phase of that), so that the eyes stay on one place."""
    return m.wave('look', (-.0135 * turn, 0, 0), 1, phase).wave('nod', nod, 2, bob)


def walk():
    m = Clip('Walk_Forward', 33, 'Walk', loop=True)
    stride(m, (0, 1.45), hip=(0, 1.04, .015, .05), duty=.605, wide=.075, ahead=.525, yaw=(6, -7), out=.012,
           roll=((0, -20), (.14, 0), (.53, 0), (.82, 17), (1, 62)),
           swing=((.24, 6, 58, 9), (.42, 19, 64, 0), (.68, 28.5, 37, -4), (.89, 27.5, 11, -2)))
    m.k(1, sink=.034, lean=(0, .066), pelvis=(0, 4.5, 0), chest=(0, 9.5, 0), look=(0, 9, 1.60), gripL=HALF_OPEN, gripR=HALF_OPEN)
    swing_arms(m, (.222, .335, -.405), (.285, .11, -.515), (.295, -.135, -.515), (.285, .07, -.53), elbow=(26, 26, 30, 27), phase=.52, palm=20)
    # the weight drops onto the front leg and is lifted over it; the hips turn with the leg that reaches and hang on the side that swings
    roll_on(m).wave('sink', .018, 2, .15).wave('pelvis', (6, 0, 0), 1, .75).wave('pelvis', (0, 0, -5), 1, .10).wave('pelvis', (0, 1.2, 0), 2, .1)
    m.wave('chest', (9.5, 0, 0), 1, .23).wave('chest', (0, 0, 2.4), 1, .08).wave('chest', (0, 1.5, 0), 2, .07)
    m.wave('shrugL', 1.6, 1, .30).wave('shrugR', 1.6, 1, .80)
    steady(m, 9.5, .23, 1.3, .72)
    return m


def jog():
    m = Clip('Jog_Forward', 23, 'Jog', loop=True)
    stride(m, (0, 3.4), hip=(0, 1.015, .026, .15), duty=.34, wide=.065, ahead=.44, yaw=(5, -6), out=.02,
           roll=((0, -8), (.2, 0), (.5, 2), (.78, 24), (1, 56)),
           swing=((.12, -22, 32, 26), (.28, -6, 66, 18), (.45, 14, 92, 12), (.75, 40, 62, 3), (.92, 33, 28, 2)))
    m.grounded = False
    m.k(1, sink=.042, lean=(0, .15), pelvis=(0, 12.5, 0), chest=(0, 23, 0), look=(0, 9, 1.5), gripL=HALF_OPEN, gripR=HALF_OPEN)
    swing_arms(m, (.19, .37, -.12), (.285, .155, -.35), (.34, -.15, -.33), (.295, .115, -.36), elbow=(30, 36, 46, 36), phase=.31, palm=12)
    m.wave('pelvis', (8, 0, 0), 1, .95).wave('pelvis', (0, 0, -4), 1, .10).wave('chest', (-14, 0, 0), 1, .93).wave('chest', (0, 0, 2), 1, .08)
    m.wave('pelvis', (0, 2, 0), 2, .3).wave('chest', (0, 2.2, 0), 2, .2)
    m.wave('shrugL', 2.2, 2, .12).wave('shrugR', 2.2, 2, .16)                       # the shoulders give at every footfall
    steady(m, -14, .93, 1.4, .39)
    return m


def sprint():
    m = Clip('Sprint_Loop', 19, 'Sprint', loop=True)
    stride(m, (0, 6.6), hip=(.03, 1.012, .024, .11), duty=.215, wide=.055, ahead=.42, yaw=(4, -4), out=.02,
           roll=((0, 7), (.3, 2), (.55, 9), (.8, 32), (1, 58)),
           swing=((.13, -27, 34, 30), (.24, -10, 76, 22), (.40, 22, 112, 14), (.66, 74, 88, 4), (.86, 53, 46, 6), (.95, 38, 31, 11)))
    m.grounded = False                                            # he falls into the run: the push comes from far behind the toes
    m.k(1, sink=.075, lean=(0, .17), pelvis=(0, 21, 0), chest=(0, 39, 0), look=(0, 9, 1.2), gripL=HALF_OPEN, gripR=HALF_OPEN)
    swing_arms(m, (.18, .39, .035), (.325, .11, -.33), (.345, -.265, -.30), (.335, .07, -.35), elbow=(27, 38, 57, 38), palm=8)
    m.wave('pelvis', (13, 2, 3.5), 1, 0.).wave('chest', (-21, 0, -4), 1, -.02).wave('chest', (0, 1.8, 0), 2, .3)
    m.wave('shrugL', 2.4, 2, .12).wave('shrugR', 2.4, 2, .16)
    steady(m, -21, -.02, 1.4, .53)
    return m


# ------------------------------------------------------------------------------------------------------------ gaits on guard
def ready(m, bounce=.014, late=.12, **keys):
    """The upper body of a fighter who moves with his hands up: a loose guard that gives a little with every step, the hands last."""
    m.k(1, **{**dict(pelvis=(-11, 4, 0), chest=(-19, 9, 0), look=(0, 6, 1.6), handL=(.36, .36, -.10), handR=(-.19, .31, -.16), elbowL=26, elbowR=32), **keys})
    m.wave('handL', (.010, .012, bounce), 2, late).wave('handR', (-.008, .010, bounce * .85), 2, late + .07)
    m.wave('shrugL', 1.8, 2, late).wave('shrugR', 1.8, 2, late + .05).wave('nod', .8, 2, late + .1).wave('chest', (0, 1., 0), 2, late - .05)
    return m.wave('handL', (.012, -.022, 0), 1, .30).wave('handR', (.010, .024, 0), 1, .34)


def walk_back():
    """Gives ground without turning away: the toes feel for the floor behind him, the heel comes down, the front foot peels off last."""
    m = Clip('Walk_Back', 31, 'Walk backwards', loop=True)
    stride(m, (0, -1.15), hip=(0, 1.0, .012, .06), duty=.62, wide=.10, ahead=.42, yaw=(3, -20), out=.01,
           roll=((0, 34), (.22, 9), (.42, 0), (.84, 0), (1, -13)),
           swing=((.22, 21, 35, -8), (.52, 9, 58, -2), (.82, -11, 43, 8)))
    roll_on(m, .05, -.08).wave('sink', .012, 2, .15).wave('pelvis', (4, 0, 0), 1, .25).wave('pelvis', (0, 0, -3), 1, .10).wave('chest', (-3.5, 0, 0), 1, .22).wave('chest', (0, 0, 1.4), 1, .1)
    return ready(m, sink=.065, lean=(0, .075))


def aside(name, title, way):
    """Step and close to the side (way = 1: left): the leading foot reaches out, the other one follows and never crosses it."""
    m = Clip(name, 23, title, loop=True)
    stride(m, (1.1 * way, 0), duty=.61, wide=.30, fwd=(.10, -.10), yaw=(4, -22), lift=.075, strike=-10, push=26, ahead=.5, peak=.45, out=0)
    m.wave('sink', .022, 2, .20).wave('pelvis', (0, 0, 2.6 * way), 2, .62).wave('chest', (0, 0, -2.2 * way), 2, .55).wave('pelvis', (3.5, 0, 0), 1, .1)
    return ready(m, sink=.115, pelvis=(-10, 5, 0), chest=(-18, 10, 1.5 * way))


def walk_left():
    return aside('Walk_Left', 'Walk to the left', 1)


def walk_right():
    return aside('Walk_Right', 'Walk to the right', -1)


def jog_back():
    m = Clip('Jog_Back', 21, 'Jog backwards', loop=True)
    stride(m, (0, -2.6), hip=(0, .99, .022, .17), duty=.36, wide=.085, ahead=.40, yaw=(3, -16), out=.02,
           roll=((0, 40), (.3, 14), (.6, 5), (1, 3)),
           swing=((.18, 27, 46, 8), (.48, 24, 80, 10), (.8, -2, 66, 16)))
    m.grounded = False
    m.wave('pelvis', (6, 0, 0), 1, .45).wave('pelvis', (0, 0, -2.5), 1, .08).wave('chest', (-6, 0, 0), 1, .42).wave('chest', (0, 1.6, 0), 2, .2)
    return ready(m, .02, .30, sink=.075, lean=(0, .03), pelvis=(-9, 8, 0), chest=(-16, 15, 0))


def skip(name, title, way):
    """Two quick side steps with a small flight (way = 1: left): the rear foot kicks the ground away, the front foot catches the body."""
    m = Clip(name, 23, title, loop=True)
    twice(m, (2.8 * way, 0), duty=.40, wide=.30, fwd=(.08, -.08), yaw=(6, -20), lift=.085, strike=-14, push=34, ahead=.5, peak=.45, out=0,
          offset=.42 if way > 0 else .58)
    m.wave('pelvis', (0, 0, 3 * way), 2, .62).wave('chest', (0, 0, -2 * way), 2, .55).wave('chest', (3, 0, 0), 1, .1)
    return ready(m, .02, .30, sink=.12, pelvis=(-9, 6, 2 * way), chest=(-16, 12, 4 * way))


def jog_left():
    return skip('Jog_Left', 'Side steps to the left', 1)


def jog_right():
    return skip('Jog_Right', 'Side steps to the right', -1)


# ------------------------------------------------------------------------------------------------------------ standing on guard
def idle(name, frames, title, breaths=1, deep=1., late=.0, **stance):
    """A combat stance to fall back to: wide, knees bent, the weight low. Give it `feet` to stand wider than the shared guard.
    The chest opens with every breath (deep: how much), the shoulders and hands ride on it a moment later, the head stays where it was."""
    m = Clip(name, frames, title, loop=True, start=stance)
    m.blend = .2
    breathe(m, breaths, deep, late)
    return m.cancel(1, frames).cost(0, 0)


def idle_earth():
    """Sits low over both feet like a boulder. The open hands lie on the air over the ground, rise with the breath and press it down
    again; once in the loop the weight grinds from one foot to the other."""
    m = idle('Idle_Earth', 103, 'Earth idle', 1, 1.9, feet=ROOTED, sink=.235, weight=.5, lean=(0, .005), pelvis=(-19, 6, 0), chest=(-22, 13, 0), look=(0, 5, 1.45), nod=0,
             handL=(.45, .30, -.31), handR=(-.36, .25, -.36), elbowL=48, elbowR=54, gripL='splay', gripR='splay',
             poseL=((-.12, .93, .22), (.05, .20, -.97)), poseR=((-.05, .95, .18), (.05, .16, -.98)))
    m.flow(drag=16, alive=.6)
    m.wave('weight', .16, 1, .06).wave('pelvis', (2.6, 0, 1.5), 1, .02).wave('chest', (3.4, 0, -1.3), 1, -.07)
    m.wave('handL', (.012, .022, -.030), 1, .52).wave('handR', (.010, .018, -.032), 1, .47)
    m.wave('curlL', .10, 1, .30).wave('curlR', .10, 1, .24)
    return m


def idle_stone():
    """A heavyweight behind his fists: chin down, forearms up, the shoulders roll slowly from side to side and the lead fist measures."""
    m = idle('Idle_Stone', 91, 'Stone idle', 2, 1., feet=ROOTED, sink=.190, weight=.5, pelvis=(-20, 4, 0), chest=(-26, 14, 0), look=(0, 4.5, 1.5), nod=3,
             handL=(.27, .345, .035), handR=(-.135, .245, .005), elbowL=24, elbowR=24, gripL='fist', gripR='fist',
             poseL=((-.10, .42, .90), (-.80, .45, -.30)), poseR=((.02, .36, .93), (-.86, .34, -.30)))
    m.flow(drag=11, alive=.6)
    m.wave('weight', .19, 1, .0).wave('pelvis', (3.5, 0, 2.4), 1, -.03).wave('chest', (6, 0, 3.4), 1, -.08).wave('sink', .017, 2, .10)
    m.wave('handL', (-.010, .020, .012), 1, .40).wave('handR', (-.008, .016, -.014), 1, .85).wave('elbowL', 5, 1, .2).wave('elbowR', 5, 1, .7)
    m.k(1, heelR=5).wave('heelR', 5, 1, .0)
    return m


def idle_water():
    """Never still: the weight pours from foot to foot, and the two hands, one high and one low, follow it round in slow circles."""
    m = idle('Idle_Water', 103, 'Water idle', 1, 1.4, feet=POISED, sink=.140, weight=.45, pelvis=(-22, 3, 0), chest=(-28, 6, 0), look=(0, 5, 1.55),
             handL=(.36, .42, .10), handR=(-.21, .33, -.27), elbowL=44, elbowR=40, gripL='water', gripR='water',
             poseL=((-.18, .62, .76), (-.25, .72, -.64)), poseR=((-.42, .90, .05), (-.08, .10, .99)))
    m.flow(drag=26, alive=.7)
    m.wave('weight', .25, 1, .0).wave('pelvis', (6, 0, 2.2), 1, -.02).wave('chest', (9, 0, -2.4), 1, -.09).wave('sink', .020, 2, .12)
    for s, sg, ph in (('L', 1, .0), ('R', -1, .5)):               # circles: up and down a quarter of a turn after to and fro
        m.wave('hand' + s, (.055, .030, 0), 1, ph - .14).wave('hand' + s, (0, .025, .050), 1, ph - .39).wave('elbow' + s, 8, 1, ph - .3)
    m.wave('curlL', .07, 1, .55).wave('curlR', .07, 1, .05)
    m.k(1, heelR=6).wave('heelR', 6, 1, .0)
    return m


def idle_fire():
    """Coiled on the balls of the feet: small quick bounces, no two alike, tight fists, and now and then the lead hand feints."""
    m = idle('Idle_Fire', 73, 'Fire idle', 2, 1., feet=POISED, sink=.130, weight=.47, lean=(0, .02), pelvis=(-24, 4, 0), chest=(-33, 11, 0), look=(0, 4.5, 1.58), nod=1,
             handL=(.33, .385, .015), handR=(-.115, .245, .015), elbowL=28, elbowR=22, gripL='fist', gripR='fist',
             poseL=((-.12, .62, .77), (-.90, .25, -.36)), poseR=((.0, .52, .85), (-.94, .16, -.28)))
    m.flow(drag=13, alive=.8)
    hop = lambda u: np.abs(np.sin(np.pi * u)) ** 1.4 - .45        # quick at the ground, a little hang at the top
    m.wave('sink', -.026, 6, .0, hop).wave('sink', .008, 2, .1).wave('chest', (0, -1.4, 0), 6, -.10, hop)
    m.k(1, heelL=9, heelR=24).wave('heelL', 8, 6, -.02, hop).wave('heelR', 9, 6, .0, hop)
    m.wave('handL', (0, .004, .013), 6, -.22, hop).wave('handR', (0, .004, .011), 6, -.28, hop)
    settle(m, .16, 1.6, .4).wave('weight', .09, 3, .1).wave('pelvis', (3, 0, 1.4), 3, .08).wave('chest', (4, 0, -1.2), 3, .02).wave('chest', (3, 0, 1.6), 1, .3)
    feint = lambda u: np.exp(-((u - .60) / .050) ** 2)
    m.wave('handL', (-.03, .085, .02), 1, 0, feint).wave('chest', (6, 1, 0), 1, .02, feint).wave('handR', (.01, -.03, .01), 1, 0, feint)
    return m


def idle_air():
    """Tall and light on the rear leg, the front foot only touches the ground with its ball. Open palms, one far out and one at the
    elbow, turn on the slow spiral that runs up through the spine."""
    m = idle('Idle_Air', 97, 'Air idle', 1, 1.2, sink=.040, weight=.30, pelvis=(-26, 0, 0), chest=(-34, 1, 0), look=(0, 6, 1.7), nod=0,
             handL=(.31, .455, .055), handR=(-.03, .325, -.135), elbowL=30, elbowR=46, gripL='balance', gripR='balance',
             poseL=((-.10, .42, .90), (-.42, .86, -.28)), poseR=((.02, .74, .66), (-.62, .45, -.64)), heelL=30)
    m.flow(drag=24, alive=.9)
    m.wave('weight', .07, 1, .2).wave('pelvis', (5, 0, -1.4), 1, .05).wave('chest', (11, 0, 2.6), 1, -.05).wave('chest', (0, 2.0, 0), 1, -.30).wave('sink', .010, 2, .1)
    m.wave('handL', (.020, .012, .030), 1, -.20).wave('handR', (.026, .012, -.026), 1, -.26).wave('heelL', 6, 1, .3).wave('elbowL', 6, 1, .1).wave('elbowR', 7, 1, .5)
    m.wave('curlL', .06, 1, .1).wave('curlR', .06, 1, .6)
    return m


# ------------------------------------------------------------------------------------------------------------ before the fight
def match_intro():
    """Waits on one knee with the right fist planted in the dirt and the head down. He breathes, looks up at the other one, drives up off the
    fist into a wide low stance, lets the hands circle in front of him and settles into the guard."""
    fist = ((.05, .30, -.95), (.10, -.95, -.30))
    m = Clip('Match_Intro', 100, 'Rises from one knee', start=dict(feet=((.22, .34, 12), (-.19, -.46, -6)), sink=.55, weight=.60, lean=(0, .06), pelvis=(-4, 54, -8), chest=(6, 97, -20), look=(-.1, 1.2, .1), nod=10,
             heelL=0, heelR=60, handL=(.33, .32, -.34), handR=(-.24, .36, -.44), elbowL=62, elbowR=30, gripL='soft', gripR='fist', poseL='down', poseR=fist))
    m.starts, m.blend = None, .2
    m.flow(drag=16, alive=.6)
    m.hold('R', -9, 44, (-.30, .40, .138), point=(0, .10, -1), palm=(0, -1, -.10), into=1, out=7)
    m.life, m.quiet = .9, ((-9, 36),)
    m.k(13, chest=(6, 92, -19), shrugL=9, shrugR=6, sink=.545).k(27, chest=(6, 98, -20), shrugL=0, shrugR=0, sink=.553, look=(-.1, 1.2, .1), nod=10)
    m.k(38, look=(0, 5, 1.5), nod=0, chest=(5, 95, -20), pelvis=(-4, 54, -8), sink=.55, weight=.60, heelR=60, handL=(.33, .32, -.34), poseL='down')       # the eyes first, nothing else moves yet
    m.k(44, sink=.54, weight=.68, lean=(0, .06), chest=(3, 84, -16), pelvis=(-6, 46, -5), gripL='fist')
    m.step('R', 47, 56, (-.36, -.22, -46), lift=.05, heel=20).step('L', 57, 63, (.33, .20, 12), lift=.05, heel=6, stamp=True)
    m.k(52, sink=.42, weight=.8, heelR=40, chest=(-24, 32, 0), pelvis=(-16, 16, 0), handL=(.32, .30, -.32), handR=(-.27, .30, -.36), elbowL=44, elbowR=42)
    m.k(58, sink=.30, weight=.42, heelR=0, chest=(-26, 14, 0), pelvis=(-20, 6, 0), handL=(.12, .36, -.20), handR=(-.10, .34, -.12), elbowL=50, elbowR=52, poseL='fist', poseR='fist')
    m.k(65, sink=.31, weight=.5, chest=(-20, 7, 0), pelvis=(-17, 4, 0), look=(0, 5, 1.5), handL=(.42, .34, .06), handR=(-.36, .28, -.02), elbowL=52, elbowR=54, gripL='claw', gripR='fist',
        poseL='push', poseR='fist')
    m.k(74, sink=.29, chest=(-24, 9, 0), pelvis=(-19, 4, 0), handL=(.38, .38, -.04), handR=(-.21, .29, -.14), elbowL=34, elbowR=38)
    m.k(79, chest=(-26, 3, 0), shrugL=5, shrugR=5).k(89, chest=(-26, 9, 0), shrugL=0, shrugR=0)      # one long breath before it starts
    m.k(82, sink=.22, weight=.5, handL=(.39, .36, -.08), handR=(-.19, .32, -.16), gripL='soft', gripR='soft', poseL='guard', poseR='guard_rear')
    m.step('L', 80, 87, HOME['L'], lift=.03, heel=8).step('R', 86, 94, HOME['R'], lift=.03, heel=10)
    m.jolt(63, .9).event(30, 'look').event(47, 'rise', hand='r').event(63, 'stamp', foot='l').cancel(66, 100).cost(0, 0)
    return m.guard(100)


# ------------------------------------------------------------------------------------------------------------ in the air
HANGING = dict(poseL=((-.05, .20, -.97), (-.98, .1, 0)), poseR=((-.05, .20, -.97), (-.98, .1, 0)))         # hands that swing past the thighs


def apex():
    """Hangs in the air: the left knee is up, the right leg trails, the arms are out like the pole of a rope walker."""
    m = Clip('Jump_Apex', 27, 'In the air', loop=True)
    m.free('L', None, None).free('R', None, None).float(-99, 999)
    handL, handR = (.55, .30, -.17), (-.65, -.07, .13)
    m.k(1, hips=(0, 0, 1.10), pelvis=(-9, 5, 3), chest=(-3, 13, -5), look=(0, 5, 1.0), handL=handL, handR=handR, elbowL=48, elbowR=78,
        poseL=loose(handL, 48, 62, -10), poseR=loose(handR, 78, 74, -12), gripL='balance', gripR='balance',
        legL=(.10, .30, -.52), kneeL=10, flexL=24, legR=(.05, -.16, -.76), kneeR=6, flexR=42, toeR=6)
    m.wave('handL', (.012, .02, .045), 1, .1).wave('handR', (.014, -.02, .05), 1, .45).wave('elbowL', 7, 1, .95).wave('elbowR', 7, 1, .3)
    m.wave('legL', (.008, .025, .02), 1, .6).wave('legR', (.006, -.03, .015), 1, .3).wave('flexL', 7, 1, .8).wave('flexR', 6, 1, .5)
    m.wave('chest', (2.5, 1.6, 1.5), 1, .7).wave('pelvis', (-1.5, 1.2, 1), 1, .55)
    m.blend = .15
    return m


def jump():
    """Deep dip with the arms swung back, then the arms tear him off the ground while hips, knees and ankles open one after the other."""
    m = Clip('Jump_Start', 20, 'Take-off')
    arrive(m, 20, 'Jump_Apex', 1)
    m.k(4, sink=.10, weight=.5, lean=(0, .01), pelvis=(-14, 10, 0), chest=(-19, 20, 0), look=(0, 3.6, 1.45), handL=(.42, .10, -.46), handR=(-.37, .06, -.47),
        elbowL=60, elbowR=62, **HANGING)
    m.k(8.5, sink=.44, lean=(0, .03), pelvis=(-8, 30, 0), chest=(-9, 52, 0), look=(0, 4, 1.30), handL=(.38, -.33, -.34), handR=(-.38, -.34, -.31), elbowL=118, elbowR=120,
        poseL=((.1, -.7, -.7), (-.75, .4, -.5)), poseR=((.1, -.7, -.7), (-.75, .4, -.5)), gripL='balance', gripR='balance', heelL=0, heelR=10)
    m.k(10.8, handL=(.36, .08, -.50), handR=(-.35, .04, -.51), elbowL=72, elbowR=74, **HANGING)
    m.k(13, handL=(.36, .50, .02), handR=(-.34, .46, .10), elbowL=36, elbowR=44, poseL=((-.05, .97, .2), (-.5, .15, -.85)), poseR=((-.05, .93, .35), (-.5, .3, -.8)))
    m.k(14, sink=-.145, heelL=58, heelR=58, pelvis=(-6, 3, 0), chest=(-6, 1, 0), look=(0, 5, 1.75))        # hips, knees and ankles are open before he leaves the ground
    m.air(14, None, gravity=.8, speed=4.3)                         # high, and a little lighter than life: he hangs
    m.free('L', 14, None).free('R', 14, None)
    m.k(16.5, legL=(.05, .04, -.92), legR=(.04, -.12, -.92), flexL=48, flexR=52, handL=(.54, .42, .02), handR=(-.48, .26, .30))
    m.event(14, 'leap', foot='r').cancel(15, 20).cost(4, .1)
    return m


def touching(name, frames, title, speed=0., **start):
    """A clip that takes over from the fall on the frame in which the feet touch: the balls of the feet are down, the body still falls."""
    m = Clip(name, frames, title, start={**pose('Jump_Apex', 1), 'feet': (HOME['L'], HOME['R']), 'legL': (.02, 0, -.9), 'legR': (.02, 0, -.9), 'kneeL': 8, 'kneeR': 8, 'flexL': 15,
                                         'flexR': 15, 'toeL': 0, 'toeR': 0, 'look': (0, 3.2, 1.0), **start})
    m.starts, m.still, m.blend, m.enter = None, [False, True], .08, (0, speed)
    return m


def land():
    """Comes down heavy: the balls of the feet touch, then knees, hips and arms swallow the fall into a wide deep crouch. The weight sits there
    for a moment before the legs lift it again."""
    wide = ((.25, .16, 8), (-.25, -.16, -38))
    m = touching('Land_Soft', 32, 'Weighted landing', feet=wide, sink=.03, weight=.5, heelL=26, heelR=32, pelvis=(-10, 7, 0), chest=(-12, 14, 0), handL=(.55, .28, .10), handR=(-.58, .13, .20))
    m.k(2, sink=.14).k(3, sink=.25).k(5, sink=.43, heelL=0, heelR=20, pelvis=(-11, 15, 0), chest=(-14, 20, 0))         # ankles and knees take the first of it ...
    m.k(8, sink=.55, lean=(0, .02), pelvis=(-13, 29, 0), chest=(-18, 41, 0), look=(0, 3.4, 1.2), handL=(.49, .20, -.30), handR=(-.46, .16, -.33), elbowL=66, elbowR=66)
    m.k(11, sink=.545, pelvis=(-13, 32, 0), chest=(-20, 54, 0), handL=(.44, .10, -.45), handR=(-.40, .10, -.47), **HANGING, gripL='balance', gripR='balance')     # ... then the back folds, the arms last
    m.k(14.5, sink=.48, heelR=12, pelvis=(-14, 28, 0), chest=(-20, 48, 0), look=(0, 3.6, 1.3))
    m.step('R', 18, 24, HOME['R'], lift=.03, heel=10).step('L', 22, 28, HOME['L'], lift=.03, heel=8)
    m.k(20, sink=.24, heelR=0, pelvis=(-18, 13, 0), chest=(-24, 22, 0), handL=(.43, .28, -.28), handR=(-.27, .24, -.34), elbowL=36, elbowR=44, look=(0, 4, 1.55))
    m.event(1, 'land', foot='r').jolt(5, .9).cancel(11, 32).cost(0, 0)
    return m.guard(32)


def roll():
    """Lands with too much speed to stop: the feet touch, the hands reach ahead, and he rolls along the left arm and shoulder, across the back
    to the right hip and onto his feet again."""
    m = touching('Land_Roll', 42, 'Landing with a shoulder roll', speed=1.9, feet=((.13, .34, 0), (-.14, .06, -14)), sink=.06, heelL=18, heelR=30, tumble=(0, -350, 0), pelvis=(-8, 6, 0),
                 chest=(-12, 16, 0), handL=(.42, .42, .06), handR=(-.36, .40, .04), look=(0, 3, .6))
    go = 2.85
    m.lie(11, 22, into=3, out=4, slip=False)
    m.free('L', 10, 25, m.home('L', (0, go)), into=4).free('R', 9, 25, (-.16, go + .05, -20), into=4)
    m.step('R', 30, 38, m.home('R', (0, go)), lift=.05)       # both feet land where they swing to, then one goes back into the guard
    m.k(3, sink=.18, tumble=(0, -343, 0))
    m.k(5, sink=.26, heelL=8, heelR=40, tumble=(0, -334, 0), pelvis=(-14, -2, 0), chest=(-26, 24, 0), handL=(.24, .50, .14), handR=(-.32, .48, .10), elbowL=80, elbowR=60)
    m.k(8, sink=.26, heelL=30, heelR=56, tumble=(0, -290, -10), pelvis=(-20, -8, 0), chest=(-40, 34, 0), handL=(.10, .46, .20), handR=(-.32, .44, .14), headown=0, elbowL=95)
    m.k(11, sink=.22, tumble=(0, -240, -28), pelvis=(-22, -18, 0), chest=(-44, 32, 0), headown=1, head=(-30, 42, 0), handL=(-.02, .38, .02), handR=(-.32, .36, .06), elbowL=85,
        legL=(.06, .14, -.80), legR=(.08, .10, -.72), kneeL=10, kneeR=10, flexL=45, flexR=40)
    m.k(15, tumble=(0, -176, -38), pelvis=(-10, -26, 0), chest=(-22, 34, 0), handL=(.30, .37, .06), handR=(-.36, .34, -.08), elbowL=70,
        legL=(.08, .44, -.50), legR=(.08, .32, -.36), flexL=25, flexR=25)
    m.k(19, tumble=(0, -112, -26), pelvis=(2, -20, 0), chest=(-4, 40, 0), head=(-10, 24, 0), handL=(.43, .32, -.18), handR=(-.43, .32, -.20),
        legL=(.08, .50, -.38), legR=(.08, .32, -.32), flexL=5, flexR=10)
    m.k(23, sink=.84, tumble=(0, -46, -8), pelvis=(-8, -8, 0), chest=(-8, 48, 0), headown=0, look=(0, 6, 1.0), handL=(.44, .42, -.04), handR=(-.42, .36, -.12), heelL=0, heelR=40,
        legL=(.10, .48, -.34), legR=(.10, .30, -.32))
    m.k(27, sink=.60, tumble=(0, -8, 0), heelR=36, pelvis=(-14, 22, 0), chest=(-16, 58, 0), look=(0, 6, 1.2), handL=(.42, .42, -.14), handR=(-.34, .36, -.24))
    m.k(32, sink=.36, tumble=(0, 0, 0), heelR=16, pelvis=(-19, 22, 0), chest=(-26, 42, 0), look=(0, 6, 1.5), handL=(.40, .36, -.28), handR=(-.27, .30, -.32))
    m.event(1, 'land', foot='l').event(11, 'roll', bone='upperarm_l').event(25, 'step', foot='l').window('immune', 4, 22).cancel(26, 42).cost(0, 0)
    return m.guard(42, travel=go)


# ------------------------------------------------------------------------------------------------------------ into the run and out of it
def leg(thigh, knee, flex, lean=0., out=.03):
    """A free leg from the angles of its joints: thigh from the vertical (+ forward), bend of the knee, foot (+ pointed). lean: how far the
    pelvis pitches on that frame. Returns the controls leg and flex."""
    a, b = np.radians(thigh + lean), np.radians(thigh + lean - knee)
    return dict(leg=(out, THIGH * np.sin(a) + CALF * np.sin(b), -THIGH * np.cos(a) - CALF * np.cos(b)), flex=flex)


def sided(s, controls):
    return {k + s: v for k, v in controls.items()}


def swinging(name, frame, s):
    """The free leg of another clip on one frame, as controls: `pose` only knows the feet that stand."""
    o, sg, i = clips.get(name), {'L': 1, 'R': -1}[s], frame - 1
    P, D = ({b: v[i] for b, v in d.items()} for d in (o.P, o.D))
    hip, k = P[f'thigh_{s.lower()}'], s.lower()
    way, side = D['pelvis'].T @ (P[f'foot_{k}'] - hip), D['pelvis'].T @ (P[f'calf_{k}'] - hip)
    level = between(np.array([0, 0, -1.]), unit(way))
    bow = level.T @ (side - unit(way) * (side @ unit(way)))
    calf, foot = D[f'calf_{k}'], D[f'foot_{k}']
    pitch = lambda M: float(np.degrees(np.arctan2(M[2, 1], M[1, 1])))
    return sided(s, dict(leg=way * STAGE * (sg, 1, 1), knee=sg * float(np.degrees(np.arctan2(bow[0], -bow[1]))), flex=pitch(calf.T @ foot),
                         toe=pitch(foot.T @ D[f'ball_{k}'])))


def pace(m, start, *rows, pull=1500):
    """The body runs through the clip with the given speed: rows of (frame, m/s forward), even changes between them. start: (lat, fwd) of its
    middle on the first of these frames. Returns where it is on the last one, as a distance forward."""
    f, v = np.array(rows, float).T
    t = np.arange(f[0], f[-1] + 1)
    speeds = np.interp(t, f, v)
    way = start[1] + np.r_[0, np.cumsum((speeds[1:] + speeds[:-1]) / 60)]
    for i, at in zip(t, way):
        m.k(i, aim=(start[0] * float(1 - ease((i - f[0]) / 8)), at, pull))
    return way[-1]


def arm(s, at, elbow, palm=8., bend=6.):
    """An arm that swings by itself: place of the hand (lat counted outward), elbow, and the hand goes on from the forearm."""
    return {'hand' + s: np.array(at) * ({'L': 1, 'R': -1}[s], 1, 1), 'elbow' + s: elbow, 'pose' + s: loose(at, elbow, palm, bend)}


FORWARD, BACK = ((.17, .42, .02), 24), ((.345, -.24, -.31), 62)                        # the ends of a hard arm swing


def sprint_start():
    """Drops into the direction of the run, the back foot shoves, a short step catches the fall, then the strides open up to full length."""
    m = Clip('Sprint_Start', 28, 'From the guard into the sprint')
    end = pace(m, (.02, -.055), (3, 0), (11, 2.9), (16, 4.9), (19, 4.9), (23, 6.6), (28, 6.6))
    to = arrive(m, 28, 'Sprint_Loop', 1, at=(0, end - .134))
    m.k(28, **swinging('Sprint_Loop', 1, 'L'), **swinging('Sprint_Loop', 1, 'R')).k(1, aim=(.02, -.057, 0))
    m.grounded = False
    m.step('L', 4, 11, (.10, .44, 2), lift=.07, heel=20)
    m.free('R', 11.5, 19, (-.07, 1.70, -6), out=2, into=2.5).free('R', 22.5, None, out=2).free('L', 16, 28, to['L'], out=2.5, into=2).air(16, 19).air(23, 28)
    m.k(4, sink=.12, heelR=18, pelvis=(-18, 16, 0), chest=(-18, 26, 0), look=(0, 5, 1.35))
    m.k(8, sink=.20, heelR=50, pelvis=(-12, 30, 0), chest=(6, 52, 0), **arm('L', *BACK), **arm('R', *FORWARD), gripL=HALF_OPEN, gripR=HALF_OPEN)
    m.k(11.5, **arm('L', (.33, .10, -.30), 42), **arm('R', (.32, .10, -.30), 42)).k(12, sink=.10, heelR=58, heelL=2).k(13, heelL=8)
    m.k(15, pelvis=(10, 29, 0), chest=(-20, 51, 0), **arm('L', *FORWARD), **arm('R', *BACK))
    m.k(16, sink=.09, heelL=58).k(19, sink=.12, heelR=0, **arm('L', (.33, .10, -.30), 42), **arm('R', (.32, .10, -.30), 42)).k(21, sink=.14, heelR=12)
    m.k(23, sink=.09, heelR=58, pelvis=(-10, 24, 0), chest=(18, 45, 0), **arm('L', *BACK), **arm('R', *FORWARD)).k(26, **arm('L', (.35, -.02, -.34), 44))
    for f, thigh, knee, flex in ((12.4, -30, 24, 44), (13.4, -16, 54, 34), (15, 26, 100, 14), (16.6, 70, 92, 6), (18.2, 48, 40, 6), (23.4, -34, 20, 46), (24.8, -24, 50, 32), (26.4, -4, 90, 18)):
        m.k(f, **sided('R', leg(thigh, knee, flex, 26)))
    for f, thigh, knee, flex in ((17.6, -26, 56, 32), (20, 14, 110, 14), (23.4, 73, 88, 4), (26, 53, 46, 6), (27.2, 38, 31, 11)):
        m.k(f, **sided('L', leg(thigh, knee, flex, 20)))
    m.event(4, 'push', foot='r').event(11, 'step', foot='l').event(19, 'step', foot='r').event(28, 'step', foot='l').cancel(8, None).cost(5, 0)
    return m


def sprint_stop():
    """Throws the hips back and the heels in: right, left, right, each step shorter and lower, the arms out for balance, then he settles."""
    m = Clip('Sprint_Stop', 40, 'Hard stop from the sprint', start=pose('Sprint_Loop', 1))
    m.starts, m.still, m.grounded = ('Sprint_Loop', 1), [False, True], False
    end = pace(m, (0, .134), (1, 6.65), (5, 6.5), (8, 6.1), (14, 3.5), (21, .9), (27, 0))
    go = end + .057
    m.k(33, aim=(.02, end, 0)).k(1, **swinging('Sprint_Loop', 1, 'L'), **swinging('Sprint_Loop', 1, 'R'))
    m.free('R', None, 8, (-.11, 2.32, -12), into=2).free('L', 4, 14, (.13, 3.27, -8), out=2, into=2).air(5, 8)
    m.step('R', 15, 22, m.home('R', (0, go)), lift=.07, heel=20).step('L', 23, 31, m.home('L', (0, go)), lift=.05, heel=14)
    for f, thigh, knee, flex in ((3, 38, 104, 10), (5, 66, 80, -4), (7, 46, 22, -14)):
        m.k(f, **sided('R', leg(thigh, knee, flex, 4)))
    for f, thigh, knee, flex in ((4.5, -31, 16, 40), (6.2, -20, 56, 26), (8.8, 14, 92, 8), (11.5, 56, 66, -10), (13.2, 48, 22, -16)):
        m.k(f, **sided('L', leg(thigh, knee, flex, -8)))
    m.k(3, **arm('L', (.36, .06, -.33), 48)).k(4, heelL=20).k(5, sink=.08, heelL=52, pelvis=(8, 6, 0), chest=(-8, 14, 0), look=(0, 9, 1.35))
    m.k(8, sink=.17, heelR=-20, pelvis=(12, -10, 0), chest=(4, -6, 0), handL=(.46, .30, -.22), handR=(-.50, .16, -.24), elbowL=46, elbowR=52,
        poseL='balance', poseR='balance', gripL='balance', gripR='balance')
    m.k(10, heelR=0).k(14, sink=.27, heelR=26, heelL=-20, pelvis=(-24, -12, 0), chest=(-14, -8, 0), handL=(.55, .40, .02), handR=(-.58, .08, -.13), elbowL=58, elbowR=62)
    m.k(16, heelL=0).k(19, sink=.36, pelvis=(-30, 6, 0), chest=(-30, 20, 0), look=(0, 9, 1.3), handL=(.50, .40, -.14), handR=(-.52, .22, -.20))
    m.k(27, sink=.20, heelR=6, pelvis=(-24, 8, 0), chest=(-32, 18, 0), look=(0, go + 4, 1.55), handL=(.42, .34, -.24), handR=(-.28, .28, -.28), elbowL=36, elbowR=44)
    m.event(1, 'step', foot='l').event(8, 'skid', foot='r').event(14, 'skid', foot='l').event(22, 'step', foot='r').event(31, 'step', foot='l')
    return m.cancel(16, 40).cost(0, 0).guard(40, travel=go)


# ------------------------------------------------------------------------------------------------------------ turning on the spot
def turn_round(name, frames, title, steps, angles):
    """Turns to the left with small steps. steps: rows (foot, lifts, lands, how far round it then stands). angles: rows (frame, eyes, chest,
    hips), all in degrees from where they were: the eyes find the new direction first, the hips come last."""
    m = Clip(name, frames, title)
    for s, f0, f1, at in steps:
        m.step(s, f0, f1, m.home(s, turn=at), lift=.05, heel=16).event(f1, 'step', foot=s.lower())
    for f, eyes, chest, hips in angles:
        a = np.radians(eyes)
        m.k(f, look=(4 * np.sin(a), 4 * np.cos(a), 1.6), chest=(chest - 27, 10, 2.5), pelvis=(hips - 20, 5, 1.5), sink=.07)
    middle = angles[len(angles) // 2][0]
    m.k(middle, handL=(.34, .33, -.15), handR=(-.20, .30, -.20), elbowL=34, elbowR=40)       # the arms come in, so he turns faster
    return m.cancel(steps[-1][1], frames).cost(0, 0).guard(frames, turn=angles[-1][1])


def pivot_90():
    return turn_round('Pivot_90', 26, 'Quarter turn to the left', (('L', 3, 9, 66), ('R', 9, 15, 90), ('L', 16, 21, 90)),
                      ((4, 50, 6, 1), (8, 92, 42, 22), (13, 92, 82, 64), (18, 90, 93, 90)))


def pivot_180():
    return turn_round('Pivot_180', 34, 'Half turn to the left', (('L', 3, 9, 78), ('R', 9, 15, 128), ('L', 15, 21, 180), ('R', 21, 27, 180)),
                      ((4, 62, 8, 2), (8, 118, 48, 26), (13, 168, 104, 78), (18, 184, 152, 132), (24, 180, 184, 180)))


CLIPS = dict(Match_Intro=match_intro, Idle_Earth=idle_earth, Idle_Stone=idle_stone, Idle_Water=idle_water, Idle_Fire=idle_fire, Idle_Air=idle_air,
             Walk_Forward=walk, Walk_Back=walk_back, Walk_Left=walk_left, Walk_Right=walk_right, Jog_Forward=jog, Jog_Back=jog_back, Jog_Left=jog_left, Jog_Right=jog_right,
             Sprint_Loop=sprint, Jump_Apex=apex, Jump_Start=jump, Land_Soft=land, Land_Roll=roll, Sprint_Start=sprint_start, Sprint_Stop=sprint_stop,
             Pivot_90=pivot_90, Pivot_180=pivot_180)
