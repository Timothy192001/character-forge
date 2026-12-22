"""Two finished clips to learn the language from: a jab with a step, and a jumping spin kick. Not part of the library."""
from motion.clip import Clip


def jab():
    """Weight goes back for a moment, the front foot steps in, and the fist lands together with the foot."""
    m = Clip('Example_Jab', 30, 'Left jab')
    m.k(5, weight=.30, sink=.045, pelvis=(-32, 3, 0), chest=(-46, 7, 2), handL=(.27, .26, -.14), handR=(-.17, .30, -.12),
        gripL='fist', gripR='fist', poseL='fist', poseR='fist', elbowL=18)
    m.step('L', 5, 11, (.150, .43, -6), lift=.05, heel=-8)        # heel first
    m.k(11, weight=.70, sink=.075, pelvis=(2, 5, 0), chest=(16, 12, -2), handL=(.05, .60, .02), handR=(-.17, .22, -.10),
        poseL=((-.02, 1., 0.), (0., 0., -1.)), elbowL=52, heelR=22)
    m.stop(11, 'handL')                                           # a real stop: here the fist hits
    m.jolt(11, .5)
    m.k(15, weight=.62, handL=(.06, .57, .0), chest=(10, 11, -1))
    m.step('R', 14, 21, m.home('R', (0, .28)), lift=.05)          # the back foot follows to its place in the guard
    m.k(20, weight=.45, handL=(.30, .32, -.10), gripL='soft', gripR='soft')
    m.guard(30, travel=.28)                                       # the front foot already stands where the guard wants it
    return (m.event(11, 'fire_jab', hand='l').hit(11, 13, 'hand_l', .28, reach=2.2, damage=8, push=.3)
            .cancel(16, 30, 'any').cost(6, .25))


CLIPS = {'Example_Jab': jab}
