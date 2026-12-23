"""Water and ice. Water never stops: big circles, the weight pours from foot to foot, the waist leads and the hands trail. Ice is the
same water that suddenly snaps still: the hands come to a hard stop with stiff, open fingers."""
import numpy as np

from motion.clip import adopt
from motion.impact import Grounded
from moves_water import column_height, rising_column
from ws_channels import ease

PALM = ((.16, .42, .90), (-.06, .90, -.42))                       # a pushing palm, seen from the chest
ICE = ((.24, .55, .80), (.02, .82, -.57))                         # a palm that stops hard, fingers spread
SPEAR = ((-.04, 1., .04), (-.35, .0, -.94))                       # a flat hand like a blade of ice


def water(name, frames, title, drag=26., **more):
    """An empty clip that flows like water: soft wrists that trail the arm."""
    m = Grounded(name, frames, title, **more).flow(drag=drag)
    m.life = .85
    return m


def closing(m, f0, f1, side=0., turn=0., **k):
    """The end of every tai chi form, instead of just letting go: the arms open to the sides (f0), sink past the hips and press the water down in
    front of the belly (f1) while the knees give and the weight pours once more from the front foot to the back. The guard rises out of that."""
    m.k(f0, handL=(.54, .26, -.06), handR=(-.48, .24, -.10), poseL=((.50, .80, -.10), (.15, -.10, -.98)), poseR=((.50, .80, -.10), (.15, -.10, -.98)), elbowL=46, elbowR=50,
        gripL='water', gripR='water')
    k = {**dict(weight=.38, sink=.135, pelvis=(-20 + turn, 5, -1), chest=(-29 + turn, 11, -3), handL=(.31, .25, -.33), handR=(-.27, .22, -.35), elbowL=42, elbowR=46,
                gripL='soft', gripR='soft', heelL=0, heelR=0, poseL=((-.42, .88, -.12), (.0, -.12, -.99)), poseR=((-.42, .88, -.12), (.0, -.12, -.99))), **k}
    return m.k(f1, **k)


def shiver(f0, f1, phase=0., size=.003):
    """A small tremble between two frames, for hands that hold against something."""
    return lambda f: size * np.clip(min(f - f0, f1 - f) / 2, 0, 1) * np.array(
        [np.sin(f * 2.1 + phase), 1.3 * np.sin(f * 1.7 + 1 + phase), np.sin(f * 1.9 + 2 + phase)])


def water_jet_burst():
    """Rolls back onto the rear leg, draws a circle down to the hip, and pours it out through both palms with a long step in and back."""
    m = water('Water_Jet_Burst', 43, 'Water jet burst')
    m.step('L', 9, 16.5, (.165, .56, 0), lift=.085, heel=-9).pivot('R', 14, 21, -12)
    m.step('L', 32, 40, m.home('L'), lift=.05, heel=16).pivot('R', 31, 39, -34)
    m.k(3, weight=.88, sink=.015, pelvis=(-12, 0, 1), chest=(-11, 1, 3))
    m.k(3.5, handL=(.27, .48, .02), handR=(-.12, .46, -.03), poseL='press', poseR='press', gripL='water', gripR='water', elbowL=40, elbowR=44)
    m.k(8, weight=.0, sink=.14, pelvis=(-38, 8, -2), chest=(-50, 24, -6), look=(-.5, 2.6, 1.05), nod=3,
        handL=(.19, .41, -.37), handR=(-.27, .34, -.41), gripL='scoop', gripR='scoop',
        poseL=((-.30, .90, -.20), (-.20, .20, 1.)), poseR=((-.10, .90, -.35), (-.35, .30, .88)))
    m.k(12, weight=.0, sink=.21, pelvis=(-54, 6, -5), chest=(-86, 11, -13), handL=(.03, .36, -.33), handR=(-.40, .15, -.26),
        poseL=((-.55, .80, -.05), (-.10, .10, 1.)), poseR=((-.30, .88, .20), (-.70, .20, .65)), elbowL=50, elbowR=60)
    m.k(14.6, handL=(-.01, .33, -.12), handR=(-.33, .18, -.03), poseL=((-.30, .60, .74), (-.60, .60, -.50)), poseR=((-.15, .60, .78), (-.70, .50, -.50)))
    m.k(16.4, weight=.10, pelvis=(-26, 8, -1), sink=.215, gripL='water', gripR='water', look=(0, 4, 1.4), nod=0, heelR=6)
    m.k(17.6, chest=(-34, 15, -4), handL=(.06, .35, .02), handR=(-.17, .30, .02))
    m.k(19.4, weight=1., sink=.23, pelvis=(6, 11, 1), chest=(8, 23, 0), handL=(.14, .56, .15), handR=(-.12, .56, .11), elbowL=36, elbowR=40, heelR=24,
        poseL=PALM, poseR=PALM, gripL='splay', gripR='splay')
    m.k(22.5, weight=1., pelvis=(4, 8, 1), chest=(6, 14, 0), handL=(.14, .515, .12), handR=(-.13, .515, .09))
    m.k(27.5, weight=1., sink=.245, pelvis=(9, 12, 1), chest=(13, 26, 0), heelR=38, handL=(.14, .555, .15), handR=(-.12, .555, .12))
    # what is left of the water carries the arms on: they open to the sides, sink past the hips and come up into the guard
    m.k(29.6, weight=1.).k(32, weight=.15, sink=.17, pelvis=(4, 5, 1), chest=(14, 12, 4), heelR=8, handL=(.46, .38, .10), handR=(-.32, .48, .04),
                              poseL=((.35, .90, .10), (.10, .10, -.98)), poseR=((.30, .92, .10), (.10, .10, -.98)), gripL='water', gripR='water', elbowL=44, elbowR=46)
    closing(m, 34.4, 38, weight=.42, sink=.115)
    m.impact(20.4, 1.2, .6, 6)
    m.event(8, 'gather', hand='r').event(21, 'jet', hand='l').event(29, 'off', hand='l')
    m.hit(21, 29, 'hand_l', .2, reach=12, damage=10, label='jet').cancel(31, 43).combo('Water_Jet_Sweep', 22, 40).cost(15, 1.7)
    m.aliases = ('Bend_W01_WaterJet_v01',)
    return m.guard(43)


def water_jet_sweep():
    """The same jet, let out to the right and swept across to the left: the hips turn it, and the rear foot crosses over in front."""
    m, S, T = water('Water_Jet_Sweep', 54, 'Water jet sweep'), .50, .60
    m.step('R', 17, 26.5, (-.175 + S, -.15 + T, 26), lift=.085, heel=-6, around=157, tuck=.28).pivot('R', 34, 45, -34)
    m.pivot('L', 18, 26, 22).step('L', 28, 37, m.home('L', (S, T)), lift=.10, heel=24, around=-156, tuck=.36)
    m.k(3, weight=.85, sink=.012, pelvis=(-13, -1, 1), chest=(-12, -2, 3), handL=(.30, .46, .04), handR=(-.10, .46, .0), poseL='press', poseR='press', gripL='water', gripR='water')
    m.k(7.5, weight=.05, sink=.15, pelvis=(-40, 9, -3), chest=(-60, 24, -8), look=(-1., 2.6, 1.05), nod=3, handL=(.12, .42, -.36),
        handR=(-.35, .28, -.38), gripL='scoop', gripR='scoop', poseL=((-.35, .90, -.20), (-.20, .20, 1.)), poseR=((-.10, .90, -.35), (-.35, .30, .88)),
        elbowL=46, elbowR=50)
    m.k(11, weight=.05, sink=.21, pelvis=(-60, 6, -4), chest=(-94, 12, -13), handL=(.03, .36, -.24), handR=(-.46, .12, -.14), elbowR=60,
        poseL=((-.45, .75, .45), (-.45, .45, .60)), poseR=((-.25, .75, .60), (-.75, .35, .25)))
    m.k(13.4, pelvis=(-50, 8, -2), chest=(-82, 13, -8), handL=(.04, .35, -.02), handR=(-.27, .28, .02), poseR=((-.05, .55, .83), (-.50, .80, -.20)))
    m.k(15.2, weight=.60, sink=.215, pelvis=(-38, 9, 0), chest=(-52, 18, -2), look=(-1.2, 4, 1.4), nod=0, handL=(.12, .56, .12), handR=(-.12, .56, .10),
        elbowL=38, elbowR=42, poseL=PALM, poseR=PALM, gripL='splay', gripR='splay')
    m.k(17.5, weight=1.).k(26, weight=1., heelL=12).k(28.5, weight=0., heelL=30)
    m.k(24, sink=.235, pelvis=(4, 11, 2), chest=(-10, 19, 2), look=(.6, 4 + T, 1.4), handL=(.08, .55, .11), handR=(-.16, .55, .12))
    m.k(33, weight=.05, sink=.20, pelvis=(38, 9, 4), chest=(50, 15, 6), look=(2.6, 4 + T, 1.4), handL=(.20, .53, .10), handR=(-.04, .56, .10), heelL=0)
    m.k(38, weight=.70, sink=.19, pelvis=(34, 7, 3), chest=(60, 13, 5), handL=(.26, .50, .08), handR=(.0, .55, .08))
    m.k(43, weight=.62, sink=.15, pelvis=(10, 5, 1), chest=(26, 10, 2), handL=(.50, .28, -.10), handR=(-.06, .47, -.10), poseL='down', poseR='down',
        gripL='soft', gripR='soft', look=(S, 4 + T, 1.55))
    m.k(48.6, weight=.42, sink=.105, pelvis=(-13, 4, -1), chest=(-18, 9, -2), handL=(.32, .26, -.32), handR=(-.24, .24, -.34))
    m.event(8, 'gather', hand='r').event(16, 'jet', hand='l').event(38, 'off', hand='l')
    m.hit(16, 38, 'hand_l', .25, reach=12, damage=14, label='jet').cancel(41, 54).cost(20, 2.5)
    return m.guard(54, travel=T, side=S)


def ice_wall():
    """Plunges both hands to the floor, heaves a sheet of water up over his head, turns the palms over and freezes it with a hard stop."""
    m = water('Ice_Wall', 49, 'Ice wall')
    m.step('L', 3, 10, (.31, .28, 18), lift=.06, heel=8).step('L', 38, 45, m.home('L'), lift=.05, heel=14)
    m.k(3.6, weight=.62, sink=.0, pelvis=(-22, -3, -1), chest=(-31, -6, -2), handL=(.50, .27, .05), handR=(-.40, .25, .02), gripL='water', gripR='water', elbowL=50, elbowR=54)
    m.k(8.6, weight=.25, sink=.27, pelvis=(-14, 15, 0), chest=(-18, 40, 0), look=(0, 3, .8), nod=2, handL=(.25, .36, -.39), handR=(-.25, .35, -.41),
        gripL='scoop', gripR='scoop', poseL=((-.30, .85, -.42), (-.25, .42, .87)), poseR=((-.30, .85, -.42), (-.25, .42, .87)))
    m.k(13, weight=.45, sink=.17, pelvis=(-14, 5, 0), chest=(-18, 12, 0), look=(0, 4, 1.5), nod=0, handL=(.29, .47, -.05), handR=(-.29, .46, -.10),
        elbowL=50, elbowR=54, poseL=((-.05, .90, -.42), (-.10, .42, .90)), poseR=((-.05, .90, -.42), (-.10, .42, .90)))
    m.k(17.4, weight=.40, sink=.02, pelvis=(-20, -4, 0), chest=(-28, -13, -2), look=(0, 4, 2.0), heelL=10, heelR=18, handL=(.30, .17, .43), handR=(-.30, .13, .41),
        gripL='water', gripR='water', poseL=((.10, .55, .82), (-.30, .10, .95)), poseR=((.10, .55, .82), (-.30, .10, .95)))
    m.k(19.6, handL=(.30, .30, .34), handR=(-.31, .27, .30), poseL=((.15, .25, .95), (-.25, .95, -.10)), poseR=((.15, .25, .95), (-.25, .95, -.10)))
    m.k(20.6, pelvis=(-8, 6, 0)).k(21.6, chest=(0, 17, 1))
    m.k(22.2, handL=(.25, .56, .10), handR=(-.23, .56, .06), poseL=ICE, poseR=ICE, gripL='splay', gripR='splay', elbowL=46, elbowR=50)
    m.k(23, weight=.80, sink=.13, heelL=0, heelR=0, look=(0, 4, 1.5))
    m.stop(22.2, 'handL', 'handR', 'poseL', 'poseR').stop(21.6, 'chest').jolt(23, .9)
    m.k(26.6, sink=.225).k(36.5, weight=.55, sink=.18, pelvis=(-9, 5, 0), chest=(-3, 13, 0), handL=(.26, .545, .09), handR=(-.24, .545, .05), poseL=ICE, poseR=ICE,
                         gripL='splay', gripR='splay')
    m.impact(23.1, 4, .5)
    closing(m, 40, 43.4, sink=.14)
    for h, ph in (('handL', 0.), ('handR', 1.7)):                 # the wall pushes back while it stands
        m.add(h, shiver(25, 37, ph))
    m.event(8, 'gather', hand='r').event(18, 'waterWall', at=(0, 1.1, 1.2)).event(23, 'freeze', at=(0, 1.1, 1.2)).event(37, 'off', at=(0, 1.1, 1.2))
    m.window('block', 18, 37).cancel(38, 49).combo('Ice_Frost_Nova', 24, 46).cost(22, 4)
    m.aliases = ('Bend_W02_IceWall_v01',)
    return m.guard(49)


def ice_spikes_thrust():
    """Three spear hands that snap out in two frames, stop dead and spring back: a long step to the chest, up tall to the head, and a drop to
    the knees that drives the last row of spikes along the ground."""
    m = water('Ice_Spikes_Thrust', 46, 'Ice spikes')
    m.step('L', 7, 14, (.16, .44, 0), lift=.07, heel=-8).step('R', 16, 21, (-.14, .14, -38), lift=.05, heel=18)
    m.step('R', 23, 28, (-.20, -.28, -30), lift=.045, heel=30)  # the rear foot shoots back while the body falls into the thrust
    m.step('L', 34, 41, m.home('L'), lift=.05, heel=16).step('R', 40, 45, m.home('R'), lift=.03, heel=10)
    m.k(2.4, weight=.85, sink=.01, pelvis=(-14, 0, 1), chest=(-18, 1, 2)).k(6.2, weight=.0, sink=.15, pelvis=(-38, 8, -2), chest=(-60, 18, -8), look=(0, 4, 1.4), handL=(.10, .42, -.28), handR=(-.34, .22, -.36),
        gripL='scoop', gripR='scoop', poseL=((-.35, .90, -.15), (-.20, .20, 1.)), poseR=((-.05, .92, -.30), (-.30, .30, .88)))
    m.k(11, weight=0, sink=.18, pelvis=(-46, 5, -2), chest=(-76, 7, -8), handL=(.14, .50, .02), handR=(-.40, -.04, -.16), elbowL=40, elbowR=44,
        gripL='spear', gripR='spear', poseL='blade', poseR=((-.05, .95, .25), (-.60, .20, -.75)))
    m.k(13, pelvis=(-14, 8, 0), handR=(-.36, .17, -.06), elbowR=50).k(14.2, chest=(4, 16, -2))
    m.k(15.2, weight=.85, sink=.20, handR=(-.05, .60, .10), handL=(.30, .10, -.22), elbowR=50, elbowL=30, heelR=24, poseR=SPEAR, poseL='blade')
    m.k(15.8, pelvis=(14, 9, 0), chest=(33, 18, 0)).stop(15.2, 'handR').stop(15.8, 'chest')
    m.k(17, handR=(-.06, .585, .09)).k(19, sink=.12, handR=(-.22, .36, -.06), handL=(.35, .18, .0), elbowL=42)
    m.k(19.2, pelvis=(-10, 4, 0)).k(20.2, chest=(-16, 4, 0))
    m.k(21.2, weight=.9, sink=.045, handL=(.09, .58, .24), handR=(-.36, .06, -.20), elbowL=46, elbowR=36, poseL=SPEAR, poseR='blade', heelL=10, heelR=6)
    m.k(21.8, pelvis=(-32, 1, 0), chest=(-54, 1, 3)).stop(21.2, 'handL').stop(21.8, 'chest')
    m.k(23, handL=(.10, .565, .22)).k(25, sink=.11, pelvis=(-38, 8, -2), handL=(.20, .42, .10), handR=(-.42, -.06, -.02), heelL=0, look=(0, 4, 1.0))
    m.k(26.2, pelvis=(-14, 13, -1)).k(27.2, chest=(2, 30, -3))
    m.k(28.2, weight=.80, sink=.30, handR=(-.04, .59, -.02), handL=(.50, -.16, .06), elbowR=52, elbowL=60, poseR=((-.02, .98, -.20), (-.25, -.20, -.95)),
        poseL='balance', gripR='splay', gripL='balance', heelR=28, look=(0, 3.4, .7))
    m.k(28.8, pelvis=(16, 16, 0), chest=(36, 38, -4)).stop(28.2, 'handR', 'poseR').stop(28.8, 'chest').jolt(28.8, .7)
    m.k(32.5, weight=.80, sink=.29, pelvis=(14, 15, 0), chest=(33, 35, -3), handR=(-.05, .575, -.02), handL=(.51, -.12, .04), heelR=30)
    for f, h, stay in ((16.1, 'R', 2.), (22.1, 'L', 2.), (29.1, 'R', 3.5)):
        m.impact(f, stay, .4, 5, 4 if stay < 3 else None, hands=h)
    closing(m, 36.4, 40.4, sink=.13, look=(0, 4, 1.55))
    m.event(6, 'gather', hand='r').event(16, 'right', hand='r').event(22, 'left', hand='l').event(29, 'right', hand='r')
    for f, h in ((16, 'hand_r'), (22, 'hand_l'), (29, 'hand_r')):
        m.hit(f, f + 2, h, .22, reach=12, damage=13, label='ice spike')
    m.aliases = ('Bend_W03_IceSpikes_v01',)
    return m.cancel(33, 46).combo('Ice_Spikes_Barrage', 30, 45).cost(20, 3).guard(46)


def water_whip_1():
    """Forehand: the hand loops back over the shoulder while hips and chest already turn, then it snaps down across from right to left."""
    m, T = water('Water_Whip_1', 28, 'Water whip: forehand', drag=34.), .30
    m.step('L', 4, 9.5, m.home('L', (0, T)), lift=.06, heel=-8).pivot('R', 7, 12, -8).step('R', 15, 22, m.home('R', (0, T)), lift=.05, heel=12)
    m.k(3, weight=.45, handR=(-.38, .14, -.20), handL=(.28, .42, -.04), gripL='water', gripR='water', poseR=((.35, .75, -.55), (-.40, .70, .55)))
    m.k(4.6, weight=.08, sink=.10, pelvis=(-44, 3, -3), look=(0, 4, 1.5)).k(5.2, chest=(-70, -2, -10), handL=(.20, .49, .06), handR=(-.50, -.08, .22),
        elbowL=38, elbowR=88, poseL='press', poseR=((.35, -.10, .93), (-.10, .95, .10)))
    m.k(7, pelvis=(-14, 6, 0), handR=(-.49, .10, .28), elbowR=98).k(7.4, chest=(-34, 4, -3))
    m.k(8.5, handR=(-.34, .46, .18), elbowR=80, poseR=((.55, .50, .66), (-.45, .85, -.10)))
    m.k(9.4, weight=.80, sink=.165, pelvis=(14, 9, 2), heelR=18, handR=(-.08, .60, .06), handL=(.37, .10, -.18), elbowL=28, elbowR=60,
        poseR=((.0, 1., .0), (-.90, .05, -.40)), gripL='soft').k(9.6, chest=(12, 15, 4))
    m.k(12.4, weight=.95, sink=.19, pelvis=(28, 9, 3), heelR=34, handR=(.16, .57, -.05), elbowR=94, poseR=((-.55, .80, -.25), (-.60, -.60, -.50))).k(12.7, chest=(50, 22, 10))
    m.k(16, sink=.15, pelvis=(18, 5, 1), chest=(38, 15, 5), handR=(.09, .57, -.18), handL=(.44, .14, -.22), elbowR=88)
    m.k(21.6, weight=.45, sink=.105, pelvis=(-11, 4, -1), chest=(-12, 10, -2), heelR=0, handR=(-.20, .32, -.34), handL=(.36, .25, -.28), elbowR=50, gripR='soft',
        poseR=((-.15, .95, .10), (-.50, .05, -.85)))
    m.impact(10.2, 0, .25, 6, hands='R')
    m.event(9, 'whip', hand='r').hit(9, 11, 'hand_r', .5, reach=4.5, damage=10, push=.4, label='whip')
    return m.cancel(17, 28).combo('Water_Whip_2', 12, 26).cost(8, .3).guard(28, travel=T)


def water_whip_2():
    """Backhand: he winds up low round his own waist, passes a long step through, and unrolls the arm upwards from left to right."""
    m, S, T = water('Water_Whip_2', 28, 'Water whip: backhand', drag=34.), -.09, .62
    m.step('R', 3, 9.5, m.home('R', (S, T)), lift=.075, heel=-9).pivot('L', 8, 13, -34).step('L', 15, 23, m.home('L', (S, T)), lift=.06, heel=20)
    m.k(1, aim=(0, 0, 0)).k(4, aim=(.05, .05, 250)).k(9, aim=(-.05, .29, 500)).k(13, aim=(-.12, .37, 400)).k(18, aim=(-.12, .47, 200)).k(23, aim=(S, T, 0))
    m.k(2, weight=.7).k(4.2, weight=1., sink=.14, pelvis=(14, 9, 3), look=(0, 4, 1.4)).k(4.8, chest=(42, 22, 11))
    m.k(4.6, handR=(.12, .58, -.10), handL=(.42, .04, -.22), elbowR=86, elbowL=36, gripL='soft', gripR='water', poseR=((-.70, .60, -.35), (-.50, -.70, -.50)))
    m.k(6.8, pelvis=(-10, 9, 0), handR=(.16, .57, -.03), elbowR=88).k(7.2, chest=(8, 15, 3))
    m.k(8.4, handR=(.06, .60, .08), elbowR=66, poseR=((-.40, .90, -.05), (-.75, -.50, -.40)))
    m.k(9.2, weight=.25, sink=.22, pelvis=(-48, 5, -2), handL=(.32, .16, -.16), heelL=22).k(9.2, chest=(-36, 6, -4))
    m.k(9.5, handR=(-.15, .60, .18), poseR=((.05, 1., .10), (-.90, .0, -.40)))
    m.k(12, weight=.10, sink=.235, pelvis=(-68, 1, -4), handL=(.24, .42, -.04), elbowR=54, handR=(-.48, .34, .28), heelL=38, poseR=((.55, .75, .35), (-.65, .55, -.50)))
    m.k(12.6, chest=(-92, -5, -12))
    m.k(15.5, sink=.19, pelvis=(-62, 2, -3), chest=(-86, 0, -8), handR=(-.62, .06, .14), handL=(.24, .47, .0), poseL='press', elbowR=48)
    m.k(21, weight=.45, sink=.12, pelvis=(-33, 5, -1), chest=(-50, 11, -4), handR=(-.42, .12, -.30), handL=(.33, .34, -.16), gripR='soft', poseR='down', elbowR=38)
    m.impact(10.4, 0, .7, 6, hands='R')
    m.event(9, 'whip', hand='r').hit(8, 11, 'hand_r', .5, reach=4.5, damage=10, push=.4, label='whip')
    return m.cancel(16, 28).combo('Water_Whip_3', 12, 26).cost(8, .3).guard(28, travel=T, side=S)


def water_whip_3():
    """Low sweep: the rear foot steps far across with a turn, he drops deep over it, and the arm cuts round at knee height."""
    m, T = water('Water_Whip_3', 32, 'Water whip: low sweep', drag=34.), .76
    m.step('R', 3, 10, (-.04, .72, 46), lift=.075, heel=-8).pivot('L', 5, 12, 44)
    m.step('L', 16.5, 24, m.home('L', (0, T)), lift=.07, heel=22).step('R', 23, 30, m.home('R', (0, T)), lift=.05, heel=12)
    m.k(1, aim=(0, 0, 0)).k(4, aim=(.03, .04, 250)).k(10, aim=(.04, .40, 500)).k(14, aim=(.03, .50, 400)).k(20, aim=(.03, .66, 200)).k(25, aim=(0, T, 0))
    m.k(2, weight=.75).k(4.4, weight=1., sink=.12, pelvis=(-36, 4, -3), look=(0, 3.6, 1.1)).k(4.8, chest=(-68, 6, -12))
    m.k(4.8, handR=(-.52, -.08, .12), handL=(.18, .48, -.04), elbowR=78, elbowL=40, gripL='water', gripR='water', poseR=((.60, -.20, .75), (-.10, .95, .10)))
    m.k(7, pelvis=(-4, 16, 0), handR=(-.52, .20, -.18), elbowR=70, poseR=((.75, .30, -.55), (-.30, .90, .10)))
    m.k(8.4, chest=(-8, 42, -4), handR=(-.28, .52, -.22), poseR=((.55, .80, -.25), (-.75, .60, .10)))
    m.k(10, weight=.30, sink=.39, pelvis=(30, 22, -4), handR=(.0, .57, -.20), handL=(.46, -.08, .02), elbowL=60, poseL='balance', gripL='balance',
        poseR=((.0, 1., -.10), (-.95, .05, -.20)), heelL=34, look=(0, 3.6, .7)).k(10.6, chest=(38, 50, -4))
    m.k(13, weight=.12, sink=.40, pelvis=(54, 18, -4), handR=(.16, .58, -.08), handL=(.53, -.12, .07), elbowR=94, poseR=((-.65, .75, .05), (-.70, -.60, -.20)), heelL=52)
    m.k(13.8, chest=(84, 34, 4))
    m.k(17.5, weight=.05, sink=.25, pelvis=(46, 11, 1), chest=(68, 20, 6), handR=(.08, .55, .02), handL=(.52, .04, -.06), elbowR=86, look=(0, 4 + T, 1.4))
    m.k(24, weight=.55, sink=.13, pelvis=(3, 6, 1), chest=(8, 12, 1), elbowR=42, handR=(-.17, .32, -.30), handL=(.40, .24, -.27), gripL='soft', gripR='soft', heelL=0,
        poseR='down', poseL='down')
    m.impact(11, 0, .5, 6, hands='R')
    m.event(9, 'whip', hand='r').hit(9, 12, 'hand_r', .5, reach=4.5, damage=12, push=.3, label='low sweep')
    return m.cancel(18, 32).combo('Water_Whip_4', 13, 30).cost(9, .4).guard(32, travel=T)


def water_whip_4():
    """A short step, a full spin that gathers the water behind him, and out of the spin a long step in as the whip cracks straight down."""
    m, T = water('Water_Whip_4', 34, 'Water whip: spinning crack', drag=34.), .50
    m.step('L', 2, 7, (.06, .25, 40), lift=.05, heel=-4).pivot('L', 7, 15.5, 322)
    m.step('R', 6.5, 15, (-.16, -.03, 326), lift=.16, heel=20, around=360, tuck=.20).pivot('R', 18, 22, 342).pivot('R', 24, 26, 336)
    m.step('L', 15, 20, m.home('L', (0, T), 360), lift=.08, heel=-9).step('R', 25.5, 32, m.home('R', (0, T), 360), lift=.05, heel=14).whirl(4, 18, 360)
    m.k(1, aim=(0, 0, 0)).k(5, aim=(.01, .08, 300)).k(9, aim=(.04, .22, 600)).k(13, aim=(.05, .24, 600)).k(16.5, aim=(-.01, .25, 500)).k(21, aim=(.03, .42, 300)).k(26, aim=(.05, .52, 0))
    m.k(3, weight=.3).k(4.4, sink=.09, pelvis=(-38, 4, -2)).k(5, weight=.95, chest=(-58, 6, -6))
    m.k(5, handR=(-.50, -.04, .04), handL=(.16, .46, .0), elbowR=66, elbowL=44, gripL='water', gripR='water', poseR=((.60, .05, .80), (-.10, .95, .10)))
    m.k(9, weight=1., sink=.07, pelvis=(-22, 4, 0), chest=(-24, 6, 4), handR=(-.52, .20, -.06), handL=(.30, .28, -.10), heelL=16)
    m.k(13, handR=(-.44, .14, .24), handL=(.26, .22, -.08), chest=(-22, 0, 4), elbowR=80, poseR=((.50, .10, .86), (-.20, .95, .0)))
    m.k(16.2, weight=.0, sink=.05, pelvis=(-30, -2, 0), chest=(-46, -9, 0), handR=(-.27, .0, .48), handL=(.22, .46, .12), elbowR=86, elbowL=50, heelL=10, poseL='press')
    m.k(18.3, handR=(-.20, .36, .40), poseR=((.25, .20, .95), (-.10, .95, -.25))).k(19.4, handR=(-.12, .60, .14))
    m.k(19.8, weight=.70, sink=.19, pelvis=(2, 12, 0), chest=(8, 28, 1), handL=(.34, .12, -.20), elbowR=52, elbowL=32, heelL=0, heelR=20,
        poseR=((.0, .98, .15), (-.30, .10, -.95)))
    m.k(22.2, weight=.95, sink=.265, pelvis=(10, 17, 0), chest=(18, 42, 2), handR=(-.05, .57, -.12), handL=(.46, -.06, -.06), heelR=38, poseR=((-.05, .95, -.30), (-.30, -.30, -.90)))
    m.k(25.5, weight=.95, sink=.20, pelvis=(4, 10, 0), chest=(10, 27, 1), handR=(-.06, .50, -.20), elbowR=60)
    m.k(29.4, weight=.46, sink=.115, pelvis=(-14, 5, -1), chest=(-18, 12, -2), heelR=0, gripR='soft', gripL='soft', handR=(-.24, .27, -.32), elbowR=40, handL=(.38, .24, -.28))
    m.impact(20.3, 0, .25, 6, hands='R')
    m.event(5, 'gather', hand='r').event(20, 'crack', hand='r').hit(19, 22, 'hand_r', .6, reach=4.5, damage=22, push=1.2, label='whip crack')
    return m.cancel(25, 34).cost(14, .8).guard(34, travel=T)


# Wound up beside the wave: all weight on the rear leg, the front heel already light, both arms wide open to the right, the rear one far back.
WOUND = dict(weight=.04, sink=.135, pelvis=(-44, 0, -3), chest=(-75, -5, -12), look=(0, 4, 1.65), heelL=18, handL=(.07, .40, .33), handR=(-.60, .06, .27),
             elbowL=70, elbowR=66, poseL=((-.35, .60, .72), (-.60, .55, -.55)), poseR=((.70, .05, .70), (-.35, .90, -.10)))


def sweep(m, o):
    """The wave, o frames into the clip. From WOUND the rear arm falls through a great circle behind him, the front leg reaches out, and hips,
    chest and two wide arms carry the water low past the right side and out in front of him. They press once more as it breaks (o + 22 to o + 28),
    run out to the left, and the last of the swing brings him home."""
    m.step('L', o + 1.6, o + 9, (.16, .62, 0), lift=.20, heel=-8).pivot('R', o + 7, o + 15, -10)
    m.step('L', o + 30, o + 39, m.home('L'), lift=.055, heel=16).pivot('R', o + 30, o + 40, -34)
    m.k(o + 5, weight=.0, sink=.15, chest=(-82, 2, -13), handL=(.08, .47, .16), handR=(-.66, .0, .06), heelR=8, heelL=8, elbowL=52, elbowR=52,
        poseL=((-.25, .95, .15), (-.35, .15, -.92)), poseR=((.90, .30, -.10), (-.10, .80, .55)))
    m.k(o + 9.5, pelvis=(-20, 10, -2), look=(0, 4, 1.45)).k(o + 10.6, chest=(-46, 17, -9), handL=(.22, .52, .0), handR=(-.60, .24, -.12),
                                                            poseR=((.55, .80, -.15), (-.60, .60, .40)), gripL='water', gripR='water')
    m.k(o + 14, weight=1., sink=.27, pelvis=(8, 14, 1), chest=(6, 29, 0), heelL=0, heelR=30, handL=(.46, .46, .10), handR=(-.40, .50, .07), elbowL=50, elbowR=54,
        poseL=((.35, .75, .55), (.10, .72, -.62)), poseR=((.30, .75, .58), (-.10, .75, -.60)), gripL='splay', gripR='splay')
    m.k(o + 18.5, sink=.25, chest=(20, 25, 3), handL=(.52, .40, .12), handR=(-.27, .52, .13), gripL='water', gripR='water')
    m.k(o + 24.5, weight=1., sink=.285, pelvis=(20, 16, 2), chest=(32, 34, 4), heelR=46, handL=(.57, .37, .10), handR=(-.17, .57, .12))
    m.k(o + 28, weight=1., sink=.25, chest=(40, 27, 6), handL=(.62, .26, .06), handR=(-.08, .56, .06), poseL='down', poseR='down')
    m.k(o + 31.5, weight=.1, sink=.25, pelvis=(8, 8, 1), chest=(20, 18, 3), heelR=14, handL=(.60, .24, -.12), handR=(-.20, .51, -.10), gripL='soft', gripR='soft',
        elbowL=38, elbowR=42)
    m.k(o + 35, sink=.21, weight=.12)
    closing(m, o + 36.6, o + 42, weight=.44, sink=.155)


def water_tidal_sphere():
    """Scoops the water off the ground, opens his arms and lifts it over his head where it grows into a great sphere, and winds up beside it."""
    N = 29
    m = water('Water_Tidal_Rush_Sphere', N, 'Tidal rush, the sphere')
    m.finishes = None
    m.k(3.6, weight=.80, sink=.18, pelvis=(-17, 13, 0), chest=(-20, 33, 1), look=(0, 3.2, 1.15), handL=(.36, .34, -.34), handR=(-.26, .32, -.38), elbowL=40, elbowR=44,
        gripL='scoop', gripR='scoop', poseL=((.05, .92, -.38), (-.20, .35, .92)), poseR=((.05, .92, -.38), (-.20, .35, .92)))
    m.k(6.4, handL=(.60, .30, .04), handR=(-.58, .27, .02), elbowL=56, elbowR=60, poseL=((.60, .70, .35), (-.40, .20, .90)), poseR=((.60, .70, .35), (-.40, .20, .90)))
    m.k(9.4, weight=.35, sink=-.01, pelvis=(-26, -4, 0), chest=(-36, -13, -2), look=(0, 2.6, 2.6), handL=(.34, .16, .43), handR=(-.36, .11, .43), elbowL=66, elbowR=70,
        heelL=14, heelR=12, gripL='ball', gripR='ball', poseL=((-.10, .25, .96), (-.90, .10, .30)), poseR=((-.10, .20, .97), (-.90, .10, .30)))
    m.k(12, weight=.62, sink=.01).k(15, weight=.60, sink=.075, pelvis=(-24, -1, 2), chest=(-34, -8, 5), handL=(.40, .18, .39), handR=(-.43, .12, .40), heelL=4, heelR=2, look=(0, 2.8, 2.5))
    m.k(21, weight=.22, sink=.105, pelvis=(-32, -3, -1), chest=(-50, -9, -5), handL=(.24, .28, .41), handR=(-.50, .10, .38), heelR=0, look=(0, 3.6, 2.0))
    m.k(N, gripL='ball', gripR='ball', **WOUND)
    m.event(9, 'sphere', at=(0, .1, 2.35)).combo('Water_Tidal_Rush_Surge', 10, N).cancel(N - 1, N)
    return m.cost(12, .5)


def water_tidal_surge():
    """Drives off the rear leg with both arms wide and sweeps the wave out in front of him."""
    N = 49
    m = water('Water_Tidal_Rush_Surge', N, 'Tidal rush, the surge', start={**WOUND, 'gripL': 'ball', 'gripR': 'ball'})
    m.starts = ('Water_Tidal_Rush_Sphere', 29)
    sweep(m, 0)
    m.event(15, 'rush', hand='r').event(28, 'off', hand='r').combo('Water_Tsunami_Finisher', 17, 42)
    m.hit(15, 26, (0, 1.6, 1.0), 1.2, reach=9, damage=45, push=4, label='tidal wave').window('armor', 8, 26).cancel(32, N).cost(20, 6)
    return m.guard(N)


def water_tidal_rush():
    """Both halves in one go, as the game's first version plays them: the sphere, the wind-up with both arms wide, and the wave."""
    m = water('Water_Tidal_Rush', 61, 'Tidal rush')
    m.k(2.8, weight=.85, sink=.075, pelvis=(-20, 8, 0), chest=(-24, 21, 1), look=(0, 3.4, 1.25), handL=(.40, .33, -.28), handR=(-.32, .31, -.32), elbowL=40, elbowR=44,
        gripL='scoop', gripR='scoop', poseL=((.05, .92, -.38), (-.20, .35, .92)), poseR=((.05, .92, -.38), (-.20, .35, .92)))
    m.k(7.6, weight=.15, sink=.0, pelvis=(-28, -4, 0), chest=(-40, -12, -2), look=(0, 3, 2.3), handL=(.36, .18, .40), handR=(-.40, .12, .41), elbowL=66, elbowR=70,
        gripL='ball', gripR='ball', poseL=((-.10, .25, .96), (-.90, .10, .30)), poseR=((-.10, .20, .97), (-.90, .10, .30)))
    m.k(13.2, **WOUND)
    sweep(m, 12)
    m.event(8, 'sphere', at=(0, .1, 2.35)).event(27, 'rush', hand='r').event(40, 'off', hand='r')
    m.hit(27, 38, (0, 1.6, 1.0), 1.2, reach=9, damage=45, push=4, label='tidal wave').window('armor', 20, 38).cancel(44, 61).cost(32, 6)
    m.aliases = ('Bend_W04_TidalRush_v01',)
    return m.guard(61)


def water_spout():
    """Reaches down to the side, stirs the water with both arms in a spiral that climbs and tightens while the weight runs round over both feet,
    and shoots up onto the toes with one arm high: under the target a vortex opens and throws it straight up."""
    m = water('Water_Spout', 54, 'Water spout', drag=30.)
    m.step('L', 4, 10.5, (.26, .34, 6), lift=.06, heel=-7).step('L', 40, 47.5, m.home('L'), lift=.05, heel=14)
    m.k(2.8, weight=.75, sink=.0, pelvis=(-15, -2, 1), chest=(-17, -4, 3), handL=(.42, .36, .03), handR=(-.24, .33, .0), gripL='water', gripR='water')
    m.k(6.7, weight=.05, sink=.20, pelvis=(-36, 12, -2), chest=(-54, 30, -8), look=(0, 3.2, .8), handL=(.12, .44, -.34), handR=(-.44, .22, -.36), elbowL=44, elbowR=46,
        poseL=((-.30, .90, -.30), (-.30, .20, .92)), poseR=((.20, .90, -.38), (-.50, .40, .76)))
    F0, F1, turns = 9.6, 22., 1.25                                # the spiral: the right hand leads, the left is half a turn behind and lower
    for i in range(6):
        u = i / 5
        f, r, a = F0 + (F1 - F0) * u, .30 - .13 * u, np.radians(200 + 360 * turns * u)
        side = np.cos(a)                                          # 1 = the leading hand is all the way to the left
        for s, t, low in (('R', a, 0.), ('L', a + np.pi, .10)):
            c, d = np.cos(t), np.sin(t)
            sg = 1 if s == 'L' else -1
            m.k(f, **{'hand' + s: (sg * .15 + r * c, .42 + .11 * d, -.26 + .54 * u - low), 'elbow' + s: 48 + 26 * u,
                      'pose' + s: ((-.30, .85 - .45 * u, -.15 + .85 * u), (-.35, .35, .85 - .6 * u))})
        m.k(f - .8, chest=(-22 + 40 * side * (1 - .4 * u), 26 - 26 * u, 7 * side)).k(f - 1.8, pelvis=(-18 + 20 * side, 11 - 10 * u, 3 * side))
        m.k(f - 2.4, weight=.5 + .38 * side * (1 - .4 * u))
        m.k(f, sink=.23 - .13 * u)
    m.k(18, look=(0, 3.4, 1.2)).k(22.6, sink=.12, look=(0, 3.4, 1.6))
    m.k(25.6, weight=.60, sink=-.01, pelvis=(-8, -4, 1), chest=(6, -12, 5), heelL=30, heelR=36, look=(0, 3.6, 2.6), handR=(-.17, .19, .50), handL=(.45, .12, -.30),
        elbowR=72, elbowL=38, poseR=((.05, .12, .99), (-.35, .92, -.10)), poseL=((.35, .80, -.45), (.05, -.35, -.93)), gripR='splay', gripL='splay')
    m.stop(25.6, 'handR', 'handL')
    m.k(33, weight=.55, sink=.0, pelvis=(-10, -3, 1), chest=(-6, -10, 3), heelL=24, heelR=28, handR=(-.22, .17, .485), handL=(.47, .15, -.27), gripR='water', gripL='water',
        poseR=((.15, .05, .98), (-.70, .70, -.05)))
    m.k(38, weight=.25, sink=.07, pelvis=(-16, 3, -1), chest=(-24, 6, -4), heelL=0, heelR=0, look=(0, 4, 1.8), handR=(-.54, .24, .20), handL=(.44, .32, -.20),
        poseR=((.65, .70, .30), (-.05, .35, -.93)), poseL='down', elbowR=52)
    m.impact(26.5, 4, .7, 6)
    closing(m, 42.4, 47.6, look=(0, 4, 1.62), sink=.14)
    m.event(7, 'gather', hand='r').event(13, 'swirl', at=(0, 3., .05)).event(26, 'spout', at=(0, 3., .05)).event(37, 'off', at=(0, 3., .05))
    m.hit(26, 32, (0, 3., 1.), 1.0, reach=8, damage=24, label='water spout')
    return m.cancel(39, 54).cost(22, 5).guard(54)


def clouds(m, f0, f1, a0, a1, y0=-20., swing=40., every=45.):
    """"Wave hands like clouds": each hand draws a big circle on its own side, half a turn apart, and the waist and the weight carry them
    from side to side. Angles of the left hand: 0 in the middle and rising, 90 on top, 180 outside, 270 low."""
    for a in np.arange(a0, a1 + 1, every):
        f = f0 + (a - a0) / (a1 - a0) * (f1 - f0)
        for s, sg, t in (('L', 1, np.radians(a)), ('R', -1, np.radians(a + 180))):
            c, d = np.cos(t), np.sin(t)
            m.k(f, **{'hand' + s: (sg * (.27 - .22 * c), .435 + .085 * c, -.05 + .25 * d), 'elbow' + s: 56 + 22 * c,
                      'pose' + s: ((-.10 - .55 * max(c, d), .75, .45 * d), (-.25 * (1 + c), -.55 * d, .15 - .85 * np.sin(t - .9)))})
        side = -np.cos(np.radians(a + 25))                        # 1 = all the way to the left
        m.k(f - 1.2, chest=(y0 + swing * side, 9, 6 * side)).k(f - 2., pelvis=(y0 + .55 * swing * side, 4, 3 * side))
        m.k(f - 3., weight=.5 + .5 * side)


def ice_spikes_barrage():
    """Two great cloud circles in a wide stance, then five splinters flicked while he steps back round the enemy: over the shoulder, across,
    low from the hip, high, and the last with both hands and a step in."""
    m, S, T = water('Ice_Spikes_Barrage', 64, 'Ice spike barrage', drag=30.), -.40, -.12
    clouds(m, 5.5, 20, 205, 655)
    m.k(2.5, chest=(-24, .5, 1), pelvis=(-19, -1, 0), sink=.0)
    m.k(3, gripL='water', gripR='water').k(9, sink=.21, look=(0, 4, 1.4)).k(18, sink=.20)
    m.step('R', 3.5, 9.5, (-.47, -.16, -46), lift=.06, heel=8).step('L', 19, 24.5, (.03, .06, -4), lift=.06)
    m.step('R', 27, 31, (-.50, -.52, -42), lift=.06, heel=20).step('L', 32, 37, (-.26, -.44, -8), lift=.06, heel=20)
    m.step('R', 38, 42, (-.56, -.56, -40), lift=.05, heel=16).step('L', 42, 47, m.home('L', (S, T)), lift=.08, heel=-10)
    m.step('R', 53, 60, m.home('R', (S, T)), lift=.05, heel=14)
    m.k(38, aim=(-.42, -.40, 0)).k(43, aim=(-.42, -.42, 200)).k(48, aim=(-.38, -.20, 500)).k(52, aim=(-.37, -.12, 300)).k(58, aim=(S, T, 0))
    out, low = ((.05, .88, .46), (-.15, .40, -.90)), ((-.25, .95, .10), (-.45, .10, .88))
    flicks = ((26, 'R', (-.36, -.04, .20), (-.05, .59, .15), out, 30, 13), (31, 'L', (.40, -.02, .10), (.07, .59, .05), out, -56, 7),
              (36, 'R', (-.50, .0, -.20), (-.03, .58, -.07), low, 36, 20), (41, 'L', (.34, -.06, .24), (.09, .57, .20), out, -58, 1))
    for f, s, back, to, pose, yaw, lean in flicks:                # hips, chest, arm, and last of all the wrist
        o, sg = 'LR'[s == 'L'], 1 if s == 'L' else -1
        m.k(f - 3.6, **{'hand' + s: back, 'pose' + s: ((.25, .10, np.sign(back[2])), (-.30, .95, .0)), 'grip' + s: 'ball', 'elbow' + s: 72})
        m.k(f - .8, **{'hand' + s: to, 'pose' + s: pose, 'grip' + s: 'splay', 'elbow' + s: 70, 'hand' + o: (-sg * .40, .16, -.14), 'elbow' + o: 44})
        m.k(f - 2.2, pelvis=(yaw * .45 - 4, 3 + lean * .4, 0)).k(f - .9, chest=(yaw, lean, 0)).stop(f - .8, 'hand' + s)
        m.k(f + .6, **{'hand' + s: (to[0], to[1] - .025, to[2] - .01)}).stop(f - .9, 'chest')
        m.k(f - 1, weight=.75 if s == 'R' else .3)
        m.impact(f + .1, 1.6, .4, 4.5, 3.4, hands=s)                 # the snap: it hits, and stands still
    m.k(27, sink=.16).k(36, sink=.21).k(41, sink=.09)
    m.k(44, sink=.12, weight=.0, pelvis=(-30, -2, -2), chest=(-40, -12, -4), handL=(.46, .06, .16), handR=(-.48, .0, .18), poseL=((.45, .10, .88), (-.05, .95, -.10)),
        poseR=((.45, .10, .88), (-.05, .95, -.10)), gripL='ball', gripR='ball', elbowL=70, elbowR=74)
    m.k(46.2, pelvis=(-6, 9, 0)).k(47.4, chest=(0, 24, 0))
    m.k(47.3, weight=.95, sink=.24, handL=(.16, .57, .08), handR=(-.12, .59, .12), poseL=ICE, poseR=ICE, gripL='splay', gripR='splay', elbowL=48, elbowR=52, heelR=26)
    m.stop(47.3, 'handL', 'handR').jolt(48, .8)
    m.k(52, weight=.8, sink=.23, pelvis=(-5, 9, 0), chest=(1, 22, 0), handL=(.17, .555, .08), handR=(-.13, .575, .12), heelR=22)
    m.impact(48.2, 3.4, .5, 5)
    closing(m, 54.4, 58.6, weight=.46, sink=.13)
    m.event(6, 'gather', at=(-.1, .6, 1.2))
    for f, s, *_ in flicks:
        m.event(f, 'spike', hand=s.lower()).hit(f, f + 1, 'hand_' + s.lower(), .22, reach=12, damage=9, label='ice spike')
    m.event(48, 'burst', hand='r').hit(48, 50, 'hand_r', .5, reach=12, damage=20, push=.8, label='ice burst')
    return m.cancel(53, 64).cost(28, 4).guard(64, travel=T, side=S)


def ice_prison():
    """Draws a ring in the air with one hand, throws both arms wide, and snaps them shut, one clawed hand locked over the other: whoever stands
    in the ring is caught in a cage of ice. He holds it shut, trembling, and lets go."""
    m = water('Ice_Prison', 54, 'Ice prison')
    m.step('L', 17, 24, (.20, .36, 4), lift=.06, heel=-8).step('L', 41, 48, m.home('L'), lift=.05, heel=14)
    m.k(1.9, weight=.60, chest=(-24, 3, 1), pelvis=(-18, 0, 1)).k(4.2, weight=.30, sink=.08, pelvis=(-31, 6, -1), chest=(-49, 15, -6), look=(0, 4, 1.4), handL=(.30, .22, -.18), handR=(-.30, .36, -.36), elbowL=34, elbowR=44,
        gripL='soft', gripR='water', poseL='guard', poseR=((-.10, .85, -.52), (-.15, .50, .85)))
    m.k(7.5, weight=.05, sink=.08, chest=(-54, 6, -4), handR=(-.52, .34, .02), poseR=((.45, .80, .40), (-.20, .55, -.80)), elbowR=60)
    m.k(11, weight=.30, sink=.03, pelvis=(-16, 0, 1), chest=(-26, -5, 3), handR=(-.18, .42, .38), poseR=((-.15, .45, .88), (-.15, .88, -.45)))
    m.k(14.5, weight=.80, sink=.08, pelvis=(0, 3, 2), chest=(12, 6, 8), handR=(.10, .54, .06), poseR=((-.60, .78, .15), (-.40, .20, -.90)), elbowR=76, look=(0, 4, 1.5))
    m.k(18, weight=.15, sink=.11, pelvis=(-14, 6, 0), chest=(-10, 14, 0), handR=(-.12, .50, -.22), poseR=((-.10, .95, -.30), (-.30, .25, .92)), elbowR=50)
    m.k(22.4, weight=.15, sink=.06, pelvis=(-24, -2, 0), chest=(-32, -9, -2), handL=(.62, .18, .14), handR=(-.60, .14, .10), elbowL=62, elbowR=66, gripL='splay', gripR='splay',
        poseL=((.60, .55, .58), (-.45, .85, -.10)), poseR=((.60, .55, .58), (-.45, .85, -.10)))
    m.k(25, handL=(.58, .27, .13), handR=(-.57, .24, .07), pelvis=(-14, 6, 0))         # the hips go first, the arms still hang back ...
    m.k(27, weight=.80, sink=.18, chest=(-6, 20, 0))
    m.k(27.6, handL=(.12, .50, .13), handR=(-.10, .51, -.05), gripL='claw', gripR='claw', elbowL=66, elbowR=50,            # ... and snap shut: one hand locks over the other
        poseL=((-.40, .88, .20), (-.35, .15, -.92)), poseR=((-.40, .88, .10), (-.35, .15, .92)))
    m.stop(27.6, 'handL', 'handR', 'poseL', 'poseR').stop(27, 'chest').jolt(28, .9)
    m.k(31, sink=.22, pelvis=(-18, 7, -1), chest=(-15, 21, -2), handL=(.13, .475, .11), handR=(-.11, .485, -.06))
    m.k(38.5, weight=.7, sink=.21, pelvis=(-19, 7, -1), chest=(-17, 20, -2), handL=(.13, .475, .11), handR=(-.11, .485, -.06), gripL='claw', gripR='claw',
        poseL=((-.40, .88, .20), (-.35, .15, -.92)), poseR=((-.40, .88, .10), (-.35, .15, .92)))
    m.impact(28.5, 4, .5)
    closing(m, 43, 47.6, sink=.145)
    for h, ph in (('handL', 0.), ('handR', 1.7)):
        m.add(h, shiver(28, 40, ph, .005))
    m.event(5, 'ring', hand='r').event(18, 'ring_closed', at=(0, 2.5, 1.1)).event(28, 'prison', at=(0, 2.5, 1.1)).event(39, 'off', hand='r')
    m.hit(28, 32, (0, 2.5, 1.0), 1.1, reach=9, damage=14, label='freeze')
    return m.cancel(42, 54).cost(24, 7).guard(54)


def water_rising_column():
    """The finished column ride of animations/water_stone, taller, and with the arms opened wider on top."""
    m = adopt(rising_column(), 'Water_Rising_Column')
    m.extra = [('root', column_height(1.45, (11.6, 9, 17), .014, (56, 15, 9), 92))]
    # the launch presses him into his knees and the braking does it again, harder; on top the hips find the balance first, the chest answers late
    push = lambda f, at, w: np.exp(-((f - at) / w) ** 2)
    m.add('sink', lambda f: .055 * push(f, 18.5, 4) + .070 * push(f, 79, 4.5) - .02 * push(f, 66, 5))
    m.add('chest', lambda f: np.array([0, 9., 0]) * push(f, 19, 4) + np.array([0, 9., 0]) * push(f, 80, 4.5) + np.array([5., 0, 5.]) * push(f, 46, 9) * np.sin((f - 42) * .55))
    m.add('pelvis', lambda f: np.array([0, 5., 0]) * (push(f, 18, 4) + push(f, 78.5, 4.5)) - np.array([3., 0, 3.]) * push(f, 46, 9) * np.sin((f - 39.5) * .55))
    m.events = []
    m.event(12, 'column', at=(0, 0, .05)).event(36, 'top', at=(0, 0, 1.5)).event(78, 'off', at=(0, 0, .05))
    return m.window('armor', 14, 74).cancel(82, 92).cost(24, 5)


def ice_frost_nova():
    """Opens wide, wraps the cold in with half a turn and coils down over it, then leaps out of the turn and slams both palms on the ground."""
    m, S, T, W = water('Ice_Frost_Nova', 52, 'Frost nova'), .22, .20, (0, 0, -1)
    m.step('R', 3, 10.5, (.37, .30, 150), lift=.07, heel=14, around=215, tuck=.33).pivot('L', 3, 12, 128)
    m.leap(19.5, 32.6, L=(.25 + S, .24 + T, 374), R=(-.20 + S, -.26 + T, 326), dip=6, crouch=.43, up=-.02, land=.31, give=3.4, absorb=.64, heel=48)
    m.step('L', 42, 48, m.home('L', (S, T), 360), lift=.04, heel=12).step('R', 46, 51.5, m.home('R', (S, T), 360), lift=.03, heel=10)
    m.k(1, aim=(0, 0, 0)).k(3.6, aim=(.03, .0, 250)).k(8, aim=(.15, .11, 500)).k(12, aim=(.26, .21, 600)).k(16.5, aim=(.27, .22, 600)).k(19.5, aim=(.25, .20, 300)).k(21, aim=(.25, .20, 0))
    m.k(3, sink=.03, weight=.85, pelvis=(-26, 0, 0), chest=(-42, -7, -2), look=(0, 4, 1.5), handL=(.60, .22, .08), handR=(-.56, .14, .10), elbowL=60, elbowR=66,
        gripL='water', gripR='water', poseL=((.75, .60, .25), (-.40, .80, .10)), poseR=((.75, .60, .25), (-.40, .80, .10)))
    m.k(6.8, sink=.14, pelvis=(58, 6, 0), chest=(50, 16, 4), handL=(.36, .44, -.02), handR=(-.36, .42, .04), headown=0)
    m.k(10.5, pelvis=(140, 16, 0), sink=.33).k(11.4, chest=(152, 46, 0), headown=1, head=(0, 14, 0), handL=(.10, .46, -.10), handR=(-.10, .43, -.24), elbowL=70, elbowR=62,
        gripL='claw', gripR='claw', poseL=((-.85, .50, .05), (-.40, -.70, -.50)), poseR=((-.85, .50, .05), (-.40, -.60, .60)))
    m.k(14.5, weight=.5, pelvis=(146, 24, 0)).k(15, chest=(152, 58, -4), handL=(.09, .46, -.12), handR=(-.10, .43, -.25))
    m.k(19.5, pelvis=(196, 2, 0)).k(20.4, chest=(216, 0, 4), handL=(.30, .22, .30), handR=(-.32, .16, .30), elbowL=70, elbowR=74, gripL='splay', gripR='splay',
        poseL=((.10, .10, .98), (-.30, .90, .10)), poseR=((.10, .10, .98), (-.30, .90, .10)))
    m.k(25, chest=(276, -16, 2), handL=(.29, .06, .46), handR=(-.31, .02, .46), headown=.6, head=(0, 6, 0))
    m.k(27, pelvis=(298, -4, 0)).k(30, chest=(322, 0, 0), handL=(.27, .10, .47), handR=(-.29, .06, .47)).k(32.6, pelvis=(338, 26, 0), headown=0, look=(S, 2.4, .4))
    for f, r in ((22.5, 0), (27, 1), (30.5, 2)):                  # knees come up under him, so that he lands already folded
        m.k(f, legL=(.10, .10 + .08 * r, -.68 + .06 * r), legR=(.10, -.12 + .12 * r, -.64 + .04 * r), kneeL=20 + 6 * r, kneeR=20 + 6 * r, flexL=36 - 8 * r, flexR=40 - 8 * r)
    m.k(33, chest=(336, 42, 0), handL=(.22, .52, .06), handR=(-.20, .52, .04), poseL=((.10, .80, .55), (.0, .60, -.80)), poseR=((.10, .80, .55), (.0, .60, -.80)))
    m.k(35.4, gripL='splay', gripR='splay', weight=.60, pelvis=(341, 46, 0), chest=(337, 90, 0), handL=(.18, .42, -.38), handR=(-.16, .42, -.40)).k(35.6, heelL=12, heelR=54)
    m.hold('L', 35.4, 39.5, (.19 + S, .50 + T, .137), point=(.30, 1, -.6), palm=W, into=2.6, out=5).hold('R', 35.8, 39, (-.15 + S, .44 + T, .136), point=(-.35, 1, -.6), palm=W, into=2.6, out=5)
    m.jolt(36, .9).k(40, weight=.58, sink=.61, pelvis=(340, 42, 0), chest=(336, 82, 0), look=(S, 3.5, .8), heelL=10, heelR=50)
    m.k(42.5, handL=(.38, .50, -.30), handR=(-.38, .48, -.32), elbowL=46, elbowR=52)
    m.k(46.4, sink=.19, pelvis=(338, 10, 0), chest=(333, 20, -1), look=(S, 4, 1.5), handL=(.36, .28, -.30), handR=(-.31, .25, -.31), elbowL=38, elbowR=44,
        gripL='soft', gripR='soft', poseL='down', poseR='down', heelL=0, heelR=0)
    m.event(6, 'gather', at=(0, 0, 1.1)).event(36, 'nova', at=(S, .4 + T, .05)).hit(36, 40, (S, .2 + T, .4), 3.2, damage=20, push=1.5, label='frost ring')
    return m.window('armor', 17, 39).cancel(43, 52).cost(26, 5).guard(52, travel=T, side=S, turn=360)


def water_wave_surf():
    """Rides a wave side-on: the board carves left and right under deep knees, the rear hand trails in the wall of water."""
    m = water('Water_Wave_Surf', 61, 'Wave surf', drag=22., loop=True, start=dict(
        feet=((.04, .46, -52), (-.04, -.42, -92)), sink=.27, pelvis=(-66, 7, 0), chest=(-40, 15, -4), look=(.2, 6, 1.35), weight=.55,
        handL=(.42, .38, .02), handR=(-.52, -.02, -.22), elbowL=52, elbowR=44, gripL='balance', gripR='water',
        poseL=((.45, .85, .15), (.0, .20, -.98)), poseR=((.80, -.30, -.50), (-.25, .75, -.60))))
    m.platform = True
    m.wave('root', (.22, 0, 0, 0, 0, 0), 1, .0).wave('root', (0, 0, .07, 0, 0, 0), 2, .1).wave('root', (0, 0, 0, 13, 0, -9), 1, .22).wave('root', (0, 0, 0, 0, 4, 0), 2, .3)
    m.wave('sink', .055, 2, .35).wave('pelvis', (6, 2, 0), 1, .30).wave('chest', (13, 0, 7), 1, .36).wave('chest', (0, 5, 0), 2, .42)
    m.wave('handL', (.05, .03, .10), 1, .45).wave('handL', (0, 0, .03), 2, .5).wave('handR', (-.05, .06, .05), 1, .55).wave('handR', (0, .02, .03), 2, .6)
    # the hips ride into every turn, the shoulders wind up against them and follow late, the arms last
    m.wave('lean', (.05, 0), 1, .24).wave('pelvis', (5, 0, 4), 1, .22).wave('chest', (6, 0, 0), 1, .42).wave('sink', .025, 1, .30)
    m.wave('weight', .24, 1, .62).wave('nod', 2., 2, .5)
    m.belt = (0., 7.)
    return m.event(1, 'wave', foot='l').event(16, 'spray', hand='r').event(46, 'spray', hand='r').cost(0, 0)


def water_healing_stance():
    """Stands and breathes: the hands gather light from both sides up over the head, bring it down past the heart, and pour it into the ground."""
    m = water('Water_Healing_Stance', 121, 'Healing stance', drag=22., loop=True, start=dict(
        sink=.085, pelvis=(-8, 2, 0), chest=(-8, 8, 0), look=(0, 3, 1.0), nod=2, weight=.5, handL=(.165, .39, -.40), handR=(-.155, .395, -.41), elbowL=54, elbowR=58,
        gripL='water', gripR='water', poseL=((-.72, .66, -.10), (.05, .30, .95)), poseR=((-.72, .66, -.10), (.05, .30, .95))))
    m.k(16, handL=(.46, .28, -.34), handR=(-.44, .26, -.36), poseL=((.45, .80, -.35), (-.10, .45, .88)), poseR=((.45, .80, -.35), (-.10, .45, .88)))
    # the breath lifts him and lets him down, and the weight pours slowly from foot to foot under it
    m.wave('weight', .13, 1, .05).wave('pelvis', (3.5, 0, 1.2), 1, .02).wave('chest', (5, 0, 1.8), 1, -.04)
    m.k(30, sink=.045, chest=(-9, 1, 0), handL=(.63, .14, -.02), handR=(-.62, .11, -.05), elbowL=36, elbowR=38,
        poseL=((.92, .35, .10), (-.05, .25, .97)), poseR=((.92, .35, .10), (-.05, .25, .97)))
    m.k(44, handL=(.40, .12, .38), handR=(-.40, .09, .37), elbowL=62, elbowR=64, poseL=((.35, .15, .92), (-.75, .25, .60)), poseR=((.35, .15, .92), (-.75, .25, .60)))
    m.k(50, sink=.0, pelvis=(-8, -2, 0), chest=(-8, -8, 0), look=(0, 3, 2.2), nod=0)
    m.k(56, handL=(.17, .22, .44), handR=(-.16, .20, .45), elbowL=76, elbowR=78, poseL=((-.55, .10, .82), (-.45, .50, -.74)), poseR=((-.55, .10, .82), (-.45, .50, -.74)))
    m.k(70, sink=.03, chest=(-8, 2, 0), look=(0, 3, 1.4), handL=(.12, .33, .05), handR=(-.11, .31, .02), elbowL=66, elbowR=68,
        poseL=((-.88, .30, .35), (-.15, -.90, -.35)), poseR=((-.88, .30, .35), (-.15, -.90, -.35)))
    m.k(80, handL=(.12, .32, -.08), handR=(-.11, .30, -.11), poseL=((-.85, .50, .10), (-.10, -.35, -.93)), poseR=((-.85, .50, .10), (-.10, -.35, -.93)))
    m.k(95, sink=.150, pelvis=(-8, 5, 0), chest=(-8, 15, 0), look=(0, 2.6, .7), handL=(.17, .36, -.39), handR=(-.16, .355, -.40), elbowL=52, elbowR=54,
        poseL=((-.45, .88, -.05), (.0, -.05, -1.)), poseR=((-.45, .88, -.05), (.0, -.05, -1.)))
    m.k(108, sink=.10, handL=(.17, .385, -.39), handR=(-.16, .39, -.40), poseL=((-.55, .80, -.06), (-.82, -.55, .05)), poseR=((-.55, .80, -.06), (-.82, -.55, .05)))
    m.wave('weight', .16, 1, .1).wave('pelvis', (2.5, 0, 1.2), 1, .2).wave('chest', (-3., 0, -1.5), 1, .3)
    m.event(20, 'gather', hand='l').event(62, 'heal', bone='spine_03').event(92, 'pour', at=(0, .3, .1))
    return m.cancel(1, 121).cost(-20, 0)


def water_mist_step():
    """Dissolves: drops low, crosses over to the left and forward, and comes out of a full turn beside the enemy as if poured there."""
    m, S, T = water('Water_Mist_Step', 32, 'Mist step', drag=30.), 1.15, 1.10
    m.blend = .07
    m.step('R', 3, 12, (.56, .52, 82), lift=.07, heel=-6, around=177, tuck=.30).pivot('L', 4, 10, 60)
    m.step('L', 11, 21, m.home('L', (S, T), 360), lift=.09, heel=26, around=230, tuck=.34).pivot('R', 11, 20, 250)
    m.step('R', 20.5, 28.5, m.home('R', (S, T), 360), lift=.06, heel=22)
    m.k(1, aim=(0, 0, 0)).k(3, aim=(.05, -.02, 10)).k(7, aim=(.24, .17, 25)).k(12, aim=(.60, .54, 25)).k(19, aim=(1.04, 1.0, 25)).k(24, aim=(S, T, 25)).k(29, aim=(S, T, 0))
    m.k(3, sink=.12, weight=.2, pelvis=(-18, 7, 4), chest=(-34, 14, -2), handL=(.22, .42, -.10), handR=(-.34, .20, -.14), gripL='water', gripR='water')
    m.k(8, sink=.27, pelvis=(52, 12, 10), handL=(.50, .28, -.04), handR=(-.02, .48, -.16), elbowL=50, elbowR=60, poseL='balance', poseR='balance').k(8.6, chest=(40, 26, 10))
    m.k(12, sink=.30, pelvis=(128, 12, 6)).k(13, chest=(118, 24, 8), handL=(.52, .16, -.02), handR=(-.30, .40, -.18))
    m.k(17, sink=.27, pelvis=(238, 9, 0)).k(18, chest=(222, 18, 2), handL=(.44, .26, -.04), handR=(-.50, .16, -.12))
    m.k(22, sink=.18, pelvis=(322, 6, 0)).k(23, chest=(308, 12, -2), handL=(.40, .40, -.10), handR=(-.44, .16, -.24))
    m.k(27, sink=.13, pelvis=(338, 6, -1), chest=(328, 13, -2), handL=(.35, .27, -.30), handR=(-.30, .23, -.33), gripL='soft', gripR='soft')
    m.spot = (9, 18, 360)
    m.event(4, 'mist', bone='spine_02').event(21, 'reform', bone='spine_02')
    return m.window('immune', 5, 20).cancel(23, 32).cost(14, 2).guard(32, travel=T, side=S, turn=360)


def water_ring_shield():
    """Both arms draw one great circle: low across the front, up on the left, back over the head while the spine arches, and down on the right,
    then they open into a wide stance and hold the ring of water out."""
    m = water('Water_Ring_Shield', 52, 'Water ring shield', drag=30.)
    m.step('L', 18, 24, (.32, .32, 14), lift=.06, heel=-6).step('L', 40, 47, m.home('L'), lift=.05, heel=14)
    m.k(3.6, weight=.05, sink=.10, pelvis=(-38, 6, -2), chest=(-56, 14, -7), look=(0, 4, 1.4), handL=(.08, .42, -.28), handR=(-.42, .20, -.28), elbowL=44, elbowR=48,
        gripL='water', gripR='water', poseL=((-.35, .92, -.15), (-.20, .40, .88)), poseR=((.15, .95, -.25), (-.55, .40, .70)))
    m.k(7.4, weight=.70, sink=.19, pelvis=(-4, 9, 1), chest=(-4, 20, 4), handL=(.22, .51, -.14), handR=(-.14, .54, -.16),
        poseL=((-.30, .92, .10), (-.10, -.10, -.98)), poseR=((.30, .92, .0), (-.55, .40, -.70)))
    m.k(10.6, weight=.97, sink=.15, pelvis=(24, 4, 4), chest=(50, 6, 12), handL=(.52, .30, .08), handR=(.04, .55, .08), elbowL=56, elbowR=80, look=(.6, 4, 1.7),
        poseL=((.55, .80, .20), (.05, .55, -.83)), poseR=((-.40, .85, .30), (-.60, .30, -.74)))
    m.k(13.8, weight=.70, sink=.05, pelvis=(20, -6, 3), chest=(36, -18, 10), handL=(.48, .02, .34), handR=(-.02, .32, .43), elbowL=78, elbowR=88, look=(.6, 4, 2.1),
        poseL=((.45, .10, .88), (.10, .95, -.20)), poseR=((-.40, .35, .85), (-.20, .85, -.45)), heelR=12)
    m.k(16.8, weight=.35, sink=.03, pelvis=(-6, -9, 0), chest=(-10, -24, -4), handL=(.16, .0, .51), handR=(-.36, -.02, .40), elbowL=84, elbowR=80,
        poseL=((-.25, -.10, .96), (-.30, .90, .10)), poseR=((.40, -.10, .90), (-.10, .95, .15)), heelR=16)
    m.k(20, weight=.05, sink=.10, pelvis=(-34, -1, -4), chest=(-54, -6, -13), handL=(-.02, .32, .40), handR=(-.58, .14, .06), elbowL=74, elbowR=54, look=(0, 4, 1.6), heelR=0,
        poseL=((-.55, .60, .58), (-.30, .60, -.74)), poseR=((.80, .55, .10), (.0, .30, -.95)))
    m.k(24, weight=.62, sink=.23, pelvis=(-14, 8, 0), chest=(-18, 14, 0), handL=(.42, .43, .02), handR=(-.44, .40, .0), elbowL=48, elbowR=52,
        gripL='splay', gripR='splay', poseL=((.45, .50, .74), (.50, .72, -.48)), poseR=((.45, .50, .74), (.50, .72, -.48)))
    m.k(28, weight=.66, sink=.25, pelvis=(-10, 7, 0), chest=(-8, 11, 2), handL=(.56, .30, .05), handR=(-.54, .32, .04), gripL='water', gripR='water',
        poseL=((.45, .30, .84), (.80, .50, -.32)), poseR=((.45, .30, .84), (.80, .50, -.32)))
    m.k(37, weight=.52, sink=.23, pelvis=(-18, 7, 0), chest=(-24, 10, -2), handL=(.55, .33, .06), handR=(-.57, .27, .05), poseL=((.45, .30, .84), (.80, .50, -.32)),
        poseR=((.45, .30, .84), (.80, .50, -.32)))
    m.impact(24.9, 1.5, .5, 5)
    closing(m, 42, 46.4, sink=.14)
    for h, sg in (('handL', 1), ('handR', -1)):                   # while it stands the hands keep the ring turning
        m.add(h, lambda f, sg=sg: .03 * ease((f - 25) / 4) * ease((40 - f) / 4) * np.array([0, sg * np.sin(f * .55), np.cos(f * .55)]))
    m.event(8, 'gather', hand='l').event(12, 'ring', at=(0, 0, 1.1)).event(24, 'shield', at=(0, 0, 1.1)).event(38, 'off', at=(0, 0, 1.1))
    return m.window('block', 12, 38).cancel(39, 52).cost(18, 3).guard(52)


def water_tsunami_finisher():
    """Steps back and draws the sea in, rolls it up his spine until he stands on his toes with both arms high, holds his breath,
    then leaps and brings it all down in front of him."""
    m, T = water('Water_Tsunami_Finisher', 104, 'Tsunami', drag=30.), .22
    m.step('R', 5, 13, (-.22, -.66, -46), lift=.05, heel=26).step('L', 16, 25, (.13, -.38, -8), lift=.05, heel=-10).pivot('R', 20, 28, -30)
    m.leap(59, 71, L=m.home('L', (0, T)), R=(-.20, -.30, -40), dip=5, crouch=.17, up=-.05, land=.12, give=5, absorb=.37, heel=50)
    m.step('R', 86, 94, m.home('R', (0, T)), lift=.055, heel=14)
    m.k(3, weight=.40).k(5, weight=.95, sink=.05, pelvis=(-18, 5, 0), chest=(-20, 15, 0), handL=(.36, .49, -.02), handR=(-.28, .51, -.05), poseL='press', poseR='press',
                             gripL='water', gripR='water', elbowL=42, elbowR=46)
    m.k(13, weight=.25, sink=.20, pelvis=(-38, 12, -2), chest=(-42, 26, -3), look=(0, 3.6, 1.0), handL=(.32, .26, -.42), handR=(-.38, .12, -.42), elbowL=34, elbowR=36,
        poseL=((.10, .80, -.60), (-.10, -.60, -.80)), poseR=((.10, .80, -.60), (-.10, -.60, -.80)))
    m.k(20, weight=.0, sink=.25, pelvis=(-32, 17, 0), chest=(-34, 40, 0), handL=(.50, -.06, -.34), handR=(-.52, -.12, -.33), elbowL=40, elbowR=42,
        poseL=((.40, -.20, -.90), (-.20, .95, -.10)), poseR=((.40, -.20, -.90), (-.20, .95, -.10)))
    m.k(27, weight=.45, sink=.27, pelvis=(-22, 20, 0), chest=(-24, 48, 0), look=(0, 3, .8), handL=(.27, .35, -.39), handR=(-.26, .345, -.40), gripL='scoop', gripR='scoop',
        poseL=((-.10, .80, -.60), (-.10, .60, .78)), poseR=((-.10, .80, -.60), (-.10, .60, .78)))
    m.k(33, pelvis=(-18, 4, 0)).k(35, sink=.10, chest=(-20, 18, 0), look=(0, 4, 1.5), handL=(.27, .48, -.08), handR=(-.26, .47, -.13), elbowL=54, elbowR=58,
                                   gripL='water', gripR='water', poseL=((.0, .85, -.52), (-.10, .50, .85)), poseR=((.0, .85, -.52), (-.10, .50, .85)))
    m.k(39, pelvis=(-16, -5, 0), heelL=6, heelR=8).k(44, weight=.5, sink=-.03, chest=(-18, -15, 0), look=(0, 4, 2.3), handL=(.25, .16, .49), handR=(-.25, .11, .49),
                                                     poseL=((.15, .20, .97), (-.25, .10, .96)), poseR=((.15, .20, .97), (-.25, .10, .96)))
    m.k(47, sink=-.055, heelL=40, heelR=42).k(51, sink=-.055, heelL=44, heelR=45, chest=(-18, -19, 0), handL=(.24, .08, .52), handR=(-.24, .03, .52), look=(0, 4, 1.8),
                                              poseL=((.20, -.10, .97), (-.20, .97, .10)), poseR=((.20, -.10, .97), (-.20, .97, .10)), gripL='splay', gripR='splay')
    m.k(55, weight=.4, pelvis=(-18, 4, 0), chest=(-22, -8, 0), handL=(.25, -.02, .47), handR=(-.25, -.08, .46))
    m.k(61, pelvis=(-14, -6, 0)).k(64, chest=(-18, -20, 0), handL=(.22, -.06, .48), handR=(-.22, -.10, .48), elbowL=78, elbowR=80, look=(0, 3.4, 1.2))
    m.k(64, legL=(.06, .26, -.62), legR=(.08, -.30, -.68), kneeL=6, kneeR=10, flexL=20, flexR=42).k(69, legL=(.06, .38, -.78), legR=(.06, -.26, -.80), flexL=4, flexR=24)
    m.k(69.4, pelvis=(-8, 14, 0), chest=(-8, 20, 0), handL=(.18, .42, .36), handR=(-.17, .40, .36))
    m.k(71.4, weight=.72, pelvis=(-6, 20, 0), chest=(-4, 44, 0), handL=(.16, .57, .08), handR=(-.14, .58, .04), elbowL=52, elbowR=56, look=(0, 3, .7), heelR=34,
        poseL=((.10, .85, .52), (-.05, .50, -.86)), poseR=((.10, .85, .52), (-.05, .50, -.86)))
    m.k(76, weight=.75, sink=.38, pelvis=(-6, 24, 0), chest=(-2, 56, 0), handL=(.20, .48, -.22), handR=(-.18, .48, -.25), gripL='water', gripR='water', heelR=44)
    m.k(83, weight=.80, sink=.30, pelvis=(-10, 18, 0), chest=(-10, 46, 0), look=(0, 3.4, .9), handL=(.46, .06, -.34), handR=(-.44, .02, -.36), elbowL=40, elbowR=42, heelR=50,
        poseL=((.30, .40, -.85), (-.10, -.85, -.45)), poseR=((.30, .40, -.85), (-.10, -.85, -.45)))
    m.k(90, look=(0, 4 + T, 1.4), sink=.22, pelvis=(-14, 10, 0), chest=(-17, 24, 0))
    closing(m, 91, 96.4, sink=.14, look=(0, 4 + T, 1.55))
    m.jolt(72, .9).impact(72.3, 1.5, .6, 6)
    m.event(6, 'gather', hand='r').event(27, 'draw', at=(0, 1.5, .1)).event(44, 'rise', at=(0, -.6, 2.6)).event(51, 'hold', at=(0, -.4, 2.8)).event(72, 'surge', at=(0, 2., .1))
    m.event(84, 'off', at=(0, 4., .1)).hit(72, 80, (0, 3.2, 1.), 2.4, reach=14, damage=60, push=8, label='tsunami').window('armor', 28, 80)
    return m.cancel(90, 104).cost(40, 12).guard(104, travel=T)


CLIPS = dict(Water_Jet_Burst=water_jet_burst, Water_Jet_Sweep=water_jet_sweep, Ice_Wall=ice_wall, Ice_Spikes_Thrust=ice_spikes_thrust,
             Ice_Spikes_Barrage=ice_spikes_barrage, Water_Tidal_Rush_Sphere=water_tidal_sphere,
             Water_Tidal_Rush_Surge=water_tidal_surge, Water_Tidal_Rush=water_tidal_rush,
             Water_Whip_1=water_whip_1, Water_Whip_2=water_whip_2, Water_Whip_3=water_whip_3, Water_Whip_4=water_whip_4,
             Water_Rising_Column=water_rising_column, Water_Spout=water_spout, Ice_Frost_Nova=ice_frost_nova, Water_Wave_Surf=water_wave_surf,
             Water_Ring_Shield=water_ring_shield, Water_Healing_Stance=water_healing_stance, Water_Mist_Step=water_mist_step,
             Ice_Prison=ice_prison, Water_Tsunami_Finisher=water_tsunami_finisher)
