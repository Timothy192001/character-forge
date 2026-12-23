"""Every check with its limit and its plain-English meaning, and which checks apply to which move (no Blender needed).

Foot slide (20 mm) and ground penetration (5 mm) are the project's requirements; the other limits are working values.
Bars that belong to one move also live here, not in the clips, so that a clip cannot set its own.
"""
from collections import namedtuple

Check = namedtuple('Check', 'limit rule unit gate label meaning')
MAX, MIN = 'max', 'min'

LIMITS = {
    'foot_slide_mm': Check(20., MAX, 'mm', True, 'Foot slide', 'furthest a planted foot moves on its support (120 Hz)'),
    'skid_mm': Check(20., MAX, 'mm', True, 'Skid', 'how far a foot slides close to the floor before it lands, after it lifts or in mid-step (skin under 6 mm, 120 Hz)'),
    'ground_penetration_mm': Check(5., MAX, 'mm', True, 'Below ground', 'deepest any point of the body goes below the floor, or below the platform it stands on (whole mesh, 120 Hz)'),
    'foot_hover_mm': Check(12., MAX, 'mm', True, 'Foot hover', 'largest gap under a foot that should be planted'),
    'joint_violations': Check(0, MAX, '', True, 'Joint limits', 'how often a joint is outside human range (120 Hz)'),
    'pop_deg': Check(25., MAX, 'deg/f²', True, 'Sudden jerk', 'largest change of any joint speed from one frame to the next'),
    'balance_mm': Check(80., MAX, 'mm', True, 'Balance', 'how far the dynamic balance point leaves the feet'),
    'com_shift_mm': Check(50., MIN, 'mm', True, 'Weight shift', 'centre-of-mass travel over the support, all directions'),
    'hip_chest_deg': Check(8., MIN, 'deg', True, 'Hip-chest twist', 'largest chest twist against the hips'),
    'eye_angle_deg': Check(35., MAX, 'deg', True, 'Eyes off target', 'turn left to the eyes after the head has turned to the target'),
    'face_visible_pct': Check(80., MIN, '%', True, 'Face visible', 'least of the face seen from the front (-20, 0 and +20 degrees, averaged)'),
    'silhouette_pct': Check(25., MIN, '%', True, 'Arm outline', 'arm area readable outside the body at the key frames'),
    'hood_margin_mm': Check(30., MIN, 'mm', True, 'Hood gap', 'hands and forearms to the hood'),
    'hand_below_eyes_mm': Check(50., MIN, 'mm', True, 'Hands below eyes', 'wrists stay this far below the eye line'),
    'skirt_margin_mm': Check(0., MIN, 'mm', True, 'Coat gap', 'hands and forearms to the coat over hips and thighs'),
    'torso_margin_mm': Check(0., MIN, 'mm', True, 'Tunic gap', 'hands and forearms to the tunic'),
    'arms_margin_mm': Check(0., MIN, 'mm', True, 'Arm-to-arm gap', 'forearms and hands to each other'),
    'arm_body_gap_mm': Check(20., MIN, 'mm', True, 'Arm to body', 'smallest gap between forearms or hands and torso, head or legs, skin to skin every half frame; below 0 = inside, 100 = 100 or more'),
    'elbow_gap_mm': Check(-3., MIN, 'mm', True, 'Elbow to body', 'smallest gap between an elbow and the torso, skin to skin; a light touch is fine, going inside (below 0) is not'),
    'arm_arm_gap_mm': Check(10., MIN, 'mm', True, 'Hand to hand', 'smallest gap between the left and the right forearm, hand and fingers, skin to skin; below 0 = inside'),
    'leg_gap_mm': Check(5., MIN, 'mm', True, 'Leg to leg', 'smallest gap between the legs below the top of the thighs, skin to skin; below 0 = inside'),
    'hem_span_mm': Check(950., MAX, 'mm', True, 'Hem spread', 'ankle spread the coat hem has to open to'),
    'knee_flex_deg': Check(100., MAX, 'deg', True, 'Knee bend', 'deepest bend of either knee; more would push it through the cloth'),
    'cues': Check(1, MIN, '', True, 'Timed effects', 'effect events that are tied to something the body does'),
    'cue_error_frames': Check(1., MAX, 'f', True, 'Effect timing', 'furthest an effect event is from the moment the body really does it'),
    'strikes': Check(1, MIN, '', True, 'Strikes', 'strikes that are declared, so that their whip order is tested'),
    'whip_faults': Check(0, MAX, '', True, 'Whip order', 'strikes that do not travel hips, chest, hand, fingertips within 1.5 to 10 frames'),
    'stall_frames': Check(3, MAX, 'f', True, 'Freeze', 'longest standstill of the whole body between the first and the last event'),
    'chest_turn_deg': Check(180., MIN, 'deg', True, 'Torso turn', 'how far the chest turns over the whole clip'),
    'com_low_pct': Check(86., MAX, '%', True, 'Low stance', 'lowest height of the centre of gravity, as a share of standing height'),
    'turned_away_frames': Check(0, MAX, 'f', True, 'Back turned', 'frames in a row with the chest facing more than 100 degrees away'),
    'dodge_clearance_mm': Check(0., MIN, 'mm', True, 'Shot clearance', 'smallest gap to a chest-high shot from EVADE_ON to EVADE_OFF'),
    'recovery_mm': Check(5., MAX, 'mm', True, 'End pose', 'furthest any joint ends from the shared guard'),
    'recovery_deg': Check(1., MAX, 'deg', True, 'End pose angle', 'largest rotation left between the last frame and the shared guard'),
    'end_speed_mm': Check(4., MAX, 'mm/f', True, 'End speed', 'fastest joint on the last frame, so the clip really comes to rest'),
    'loop_jump_mm': Check(2., MAX, 'mm/f', True, 'Loop seam', 'change of speed where the idle loops'),
    'garment_exposure_pct': Check(.5, MAX, '%', False, 'Skin showing', 'covered skin that pokes through a real garment mesh'),
}

IDLE = 'I00'                                                      # the combat idle: it only stands, breathes and loops
IDLE_SKIPS = ('com_shift_mm', 'hip_chest_deg', 'silhouette_pct', 'stall_frames', 'cues')
STRIKERS = ('W01', 'W02', 'W03', 'W04', 'S05')                    # these must declare at least one strike
TARGETS = {'StoneRide': {'chest_turn_deg': 350., 'com_low_pct': 84.},
           'Dodge': {'chest_turn_deg': 180., 'com_low_pct': 86.},
           'DodgeSpin': {'chest_turn_deg': 350., 'com_low_pct': 88.}}
TURN_AWAY = {'S03': 14, 'S04': 14}                                # frames in a row; every other move: none
# What can be asked of an action this package did not make. The rest is still measured, but only as advice.
# Hands may touch each other there: it could be a clap.
UNIVERSAL = ('foot_slide_mm', 'ground_penetration_mm', 'joint_violations', 'pop_deg', 'hood_margin_mm',
             'skirt_margin_mm', 'torso_margin_mm', 'arm_body_gap_mm', 'elbow_gap_mm', 'leg_gap_mm', 'hem_span_mm')
SKIN = ('arm_body_gap_mm', 'elbow_gap_mm', 'arm_arm_gap_mm', 'leg_gap_mm')     # these share one line on screen
NEED_AUTHOR = ('cues', 'cue_error_frames', 'strikes', 'whip_faults', 'stall_frames', 'eye_angle_deg', 'silhouette_pct',
               'turned_away_frames', 'recovery_mm', 'recovery_deg', 'end_speed_mm', 'com_shift_mm', 'hip_chest_deg')


def base_name(meta):
    """'BendWS_S04_DodgeMirror_v02' -> 'Dodge'"""
    p = meta['action'].split('_')
    return p[2].replace('Mirror', '') if len(p) > 2 else meta['action']


def limits_for(meta, gate_garment=False):
    """The checks that apply to this action: {name: Check}."""
    out = dict(LIMITS)
    if gate_garment:
        out['garment_exposure_pct'] = out['garment_exposure_pct']._replace(gate=True)
    own = {} if meta.get('detected') else TARGETS.get(base_name(meta), {})
    for k in ('chest_turn_deg', 'com_low_pct'):
        if k in own:
            out[k] = out[k]._replace(limit=own[k])
        else:
            del out[k]
    if meta.get('detected'):                                      # a foreign action: nothing was declared about it
        return {k: c._replace(gate=c.gate and k in UNIVERSAL) for k, c in out.items()
                if k not in NEED_AUTHOR + ('loop_jump_mm', 'dodge_clearance_mm')}
    out['turned_away_frames'] = out['turned_away_frames']._replace(limit=TURN_AWAY.get(meta['code'], 0))
    if meta['code'] not in STRIKERS:
        del out['strikes']
    for k in IDLE_SKIPS if meta['code'] == IDLE else ('loop_jump_mm',):
        out.pop(k, None)
    return out


def verdict(check, value):
    return bool(value <= check.limit if check.rule == MAX else value >= check.limit)


def used(rule, limit, value):
    """Share of the limit that is used up: 0 = plenty of room, 1 = exactly at the limit, above 1 = over it."""
    if rule == MAX:
        return max(value, 0) / limit if limit else float(value > 0) * (1 + value)
    if limit <= 0:                                                # a gap that may close: 50 mm more is plenty of room
        return max(1 - (value - limit) / 50., 0.)
    return limit / value if value > limit / 2 else 3 - 2 * value / limit


def show(value, unit=''):
    """12.34, 'mm' -> '12.3 mm'"""
    v = f'{value:.0f}' if abs(value) >= 100 or float(value).is_integer() else f'{value:.1f}'
    v = '0' if v in ('-0', '-0.0', '0.0') else v
    unit = {'deg': '°', 'deg/f²': '°/f²', 'f': ' frames', 'mm/f': ' mm/frame'}.get(unit, f' {unit}' if unit else '')
    return v + unit
