# report.json

Schema version 2. `[]` stands for every entry of a list and `*` for any key.
This page is written by `python3 qa/bending_qa/run_tests.py --write-docs`; edit `FORMAT` in `qa_report.py`.

| Field | Type | Meaning |
|---|---|---|
| `schema` | int | version of this format; it goes up when a field changes its meaning or disappears |
| `rig` | str | name of the armature that was tested |
| `rig_status` | str | whether the bones, joints, scale and height match the verified Athlete V68 numbers |
| `standin` | bool | true when the test body was used instead of an Athlete V68 file |
| `blender` | str | Blender version that played the actions |
| `file` | str | name of the .blend that was open, empty if none |
| `existing_data_unchanged` | bool | actions, NLA, bind pose, weights and meshes were the same before and after |
| `passed` | bool | every action passed every gate |
| `actions[].action` | str | name of the Blender action |
| `actions[].code` | str | move code such as W01; empty for actions this package did not make |
| `actions[].title` | str | name to show to people |
| `actions[].frames` | int | length in frames; frame 1 is the first frame of the action |
| `actions[].fps` | int | always 30 |
| `actions[].contacts` | str | where the planted-foot ranges come from: declared by the action, or detected from the motion |
| `actions[].pass` | bool | every gate passed |
| `actions[].problems[]` | str | one sentence per failed gate |
| `actions[].notes[]` | str | details that help to find a problem |
| `actions[].events[].name` | str | effect event |
| `actions[].events[].frame` | int | frame it is marked on |
| `actions[].metrics.*.label` | str | name to show to people |
| `actions[].metrics.*.value` | number | worst value of the clip |
| `actions[].metrics.*.frame` | int/null | frame of the worst value, null if it belongs to the whole clip |
| `actions[].metrics.*.why` | str | what exactly caused the worst value; empty if there is nothing to add |
| `actions[].metrics.*.limit` | number | the limit |
| `actions[].metrics.*.rule` | str | max: value must not be above the limit; min: not below it |
| `actions[].metrics.*.unit` | str | mm, deg, %, f = frames, deg/f² and mm/f = per frame |
| `actions[].metrics.*.gate` | bool | false = advice only, never fails the action |
| `actions[].metrics.*.pass` | bool | the value is within the limit |
| `actions[].per_frame.*[]` | number | one value per frame; foot_slide and planted also per foot (_l, _r), planted is 0 or 1 |
| `actions[].info.*` | any | measurements behind the checks: cues, whip, joint ranges, joints over their limit by frame, meshes (the body, its garments, hidden ones that were left out), not_measured (check: reason), ... |

## Checks

The keys of `metrics`. A move only has the checks that apply to it.

| Check | Usual limit | Meaning |
|---|---|---|
| `foot_slide_mm` | at most 20 mm | furthest a planted foot moves on its support (120 Hz) |
| `skid_mm` | at most 20 mm | how far a foot slides close to the floor before it lands, after it lifts or in mid-step (skin under 6 mm, 120 Hz) |
| `ground_penetration_mm` | at most 5 mm | deepest any point of the body goes below the floor, or below the platform it stands on (whole mesh, 120 Hz) |
| `foot_hover_mm` | at most 12 mm | largest gap under a foot that should be planted |
| `joint_violations` | at most 0 | how often a joint is outside human range (120 Hz) |
| `pop_deg` | at most 25°/f² | largest change of any joint speed from one frame to the next |
| `balance_mm` | at most 80 mm | how far the dynamic balance point leaves the feet |
| `com_shift_mm` | at least 50 mm | centre-of-mass travel over the support, all directions |
| `hip_chest_deg` | at least 8° | largest chest twist against the hips |
| `eye_angle_deg` | at most 35° | turn left to the eyes after the head has turned to the target |
| `face_visible_pct` | at least 80 % | least of the face seen from the front (-20, 0 and +20 degrees, averaged) |
| `silhouette_pct` | at least 25 % | arm area readable outside the body at the key frames |
| `hood_margin_mm` | at least 30 mm | hands and forearms to the hood |
| `hand_below_eyes_mm` | at least 50 mm | wrists stay this far below the eye line |
| `skirt_margin_mm` | at least 0 mm | hands and forearms to the coat over hips and thighs |
| `torso_margin_mm` | at least 0 mm | hands and forearms to the tunic |
| `arms_margin_mm` | at least 0 mm | forearms and hands to each other |
| `arm_body_gap_mm` | at least 20 mm | smallest gap between forearms or hands and torso, head or legs, skin to skin every half frame; below 0 = inside, 100 = 100 or more |
| `elbow_gap_mm` | at least -3 mm | smallest gap between an elbow and the torso, skin to skin; a light touch is fine, going inside (below 0) is not |
| `arm_arm_gap_mm` | at least 10 mm | smallest gap between the left and the right forearm, hand and fingers, skin to skin; below 0 = inside |
| `leg_gap_mm` | at least 5 mm | smallest gap between the legs below the top of the thighs, skin to skin; below 0 = inside |
| `hem_span_mm` | at most 950 mm | ankle spread the coat hem has to open to |
| `knee_flex_deg` | at most 100° | deepest bend of either knee; more would push it through the cloth |
| `cues` | at least 1 | effect events that are tied to something the body does |
| `cue_error_frames` | at most 1 frames | furthest an effect event is from the moment the body really does it |
| `strikes` | at least 1 | strikes that are declared, so that their whip order is tested |
| `whip_faults` | at most 0 | strikes that do not travel hips, chest, hand, fingertips within 1.5 to 10 frames |
| `stall_frames` | at most 3 frames | longest standstill of the whole body between the first and the last event |
| `chest_turn_deg` | at least 180° | how far the chest turns over the whole clip |
| `com_low_pct` | at most 86 % | lowest height of the centre of gravity, as a share of standing height |
| `turned_away_frames` | at most 0 frames | frames in a row with the chest facing more than 100 degrees away |
| `dodge_clearance_mm` | at least 0 mm | smallest gap to a chest-high shot from EVADE_ON to EVADE_OFF |
| `recovery_mm` | at most 5 mm | furthest any joint ends from the shared guard |
| `recovery_deg` | at most 1° | largest rotation left between the last frame and the shared guard |
| `end_speed_mm` | at most 4 mm/frame | fastest joint on the last frame, so the clip really comes to rest |
| `loop_jump_mm` | at most 2 mm/frame | change of speed where the idle loops |
| `garment_exposure_pct` | at most 0.5 % (advice) | covered skin that pokes through a real garment mesh |
