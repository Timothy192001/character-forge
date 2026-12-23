"""Writes the results: report.json for programs, report.md for people, per_frame.csv for spreadsheets (no Blender)."""
import csv
import json
import os

from qa_limits import LIMITS, show

SCHEMA = 2
# One line per field of report.json: path, type, meaning. [] = every entry of a list, * = any key, ? = may be missing.
# validate() checks a report against this text and REPORT_FORMAT.md is made from it, so the three cannot drift apart.
FORMAT = '''
schema | int | version of this format; it goes up when a field changes its meaning or disappears
rig | str | name of the armature that was tested
rig_status | str | whether the bones, joints, scale and height match the verified Athlete V68 numbers
standin | bool | true when the test body was used instead of an Athlete V68 file
blender | str | Blender version that played the actions
file | str | name of the .blend that was open, empty if none
existing_data_unchanged | bool | actions, NLA, bind pose, weights and meshes were the same before and after
passed | bool | every action passed every gate
actions[].action | str | name of the Blender action
actions[].code | str | move code such as W01; empty for actions this package did not make
actions[].title | str | name to show to people
actions[].frames | int | length in frames; frame 1 is the first frame of the action
actions[].fps | int | always 30
actions[].contacts | str | where the planted-foot ranges come from: declared by the action, or detected from the motion
actions[].pass | bool | every gate passed
actions[].problems[] | str | one sentence per failed gate
actions[].notes[] | str | details that help to find a problem
actions[].events[].name | str | effect event
actions[].events[].frame | int | frame it is marked on
actions[].metrics.*.label | str | name to show to people
actions[].metrics.*.value | number | worst value of the clip
actions[].metrics.*.frame | int/null | frame of the worst value, null if it belongs to the whole clip
actions[].metrics.*.why | str | what exactly caused the worst value; empty if there is nothing to add
actions[].metrics.*.limit | number | the limit
actions[].metrics.*.rule | str | max: value must not be above the limit; min: not below it
actions[].metrics.*.unit | str | mm, deg, %, f = frames, deg/f² and mm/f = per frame
actions[].metrics.*.gate | bool | false = advice only, never fails the action
actions[].metrics.*.pass | bool | the value is within the limit
actions[].per_frame.*[] | number | one value per frame; foot_slide and planted also per foot (_l, _r), planted is 0 or 1
actions[].info.* | any | measurements behind the checks: cues, whip, joint ranges, joints over their limit by frame, meshes (the body, its garments, hidden ones that were left out), not_measured (check: reason), ...
'''
FIELDS = [tuple(x.strip() for x in line.split('|')) for line in FORMAT.strip().splitlines()]
TYPES = {'int': int, 'str': str, 'bool': bool, 'number': (int, float), 'int/null': (int, type(None)), 'any': object}


def leaves(x, path=''):
    """Every value of a report with its path: actions[].metrics.*.value"""
    if path.endswith('info.*'):
        yield path, x
    elif isinstance(x, dict):
        free = path.endswith(('metrics', 'per_frame', 'info'))
        for k, v in x.items():
            yield from leaves(v, f'{path}.{"*" if free else k}'.lstrip('.'))
    elif isinstance(x, list):
        for v in x:
            yield from leaves(v, path + '[]')
    else:
        yield path, x


def validate(report):
    """Differences between a report and FORMAT; an empty list means it fits."""
    kinds, seen, bad = {p: t for p, t, _ in FIELDS}, set(), []
    for path, v in leaves(report):
        seen.add(path)
        if path not in kinds:
            bad.append(f'{path} is not described')
        elif not isinstance(v, TYPES[kinds[path]]) or (isinstance(v, bool) and kinds[path] in ('int', 'number')):
            bad.append(f'{path} is {type(v).__name__}, expected {kinds[path]}')
    must = [p for p in kinds if '[]' not in p or (report.get('actions') and p.count('[]') == 1 and '*' not in p)]
    bad += [f'{p} is missing' for p in must if p not in seen]
    return sorted(set(bad))


def format_page():
    """REPORT_FORMAT.md"""
    return '\n'.join(['# report.json', '', f'Schema version {SCHEMA}. `[]` stands for every entry of a list and `*` for any key.',
                      'This page is written by `python3 qa/bending_qa/run_tests.py --write-docs`; edit `FORMAT` in `qa_report.py`.',
                      '', '| Field | Type | Meaning |', '|---|---|---|', *(f'| `{p}` | {t} | {m} |' for p, t, m in FIELDS), '',
                      '## Checks', '', 'The keys of `metrics`. A move only has the checks that apply to it.', '',
                      '| Check | Usual limit | Meaning |', '|---|---|---|',
                      *(f"| `{k}` | {limit_text(c)}{'' if c.gate else ' (advice)'} | {c.meaning} |" for k, c in LIMITS.items()), ''])


def limit_text(c):
    c = c if isinstance(c, dict) else c._asdict()
    return ('at most ' if c['rule'] == 'max' else 'at least ') + show(c['limit'], c['unit'])


def cell(x):
    if not x:
        return ''
    s = show(x['value'], x['unit']) + (f" ({x['frame']})" if x['frame'] and (x['value'] or x['rule'] == 'min') else '')
    return s if x['pass'] else f'**{s}** ❌' if x['gate'] else f'{s} ⚠️'


def markdown(rep):
    acts = rep['actions']
    ok = sum(a['pass'] for a in acts)
    verdict = f'All {ok} clips pass' if ok == len(acts) else f'{ok} of {len(acts)} clips pass'
    if len(acts) == 1:
        verdict = 'The clip passes' if ok else 'The clip does not pass'
    L = ['# Bending QA report', '', f'**{verdict} every check.**', '',
         f"Tested on `{rep['rig']}` in Blender {rep['blender']}. The rig {rep['rig_status']}. "
         + ('Nothing that was already in the file changed.' if rep['existing_data_unchanged'] else
            '**Existing data in the file changed during the test. That must not happen: do not use the file.**'), '']
    m = next((a['info']['meshes'] for a in acts if 'meshes' in a['info']), None)
    if m:
        code = lambda names: ', '.join(f'`{n}`' for n in names)
        L += [f"Measured on the skin of `{m['body']}`" + (f", dressed in {code(m['garments'])}." if m['garments'] else '; no clothes were found.')
              + (f" Hidden and left out: {code(m['hidden'])}." if m['hidden'] else '')
              + (f" Even in the rest pose the clothes reach {m['clothes_below_floor_mm']} mm below the floor (the boots?), so they will do that in "
                 'every move. The ground checks are about the bare feet.' if m['clothes_below_floor_mm'] > 1 else ''), '']
    if rep['standin']:
        L += ['> This is the test body with a preview robe, not the Athlete V68 file. Run the same test on the V68 file for the '
              'final word.', '']
    absent = lambda a, k: a['info'].get('not_measured', {}).get(k, '')
    gone = {}
    for k in LIMITS:
        for why in {absent(a, k) for a in acts if LIMITS[k].gate} - {''}:
            gone.setdefault(why, []).append(LIMITS[k].label)
    L += [x for why, names in gone.items() for x in (f"> Not measured, so not part of the result: {', '.join(names)} ({why}).", '')]
    L += ['| Clip | Length | Result | What is wrong |', '|---|---|---|---|']
    for a in acts:
        p = a['problems']
        L.append(f"| {a['title']} | {a['frames']} frames, {a['frames'] / 30:.1f} s | {'PASS ✅' if a['pass'] else 'FAIL ❌'} | "
                 + '; '.join(x.split(' (limit')[0] for x in p[:3]) + (f'; and {len(p) - 3} more' if len(p) > 3 else '') + ' |')
    if ok < len(acts):
        L += ['', '## What went wrong']
        for a in acts:
            if a['pass']:
                continue
            L += ['', f"**{a['title']}**", '']
            for k, x in a['metrics'].items():
                if x['gate'] and not x['pass']:
                    at = (f" at frame {x['frame']}" if x['frame'] else '') + (f" ({x['why']})" if x['why'] else '')
                    what = LIMITS[k].meaning
                    L.append(f"- **{x['label']}** is {show(x['value'], x['unit'])}{at}; it should be {limit_text(x)}. "
                             f'{what[0].upper()}{what[1:]}.')
    keys = [k for k in LIMITS if any(k in a['metrics'] or absent(a, k) for a in acts)]
    L += ['', '## Worst value of every check', '',
          'The number in brackets is the frame where it happens. Empty = the check does not apply to that clip.', '',
          '| Check | Limit | ' + ' | '.join(a['title'] for a in acts) + ' |', '|---|---|' + '---|' * len(acts)]
    for k in keys:
        rows = [a['metrics'].get(k) for a in acts]
        lims = sorted({limit_text(x) for x in rows if x})
        lim = lims[0] if len(lims) == 1 else 'set per clip' if lims else ''
        advice = '' if any(x['gate'] for x in rows if x) or not lims and LIMITS[k].gate else ' (advice)'
        none = lambda why: why if why.startswith('not ') or not why else 'not measured'
        L.append(f'| {LIMITS[k].label}{advice} | {lim} | ' + ' | '.join(cell(x) or none(absent(a, k)) for a, x in zip(acts, rows)) + ' |')
    cued = [(a, c) for a in acts for c in a['info'].get('cues', [])]
    if cued:
        L += ['', '## Effect timing', '', 'The frame an effect is marked on, and the moment the body really does it.', '',
              '| Clip | Effect | Marked | Measured | Off by |', '|---|---|---|---|---|']
        for a, c in cued:
            got = 'never happens' if c['measured'] is None else f"{c['measured']:.1f}"
            L.append(f"| {a['title']} | {c['event'].replace('_', ' ')} ({c['cue']}) | {c['frame']} | {got} | "
                     + ('' if c['measured'] is None else f"{c['error']:.1f} frames") + ' |')
    whips = [(a, w) for a in acts for w in a['info'].get('whip', [])]
    if whips:
        L += ['', '## Strikes', '', 'The frame at which each part is fastest. A good strike travels outwards, from left to right.',
              '', '| Clip | Strike | Hips | Chest | Hand | Fingertips |', '|---|---|---|---|---|---|']
        for a, w in whips:
            L.append(f"| {a['title']} | {w['event'].replace('_', ' ')} | "
                     + ' | '.join(f'{v:.1f}' for v in w['peak_frames'].values()) + ' |')
    L += ['', '## What each check means', ''] + [f'- **{LIMITS[k].label}**: {LIMITS[k].meaning}' for k in keys]
    found = [a['title'] for a in acts if a['contacts'].startswith('detected')]
    if found:
        L += ['', '## Read from the motion', '', ', '.join(found) + ': no notes from the animator, so the planted feet were '
              'found from the motion itself. Only general checks count; timing, dodge and end-pose checks are left out.']
    if any(a['notes'] for a in acts):
        L += ['', '## Details', ''] + [f"- {a['title']} (`{a['action']}`): " + '; '.join(a['notes']) for a in acts if a['notes']]
    return '\n'.join(L) + '\n'


def csv_rows(rep):
    """Header and one row per frame of every action."""
    keys = sorted({k for a in rep['actions'] for k in a['per_frame']})
    yield ['action', 'frame', 'seconds', 'event', 'joints_over_limit', *keys]
    for a in rep['actions']:
        over = a['info'].get('joints_over_limit_by_frame', {})
        for i in range(a['frames']):
            yield [a['action'], i + 1, round(i / a['fps'], 4), ' '.join(e['name'] for e in a['events'] if e['frame'] == i + 1),
                   '; '.join(over.get(str(i + 1), [])), *(a['per_frame'][k][i] if k in a['per_frame'] else '' for k in keys)]


def write(rep, out):
    """Write all three files into out and return the path of report.md."""
    bad = validate(rep)
    if bad:
        raise ValueError('report.json does not match its own description: ' + '; '.join(bad[:5]))
    os.makedirs(out, exist_ok=True)
    with open(os.path.join(out, 'report.json'), 'w', encoding='utf-8') as f:
        json.dump(rep, f, separators=(',', ':'))
    with open(os.path.join(out, 'per_frame.csv'), 'w', encoding='utf-8', newline='') as f:
        csv.writer(f).writerows(csv_rows(rep))
    path = os.path.join(out, 'report.md')
    with open(path, 'w', encoding='utf-8') as f:
        f.write(markdown(rep))
    return path
