"""Compares two test results of the same move: what got better, what got worse (no Blender needed)."""
import re

from qa_limits import LIMITS, show, used
from qa_report import limit_text

SCHEMA = 1
WORDS = {'fixed': 'now passes', 'broken': 'now fails', 'better': 'better', 'worse': 'worse', 'same': 'same',
         'added': 'new check', 'dropped': 'not checked now'}
GOOD, POOR = ('fixed', 'better'), ('broken', 'worse')


def stem(name):
    """'BendWS_W01_WaterJet_v02.001' -> 'BendWS_W01_WaterJet'"""
    return re.sub(r'(_v\d+)?(\.\d{3})?$', '', name)


def pair(new, old):
    """[(new name, old name)]: same move, whatever the version number. A single old one fits a single new one by any name."""
    if len(new) == len(old) == 1 and new != old:
        return [(new[0], old[0])]
    by = {}
    for n in sorted(old):                                         # the highest version wins
        by[stem(n)] = n
    return [(n, by[stem(n)]) for n in new if stem(n) in by and by[stem(n)] != n]


def align(new_len, old_len, new_at=1, old_at=1):
    """Put clip frames new_at and old_at on the same moment. Returns (length, frames to wait before new, before old)."""
    top = max(new_at, old_at)
    a, b = top - new_at, top - old_at
    return max(new_len + a, old_len + b), a, b


def seconds(text):
    """'41.5' or '1:03.2' -> seconds"""
    out = 0.
    for part in text.split(':'):
        out = out * 60 + float(part)
    return out


def verdict(old, new):
    """One of WORDS for a check: old and new are its rows from report.json, or None."""
    if not old or not new:
        return 'added' if new else 'dropped'
    if old['pass'] != new['pass']:
        return 'fixed' if new['pass'] else 'broken'
    gain = used(old['rule'], old['limit'], old['value']) - used(new['rule'], new['limit'], new['value'])
    least = .10 if new['pass'] else .02                           # inside the limits small differences do not matter
    return 'same' if abs(gain) < least else 'better' if gain > 0 else 'worse'


def compare(old, new):
    """{check: {before, now, limit, ..., change}} for two action results; old may be None (a video has no numbers)."""
    a, b = old['metrics'] if old else {}, new['metrics']
    out = {}
    for k in LIMITS:
        x, y = a.get(k), b.get(k)
        if x or y:
            r = y or x
            out[k] = {'label': LIMITS[k].label, 'before': x and x['value'], 'now': y and y['value'], 'limit': r['limit'],
                      'rule': r['rule'], 'unit': r['unit'], 'gate': r['gate'],
                      'before_pass': x and x['pass'], 'now_pass': y and y['pass'], 'change': verdict(x, y) if old else 'added'}
    return out


def notable(rows, most):
    """The checks worth showing in the video: what changed most first, then the main ones."""
    order = {w: i for i, w in enumerate(('broken', 'fixed', 'worse', 'better', 'added', 'same', 'dropped'))}
    keys = list(rows)
    return sorted((k for k in keys if rows[k]['gate'] and rows[k]['now'] is not None),
                  key=lambda k: (order[rows[k]['change']], keys.index(k)))[:most]


def tally(rows):
    """'2 fixed, 3 better, 1 worse'"""
    n = {w: sum(r['gate'] and r['change'] == w for r in rows.values()) for w in ('fixed', 'better', 'broken', 'worse')}
    words = {'fixed': 'fixed', 'better': 'better', 'broken': 'now failing', 'worse': 'worse'}
    return ', '.join(f'{v} {words[w]}' for w, v in n.items() if v) or 'no real change'


def markdown(rep):
    L = ['# Before and now', '', f"Before: {rep['before_source']}. Now: {rep['now_source']}.", '',
         '| Move | Before | Now | Change |', '|---|---|---|---|']
    word = lambda ok: 'no numbers (video)' if ok is None else 'PASS ✅' if ok else 'FAIL ❌'
    for m in rep['moves']:
        change = '' if m['before']['pass'] is None else tally(m['metrics'])
        L.append(f"| {m['title']} | {word(m['before']['pass'])} | {word(m['now']['pass'])} | {change} |")
    for m in rep['moves']:
        s = m['sync']
        L += ['', f"## {m['title']}", '',
              f"Before is `{m['before']['name']}`, now is `{m['now']['name']}`. In step at "
              + (f"{s['event'].replace('_', ' ')} (frame {s['before_frame']} before, frame {s['now_frame']} now)." if s['event'] else 'the first frame.'),
              '', '| Check | Limit | Before | Now | Change |', '|---|---|---|---|---|']
        val = lambda v, ok, r: '' if v is None else show(v, r['unit']) + ('' if ok else ' ❌' if r['gate'] else ' ⚠️')
        for r in m['metrics'].values():
            mark = {'fixed': ' 👍', 'better': ' 👍', 'broken': ' 👎', 'worse': ' 👎'}.get(r['change'], '')
            change = '' if m['before']['pass'] is None else WORDS[r['change']] + mark
            L.append(f"| {r['label']}{'' if r['gate'] else ' (advice)'} | {limit_text(r)} | {val(r['before'], r['before_pass'], r)} | "
                     f"{val(r['now'], r['now_pass'], r)} | {change} |")
    return '\n'.join(L) + '\n'
