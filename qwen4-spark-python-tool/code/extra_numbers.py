"""The numbers of the README that no as-run summary has in this form (reported only, computed after the runs). tables.py runs this inside the rebuilt run folders; prints JSON.

"79" = the public and private problems the drafter of B2-opt and of the Dec 22 setup was not trained on. All times and the main comparison use these.
"""
import csv
import json
import math
import random
import statistics as st
from pathlib import Path

import analyze_setups as A  # as run: loads every run, with and without the tool

HERE = Path(__file__).resolve().parent
NEW, OFF = (A.with_tool(sorted((HERE / 'results' / s).glob('Q?.jsonl')), HERE / 'results' / s / 'status.json') for s in ('new', 'fp8'))
OPT, ids, clean = A.opt, A.ids, A.clean
WITH = {'official': OFF, 'b2opt': OPT, 'new': NEW}
PLAIN = {'official': {'part3': A.fp8_a, 'part4': A.fp8_b}, 'b2opt': {'dec11': A.opt_a, 'b2opt': A.opt_b}, 'new': {'run1': A.new_a, 'run2': A.new_b}}
TIMED = {'official': [A.fp8_b], 'b2opt': [A.opt_b], 'new': [A.new_a, A.new_b]}                 # one request at a time on this very setup
r = lambda x, k=2: [round(v, k) for v in x]


def wilson(n, m):
    z, p = 1.959964, n / m
    c, h = (p + z * z / 2 / m) / (1 + z * z / m), z * math.sqrt(p * (1 - p) / m + z * z / 4 / m / m) / (1 + z * z / m)
    return [round(100 * (c - h)), round(100 * (c + h))]


def one(a, timed):
    x = {'correct': sum(a[i]['ok'] for i in ids), 'wilson': wilson(sum(a[i]['ok'] for i in ids), 100), 'private_60': sum(a[i]['ok'] for i in A.private), 'public_40': sum(a[i]['ok'] for i in A.public),
         'correct_of_79': sum(a[i]['ok'] for i in clean), 'tokens_per_correct': round(A.cost([a], ids, 'out')), 'tokens_per_correct_79': round(A.cost([a], clean, 'out')), 'no_answer': sum(a[i]['none'] for i in ids)}
    if timed:
        x |= {'hours_79': round(sum(a[i]['wall'] for i in clean) / 3600, 2), 'minutes_per_correct_79': round(A.cost([a], clean, 'wall') / 60, 2), 'median_s_79': round(st.median(a[i]['wall'] for i in clean)),
              'longest_min_79': round(max(a[i]['wall'] for i in clean) / 60, 1), 'tok_s_79': round(sum(a[i]['out'] for i in clean) / sum(a[i]['gen'] for i in clean), 1)}
    return x


out = {'with_the_tool': {k: one(a, True) for k, a in WITH.items()},
       'without': {f'{k}/{n}': one(a, any(a is t for t in TIMED[k])) for k, p in PLAIN.items() for n, a in p.items()}}
out['without']['new/both runs'] = {'minutes_per_correct_79': round(A.cost(TIMED['new'], clean, 'wall') / 60, 2)}
# the plain runs scored a second time elsewhere (Part 3 at 22 requests; the Dec 11 recipe, which writes the same distribution as B2-opt): both runs' answers at the setup's own speed
speed = {k: (lambda t: lambda s: sum(t[i]['wall'] for i in s) / sum(t[i]['out'] for i in s))(TIMED[k][0]) for k in ('official', 'b2opt')}
both = {k: (lambda k: lambda s: A.cost(list(PLAIN[k].values()), s, 'out') * speed[k](s))(k) for k in ('official', 'b2opt')}
out['without']['official/answers of both runs'] = {'minutes_per_correct_79': round(both['official'](clean) / 60, 1), 'correct_of_158': sum(a[i]['ok'] for a in PLAIN['official'].values() for i in clean)}
out['without']['b2opt/answers of both runs'] = {'minutes_per_correct_79': round(both['b2opt'](clean) / 60, 1), 'correct_of_158': sum(a[i]['ok'] for a in PLAIN['b2opt'].values() for i in clean)}

# what the tool and the engine each change, on the same 79 problems
w = lambda runs: (lambda s: A.cost(runs, s, 'wall'))


def ratio(x, y):
    def f(s):
        a, b = x(s), y(s)
        return None if not a or not b else a / b
    return r(A.boot(f, clean))


def crossed(s):
    v = [g(s) for g in (w([A.fp8_b]), w([OFF]), w([A.opt_b]), w([OPT]))]
    return None if not all(v) else (v[0] / v[1]) / (v[2] / v[3])


out['times_less_time_per_correct_79'] = {
    'tool on the official setup': ratio(w([A.fp8_b]), w([OFF])), 'tool on B2-opt': ratio(w([A.opt_b]), w([OPT])), 'tool on the Dec 22 setup': ratio(w(TIMED['new']), w([NEW])),
    'B2-opt against official, without the tool': ratio(w([A.fp8_b]), w([A.opt_b])), 'B2-opt against official, with it': ratio(w([OFF]), w([OPT])),
    'Dec 22 setup against official, without the tool': ratio(w([A.fp8_b]), w(TIMED['new'])), 'Dec 22 setup against official, with it': ratio(w([OFF]), w([NEW])),
    'B2-opt with the tool against official without': ratio(w([A.fp8_b]), w([OPT])), 'the same, answers of both official runs': ratio(both['official'], w([OPT])),
    'Dec 22 setup with the tool against official without': ratio(w([A.fp8_b]), w([NEW])), 'the same for the Dec 22 setup, answers of both official runs': ratio(both['official'], w([NEW])),
    'tool on the official setup, answers of both official runs': ratio(both['official'], w([OFF])), 'tool on B2-opt, answers of both runs': ratio(both['b2opt'], w([OPT])),
    'gain of the tool, official over B2-opt (1 = the two gains multiply)': r(A.boot(crossed, clean))}
out['points_79'] = {k: r(A.boot(A.points(a, list(PLAIN[k].values())), clean), 1) for k, a in WITH.items()}
out['points_100'] = {k: r(A.boot(A.points(a, list(PLAIN[k].values())), ids), 1) for k, a in WITH.items()}

# problems no run without the tool solved. Chosen after the fact, so some would be solved by luck: what a seventh try without the tool would do is seen by leaving one of the six runs out
six = [a for p in PLAIN.values() for a in p.values()]
never = [i for i in ids if not any(a[i]['ok'] for a in six)]
left = []
for a in six:
    s = [i for i in ids if not any(b[i]['ok'] for b in six if b is not a)]
    left.append((sum(a[i]['ok'] for i in s), len(s)))
out['never solved without the tool in six runs'] = {'problems': len(never), 'solved_with_it': {k: sum(a[i]['ok'] for i in never) for k, a in WITH.items()}, 'by_category': {c: sum(OPT[i]['row']['category'] == c for i in never) for c in sorted({OPT[i]['row']['category'] for i in ids})},
                                                    'one run against the other five: solved, of the problems the five missed': left}
always = [i for i in ids if all(a[i]['ok'] for a in six)]
out['solved in all six runs without the tool'] = {'problems': len(always), 'solved_with_it': {k: sum(a[i]['ok'] for i in always) for k, a in WITH.items()}}
out['wrong with the tool'] = {k: [i for i in ids if not a[i]['ok']] for k, a in WITH.items()}
out['by_category_of_20'] = {c: {**{f'{k} with': sum(a[i]['ok'] for i in ids if a[i]['row']['category'] == c) for k, a in WITH.items()}, **{f'{k}/{n}': sum(a[i]['ok'] for i in ids if OPT[i]['row']['category'] == c) for k, p in PLAIN.items() for n, a in p.items()}}
                            for c in sorted({OPT[i]['row']['category'] for i in ids})}
# how the tool is used
use = {}
for k, a in WITH.items():
    R = [a[i]['row'] for i in ids]
    T = sum(x['wall_s'] for x in (a[i]['row'] for i in clean))
    use[k] = {'calls': sum(x['calls'] for x in R), 'median_calls': st.median(x['calls'] for x in R), 'most_calls': max(x['calls'] for x in R), 'problems_without_a_call': sum(not x['calls'] for x in R),
              'share_of_time_79': {n: round(sum(a[i]['row'][f] for i in clean) / T, 3) for n, f in (('writing', 'gen_s'), ('scripts', 'tool_s'), ('waiting for the first token', 'wait_s'))},
              'tokens_before_the_first_script_median': round(st.median(x['turns'][0]['out'] for x in R)), 'share_of_tokens_in_the_first_round': round(sum(x['turns'][0]['out'] for x in R) / sum(x['out'] for x in R), 2),
              'prompt_tokens_of_later_rounds_from_the_cache': round(sum(t['cached'] for x in R for t in x['turns'][1:]) / sum(t['prompt'] for x in R for t in x['turns'][1:]), 3) if k != 'official' else 'the server reuses them but does not report how many',
              'first_token_s_median_at_prompts_above_60000': round(st.median(t['first_token_s'] for x in R for t in x['turns'][1:] if t['prompt'] > 60000), 2),
              'largest_context': max(t['prompt'] + t['out'] for x in R for t in x['turns']), 'five_longest_share_of_time_79': round(sum(sorted((a[i]['wall'] for i in clean), reverse=True)[:5]) / sum(a[i]['wall'] for i in clean), 2)}
out['use'] = use
# plan D: the Dec 22 setup with and without the tool on 96 harder maths problems
M = {}
for x in csv.DictReader(open(HERE / 'arxivmath.csv')):
    M.setdefault((x['edition'], int(x['problem_idx'])), {})['with' if x['tool'] == '1' else 'without'] = {k: int(v) for k, v in x.items() if k not in ('edition', 'tool')}


def pair(k):
    """Only with the tool, only without, exact two-sided McNemar test."""
    b, c = (sum(M[i][s][k] > M[i][t][k] for i in M) for s, t in (('with', 'without'), ('without', 'with')))
    return {'only with': b, 'only without': c, 'p': round(min(1.0, 2 * sum(math.comb(b + c, j) for j in range(min(b, c) + 1)) / 2 ** (b + c)), 4)}


rng, order = random.Random(1), sorted(M)
gain = sorted(sum(M[i]['with']['correct'] - M[i]['without']['correct'] for i in rng.choices(order, k=len(order))) for _ in range(10000))
out['96 harder maths problems (plan D)'] = {
    **{s: {'correct': sum(m[s]['correct'] for m in M.values()), 'correct by edition': {e: f'{sum(M[i][s]["correct"] for i in M if i[0] == e)}/{sum(i[0] == e for i in M)}' for e in ('1026', '1126')},
           **{k: sum(m[s][k] for m in M.values()) for k in ('final_answer', 'window_filled', 'ends_in_a_loop', 'output_tokens', 'scripts', 'scripts_failed')}} for s in ('without', 'with')},
    'problems with a script': sum(m['with']['scripts'] > 0 for m in M.values()), 'loops without any script': sum(m['with']['ends_in_a_loop'] and not m['with']['scripts'] for m in M.values()),
    'correct': {**pair('correct'), 'difference': [gain[250], sum(m['with']['correct'] - m['without']['correct'] for m in M.values()), gain[9750]]}, 'window filled (looked at after the run)': pair('window_filled'), 'ends in a loop (looked at after the run)': pair('ends_in_a_loop')}
print(json.dumps(out, indent=1))
