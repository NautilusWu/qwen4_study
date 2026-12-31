"""The rules of PLAN.md on the finished run. Prints ids, counts and times only.
  python3 analyze_setups.py           the two setups with the tool against B2-opt's run with the tool (../tools100) and against the runs without
  python3 analyze_setups.py --check   the same functions on runs whose numbers are known (before the run)"""
import importlib.util
import json
import math
import random
import statistics as st
import sys
from math import comb
from pathlib import Path

HERE = Path(__file__).resolve().parent
Q = Path(__import__('os').environ.get('STUDY_ROOT', 'STUDY_ROOT_not_set'))
TRAINED = {f'VRB-P{k:03d}' for k in (1, 2, 4, 5, 9, 11, 12, 13, 16, 17, 18, 21, 22, 25, 26, 27, 29, 33, 34, 35, 37)}   # our drafter was trained on these: no times of B2-opt or the new version
P4, P3, NEW = Q / 'optimized_inference/private/p3', Q / 'spark_baseline/private/run3_q4/q4', HERE.parent / 'b2_new'
LINE, NONE = 92, 3                                           # the new version: at least so many correct, at most so many without an answer


def scores(d):
    return {x['id']: x['status'] == 'correct' for sp in ('public', 'dev', 'holdout') for x in json.loads((d / f'score_{sp}.json').read_text())['items']}


def without(ok, files):
    o = {r['id']: {'ok': ok[r['id']], 'out': r['completion_tokens'], 'wall': r['t_end'], 'none': r['finish'] == 'length', 'gen': r['t_last'] - r['t_first']}
         for f in files for r in map(json.loads, open(f)) if r['section'] == 'vrb' and not r['error']}
    assert len(o) == 100
    return o


def phase3(root, label):
    return without(scores(root / 'combined' / label), sorted(root.glob(f'{label}_Q*/requests.jsonl')))


def with_tool(files, status):
    ok = json.loads(status.read_text())
    return {x['id']: {'ok': ok[x['id']] == 'correct', 'status': ok[x['id']], 'out': x['out'], 'wall': x['wall_s'], 'none': x['finish'] == 'length' or x['turns'][-1]['calls'] > 0, 'gen': x['gen_s'], 'row': x}
            for f in files for x in map(json.loads, open(f))}


def boot(f, s, n=10000):
    rng, v = random.Random(20261228), []
    for _ in range(n):
        x = f([rng.choice(s) for _ in s])
        if x is not None:
            v.append(x)
    v.sort()
    return f(s), v[int(.025 * len(v))], v[int(.975 * len(v))]


# a against the mean of the runs in refs
points = lambda a, refs: lambda s: 100 * (sum(a[i]['ok'] for i in s) - sum(r[i]['ok'] for r in refs for i in s) / len(refs)) / len(s)
cost = lambda runs, s, k: sum(r[i][k] for r in runs for i in s) / sum(r[i]['ok'] for r in runs for i in s) if any(r[i]['ok'] for r in runs for i in s) else None


def cheaper(a, refs, k):
    """How many times less `a` needs per correct answer (k: 'wall' seconds or 'out' tokens)."""
    def f(s):
        x, y = cost([a], s, k), cost(refs, s, k)
        return None if x is None or y is None else y / x
    return f


typical = lambda a, b, k: lambda s: math.exp(st.mean(math.log(b[i][k] / a[i][k]) for i in s))                                      # geometric mean over the problems of b / a
speed = lambda a, b: lambda s: math.exp(st.mean(math.log(a[i]['out'] / a[i]['gen'] / b[i]['out'] * b[i]['gen']) for i in s))                             # tokens per second a / b, geometric mean


def only(a, b, ids):
    x, y = sum(a[i]['ok'] and not b[i]['ok'] for i in ids), sum(b[i]['ok'] and not a[i]['ok'] for i in ids)
    return f'{x} : {y}, McNemar p {min(1, 2 * sum(comb(x + y, k) for k in range(min(x, y) + 1)) / 2 ** (x + y)):.4f}'


def machine(ref, run, drafts):
    """Time per step in the ~10 s windows of the server log that lie inside one reply, against a fit (constant, drafts, context) on the same setup's earlier runs. 0 = as fast as then."""
    sp = importlib.util.spec_from_file_location('vrb_b2opt', Q / 'b2_opt/vrb100/analyze.py')
    A = importlib.util.module_from_spec(sp)
    sp.loader.exec_module(A)
    x = lambda r: [1, r[2], r[3] / 1e5] if drafts else [1, r[3] / 1e5]
    R, W = A.windows(ref), A.windows(run)
    c = A.wls([x(r) for r in R], [r[1] for r in R], [r[0] for r in R])
    return sum(r[0] * r[1] for r in W) / sum(r[0] * sum(a * b for a, b in zip(c, x(r))) for r in W) - 1, len(W), len(R), c


def replies(files):
    return {(f, r['id']): (f.parent, r) for f in files for r in map(json.loads, open(f)) if r['section'] == 'vrb' and not r['error']}


def rounds(d):
    """The replies of a run with the tool in the form machine() reads."""
    return {(x['id'], k, s): (s, {'t_sent_wall': u['at'][0], 't_first': u['at'][1] - u['at'][0], 't_end': u['at'][2] - u['at'][0], 'prompt_tokens': u['prompt'], 'completion_tokens': u['out'], 'id': x['id']})
            for f in sorted(d.glob('Q?.jsonl')) for x in map(json.loads, open(f)) for k, u in enumerate(x['turns']) if u['at'][1] for s in sorted(d.glob(f'{f.stem}_server*'))}


T100 = HERE.parent / 'tools100/results'
opt = with_tool(sorted(T100.glob('Q?.jsonl')), T100 / 'status.json')
ids = sorted(opt)
clean, private, public = [i for i in ids if i not in TRAINED], [i for i in ids if '-P' not in i], [i for i in ids if '-P' in i]
fp8_a, fp8_b = without(scores(P3), [P3 / 'block/requests.jsonl']), phase3(P4, 'b0')                                               # Part 3 (22 at once: no times) and Part 4 (one at a time)
new_a, new_b = phase3(NEW / 'vrb100/private/p3', 'b2'), phase3(NEW / 'vrb100_s2/private/p3', 'b2')
opt_a, opt_b = phase3(P4, 'b2'), phase3(Q / 'b2_opt/vrb100/private/p3', 'b2')
assert len(ids) == 100 and len(clean) == 79
FP8_LOGS, NEW_LOGS = sorted(P4.glob('b0_Q*/requests.jsonl')), sorted(NEW.glob('vrb100*/private/p3/b2_Q*/requests.jsonl'))
f3 = lambda x: '%.2f (%.2f-%.2f)' % x


def rule_fp8(a, plain=(fp8_a, fp8_b), timed=fp8_b):
    d, m = boot(points(a, plain), ids), boot(cheaper(a, [timed], 'wall'), ids)
    print(f'   correct {sum(a[i]["ok"] for i in ids)} against {" and ".join(str(sum(r[i]["ok"] for i in ids)) for r in plain)}: %+.1f points (%+.1f to %+.1f)' % d, '->', 'more correct' if d[1] > 0 else 'fewer' if d[2] < 0 else 'not confirmed')
    print(f'   minutes per correct {cost([a], ids, "wall") / 60:.2f} against {cost([timed], ids, "wall") / 60:.2f}: {f3(m)} times less ->', 'less time' if m[1] > 1 else 'not confirmed')
    return 'confirmed' if d[1] > 0 and m[1] > 1 else 'not confirmed'


def rule_new(a, b=opt):
    n, z, g = sum(a[i]['ok'] for i in ids), sum(a[i]['none'] for i in ids), boot(typical(a, b, 'wall'), clean)
    print(f'   correct {n} (line {LINE}); without an answer {z} (at most {NONE}); time on the usual problem, B2-opt / new: {f3(g)}')
    return ('suggest the new version for use with the tool' if g[1] > 1 else 'as good, faster not confirmed: B2-opt stays') if n >= LINE and z <= NONE else 'B2-opt stays'


def table(name, a, times=True):
    w = f'{cost([a], ids, "wall") / 60:.2f}' if times == 'all' else '-'
    print(f'{name:22s} correct {sum(a[i]["ok"] for i in ids):3d}  private {sum(a[i]["ok"] for i in private):2d}/60  public {sum(a[i]["ok"] for i in public):2d}/40  no answer {sum(a[i]["none"] for i in ids):2d}  tokens per correct {cost([a], ids, "out"):8.0f}'
          + (f'  | 79 problems: {sum(a[i]["ok"] for i in clean)} right, {cost([a], clean, "wall") / 60:.2f} min per correct, median {st.median(a[i]["wall"] for i in clean):.0f} s, {sum(a[i]["out"] for i in clean) / sum(a[i]["gen"] for i in clean):.1f} tok/s  | all 100: {w}' if times else ''))


if __name__ == '__main__' and '--check' in sys.argv:
    P = HERE.parent / 'pipeline_2026-12-27/results/tools_vrb40'
    print('1. known from ../tools100: +38.5 (+29.5 to +47.0), tokens 7.74 (5.14-12.05), time 8.86 (6.29-12.82)')
    print('   %+.1f (%+.1f to %+.1f)' % boot(points(opt, (opt_a, opt_b)), ids), f3(boot(cheaper(opt, (opt_a, opt_b), 'out'), ids)), f3(boot(cheaper(opt, [opt_b], 'wall'), clean)))
    pil = with_tool([P / 'items.jsonl'], P / 'status.json')
    print('2. B2-opt against itself, 40 public problems, two seeds: time per correct', f3(boot(cheaper(pil, [opt], 'wall'), public)), 'usual problem', f3(boot(typical(pil, opt, 'wall'), public)), 'tokens', f3(boot(typical(pil, opt, 'out'), public)),
          'tok/s', f3(boot(speed(pil, opt), public)))
    print('3. the rules on B2-opt\'s own run'); print('  ', rule_fp8(opt)); print('  ', rule_new(opt))
    a, b = (sorted(NEW.glob(f'{r}/private/p3/b2_Q*/requests.jsonl')) for r in ('vrb100', 'vrb100_s2'))
    print('4. machine: second run of the new version against the first %+.2f%% (%d windows, fit on %d) ' % ((lambda m: (100 * m[0], m[1], m[2]))(machine(replies(a), replies(b), True))),
          'official setup, blocks 3-4 against 1-2 %+.2f%% (%d, %d)' % ((lambda m: (100 * m[0], m[1], m[2]))(machine(replies(FP8_LOGS[:2]), replies(FP8_LOGS[2:]), False))))
elif __name__ == '__main__':
    R = {}
    for s in ('new', 'fp8'):
        d = HERE / 'results' / s
        if (d / 'status.json').exists():
            R[s] = with_tool(sorted(d.glob('Q?.jsonl')), d / 'status.json')
            assert sorted(R[s]) == ids
    for name, a, times in (('B2-opt + tool', opt, True), *((f'{s} + tool', R[s], 'all' if s == 'fp8' else True) for s in R), ('B2-opt, run 1 (B2)', opt_a, True), ('B2-opt, run 2', opt_b, True), ('new, run 1', new_a, True), ('new, run 2', new_b, True),
                           ('official, Part 3', fp8_a, False), ('official, Part 4', fp8_b, 'all')):
        table(name, a, times)
    if 'fp8' in R:
        a = R['fp8']
        print('\nOFFICIAL FP8, with the tool against without'); print('   RULE:', rule_fp8(a))
        print('   tokens per correct', f3(boot(cheaper(a, (fp8_a, fp8_b), 'out'), ids)), 'times fewer')
        print('   against B2-opt, both with the tool: correct %+.1f points (%+.1f to %+.1f);' % boot(points(a, [opt]), ids), 'only official : only B2-opt', only(a, opt, ids))
        print('   79 problems, B2-opt needs less time per correct:', f3(boot(cheaper(opt, [a], 'wall'), clean)), 'usual problem', f3(boot(typical(opt, a, 'wall'), clean)), 'tok/s on the usual problem', f3(boot(speed(opt, a), clean)), 'tokens per correct', f3(boot(cheaper(opt, [a], 'out'), ids)))
        print('   B2-opt with the tool against the official setup without, 79 problems, time per correct:', f3(boot(cheaper(opt, [fp8_b], 'wall'), clean)))
    if 'new' in R:
        a = R['new']
        print('\nNEW VERSION against B2-opt, both with the tool'); print('   RULE:', rule_new(a))
        print('   correct %+.1f points (%+.1f to %+.1f);' % boot(points(a, [opt]), ids), 'only new : only B2-opt', only(a, opt, ids))
        print('   79 problems: time per correct, B2-opt / new', f3(boot(cheaper(a, [opt], 'wall'), clean)), 'tok/s on the usual problem, new / B2-opt', f3(boot(speed(a, opt), clean)), 'tokens on the usual problem, B2-opt / new', f3(boot(typical(a, opt, 'out'), clean)))
        print('   with the tool against without: correct %+.1f points (%+.1f to %+.1f);' % boot(points(a, (new_a, new_b)), ids), 'time per correct', f3(boot(cheaper(a, (new_a, new_b), 'wall'), clean)), 'times less')
    print()
    for s, a in {'B2-opt': opt, **R}.items():
        w, rows = sum(a[i]['wall'] for i in clean), [a[i]['row'] for i in ids]
        print(f'{s}: writing %.1f%%, scripts %.1f%%, waiting for the first token %.1f%%;' % tuple(100 * sum(a[i]['row'][k] for i in clean) / w for k in ('gen_s', 'tool_s', 'wait_s')), 'calls', sum(x['calls'] for x in rows), 'median', st.median(x['calls'] for x in rows),
              'without a call', sum(not x['calls'] for x in rows), 'scripts that failed', sum(x['tool_failed'] for x in rows), 'calls read back', sum(x['calls_reread'] for x in rows), 'server failures', [x['id'] for x in rows if x['server_failed']],
              'not correct', {i: a[i]['status'] for i in ids if not a[i]['ok']})
    for c in sorted({opt[i]['row']['category'] for i in ids}):
        k = [i for i in ids if opt[i]['row']['category'] == c]
        print(f'   {c:20s} {len(k)}:', ', '.join(f'{s} {sum(a[i]["ok"] for i in k)}' for s, a in {'B2-opt + tool': opt, **{f'{s} + tool': a for s, a in R.items()}, 'B2': opt_a, 'B2-opt': opt_b, 'new': new_a, 'new (2)': new_b, 'official': fp8_a, 'official (2)': fp8_b}.items()))
    for s, ref, drafts in (('new', NEW_LOGS, True), ('fp8', FP8_LOGS, False)):
        if s in R:
            m = machine(replies(ref), rounds(HERE / 'results' / s), drafts)
            print(f'time per step, {s}: %+.2f%% against the runs without a tool (%d windows, fit on %d)' % (100 * m[0], m[1], m[2]), '' if abs(m[0]) <= .02 else 'OUTSIDE 2%: look for the cause first')
