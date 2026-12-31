"""After the run, for understanding only: where the new version's 1.30 comes from; accuracy of new and older weights over all runs. Ids, counts and ratios only."""
import math, statistics as st
import analyze_setups as A
E = str(__import__('pathlib').Path(__file__).resolve().parent / 'results')
from pathlib import Path
new, fp8 = (A.with_tool(sorted(Path(E, s).glob('Q?.jsonl')), Path(E, s, 'status.json')) for s in ('new', 'fp8'))
opt, clean, ids, f3 = A.opt, A.clean, A.ids, A.f3
for a in (new, opt, fp8):
    for i in ids:
        r = a[i]['row']; a[i]['rest'] = max(r['wall_s'] - r['gen_s'], .01); a[i]['tool'] = r['tool_s']
print('usual problem, B2-opt / new: whole time', f3(A.boot(A.typical(new, opt, 'wall'), clean)), 'writing only', f3(A.boot(A.typical(new, opt, 'gen'), clean)), 'tokens', f3(A.boot(A.typical(new, opt, 'out'), clean)), 'tok/s new / B2-opt', f3(A.boot(A.speed(new, opt), clean)))
fast = [i for i in clean if new[i]['tool'] < 60 and opt[i]['tool'] < 60]
print(f'without the {79 - len(fast)} problems with a minute or more of scripts in either run', f3(A.boot(A.typical(new, opt, 'wall'), fast)))
print('without the tool, usual problem, tokens: B2 / new1', f3(A.boot(A.typical(A.new_a, A.opt_a, 'out'), clean)), 'B2-opt / new1', f3(A.boot(A.typical(A.new_a, A.opt_b, 'out'), clean)), 'B2 / new2', f3(A.boot(A.typical(A.new_b, A.opt_a, 'out'), clean)), 'B2-opt / new2', f3(A.boot(A.typical(A.new_b, A.opt_b, 'out'), clean)))
print('public 40 with the tool, tokens on the usual problem: B2-opt / new', f3(A.boot(A.typical(new, opt, 'out'), [i for i in clean if '-P' in i])), ' private', f3(A.boot(A.typical(new, opt, 'out'), [i for i in clean if '-P' not in i])))
# all runs of the two weights: 3 of the newer, 3 of the older (the pilot on 40 is left out)
N, O = (A.new_a, A.new_b, new), (A.opt_a, A.opt_b, opt)
d = lambda s: 100 * sum(sum(a[i]['ok'] for a in N) - sum(a[i]['ok'] for a in O) for i in s) / 3 / len(s)
print('correct over three runs each: newer weights', [sum(a[i]['ok'] for i in ids) for a in N], 'older', [sum(a[i]['ok'] for i in ids) for a in O], 'difference per 100 %+.1f (%+.1f to %+.1f)' % A.boot(d, ids))
print('official, 79 problems, without / with the tool: time per correct', f3(A.boot(A.cheaper(fp8, [A.fp8_b], 'wall'), clean)), '| new with the tool against official without', f3(A.boot(A.cheaper(new, [A.fp8_b], 'wall'), clean)), '| new against official, both with', f3(A.boot(A.cheaper(new, [fp8], 'wall'), clean)))
for s, a in (('B2-opt', opt), ('new', new), ('fp8', fp8)):
    w = sorted((a[i]['wall'] for i in clean), reverse=True)
    print(s, 'whole time of the 79: %.0f min, the five longest %.0f%%' % (sum(w) / 60, 100 * sum(w[:5]) / sum(w)), 'slower than 5 min', sum(x > 300 for x in w), 'mean', round(st.mean(w)), 's')
