"""Phase 2 summary table (PLAN.md, "第二阶段") from p2/results/<bx>/check.json and monitor.csv. Numbers and labels only.

  python3 summarize_p2.py
"""
import csv
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
NAMES = {'b0': 'B0 vLLM + MTP 3', 'b1': 'B1 NInfer', 'b2': 'B2 Alssndr0 vLLM', 'b3': 'B3 Hibana fast'}


def yn(x):
    return '✓' if x else '✗'


def main():
    print('| config | ready s | MemAvailable after load / lowest GiB | t: prompt tokens (official 189) | xhigh marker | '
          'n: no egress | p: parsed, correct /4 | f: 4 × 128K | c-w: 254K prompt | c-long tokens (finish) | g | '
          'v: gen tok/s at 4K / 16K / 64K / 128K / 200K (mean of 3) |')
    print('|---|---|---|---|---|---|---|---|---|---|---|---|')
    for bx, name in NAMES.items():
        f = HERE / 'results' / bx / 'check.json'
        if not f.exists():
            print(f'| {name} | not run |' + ' |' * 11)
            continue
        d = json.loads(f.read_text())
        mem = [float(r['mem_avail_gib']) for r in csv.DictReader(open(HERE / 'results' / bx / 'monitor.csv'))
               if r.get('mem_avail_gib')]
        t, p, fx, cw, cl, g = d.get('t', {}), d.get('p', {}), d.get('f', {}), d.get('c_w', {}), d.get('c_long', {}), \
            d.get('g', {})
        st = p.get('status', {})
        n_ok = sum(1 for v in st.values() if v == 'correct')
        parsed = sum(1 for v in st.values() if v in ('correct', 'wrong'))
        cl_s = ', '.join(f'{k[4:]} {v["completion_tokens"]} ({v["finish"]})' for k, v in cl.items())
        v = d.get('v', {})
        v_s = ' / '.join(f'{sum(v[k]["gen_tok_s"]) / len(v[k]["gen_tok_s"]):.0f}' for k in v)
        print(f'| {name} | {d["a"]["startup_s"]} | {d["a"]["mem_after_load_gib"]} / {min(mem):.1f} | '
              f'{t.get("engine_prompt_tokens")} {yn(t.get("ok"))} | {"✓" if t.get("marker_found") else "n/a (not vLLM)"} | '
              f'{yn(d.get("n", {}).get("isolated") and d.get("n", {}).get("host_reaches_server"))} | '
              f'{parsed}/4 parsed, {n_ok}/4 correct {yn(p.get("ok"))} | '
              f'{sum(1 for e in fx.get("errors", []) if e is None)}/4 no error {yn(fx.get("ok"))} | '
              f'{cw.get("completion_tokens")} tokens ({cw.get("finish")}) {yn(cw.get("ok"))} | {cl_s} {yn(d.get("c_long_ok"))} | '
              f'{yn(g.get("alive") and not g.get("guard_fired") and not g.get("request_errors"))} | {v_s} |')


if __name__ == '__main__':
    main()
