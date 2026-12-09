"""Summarize P1-E1-day0 for one engine: python3 analyze_day0.py <engine out dir>  -> <dir>/summary.md

b: the Part 4 example grader, run in the offline sandbox (qwen38-study:0.1.0, --network=none);
c: MTP on vs off, greedy, first 4,096 tokens: identical or not (and the shared prefix in characters);
d, f: harness checks; speeds from the stream timings; MTP acceptance from the engine's /metrics (before/after).
All prompts are public, so outputs may be inspected by hand afterwards.
"""
import json
import re
import statistics
import subprocess
import sys
import tempfile
from pathlib import Path

HARNESS = Path(__file__).resolve().parent.parent.parent / 'harness'
sys.path.insert(0, str(HARNESS))
import checks  # noqa: E402

P1 = HARNESS.parent.parent
EX = Path(os.environ.get('PART4_EXAMPLES', 'PART4_EXAMPLES_not_set'))
SANDBOX = ['docker', 'run', '--rm', '--pull=never', '--network=none', '--memory=2g', '--cpus=2']
GRADE = '''import json, sys
sys.path.insert(0, "/g")
from grading import grade
tasks = {json.loads(l)["id"]: json.loads(l) for l in open("/t/dev.jsonl")}
ans = json.load(open("/a/answers.json"))
out = []
for i, text in ans.items():
    s, ok, detail = grade(tasks[i]["grader"], text, False)
    out.append([i, bool(ok), str(detail)[:80]])
print(json.dumps(out))
'''


def jsonl(p):
    return [json.loads(l) for l in Path(p).read_text(encoding='utf-8').splitlines()] if Path(p).exists() else []


def grade_examples(rows):
    with tempfile.TemporaryDirectory() as d:
        Path(d, 'answers.json').write_text(json.dumps({r['id']: r['answer'] or '' for r in rows}))
        Path(d, 'run.py').write_text(GRADE)
        Path(d).chmod(0o755)
        for p in Path(d).iterdir():
            p.chmod(0o644)
        r = subprocess.run(SANDBOX + ['-v', f'{EX / "grader"}:/g:ro', '-v', f'{EX / "tasks"}:/t:ro', '-v', f'{d}:/a:ro',
                                      '--tmpfs', '/tmp:exec', '--entrypoint', 'bash', 'qwen38-study:0.1.0', '-c',
                                      'cd /tmp && python3 /a/run.py'], capture_output=True, text=True, timeout=900)
        try:
            return json.loads(r.stdout.strip().splitlines()[-1])
        except (IndexError, json.JSONDecodeError):
            return [['grader failed', False, (r.stdout + r.stderr)[-200:]]]


def spec_stats(d):
    def read(name):
        p = d / name
        if not p.exists() or p.read_text().startswith('unavailable'):
            return None
        vals = {}
        for line in p.read_text().splitlines():
            if line.startswith('#'):
                continue
            m = re.match(r'([a-zA-Z_:]+)(\{[^}]*\})?\s+([0-9.eE+-]+)$', line)
            if m and ('spec' in m.group(1) or 'accept' in m.group(1)):
                vals[m.group(1)] = vals.get(m.group(1), 0.0) + float(m.group(3))
        return vals
    a, b = read('metrics_before.txt'), read('metrics_after.txt')
    if a is None or b is None:
        return 'metrics unavailable'
    diff = {k: b.get(k, 0) - a.get(k, 0) for k in b}
    drafts = diff.get('vllm:spec_decode_num_drafts_total')
    acc = diff.get('vllm:spec_decode_num_accepted_tokens_total')
    if drafts:
        return f'vLLM: {acc:.0f} accepted draft tokens over {drafts:.0f} verify steps -> mean accepted length {1 + acc / drafts:.2f} tokens/step'
    keys = {k: round(v, 3) for k, v in b.items()}
    return f'raw spec/accept metrics after the run: {keys}' if keys else 'no spec/accept metrics found'


def text_of(r):
    return json.dumps([r.get('reasoning'), r.get('answer'), r.get('tool_calls')], ensure_ascii=False)


def main(d):
    d = Path(d)
    res = json.loads((d / 'day0.json').read_text())
    L = [f'# P1-E1-day0: {res["engine"]}\n']
    p = L.append
    for at in res['attempts']:
        p(f'- level {at["level"]} ({at["config"]}): started {at["started"]}; error {at["error"]}; memory guard {at["guard"]}; '
          f'OOMKilled/exit {at["oom"]}')
    if not res.get('level_used'):
        p('\nNo level started; nothing else ran.')
        (d / 'summary.md').write_text('\n'.join(L) + '\n')
        print('\n'.join(L))
        return
    lv = res['level_used']
    A, B = d / f'A_level{lv}', d / f'B_level{lv}'
    ba = json.loads((A / 'block.json').read_text())
    bb = json.loads((B / 'block.json').read_text()) if (B / 'block.json').exists() else {}
    ra = jsonl(A / 'requests.jsonl')
    rb = jsonl(B / 'requests.jsonl')
    p(f'- server A: startup {ba.get("server", {}).get("startup_s")} s; MemAvailable before {ba.get("mem_before_gib")} / after load '
      f'{ba.get("mem_after_load_gib")} GiB; request errors {ba.get("n_request_errors")}; container at end '
      f'{ba.get("container_state_end")}; memory guard {ba.get("guard_fired")}; skipped {ba.get("skipped")}')
    if bb:
        p(f'- server B (MTP off): startup {bb.get("server", {}).get("startup_s")} s; start error {bb.get("start_error")}; '
          f'request errors {bb.get("n_request_errors")}; container at end {bb.get("container_state_end")}; '
          f'memory guard {bb.get("guard_fired")}')
    errs = [f'{r["section"]}:{r["id"]}:{r["error"]}' for r in ra + rb if r['error'] or r['cancelled']]
    p(f'- request errors/timeouts: {len(errs)} {errs[:8]}\n')

    sec = lambda s: [r for r in ra if r['section'] == s]  # noqa: E731
    b = sec('b')
    gb = grade_examples(b) if b else []
    p(f'**b. Part 4 examples:** {sum(x[1] for x in gb)}/{len(gb)} correct ' + ', '.join(f'{i} {"ok" if ok else "no"}' for i, ok, _ in gb))
    p('  ' + '; '.join(f'{r["id"]} out={r["completion_tokens"]} finish={r["finish"]}' for r in b))

    con = {r['id']: r for r in sec('c-on')}
    coff = {r['id']: r for r in rb if r['section'] == 'c-off'}
    same, rows = 0, []
    for i in con:
        if i not in coff:
            rows.append(f'{i} (no MTP-off result)')
            continue
        x, y = text_of(con[i]), text_of(coff[i])
        k = next((n for n, (u, v) in enumerate(zip(x, y)) if u != v), min(len(x), len(y)))
        same += x == y
        rows.append(f'{i} {"identical" if x == y else f"differs after {k} chars"}')
    p(f'\n**c. MTP lossless (greedy, 4,096-token cap):** {same}/{len(con)} identical with MTP on and off. ' + '; '.join(rows))

    short = {r['id']: r for r in jsonl(P1 / 'prompts' / 'short' / 'prompts.jsonl')}
    longc = {r['id']: r for r in jsonl(P1 / 'prompts' / 'longctx' / 'longctx.jsonl')}
    dd = [(r, checks.check(short[r['id']], r)) for r in sec('d')]
    p(f'\n**d. tool calls:** {sum(c[0] for _, c in dd)}/{len(dd)} pass. ' + '; '.join(f'{r["id"]} {c[1]}' for r, c in dd))
    ff = [(r, checks.check(longc[r['id']], r)) for r in sec('f')]
    p(f'\n**f. 128K long context:** {sum(c[0] for _, c in ff)}/{len(ff)} answers correct. ' + '; '.join(
        f'{r["id"]} prompt={r["prompt_tokens"]} ttft={r["t_first"] and round(r["t_first"], 1)}s out={r["completion_tokens"]} '
        f'finish={r["finish"]} {c[1]}' for r, c in ff))

    p('\n**Speed (report only, single stream, greedy for c):**')
    for s in ('b', 'c-on', 'd', 'f'):
        g = [r['gen_tok_s'] for r in sec(s) if r['gen_tok_s']]
        if g:
            p(f'- {s}: generation geomean {statistics.geometric_mean(g):.1f} tok/s (n={len(g)}, min {min(g):.1f}, max {max(g):.1f})')
    g = [r['gen_tok_s'] for r in rb if r['section'] == 'c-off' and r['gen_tok_s']]
    if g:
        p(f'- c-off (MTP off): generation geomean {statistics.geometric_mean(g):.1f} tok/s (n={len(g)})')
    pre = [r['prefill_tok_s'] for r in sec('f') if r.get('prefill_tok_s')]
    if pre:
        p(f'- f prefill: {min(pre):,.0f}-{max(pre):,.0f} tok/s')
    p(f'- MTP: {spec_stats(A)}')
    caps = [f'{r["section"]}:{r["id"]}' for r in ra + rb if r['finish'] == 'length']
    p(f'- replies that hit their cap: {len(caps)} {caps}')
    text = '\n'.join(L) + '\n'
    (d / 'summary.md').write_text(text)
    print(text)


if __name__ == '__main__':
    main(sys.argv[1])
