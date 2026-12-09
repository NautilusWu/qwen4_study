"""V0: tests of the harness with no GPU. Prints one line per test and ALL OK at the end.

  python3 -u test_harness.py [--skip-sandbox] [--skip-block]

1. timing against a mock server with a known speed (single tokens and 3-token bursts), first token time;
2. tool-call fragments joined, HTTP error recorded, time limit cancels;
3. energy integration on known power curves;
4. checks: reference solutions pass and wrong ones fail through the same path as model outputs (sandbox),
   answer, tool-call, writing and long-context checks on hand-made right and wrong outputs;
5. a whole block (warmup, S1, S3, S4 closed loop, idle, probe) against the mock server: request counts, speeds,
   S4 throughput, output caps;
6. S4 timed windows against the mock server: no request starts after the deadline, the running ones are cut at it,
   the clients stay busy, the prompt list cycles with new seeds, throughput; the wait for an idle GPU.
"""
import argparse
import json
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import checks  # noqa: E402
import mock_server  # noqa: E402
import run_block  # noqa: E402
import stream  # noqa: E402
from monitor import Monitor  # noqa: E402

PORT = 8199
URL = f'http://127.0.0.1:{PORT}/v1/chat/completions'
fails = []


def report(name, ok, detail=''):
    print(f'{"ok  " if ok else "FAIL"} {name} {detail}', flush=True)
    if not ok:
        fails.append(name)


def body(**kw):
    return {'model': 'mock', 'messages': [{'role': 'user', 'content': 'hi'}], 'stream': True,
            'stream_options': {'include_usage': True}, **kw}


def test_timing():
    for n, rate, burst, ttft in ((301, 50, 1, 0.3), (301, 150, 3, 0.3), (1201, 400, 4, 0.1)):
        r = stream.send(URL, body(mock_n=n, mock_rate=rate, mock_burst=burst, mock_ttft=ttft))
        err = r['gen_tok_s'] / rate - 1
        report(f'timing n={n} rate={rate} burst={burst}', abs(err) < 0.01 and r['completion_tokens'] == n,
               f'measured {r["gen_tok_s"]:.2f} tok/s ({err:+.2%}), tokens {r["completion_tokens"]}')
        report(f'first token n={n}', abs(r['t_first'] - ttft) < 0.05, f'{r["t_first"]:.3f} s vs {ttft}')
        report(f'text split n={n}', r['reasoning'].count('t') + r['answer'].count('a') == n and r['finish'] == 'stop')


def test_paths():
    r = stream.send(URL, body(mock_n=40, mock_rate=200, mock_burst=1, tools=[{'type': 'function'}]))
    calls = r['tool_calls']
    ok = len(calls) == 1 and calls[0]['name'] == 'get_weather' and json.loads(calls[0]['arguments']) == \
        {'city': 'Lisbon', 'unit': 'celsius'}
    report('tool-call fragments joined', ok, json.dumps(calls))
    r = stream.send(URL, body(mock_error=True))
    report('HTTP error recorded', r['error'] is not None and r['http_status'] == 500 and r['gen_tok_s'] is None, r['error'])
    r = stream.send(URL, body(mock_n=301, mock_rate=50, mock_burst=1), limit_s=0.6)
    report('time limit cancels', r['cancelled'] and r['t_end'] < 1.5, f't_end {r["t_end"]:.2f}')
    r = stream.send(URL, body(mock_n=500, mock_rate=1000, mock_burst=1, max_tokens=100))
    report('length finish', r['finish'] == 'length' and r['completion_tokens'] == 100)
    dl = time.perf_counter() + 0.5
    r = stream.send(URL, body(mock_n=2000, mock_rate=200, mock_burst=1), deadline_mono=dl)
    report('deadline cuts the stream', r['cut_at_deadline'] and not r['cancelled'] and r['error'] is None and
           r['completion_tokens'] is None and 0.49 < r['t0_mono'] + r['t_end'] - dl + 0.5 < 0.6 and len(r['reasoning']) > 0,
           f'cut {r["t0_mono"] + r["t_end"] - dl:+.3f} s from the deadline, {len(r["reasoning"]) // 2} tokens received')
    r = stream.send('http://127.0.0.1:9/v1/chat/completions', body())
    report('connection refused recorded', r['error'] is not None and 'ConnectionRefused' in r['error'], r['error'])


def test_energy():
    with tempfile.TemporaryDirectory() as d:
        m = Monitor(Path(d) / 'm.csv')
        m.close()
        m.power = [(float(t), 10.0) for t in range(0, 101)]
        e1 = m.energy_j(10.0, 20.0)
        m.power = [(float(t), float(t)) for t in range(0, 101)]       # P(t) = t W
        e2 = m.energy_j(10.5, 20.5)                                   # integral = (20.5^2 - 10.5^2) / 2 = 155
        m.power = [(float(t), 10.0) for t in range(0, 101, 5)]        # sparse samples: refuse windows with gaps
        e3 = m.energy_j(30.0, 31.0)
        report('energy constant', abs(e1 - 100) < 1e-9, f'{e1}')
        report('energy ramp', abs(e2 - 155) < 1e-9, f'{e2}')
        report('energy window inside one interval', e3 is not None and abs(e3 - 10) < 1e-9, f'{e3}')
        m.power = [(0.0, 10.0), (1.0, 10.0)]
        report('energy refuses uncovered window', m.energy_j(5.0, 9.0) is None)
        rows = list(open(Path(d) / 'm.csv'))
        report('monitor csv written', len(rows) >= 2, f'{len(rows)} lines')


def test_idle_wait():
    class Stub:
        lock, util = threading.Lock(), []

    def feed(stub, busy_s, total_s):
        t0 = time.perf_counter()
        while time.perf_counter() - t0 < total_s:
            with stub.lock:
                stub.util.append((time.perf_counter(), 90 if time.perf_counter() - t0 < busy_s else 0))
            time.sleep(0.2)

    a = Stub()
    threading.Thread(target=feed, args=(a, 2.0, 6.0), daemon=True).start()
    w, ok = Monitor.wait_gpu_idle(a, consecutive=5, max_s=10)
    report('idle wait: busy 2 s then idle', ok and 2.0 <= w <= 4.0, f'{w} s')
    b = Stub()
    threading.Thread(target=feed, args=(b, 9.0, 3.0), daemon=True).start()
    w, ok = Monitor.wait_gpu_idle(b, consecutive=5, max_s=1.5)
    report('idle wait: gives up when busy', ok is False and 1.5 <= w <= 2.5, f'{w} s')


def test_checks(skip_sandbox):
    short, longc = run_block.load_prompts()
    if not skip_sandbox:
        res = checks.self_test(list(short.values()))
        bad = [r for r in res if not (r[1] and r[2])]
        report('reference passes / wrong fails (code, SQL, answers)', not bad, f'{len(res) - len(bad)}/{len(res)} {bad}')
    calls = {
        'T01': ([('get_weather', {'city': 'Lisbon', 'unit': 'celsius'})], [('get_weather', {'city': 'Porto', 'unit': 'celsius'})]),
        'T02': ([('search_files', {'pattern': 'def load_config', 'path': 'src'})], [('search_files', {'pattern': 'config'})]),
        'T03': ([('create_calendar_event', {'title': 'Export review', 'start': '2026-12-11T10:00:00', 'end': '2026-12-11T10:30:00',
                                            'attendees': ['li@example.com', 'ana@example.com']})],
                [('create_calendar_event', {'title': 'Export review', 'start': '2026-12-10T10:00:00', 'end': '2026-12-10T10:30:00',
                                            'attendees': ['ana@example.com', 'li@example.com']})]),
        'T05': ([('run_sql', {'query': "SELECT COUNT(*) FROM orders WHERE created_at LIKE '2025-11%'"})],
                [('run_sql', {'query': 'SELECT * FROM users'})]),
        'T06': ([('get_stock_price', {'symbol': s}) for s in ('NVDA', 'AAPL', 'MSFT')],
                [('get_stock_price', {'symbol': s}) for s in ('AAPL', 'MSFT')]),
        'T08': ([('write_file', {'path': 'config/app.toml', 'content': 'port = 8080\nhost = "0.0.0.0"\ndebug = true\n'})],
                [('write_file', {'path': 'config/app.toml', 'content': 'port = 8080\nhost = "0.0.0.0"\n'})]),
    }
    for pid, (good, bad) in calls.items():
        mk = lambda cs: [{'name': n, 'arguments': json.dumps(a)} for n, a in cs]  # noqa: E731
        g = checks.check(short[pid], {'answer': '', 'tool_calls': mk(good)})
        b = checks.check(short[pid], {'answer': '', 'tool_calls': mk(bad)})
        report(f'tool check {pid}', g[0] and not b[0], f'{g[1]} / {b[1]}')
    for pid, good, bad in (('T04', 'That is 41,237.5 JPY.', '41,000 JPY'), ('T07', 'It is 391.', 'It is 392.')):
        g = checks.check(short[pid], {'answer': good, 'tool_calls': []})
        b = checks.check(short[pid], {'answer': bad, 'tool_calls': []})
        b2 = checks.check(short[pid], {'answer': good, 'tool_calls': [{'name': 'x', 'arguments': '{}'}]})
        report(f'final check {pid}', g[0] and not b[0] and not b2[0])
    w = short['W04']['check']
    g = checks.check(short['W04'], {'answer': 'word ' * ((w['min_words'] + w['max_words']) // 2)})
    b = checks.check(short['W04'], {'answer': '词' * 200})
    b2 = checks.check(short['W04'], {'answer': 'word ' * (w['max_words'] + 50)})
    report('writing check en', g[0] and not b[0] and not b2[0], f'{g[1]} / {b[1]} / {b2[1]}')
    z = short['Z03']['check']
    g = checks.check(short['Z03'], {'answer': '好' * ((z['min_chars'] + z['max_chars']) // 2)})
    b = checks.check(short['Z03'], {'answer': 'word ' * 300})
    report('writing check zh', g[0] and not b[0], f'{g[1]} / {b[1]}')
    variants = {'M06': ['Answer: $\\frac{38}{35}$', 'Answer: 38/35.', 'Answer: **38/35**'],
                'M03': ['Answer: 25.4558', 'Answer: ≈ 25.45584 cm^3', 'Answer: \\boxed{25.4558}'],
                'M07': ['Answer: 4,921,000', 'Answer: 4921000 bacteria']}
    for pid, vs in variants.items():
        res = [checks.check(short[pid], {'answer': 'x\n' + v})[0] for v in vs]
        report(f'answer formats {pid}', all(res), str(res))
    for pid, row in longc.items():
        v = row['check']['value']
        alt = f'${float(v):,.2f}' if '.' in v else v
        g = checks.check(row, {'answer': f'reasoning\nAnswer: {alt}'})
        b = checks.check(row, {'answer': 'reasoning\nAnswer: 1999-01-01' if '-' in v else 'reasoning\nAnswer: 1'})
        report(f'longctx check {pid}', g[0] and not b[0], f'{alt}')


def test_block():
    with tempfile.TemporaryDirectory() as d:
        r = subprocess.run([sys.executable, '-u', str(HERE / 'run_block.py'), '--config', str(HERE / 'configs' / 'mock.json'),
                            '--out', d, '--sections', 'warmup,S1,S3,S4,idle,probe'],   # S4 default = closed
                           capture_output=True, text=True)
        if r.returncode != 0:
            report('block run', False, r.stderr[-800:])
            return
        rows = [json.loads(l) for l in open(Path(d) / 'requests.jsonl')]
        info = json.load(open(Path(d) / 'block.json'))
        from collections import Counter
        cnt = Counter(x['section'] for x in rows)
        want = {'warmup': 2, 'S1': 30, 'S3': 12, 'S4c2': 30, 'S4c4': 30, 'probe-cache': 3, 'probe-seed': 3}
        report('block request counts', dict(cnt) == want, str(dict(cnt)))
        report('block no errors', info['n_request_errors'] == 0 and not any(x['error'] for x in rows))
        caps = {(x['section'], x['max_tokens']) for x in rows if x['section'] in ('warmup', 'S1', 'S3', 'S4c2')}
        warm = [x['id'] for x in rows if x['section'] == 'warmup']
        report('block output caps', caps == {('warmup', 8192), ('S1', 32768), ('S3', 32768), ('S4c2', 32768)} and
               (info['max_short'], info['max_long'], info['max_warmup']) == (32768, 32768, 8192) and
               info['s4_mode'] == 'closed', str(sorted(caps)))
        report('block warmup prompts', warm == ['W01', 'T01'] and info['warmup_ids'] == ['W01', 'T01'], str(warm))
        s1 = [x for x in rows if x['section'] == 'S1']
        rate = mock_server.CFG['rate']
        devs = [abs(x['gen_tok_s'] / rate - 1) for x in s1]
        report('block S1 speeds', max(devs) < 0.02, f'max deviation {max(devs):.2%}')
        report('block S1 order', [x['id'] for x in s1][:6] == ['C03', 'M03', 'W03', 'Z03', 'T03', 'C04'])
        nonces = {x['nonce'] for x in s1}
        report('block nonces distinct', len(nonces) == 30)
        pc = [x for x in rows if x['section'] == 'probe-cache']
        report('probe nonces A, A, B', pc[0]['nonce'] == pc[1]['nonce'] != pc[2]['nonce'])
        ps = [x for x in rows if x['section'] == 'probe-seed']
        report('probe seeds 1, 1, 2', [x['seed'] for x in ps] == [1, 1, 2] and len({x['nonce'] for x in ps}) == 1)
        runs = info['section_info']['S4']['runs']
        for run in runs:
            c = run['concurrency']
            sub = [x for x in rows if x['section'] == f'S4c{c}']
            agg = sum(x['completion_tokens'] for x in sub) / run['makespan_s']
            # mock: every request is ttft + (n-1)/rate long and requests do not slow each other down
            ideal = sum(x['completion_tokens'] for x in sub) / (30 / c * (0.05 + (mock_server.CFG['n'] - 1) / rate))
            report(f'block S4 c={c} throughput', 0.85 < agg / ideal <= 1.02, f'{agg:.0f} tok/s vs ideal {ideal:.0f}')
        report('block energy recorded', all(x['energy_j'] is not None for x in rows if x['t_end'] > 3) and
               info['section_info']['idle']['energy_j'] is not None, f'idle {info["section_info"]["idle"]["mean_power_w"]:.2f} W')
        req0 = s1[0]
        sysmsg = run_block.with_nonce(run_block.load_prompts()[0]['C03']['messages'], 'abc')[0]['content']
        report('nonce line at the very start', sysmsg.startswith('Session nonce: abc\n\n'), repr(sysmsg[:40]))


def test_window():
    import analyze
    W = 8.0
    with tempfile.TemporaryDirectory() as d:
        r = subprocess.run([sys.executable, '-u', str(HERE / 'run_block.py'), '--config', str(HERE / 'configs' / 'mock.json'),
                            '--out', d, '--sections', 'S4', '--s4-mode', 'window', '--s4-window-s', str(W)],
                           capture_output=True, text=True)
        if r.returncode != 0:
            report('window run', False, r.stderr[-800:])
            return
        rows = [json.loads(l) for l in open(Path(d) / 'requests.jsonl')]
        for i, x in enumerate(rows):
            x['_i'] = i
        info = json.load(open(Path(d) / 'block.json'))
        report('window no errors', info['n_request_errors'] == 0 and not any(x['error'] or x['cancelled'] for x in rows))
        rate, n = mock_server.CFG['rate'], mock_server.CFG['n']
        for run in info['section_info']['S4']['runs']:
            c = run['concurrency']
            sub = [x for x in rows if x['section'] == f'S4w{c}']
            cut = [x for x in sub if x['cut_at_deadline']]
            late = [x['t0_mono'] for x in sub if x['t0_mono'] >= run['deadline_mono']]
            report(f'window c={c} nothing starts after the deadline', not late and run['mode'] == 'window', f'{len(sub)} started')
            ends = [x['t0_mono'] + x['t_end'] - run['deadline_mono'] for x in cut]
            report(f'window c={c} running requests cut at the deadline', 1 <= len(cut) <= c and all(0 <= e < 0.1 for e in ends)
                   and run['clients_returned_after_deadline_s'] < 0.5,
                   f'{len(cut)} cut, {max(ends) if ends else 0:.3f} s after it; clients back after '
                   f'{run["clients_returned_after_deadline_s"]} s')
            first = {x['id']: x['seed'] for x in sub if x['cycle'] == 0}
            again = [x for x in sub if x['cycle'] >= 1]
            report(f'window c={c} list cycles with new seeds', len(again) > 0 and all(x['seed'] != first[x['id']] for x in again)
                   and [x['id'] for x in sorted(sub, key=lambda x: x['queue_index'])][:3] == ['C03', 'M03', 'W03'],
                   f'{len(again)} requests in cycle 1+')
            w = analyze.window_stats(rows, None, run)
            # mock: a client is never idle; each request is ttft + (n-1)/rate long and yields n tokens
            ideal = c * n / (0.05 + (n - 1) / rate)
            report(f'window c={c} clients busy, throughput', w['all_busy'] > 0.95 and 0.85 < w['tok_s'] / ideal <= 1.02,
                   f'all busy {w["all_busy"]:.1%}; {w["tok_s"]:.0f} tok/s vs ideal {ideal:.0f} ({w["how"]})')
        r = subprocess.run([sys.executable, str(HERE / 'analyze.py'), 'summary', d], capture_output=True, text=True)
        report('window summary', r.returncode == 0 and 'S4 timed windows' in r.stdout, r.stderr[-300:])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--skip-sandbox', action='store_true')
    ap.add_argument('--skip-block', action='store_true')
    a = ap.parse_args()
    srv = mock_server.serve(PORT, n=200, rate=500.0, burst=3, ttft=0.05)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    time.sleep(0.2)
    test_timing()
    test_paths()
    test_energy()
    test_idle_wait()
    test_checks(a.skip_sandbox)
    if not a.skip_block:
        test_block()
        test_window()
    srv.shutdown()
    print()
    print('ALL OK' if not fails else f'{len(fails)} FAILED: {fails}')
    sys.exit(1 if fails else 0)


if __name__ == '__main__':
    main()
