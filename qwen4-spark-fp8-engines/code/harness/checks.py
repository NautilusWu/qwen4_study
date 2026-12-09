"""Output checks for the public speed prompts. They catch an engine that writes garbage; they are not a benchmark.

check(row, res) -> (ok, detail). `row` is a prompt from prompts/short or prompts/longctx, `res` the request result
from stream.send (only `answer`, `tool_calls` and `finish` are used; the thinking text is never graded).
Code and SQL run after the block, never while a server is being measured, in an offline sandbox container
(no network, no capabilities, read-only root, 2 GB memory, 2 CPUs on the Cortex-A725 cores).
"""
import json
import re
import subprocess
import tempfile
from fractions import Fraction
from pathlib import Path

SANDBOX_IMAGE = 'qwen38-study:0.1.0'
SANDBOX = ['docker', 'run', '--rm', '--pull=never', '--network', 'none', '--cap-drop', 'ALL',
           '--security-opt', 'no-new-privileges', '--read-only', '--memory', '2g', '--memory-swap', '2g', '--cpus', '2',
           '--cpuset-cpus', '0-4,10-14', '--pids-limit', '128', '--tmpfs', '/tmp:rw,exec,size=256m', '--user', '1000:1000']


# --- extraction -----------------------------------------------------------------------------------------------

def code_block(text, langs):
    blocks = re.findall(r'```([\w+#-]*)[^\n]*\n(.*?)```', text, re.S)
    tagged = [b for tag, b in blocks if tag.lower() in langs]
    if tagged:
        return tagged[-1]
    return blocks[-1][1] if blocks else None


def answer_line(text, zh=False):
    pat = r'(?:答案|Answer)\s*[:：]\s*(.+)' if zh else r'Answer\s*[:：]\s*(.+)'
    hits = re.findall(pat, text, re.I)
    return hits[-1].strip() if hits else None


def clean(s):
    s = re.sub(r'\\(?:boxed|text|mathrm)\{([^{}]*)\}', r'\1', s)
    return s.replace('`', '').replace('**', '').replace('$', '').strip().rstrip('.。').strip()


def num(s):
    m = re.search(r'-?\d[\d,  ]*(?:\.\d+)?', s)
    if not m:
        return None
    t = re.sub(r'[,  ]', '', m.group(0))
    try:
        return float(t)
    except ValueError:
        return None


def frac(s):
    m = re.search(r'\\d?frac\{\s*(-?\d+)\s*\}\{\s*(\d+)\s*\}', s) or re.search(r'(-?\d+)\s*/\s*(\d+)', s)
    if m:
        return Fraction(int(m.group(1)), int(m.group(2)))
    x = num(s)
    return Fraction(x).limit_denominator(10**6) if x is not None else None


# --- sandbox --------------------------------------------------------------------------------------------------

def sandbox(files, cmd, timeout=120):
    with tempfile.TemporaryDirectory() as d:
        for name, text in files.items():
            (Path(d) / name).write_text(text)
        Path(d).chmod(0o755)
        for p in Path(d).iterdir():
            p.chmod(0o644)
        try:
            r = subprocess.run(SANDBOX + ['-v', f'{d}:/w:ro', '--entrypoint', 'bash', SANDBOX_IMAGE, '-c', cmd],
                               capture_output=True, text=True, timeout=timeout)
        except subprocess.TimeoutExpired:
            return 124, 'timeout'
        return r.returncode, (r.stdout + r.stderr)[-300:]


SQL_RUNNER = '''import json, sqlite3
c = json.load(open("/w/case.json"))
con = sqlite3.connect(":memory:")
con.execute("CREATE TABLE customers (id INTEGER PRIMARY KEY, name TEXT, region TEXT)")
con.execute("CREATE TABLE orders (id INTEGER PRIMARY KEY, customer_id INTEGER, amount_cents INTEGER, created_at TEXT)")
con.executemany("INSERT INTO customers VALUES (?,?,?)", c["setup"]["customers"])
con.executemany("INSERT INTO orders VALUES (?,?,?,?)", c["setup"]["orders"])
print(json.dumps([list(r) for r in con.execute(c["query"]).fetchall()]))
'''


# --- checks ---------------------------------------------------------------------------------------------------

def _args(call):
    try:
        a = json.loads(call.get('arguments') or '{}')
        return a if isinstance(a, dict) else None
    except json.JSONDecodeError:
        return None


def _match_call(exp, call):
    if call.get('name') != exp['name']:
        return False
    a = _args(call)
    if a is None:
        return False
    for k, v in exp.get('args_equal', {}).items():
        if str(a.get(k, '')).strip().lower() != str(v).lower():
            return False
    for k, v in exp.get('args_contain', {}).items():
        if v not in str(a.get(k, '')):
            return False
    for k, vs in exp.get('args_contain_ci', {}).items():
        if not all(v.lower() in str(a.get(k, '')).lower() for v in vs):
            return False
    for k, v in exp.get('args_prefix', {}).items():
        if not str(a.get(k, '')).startswith(v):
            return False
    for k, vs in exp.get('args_set', {}).items():
        got = a.get(k)
        if not isinstance(got, list) or {str(x).lower() for x in got} != {v.lower() for v in vs}:
            return False
    cc = exp.get('content_check')
    if cc:
        body = str(a.get(cc['arg'], ''))
        if not all(s in body for s in cc.get('contains', [])):
            return False
        if 'endswith_stripped' in cc and not body.strip().endswith(cc['endswith_stripped']):
            return False
    return True


def check(row, res):
    c, ans, calls = row['check'], res.get('answer') or '', res.get('tool_calls') or []
    t = c['type']
    if res.get('error'):
        return False, 'request error'
    if t in ('python_tests', 'cpp_tests'):
        code = code_block(ans, {'python', 'py'} if t == 'python_tests' else {'cpp', 'c++', 'cc', 'cxx'})
        if not code:
            return False, 'no code block'
        if t == 'python_tests':
            rc, out = sandbox({'t.py': code + '\n' + c['tests']}, 'cd /tmp && timeout 60 python3 /w/t.py')
        else:
            rc, out = sandbox({'t.cpp': code + '\n' + c['tests']},
                              'cd /tmp && timeout 60 g++ -std=c++17 -O1 -o t /w/t.cpp && timeout 60 ./t')
        return rc == 0, 'tests pass' if rc == 0 else f'tests fail rc={rc}'
    if t == 'sql_query':
        q = code_block(ans, {'sql'})
        if not q:
            return False, 'no sql block'
        rc, out = sandbox({'run.py': SQL_RUNNER, 'case.json': json.dumps({'setup': c['setup'], 'query': q})},
                          'cd /tmp && timeout 60 python3 /w/run.py')
        if rc != 0:
            return False, f'query error rc={rc}'
        try:
            got = json.loads(out.strip().splitlines()[-1])
        except (json.JSONDecodeError, IndexError):
            return False, 'unreadable result'
        return got == c['expected'], 'rows match' if got == c['expected'] else 'rows differ'
    if t == 'answer':
        zh = row.get('lang') == 'zh'
        line = answer_line(ans, zh=zh)
        if line is None:
            lines = [l for l in ans.strip().splitlines() if l.strip()]
            if c['kind'] != 'numbers_in_order' or not lines:
                return False, 'no answer line'
            line = lines[-1]
        line = clean(line)
        k, v = c['kind'], c['value']
        if k.startswith('decimal'):
            x, d = num(line), int(k[len('decimal'):])
            ok = x is not None and abs(x - float(v)) <= 10 ** -d + 1e-12
        elif k == 'int':
            x = num(line)
            ok = x is not None and x == int(v)
        elif k == 'fraction':
            x = frac(line)
            ok = x is not None and abs(x - Fraction(v)) < Fraction(1, 10**4)
        elif k == 'numbers_in_order':
            ok = [int(n) for n in re.findall(r'\d+', line)][:len(c['numbers'])] == c['numbers']
        elif k == 'text':
            if re.fullmatch(r'\d{4}-\d{2}-\d{2}', v):
                ok = re.search(re.escape(v), line) is not None
            else:
                x = num(line)
                ok = x is not None and abs(x - float(v)) < 0.005 + 1e-9
        else:
            return False, f'unknown answer kind {k}'
        return ok, f'answer {"matches" if ok else "differs"}'
    if t == 'writing':
        if c['language'] == 'en':
            letters = re.findall(r'[^\W\d_]', ans)
            ascii_share = sum(ch.isascii() for ch in letters) / max(len(letters), 1)
            n = len(re.findall(r"[A-Za-z0-9]+(?:['’-][A-Za-z0-9]+)*", ans))
            ok_lang, ok_len = ascii_share >= 0.9, c['min_words'] <= n <= c['max_words']
            size = f'{n} words'
        else:
            cjk = len(re.findall(r'[\u4e00-\u9fff]', ans))
            letters = len(re.findall(r'[^\W\d_]', ans))
            ok_lang, ok_len = cjk >= 0.5 * max(letters, 1), c['min_chars'] <= cjk <= c['max_chars']
            size = f'{cjk} CJK chars'
        missing = [s for s in c.get('must_contain', []) if s not in ans]
        ok = ok_lang and ok_len and not missing
        return ok, f'lang {"ok" if ok_lang else "WRONG"}, {size} ({"in" if ok_len else "OUT OF"} range)' + \
            (f', missing {missing}' if missing else '')
    if t == 'tool_call':
        if 'calls_set' in c:
            cs = c['calls_set']
            got = set()
            for call in calls:
                a = _args(call)
                if call.get('name') == cs['name'] and a is not None:
                    got.add(str(a.get(cs['arg'], '')).upper())
            ok = got == {v.upper() for v in cs['values']}
            return ok, f'{len(calls)} calls, values {"match" if ok else "differ"}'
        left = list(calls)
        for exp in c['calls']:
            hit = next((call for call in left if _match_call(exp, call)), None)
            if hit is None:
                return False, f'{len(calls)} calls, no match for {exp["name"]}'
            left.remove(hit)
        return True, f'{len(calls)} calls, all expected calls match'
    if t == 'final_contains':
        if c.get('no_tool_call') and calls:
            return False, f'unexpected tool call ({len(calls)})'
        ok = any(s in ans for s in c['any'])
        return ok, 'final answer contains the value' if ok else 'value missing'
    return False, f'unknown check {t}'


def self_test(rows):
    """Reference solutions must pass and wrong ones fail, through the same code path as model outputs."""
    out = []
    for r in rows:
        c = r['check']
        if c['type'] in ('python_tests', 'cpp_tests', 'sql_query'):
            lang = {'python_tests': 'python', 'cpp_tests': 'cpp', 'sql_query': 'sql'}[c['type']]
            good = check(r, {'answer': f'```{lang}\n{c["reference"]}\n```'})[0]
            bad = check(r, {'answer': f'```{lang}\n{c["wrong"]}\n```'})[0]
            out.append((r['id'], good, not bad))
        elif c['type'] == 'answer':
            v = c['value']
            good_txt = f'Work.\n\n答案：{v}' if r.get('lang') == 'zh' else f'Work.\n\nAnswer: {v}'
            wrong_v = '0' if c['kind'] != 'numbers_in_order' else '鸡 1 只，兔 2 只'
            bad_txt = f'Work.\n\n答案：{wrong_v}' if r.get('lang') == 'zh' else f'Work.\n\nAnswer: {wrong_v}'
            out.append((r['id'], check(r, {'answer': good_txt})[0], not check(r, {'answer': bad_txt})[0]))
    return out
