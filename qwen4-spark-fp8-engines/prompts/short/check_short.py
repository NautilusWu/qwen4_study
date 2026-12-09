"""Self-check for prompts.jsonl.

- code prompts: the reference solution must pass the tests and the wrong solution must fail,
  run in the offline sandbox (docker, --network=none);
- SQL: the reference query must return the expected rows (computed in Python by build_short.py),
  the wrong query must not;
- schema: ids, splits, categories, and every check has the fields it needs.

Usage: python3 -I check_short.py [--image qwen38-study:0.1.0]
"""
import argparse
import json
import sqlite3
import subprocess
import tempfile
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
ap = argparse.ArgumentParser()
ap.add_argument("--image", default="qwen38-study:0.1.0")
args = ap.parse_args()

rows = [json.loads(l) for l in (HERE / "prompts.jsonl").read_text(encoding="utf-8").splitlines()]
problems = []


def sandbox(files, cmd, timeout=120):
    with tempfile.TemporaryDirectory() as d:
        for name, text in files.items():
            (Path(d) / name).write_text(text)
        r = subprocess.run(["docker", "run", "--rm", "--pull=never", "--network=none", "--memory=2g",
                            "--cpus=2", "-v", f"{d}:/w:ro", "--tmpfs", "/tmp:exec", "--entrypoint", "bash",
                            args.image, "-c", cmd], capture_output=True, text=True, timeout=timeout)
        return r.returncode, (r.stdout + r.stderr)[-400:]


def run_code(check, which):
    src = check[which]
    if check["type"] == "python_tests":
        return sandbox({"t.py": src + "\n" + check["tests"]}, "cd /tmp && python3 /w/t.py")
    if check["type"] == "cpp_tests":
        return sandbox({"t.cpp": src + "\n" + check["tests"]},
                       "cd /tmp && g++ -std=c++17 -O1 -o t /w/t.cpp && ./t")
    raise ValueError(check["type"])


def run_sql(check, which):
    con = sqlite3.connect(":memory:")
    con.execute("CREATE TABLE customers (id INTEGER PRIMARY KEY, name TEXT, region TEXT)")
    con.execute("CREATE TABLE orders (id INTEGER PRIMARY KEY, customer_id INTEGER, amount_cents INTEGER, created_at TEXT)")
    con.executemany("INSERT INTO customers VALUES (?,?,?)", check["setup"]["customers"])
    con.executemany("INSERT INTO orders VALUES (?,?,?,?)", check["setup"]["orders"])
    got = [list(r) for r in con.execute(check[which]).fetchall()]
    return got == check["expected"]


ids = [r["id"] for r in rows]
if len(rows) != 40 or len(set(ids)) != 40:
    problems.append("need 40 unique ids")
cats = Counter(r["category"] for r in rows)
if set(cats.values()) != {8}:
    problems.append(f"categories not 8 each: {cats}")
if Counter(r["split"] for r in rows) != Counter({"test": 30, "tune": 10}):
    problems.append("split counts")

for r in rows:
    c = r["check"]
    t = c["type"]
    if t in ("python_tests", "cpp_tests"):
        rc_ref, out_ref = run_code(c, "reference")
        rc_bad, _ = run_code(c, "wrong")
        status = "ok" if rc_ref == 0 and rc_bad != 0 else "FAIL"
        if status != "ok":
            problems.append(f"{r['id']}: reference rc={rc_ref} wrong rc={rc_bad} {out_ref}")
        print(f"{r['id']} {t:13s} reference passes: {rc_ref == 0}  wrong fails: {rc_bad != 0}")
    elif t == "sql_query":
        ok_ref, ok_bad = run_sql(c, "reference"), run_sql(c, "wrong")
        if not ok_ref or ok_bad:
            problems.append(f"{r['id']}: sql reference={ok_ref} wrong={ok_bad}")
        print(f"{r['id']} sql_query     reference passes: {ok_ref}  wrong fails: {not ok_bad}")
    elif t == "answer":
        assert c.get("value") and c.get("kind")
    elif t == "writing":
        assert c["language"] in ("en", "zh")
    elif t in ("tool_call", "final_contains"):
        assert r.get("tools"), r["id"]
    else:
        problems.append(f"{r['id']}: unknown check type {t}")

print()
print("ALL OK" if not problems else "PROBLEMS:\n" + "\n".join(problems))
