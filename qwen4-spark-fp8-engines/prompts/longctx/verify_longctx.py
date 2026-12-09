"""Recompute every long-context answer from the prompt text alone (not from the generator's
internals), as an independent check of longctx.jsonl. Usage: python3 -I verify_longctx.py
"""
import json
import re
from pathlib import Path

HERE = Path(__file__).resolve().parent
bad = 0
for line in (HERE / "longctx.jsonl").read_text(encoding="utf-8").splitlines():
    r = json.loads(line)
    text = r["messages"][1]["content"]
    kind = r["kind"]
    if kind == "log":
        t0, t1 = re.search(r"between (\S+)Z and (\S+)Z", text).groups()
        got = sum(1 for ts in re.findall(r"^(\S+)Z service=billing level=ERROR ", text, re.M) if t0 <= ts <= t1)
    elif kind == "code":
        const = {k: int(v) for k, v in re.findall(r"^(HERON_\w+) = (\d+)$", text, re.M)}
        expr = re.search(r"def heron_timeout\(attempts\):\n.*\n    return (.+)\n", text).group(1)
        got = eval(expr, {"__builtins__": {}}, {**const, "attempts": 3})
    elif kind == "table":
        cents = sum(int(a) for c, reg, a, d in re.findall(r"^O\d+,(C-\d+),(\w+),(\d+),(\d{4}-\d{2}-\d{2})$", text, re.M)
                    if c == "C-0412" and reg == "west" and d.startswith("2026-10-"))
        got = f"{cents / 100:.2f}"
    elif kind == "notes":
        dates = re.findall(r"Project Heron: launch (?:date set to|moved to) (\d{4}-\d{2}-\d{2})", text)
        got = dates[-1]
    ok = str(got) == r["check"]["value"]
    bad += not ok
    print(f"{r['id']:14s} expected {r['check']['value']:>10s}  recomputed {str(got):>10s}  {'ok' if ok else 'MISMATCH'}")
print("ALL OK" if not bad else f"{bad} MISMATCH")
