"""Generate the 12 public long-context prompts for P1 (4 kinds x 8K / 32K / 128K tokens).

Everything is synthetic and deterministic (fixed seeds), and every answer is computed here.
The document comes first and the question last. The speed runner adds a random
"Session nonce" line at the start of each request so that no engine can reuse a cached
prefix between repeats; that line is not part of this file.

Kinds:
  log    server log lines; count ERROR lines of one service in a time window
  code   a synthetic Python package; evaluate one function that uses constants from three modules
  table  CSV order records; sum one customer's orders in one region and month
  notes  meeting notes; the final launch date of one project after two changes

Usage: python3 -I make_longctx.py [--units-only]   (writes longctx.jsonl next to this file)
UNITS (records per document) were calibrated once with the checkpoint's
tokenizer-compat/tokenizer.json so that the documents are about 8,000 / 32,000 / 128,000 tokens;
calibrate.py re-measures them.
"""
import json
import random
import sys
from datetime import date, datetime, timedelta
from pathlib import Path

HERE = Path(__file__).resolve().parent
SYSTEM = "You are a helpful assistant."
ANS = "Give the final answer on the last line in the form `Answer: <value>`."
TARGETS = {"8k": 8000, "32k": 32000, "128k": 128000}

# records per document, from calibrate.py (tokens per record measured with tokenizer-compat)
UNITS = {
    "log":   {"8k": 172, "32k": 690, "128k": 2760},
    "code":  {"8k": 67, "32k": 241, "128k": 941},
    "table": {"8k": 235, "32k": 950, "128k": 3811},
    "notes": {"8k": 87, "32k": 353, "128k": 1418},
}

SERVICES = ["auth", "billing", "search", "cart", "mail", "gateway", "inventory", "reports"]
LEVELS = ["INFO"] * 70 + ["DEBUG"] * 15 + ["WARN"] * 10 + ["ERROR"] * 5
MSG = {
    "INFO": ["request completed id={} status=200 ms={}", "cache refreshed keys={} took_ms={}", "user session started uid={} region={}"],
    "DEBUG": ["query plan chosen idx={} rows={}", "retry budget left={} of {}", "payload size bytes={} chunks={}"],
    "WARN": ["slow response id={} ms={}", "queue depth high depth={} limit={}", "deprecated parameter used name=p{} count={}"],
    "ERROR": ["upstream timeout id={} after_ms={}", "write failed table=t{} code={}", "unexpected status id={} status={}"],
}


def doc_log(n, seed):
    rng = random.Random(seed)
    t = datetime(2026, 11, 3, 0, 0, 0)
    lines = []
    for i in range(n):
        t += timedelta(seconds=rng.randint(1, 20))
        svc = rng.choice(SERVICES)
        lvl = "ERROR" if svc == "billing" and rng.random() < 0.12 else rng.choice(LEVELS)
        if i % 23 == 11:                       # a steady trickle of billing errors, so every window has some
            svc, lvl = "billing", "ERROR"
        msg = rng.choice(MSG[lvl]).format(rng.randint(1000, 99999), rng.randint(1, 5000))
        lines.append((t, f"{t:%Y-%m-%dT%H:%M:%S}Z service={svc} level={lvl} msg=\"{msg}\""))
    t0 = lines[int(n * 0.35)][0].replace(second=0)
    t1 = lines[int(n * 0.70)][0].replace(second=59)
    ans = sum(1 for tt, l in lines if t0 <= tt <= t1 and "service=billing level=ERROR" in l)
    assert ans >= 2, (n, ans)
    q = (f"How many lines with level=ERROR did service=billing write between {t0:%Y-%m-%dT%H:%M:%S}Z and "
         f"{t1:%Y-%m-%dT%H:%M:%S}Z, both inclusive?")
    return "Here is a server log:\n\n" + "\n".join(l for _, l in lines), q, str(ans)


WORDS = ["alpha", "bravo", "cedar", "delta", "ember", "fjord", "garnet", "harbor", "indigo", "juniper",
         "kestrel", "lumen", "maple", "nectar", "onyx", "pylon", "quartz", "raven", "sierra", "tundra"]


def filler_module(rng, k):
    pre = rng.choice(WORDS).upper()
    c1, c2 = rng.randint(2, 90), rng.randint(2, 90)
    f1, f2 = rng.choice(WORDS), rng.choice(WORDS)
    return (f"# file: pkg/mod_{k:04d}.py\n"
            f"{pre}_LIMIT_{k} = {c1}\n"
            f"{pre}_SCALE_{k} = {c2}\n\n"
            f"def {f1}_{k}(items):\n"
            f"    \"\"\"Return the items whose weight is below the {f1} limit.\"\"\"\n"
            f"    return [x for x in items if x.weight < {pre}_LIMIT_{k}]\n\n"
            f"def {f2}_score_{k}(value, factor=1):\n"
            f"    total = value * {pre}_SCALE_{k}\n"
            f"    if total > {c1 * c2}:\n"
            f"        total = {c1 * c2}\n"
            f"    return total * factor\n")


def doc_code(n, seed):
    rng = random.Random(seed)
    base, factor, grace = rng.randint(4, 12), rng.randint(2, 5), rng.randint(3, 15)
    pos = sorted(rng.sample(range(n), 4))
    special = {
        pos[0]: f"# file: pkg/mod_{pos[0]:04d}.py\nHERON_BASE_TIMEOUT_S = {base}\n\ndef heron_base():\n    return HERON_BASE_TIMEOUT_S\n",
        pos[1]: f"# file: pkg/mod_{pos[1]:04d}.py\nHERON_RETRY_FACTOR = {factor}\nHERALD_RETRY_FACTOR = {factor + 4}\n",
        pos[2]: (f"# file: pkg/mod_{pos[2]:04d}.py\nfrom pkg.mod_{pos[0]:04d} import HERON_BASE_TIMEOUT_S\n"
                 f"from pkg.mod_{pos[1]:04d} import HERON_RETRY_FACTOR\nfrom pkg.mod_{pos[3]:04d} import HERON_GRACE_S\n\n"
                 f"def heron_timeout(attempts):\n    \"\"\"Total time budget in seconds for the Heron client.\"\"\"\n"
                 f"    return HERON_BASE_TIMEOUT_S * HERON_RETRY_FACTOR * attempts + HERON_GRACE_S\n"),
        pos[3]: f"# file: pkg/mod_{pos[3]:04d}.py\nHERON_GRACE_S = {grace}\nHERALD_GRACE_S = {grace + 7}\n",
    }
    mods = [special.get(k) or filler_module(rng, k) for k in range(n)]
    ans = base * factor * 3 + grace
    q = "In this package, what value does `heron_timeout(3)` return?"
    return "Here is the source code of a Python package:\n\n" + "\n".join(mods), q, str(ans)


def doc_table(n, seed):
    rng = random.Random(seed)
    regions = ["north", "south", "east", "west"]
    rows, target = [], ("C-0412", "west")
    d0 = date(2026, 1, 1)
    special = set(rng.sample(range(n), 12))
    for i in range(n):
        if i in special:
            cust, reg = target[0], rng.choice(["west", "west", "east"])
        else:
            cust, reg = f"C-{rng.randint(1, 999):04d}", rng.choice(regions)
            if cust == target[0]:
                cust = "C-0413"
        d = d0 + timedelta(days=rng.randint(0, 364))
        if i in special and rng.random() < 0.6:
            d = date(2026, 10, rng.randint(1, 31))
        rows.append((f"O{i + 1:06d}", cust, reg, rng.randint(100, 250000), d))
    hits = [a for _, c, r, a, d in rows if c == target[0] and r == target[1] and d.year == 2026 and d.month == 10]
    assert len(hits) >= 3, (n, len(hits))
    total = sum(hits)
    body = "order_id,customer,region,amount_cents,order_date\n" + "\n".join(
        f"{o},{c},{r},{a},{d.isoformat()}" for o, c, r, a, d in rows)
    q = ("What is the total amount, in dollars with two decimals, of the orders placed by customer C-0412 in region west "
         "with an order_date in October 2026?")
    return "Here is a CSV export of orders:\n\n" + body, q, f"{total / 100:.2f}"


PROJECTS = ["Osprey", "Wren", "Kite", "Plover", "Egret", "Finch", "Starling", "Herald", "Tern", "Lark"]
NAMES = ["Ana", "Ben", "Chen", "Dara", "Eli", "Fatima", "Goran", "Hana", "Ivo", "Jun", "Kofi", "Lena"]


def doc_notes(n, seed):
    rng = random.Random(seed)
    d = date(2026, 1, 5)
    meetings = []
    pos = sorted(rng.sample(range(int(n * 0.1), n), 3))
    launch = date(2027, 3, 2)
    final = None
    for i in range(n):
        d += timedelta(days=rng.choice([1, 2, 3, 4, 7]))
        att = ", ".join(rng.sample(NAMES, 4))
        items = []
        for _ in range(rng.randint(2, 4)):
            p = rng.choice(PROJECTS)
            items.append(rng.choice([
                f"- Project {p}: reviewed the open bugs; {rng.randint(2, 30)} remain, owner {rng.choice(NAMES)}.",
                f"- Project {p}: budget request of {rng.randint(5, 90)}k approved for the next quarter.",
                f"- Project {p}: launch target confirmed for {date(2027, rng.randint(1, 12), rng.randint(1, 28)).isoformat()}.",
                f"- Project {p}: design review postponed by one week; {rng.choice(NAMES)} to send the new draft.",
            ]))
        if i == pos[0]:
            items.append(f"- Project Heron: launch date set to {launch.isoformat()}.")
            final = launch
        elif i in pos[1:]:
            launch = launch + timedelta(days=rng.randint(10, 40))
            items.append(f"- Project Heron: launch moved to {launch.isoformat()} after the vendor delay.")
            final = launch
        meetings.append(f"Meeting {i + 1} ({d.isoformat()})\nAttendees: {att}\n" + "\n".join(items))
    q = "According to these notes, what is the final launch date of Project Heron? Give it as YYYY-MM-DD."
    return "Here are the notes from a team's weekly meetings:\n\n" + "\n\n".join(meetings), q, final.isoformat()


KINDS = {"log": doc_log, "code": doc_code, "table": doc_table, "notes": doc_notes}


def build(units):
    rows = []
    for kind, fn in KINDS.items():
        for k, (lname, _) in enumerate(TARGETS.items()):
            n = units[kind][lname]
            doc, q, ans = fn(n, seed=f"{kind}-{lname}-2026")
            rows.append({"id": f"L-{kind}-{lname}", "category": "longctx", "kind": kind, "target_tokens": TARGETS[lname],
                         "units": n, "messages": [{"role": "system", "content": SYSTEM},
                                                  {"role": "user", "content": f"{doc}\n\n{q}\n\n{ANS}"}],
                         "check": {"type": "answer", "kind": "text", "value": ans}})
    return rows


if __name__ == "__main__":
    assert all(v > 0 for d in UNITS.values() for v in d.values()), "run calibrate.py first and fill UNITS"
    rows = build(UNITS)
    with (HERE / "longctx.jsonl").open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    for r in rows:
        print(r["id"], "units", r["units"], "chars", len(r["messages"][1]["content"]), "answer", r["check"]["value"])
