"""Measure tokens per record for each long-context kind with the checkpoint's
tokenizer-compat/tokenizer.json (the `tokenizers` package; no remote code), and print the
record counts that give about 8,000 / 32,000 / 128,000 tokens per document.

Usage: python3 calibrate.py <path to tokenizer.json> [--check]
  --check: tokenize the documents built with the current UNITS and print their lengths.
"""
import sys
from pathlib import Path

from tokenizers import Tokenizer

sys.path.insert(0, str(Path(__file__).resolve().parent))
import make_longctx as M  # noqa: E402

tok = Tokenizer.from_file(sys.argv[1])


def n_tokens(text):
    return len(tok.encode(text).ids)


if "--check" in sys.argv:
    for r in M.build(M.UNITS):
        print(f"{r['id']:16s} units {r['units']:6d} tokens {n_tokens(r['messages'][1]['content']):7d} target {r['target_tokens']}")
    sys.exit()

units = {}
for kind, fn in M.KINDS.items():
    small, big = 200, 1200
    t_small = n_tokens(fn(small, seed=f"cal-{kind}")[0])
    t_big = n_tokens(fn(big, seed=f"cal-{kind}")[0])
    per = (t_big - t_small) / (big - small)
    fixed = t_small - per * small
    units[kind] = {name: max(5, round((target - fixed - 80) / per)) for name, target in M.TARGETS.items()}
    print(f"{kind:6s} tokens/record {per:7.2f}  fixed {fixed:6.0f}  units {units[kind]}")
print("UNITS =", units)
