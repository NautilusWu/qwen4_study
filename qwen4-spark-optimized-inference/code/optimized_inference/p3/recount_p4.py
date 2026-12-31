"""Part 4 Phase 3, report-only (PLAN.md "分析", token item): recount every scored reply with the official tokenizer.

Written after the run (2026-12-21); no locked test depends on it. Counts only, never task or reply text.

Official BPE = the checkpoint's tiktoken.model with the pattern from its tokenization_qwen4.py (B0's snapshot
96ea0a85). Thinking, answer and tool-call arguments are encoded separately as plain text (encode_ordinary: no special
tokens), as harness/recount.py does. Each reply is also encoded with tokenizer-compat/tokenizer.json (HF tokenizers)
as a cross-check that the two give the same counts.

Scored replies = per config the 100 items of the primary analysis: section vrb, no error, the last such record of an
id (B2 Q2: the 7 items before the stop from b2_Q2, the rest from b2_Q2r; the failed attempts are not counted).

Runs offline in a container that has tiktoken and tokenizers:
  docker run --rm --network=none -u $(id -u):$(id -g) -e HOME=/tmp -v <private/p3>:/p3:ro -v <hub>:/hub:ro \
      -v <p3 code>:/c:ro --entrypoint python3 ngc-vllm:26.09-pinned -I /c/recount_p4.py /p3 /hub/<snapshot>
Prints one JSON line per scored reply.
"""
import json
import sys
from pathlib import Path

import tiktoken
from tiktoken.load import load_tiktoken_bpe
from tokenizers import Tokenizer

PAT = (r"(?i:'s|'t|'re|'ve|'m|'ll|'d)"
       r"|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+"
       r"|\p{N}"
       r"| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*"
       r"|\s*[\r\n]+"
       r"|\s+(?!\S)"
       r"|\s+")   # tokenization_qwen4.py, pat_str


def main():
    p3, snap = Path(sys.argv[1]), Path(sys.argv[2])
    ranks = load_tiktoken_bpe(str(snap / 'tiktoken.model'))
    enc = tiktoken.Encoding(name='qwen4', pat_str=PAT, mergeable_ranks=ranks, special_tokens={})
    compat = Tokenizer.from_file(str(snap / 'tokenizer-compat' / 'tokenizer.json'))
    for bx in ('b0', 'b1', 'b2', 'b3'):
        best = {}
        for d in sorted(p3.glob(f'{bx}_Q[1-4]')) + sorted(p3.glob(f'{bx}_Q[1-4]r')):
            for line in open(d / 'requests.jsonl'):
                r = json.loads(line)
                if r.get('section') == 'vrb' and not r.get('error'):
                    best[r['id']] = (d.name, r)
        for i, (blk, r) in sorted(best.items()):
            parts = {'reasoning': r.get('reasoning') or '', 'answer': r.get('answer') or '',
                     'tools': ' '.join(c.get('name', '') + ' ' + c.get('arguments', '') for c in r.get('tool_calls') or [])}
            n = {k: len(enc.encode_ordinary(v)) if v else 0 for k, v in parts.items()}
            nc = sum(len(compat.encode(v, add_special_tokens=False).ids) for v in parts.values() if v)
            u = r.get('completion_tokens')
            det = (r.get('usage') or {}).get('completion_tokens_details') or {}
            tot = sum(n.values())
            print(json.dumps({'bx': bx, 'block': blk, 'id': i, 'finish': r.get('finish'), 'usage': u,
                              'usage_reasoning': det.get('reasoning_tokens'), 'recount': tot,
                              'recount_reasoning': n['reasoning'], 'recount_answer': n['answer'],
                              'recount_tools': n['tools'], 'compat': nc,
                              'ratio': (u / tot) if u and tot else None}), flush=True)


if __name__ == '__main__':
    main()
