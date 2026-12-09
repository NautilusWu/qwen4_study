"""Recount the generated tokens of each request with the checkpoint's tokenizer, to check the server's usage counts
(an engine with multi-token prediction could, for example, count drafted tokens that were not kept).

Runs inside a container that has the `tokenizers` package, with no network and no remote code:
  docker run --rm --network=none -u $(id -u):$(id -g) -e HOME=/tmp -v <block>:/b:ro -v <hub>:/hub:ro \
      -v <harness>:/h:ro --entrypoint python3 ngc-vllm:26.09-pinned -I /h/recount.py /hub/<…>/tokenizer.json /b/requests.jsonl
Prints one JSON line per request: id, section, usage completion_tokens, recount (thinking + answer + tool-call
arguments, each encoded separately, without special tokens), ratio.
"""
import json
import sys

from tokenizers import Tokenizer

tok = Tokenizer.from_file(sys.argv[1])
for line in open(sys.argv[2]):
    r = json.loads(line)
    parts = [r.get('reasoning') or '', r.get('answer') or '']
    parts += [c.get('name', '') + ' ' + c.get('arguments', '') for c in r.get('tool_calls') or []]
    n = sum(len(tok.encode(p, add_special_tokens=False).ids) for p in parts if p)
    u = r.get('completion_tokens')
    print(json.dumps({'section': r['section'], 'id': r['id'], 'repeat': r.get('repeat'), 'usage': u, 'recount': n,
                      'ratio': (u / n) if u and n else None, 'finish': r.get('finish')}))
