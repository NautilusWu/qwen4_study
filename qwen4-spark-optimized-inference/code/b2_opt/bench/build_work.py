"""Contexts for the B2-opt runs: public VRB items only, each "prompt + B2's own Phase 3 reasoning", cut at a fixed length.
  python3 bench/build_work.py extract      host: private/work_src.json (messages and reasoning text; never printed or published)
  python3 bench/build_work.py tokenize     offline container without GPU: private/work.json (token ids)
Prints ids and counts only."""
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
P4 = Path(__file__).resolve().parents[2] / 'optimized_inference'
# class -> [(item, context tokens)]; the replies are long enough that B2 itself went on for at least 5,000 tokens after the cut
CLASSES = {
    'short': [(f'VRB-P{i}', 4096) for i in ('024', '039', '028', '031', '022', '025', '004', '001')],
    'medium': [(f'VRB-P{i}', 32768) for i in ('006', '019', '003', '040', '033', '018', '035', '002')],
    'long': [(f'VRB-P{i}', 131072) for i in ('021', '034', '037', '038')] + [('VRB-P021', 180000), ('VRB-P038', 180000)]}
ITEMS = sorted({i for v in CLASSES.values() for i, _ in v})


def extract():
    sys.path.insert(0, str(Path(__file__).resolve().parents[4] / 'qwen4-spark-fp8-engines/code/e3_quality'))
    import run_e3
    rows = {r['id']: r for r in run_e3.load_rows() if r['split'] == 'public'}
    assert set(ITEMS) <= set(rows) and all(i.startswith('VRB-P') for i in ITEMS), 'public items only'
    recs = {}
    for f in sorted(P4.glob('private/p3/b2_Q*/requests.jsonl')):
        for line in open(f):
            r = json.loads(line)
            if r['id'] in ITEMS and r['section'] == 'vrb' and not r.get('error'):
                recs[r['id']] = r
    out = {i: {'messages': rows[i]['messages'], 'reasoning': recs[i]['reasoning'], 'prompt_tokens': recs[i]['prompt_tokens'],
               'completion_tokens': recs[i]['completion_tokens']} for i in ITEMS}
    (ROOT / 'private/work_src.json').write_text(json.dumps(out, ensure_ascii=False))
    print(len(out), 'public items')


def tokenize():
    r = subprocess.run(['docker', 'run', '--rm', '--network=none', '-u', '1000:1000', '-e', 'HOME=/tmp', '-e', 'TIKTOKEN_CACHE_DIR=', '-v', f'{ROOT}:/w',
                        '-v', str(Path(__file__).resolve().parents[2] / 'speed_research/b2_profile') + ':/prof:ro', '-v', __import__('os').environ['HF_DIR'] + '/extra:/hf:ro',
                        '--entrypoint', 'python3', 'ngc-vllm:26.09-pinned', '/w/bench/build_work.py', 'inside'], capture_output=True, text=True)
    print(r.stdout, r.stderr[-800:] if r.returncode else '')


def inside():
    import tiktoken
    from tiktoken.load import load_tiktoken_bpe
    sys.path.insert(0, '/prof')
    from build_ctx import PAT
    snap = Path('/hf/hub/models--Qwen--Qwen4-35B-A3B-FP8/snapshots/96ea0a8503cae69ab63ba4710bce595e50d2998e')
    enc = tiktoken.Encoding(name='qwen4', pat_str=PAT, mergeable_ranks=load_tiktoken_bpe(str(snap / 'tiktoken.model')), special_tokens={})
    src = json.loads(Path('/w/private/work_src.json').read_text())
    need = {i: max(n for v in CLASSES.values() for j, n in v if j == i) for i in ITEMS}
    out = {}
    for i, v in src.items():
        ids = enc.encode_ordinary(v['reasoning'])
        room = v['prompt_tokens'] + len(ids) - need[i]
        out[i] = {'messages': v['messages'], 'prompt_tokens': v['prompt_tokens'], 'ids': ids[:need[i] + 8192]}
        print(i, 'reasoning tokens', len(ids), 'cut at', need[i], 'left after the cut', room)
        assert room >= 5000, i
    Path('/w/private/work.json').write_text(json.dumps(out))


if __name__ == '__main__':
    {'extract': extract, 'tokenize': tokenize, 'inside': inside}[sys.argv[1]]()
