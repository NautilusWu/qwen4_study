"""Addendum A3 (see ADDENDUM.md): server configs for Qwen4-35B-A3B-FP8 in the Spark baseline. Run once; the JSON files
are locked.

Level 1: the baseline's unified vLLM nightly (vllm-openai:nightly-20261210 = vLLM main a7969e711, which contains #71659
Qwen4 MoE and the 2026-12-08 recipe #72610; the same image as 27B and Inkling) with Part 1's serve flags: fp8 KV cache
(user, 2026-12-14: NVFP4 KV is a later, separate experiment), --attention-config.indexer_kv_dtype fp8, MTP 3 with
index_share_for_mtp_iteration, qwen4 tool and reasoning parsers, prefix caching, --disable-flashinfer-autotune,
--gpu-memory-utilization 0.75, VLLM_USE_RUST_FRONTEND=1. Three changes from Part 1: --max-model-len 262144 (user),
--max-num-seqs 32 (main plan) and --language-model-only (this host's driver is R580; the recipe says the vision encoder
needs R595+ and #72610 ran DGX Spark with text only). Asserted below.
Fallbacks as for 27B and Inkling in the main plan, on the same image: 2m (--gpu-memory-utilization 0.7) and 2e (level 1
+ --enforce-eager). No fallback to the qwen4 image (user, 2026-12-14).
Container options, local paths, port and served name follow make_configs.py (copied: importing it would rewrite the
locked configs). No --privileged.
"""
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
OUT = HERE.parent / 'configs'
NIGHTLY = 'vllm-openai:nightly-20261210'
CACHE = '${SB_CACHE_DIR}'
PORT = 8120
PART1_CFG = HERE.parents[2] / 'qwen4-spark-fp8-engines' / 'code' / 'harness' / 'configs' / 'q4fp8_vllm_mtp3.json'
Q4_PATH = '/hf/extra/hub/models--Qwen--Qwen4-35B-A3B-FP8/snapshots/7e689cc8aa1658cac9c3186dacd502852f312385'
Q4_CKPT = {'target': 'Qwen/Qwen4-35B-A3B-FP8@7e689cc8aa1658cac9c3186dacd502852f312385'}
SERVED = 'Qwen4-35B-A3B-FP8'
SAMPLING = {'temperature': 1.0, 'top_p': 0.95, 'top_k': 20, 'min_p': 0.0, 'presence_penalty': 0.0,
            'repetition_penalty': 1.0}   # model card, thinking mode (same values as the Qwen3.8 configs)
EXTRA = {'chat_template_kwargs': {'reasoning_effort': 'xhigh'}}   # the model card's way to pass the effort
MARKER = 'Reasoning effort is set to xhigh'   # system line written by encoding_qwen4.py and vLLM's Rust renderer
SPEC = json.dumps({'method': 'mtp', 'num_speculative_tokens': 3, 'index_share_for_mtp_iteration': True},
                  separators=(',', ':'))


def docker_args(model_key, env):   # = make_configs.docker_args
    a = ['--gpus', 'all', '--ipc', 'host', '--network', 'host', '--cpuset-cpus', '5-9,15-19', '--shm-size', '16g',
         '--ulimit', 'memlock=-1', '--ulimit', 'stack=67108864',
         '-e', 'HF_HUB_OFFLINE=1', '-e', 'TRANSFORMERS_OFFLINE=1', '-e', 'VLLM_ENGINE_READY_TIMEOUT_S=1800',
         '-v', '${HF_DIR}:/hf:ro',
         '-v', f'{CACHE}/{model_key}/vllm:/root/.cache/vllm',
         '-v', f'{CACHE}/{model_key}/flashinfer:/root/.cache/flashinfer',
         '-v', f'{CACHE}/{model_key}/triton:/root/.triton',
         '-v', f'{CACHE}/{model_key}/b12x:/root/.cache/b12x']
    for k, v in env:
        a += ['-e', f'{k}={v}']
    return a


def common():   # = make_configs.common
    return ['--served-model-name', SERVED, '--host', '127.0.0.1', '--port', str(PORT)]


FLAGS = ['--trust-remote-code', '--enable-prefix-caching', '--tensor-parallel-size', '1',
         '--max-model-len', '262144', '--disable-flashinfer-autotune',
         '--kv-cache-dtype', 'fp8', '--attention-config.indexer_kv_dtype', 'fp8',
         '--enable-auto-tool-choice', '--tool-call-parser', 'qwen4', '--reasoning-parser', 'qwen4',
         '--speculative-config', SPEC, '--max-num-seqs', '32', '--language-model-only']


def cfg(name, cmd, note):
    return {'name': name, 'engine': f'vLLM ({NIGHTLY})', 'note': note, 'model': SERVED, 'port': PORT,
            'container': 'sb-server', 'image': NIGHTLY, 'checkpoint': Q4_CKPT,
            'docker_args': docker_args('q4', [('VLLM_USE_RUST_FRONTEND', '1')]), 'cmd': cmd, 'ready': 'openai',
            'parallel': 32, 'sampling': SAMPLING, 'request_extra': EXTRA, 'template_marker': MARKER,
            'metrics_path': '/metrics'}


def as_pairs(cmd):
    """Serve flags of a cmd list as a sorted list of (flag, value) without the model path, host, port and name."""
    out, i = [], 1
    while i < len(cmd):
        f = cmd[i]
        v = cmd[i + 1] if i + 1 < len(cmd) and not cmd[i + 1].startswith('--') else None
        out.append((f, json.loads(v) if f == '--speculative-config' else v))
        i += 2 if v is not None else 1
    return sorted((f, json.dumps(v, sort_keys=True)) for f, v in out
                  if f not in ('--served-model-name', '--host', '--port'))


def envs(c):
    d = c['docker_args']
    return sorted(d[i + 1] for i, x in enumerate(d) if x == '-e')


NOTE = ('A3: Part 1\'s serve flags (fp8 KV cache; user 2026-12-14) on the baseline\'s vLLM nightly (vLLM main '
        'a7969e711, contains Qwen4 support and the 2026-12-08 recipe); gpu-memory-utilization 0.75 (recipe value for '
        'DGX Spark); + --language-model-only (driver R580 < R595 needed by the vision encoder); --max-model-len 262144 '
        '(user), --max-num-seqs 32 (main plan); effort xhigh via chat_template_kwargs (user); sampling = model card '
        'thinking mode.')

l1_cmd = [Q4_PATH, *common(), *FLAGS, '--gpu-memory-utilization', '0.75']
l1 = cfg('q4_fp8_nightly_l1', l1_cmd, NOTE)
l2m = cfg('q4_fp8_nightly_l2m', [Q4_PATH, *common(), *FLAGS, '--gpu-memory-utilization', '0.7'],
          NOTE + ' Fallback 2m (main plan): --gpu-memory-utilization 0.7.')
l2e = cfg('q4_fp8_nightly_l2e', l1_cmd + ['--enforce-eager'], NOTE + ' Fallback 2e (main plan): --enforce-eager.')

# level 1 = Part 1's flags except the window, --max-num-seqs and --language-model-only; same checkpoint, served name
# and container environment as Part 1; same image as the baseline's 27B and Inkling
p1 = json.loads(PART1_CFG.read_text())
want = sorted(set(as_pairs(p1['cmd'])) - {('--max-model-len', json.dumps('163840'))}
              | {('--max-model-len', json.dumps('262144')), ('--max-num-seqs', json.dumps('32')),
                 ('--language-model-only', json.dumps(None))})
assert as_pairs(l1_cmd) == want, (as_pairs(l1_cmd), want)
assert ('--kv-cache-dtype', json.dumps('fp8')) in as_pairs(l1_cmd)
assert p1['checkpoint'] == Q4_CKPT and p1['model'] == SERVED and envs(p1) == envs(l1), (envs(p1), envs(l1))
for other in ('q27_bf16_vllm_l1', 'inkling_vllm_l1'):
    assert json.loads((OUT / f'{other}.json').read_text())['image'] == NIGHTLY
# the fallbacks change one thing each, as in the main plan
assert set(as_pairs(l2m['cmd'])) ^ set(as_pairs(l1_cmd)) == {('--gpu-memory-utilization', json.dumps('0.75')),
                                                             ('--gpu-memory-utilization', json.dumps('0.7'))}
assert set(as_pairs(l2e['cmd'])) ^ set(as_pairs(l1_cmd)) == {('--enforce-eager', json.dumps(None))}
for c in (l1, l2m, l2e):
    assert '--privileged' not in c['docker_args'] and not any('unconfined' in x for x in c['docker_args'])
    OUT.mkdir(exist_ok=True)
    (OUT / f'{c["name"]}.json').write_text(json.dumps(c, indent=1) + '\n')
    print(c['name'])
