"""Write the server configs of the Spark baseline (see s0/PLAN.md) into configs/. Run once; the JSON files are locked.

Official checkpoint + official serving settings per model, one vLLM build for all (vLLM nightly 2026-12-10, arm64
sha256:88e0b17b..., tagged locally vllm-openai:nightly-20261210). The same three changes for every model:
  --gpu-memory-utilization 0.8 (vLLM's default 0.9 would leave less than the 12 GiB memory guard on the Spark;
    NVIDIA's own Spark command for Flash Next uses 0.8), --max-num-seqs 32 (room for the concurrency scan of stage 0),
  --max-model-len 262144 (the Qwen models' native window; Inkling's official recipe caps DGX Spark at 262,144).
Local paths, host/port and served names are ours. No --privileged, no seccomp/apparmor changes.
Fallback levels (pre-registered, see the plan): 27B and Inkling 2m (gpu-memory-utilization 0.7) or 2e (--enforce-eager);
Flash Next 2 (the community container eugr/spark-vllm-b12x:latest named on NVIDIA's model card, same flags) and
3 (that container with NVIDIA's command exactly, --max-num-seqs 8).
"""
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
OUT = HERE / 'configs'
NIGHTLY = 'vllm-openai:nightly-20261210'
EUGR = 'eugr/spark-vllm-b12x:latest'
CACHE = '${SB_CACHE_DIR}'
PORT = 8120

QWEN_SAMPLING = {'temperature': 1.0, 'top_p': 0.95, 'top_k': 20, 'min_p': 0.0, 'presence_penalty': 0.0,
                 'repetition_penalty': 1.0}   # model cards, thinking mode
QWEN_EXTRA = {'chat_template_kwargs': {'enable_thinking': True, 'reasoning_effort': 'xhigh'}}


def docker_args(model_key, env, entrypoint=None):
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
    if entrypoint:
        a += ['--entrypoint', entrypoint]
    return a


def common(served):
    return ['--served-model-name', served, '--host', '127.0.0.1', '--port', str(PORT)]


def write(cfg):
    OUT.mkdir(exist_ok=True)
    (OUT / f'{cfg["name"]}.json').write_text(json.dumps(cfg, indent=1) + '\n')


def base(name, model, image, ckpt, args, cmd, sampling, extra, marker, note):
    return {'name': name, 'engine': f'vLLM ({image})', 'note': note, 'model': model, 'port': PORT,
            'container': 'sb-server', 'image': image, 'checkpoint': ckpt, 'docker_args': args, 'cmd': cmd,
            'ready': 'openai', 'parallel': 32, 'sampling': sampling, 'request_extra': extra,
            'template_marker': marker, 'metrics_path': '/metrics'}


# --- Qwen3.8-27B, official BF16 -------------------------------------------------------------------------------
Q27_PATH = '/hf/hub/models--Qwen--Qwen3.8-27B/snapshots/1d4bf0f2ff6012fd82039f2fa52739d0dd7c60c0'
q27_flags = ['--tensor-parallel-size', '1', '--enable-auto-tool-choice', '--tool-call-parser', 'qwen3_coder',
             '--reasoning-parser', 'qwen3', '--mm-encoder-tp-mode', 'data',
             '--speculative-config', json.dumps({'method': 'mtp', 'num_speculative_tokens': 3}),
             '--max-model-len', '262144', '--max-num-seqs', '32']
for lvl, extra_flags, gmu in (('1', [], '0.8'), ('2m', [], '0.7'), ('2e', ['--enforce-eager'], '0.8')):
    write(base(f'q27_bf16_vllm_l{lvl}', 'Qwen3.8-27B', NIGHTLY,
               {'target': 'Qwen/Qwen3.8-27B@1d4bf0f2ff6012fd82039f2fa52739d0dd7c60c0'},
               docker_args('q27', [('VLLM_USE_RUST_FRONTEND', '1')]),
               [Q27_PATH, *common('Qwen3.8-27B'), *q27_flags, '--gpu-memory-utilization', gmu, *extra_flags],
               QWEN_SAMPLING, QWEN_EXTRA, 'Reasoning effort is set to xhigh',
               'vLLM recipe Qwen/Qwen3.8-27B (BF16 TP1 serve block + the recipe\'s MTP line, 3 tokens); sampling = '
               'model card thinking mode; reasoning_effort xhigh (template default).'))

# --- Inkling 2 Mini, official checkpoint ---------------------------------------------------------------------
INK_PATH = '/hf/extra/thinkingmachines/Inkling-2-Mini-fcd43a42'
ink_flags = ['--tensor-parallel-size', '1', '--reasoning-parser', 'inkling',
             '--speculative-config', json.dumps({'method': 'dspark', 'num_speculative_tokens': 7,
                                                 'draft_sample_method': 'probabilistic'}),
             '--max-model-len', '262144', '--max-num-seqs', '32']
for lvl, extra_flags, gmu in (('1', [], '0.8'), ('2m', [], '0.7'), ('2e', ['--enforce-eager'], '0.8')):
    write(base(f'inkling_vllm_l{lvl}', 'Inkling-2-Mini', NIGHTLY,
               {'target': 'thinkingmachines/Inkling-2-Mini@fcd43a4241eb71e9f56f5f4d4bb125438cc613d9'},
               docker_args('inkling', []),
               [INK_PATH, *common('Inkling-2-Mini'), *ink_flags, '--gpu-memory-utilization', gmu, *extra_flags],
               {'temperature': 1.0}, {'chat_template_kwargs': {'reasoning_effort': 0.99}},
               'Thinking effort level: 0.99',
               'vLLM recipe thinkingmachines/Inkling-2-Mini (TP1, inkling reasoning parser, DSpark 7 probabilistic; '
               'DGX Spark capped at 262,144); sampling = generation_config (temperature 1.0 only); effort 0.99 = '
               'the template\'s xhigh/max.'))

# --- Qwen3.8-Flash-Next, NVIDIA FP4-Local ------------------------------------------------------------------------
FN_PATH = '/hf/extra/nvidia/Qwen3.8-Flash-Next-FP4-Local-b9ce18a6'
FN_ENV = [('VLLM_PLE_TABLE_MEMORY', 'disk'), ('B12X_DISK_BACKEND', 'io_uring'), ('CUTE_DSL_ARCH', 'sm_121a'),
          ('SAFETENSORS_FAST_GPU', '1'), ('VLLM_WORKER_MULTIPROC_METHOD', 'spawn'), ('VLLM_SSM_CONV_STATE_LAYOUT', 'DS'),
          ('VLLM_USE_AOT_COMPILE', '1'), ('VLLM_USE_MEGA_AOT_ARTIFACT', '1'), ('VLLM_USE_V2_MODEL_RUNNER', '1'),
          ('B12X_POLICY_MODE', 'auto'), ('VLLM_MXFP8_LM_HEAD', '1'), ('VLLM_B12X_MOE_FP4_LAYER_MAX_INPUT_SCALE', 'w13'),
          ('VLLM_B12X_MOE_FP4_FORCE_A16', '1'), ('B12X_W4A16_A4_PREFILL', '1')]


def fn_flags(seqs):
    return ['--tensor-parallel-size', '1', '--pipeline-parallel-size', '1', '--mamba-cache-mode', 'align',
            '--enable-prefix-caching', '--enable-chunked-prefill', '--dtype', 'bfloat16', '--kv-cache-dtype', 'fp8',
            '--quantization', 'modelopt_mixed', '--block-size', '16', '--load-format', 'b12x',
            '--max-model-len', '262144', '--max-num-seqs', str(seqs), '--max-num-batched-tokens', '4096',
            '--speculative-config', json.dumps({'method': 'mtp', 'num_speculative_tokens': 4}),
            '--gdn-decode-kernel', 'b12x', '--linear-backend', 'b12x', '--moe-backend', 'b12x',
            '--no-enable-flashinfer-autotune', '--mm-encoder-tp-mode', 'data', '--reasoning-parser', 'qwen3',
            '--tool-call-parser', 'qwen3_xml', '--enable-auto-tool-choice',
            '--compilation-config', json.dumps({'pass_config': {'fuse_act_quant': True}}),
            '--gpu-memory-utilization', '0.8']


FN_NOTE = ('NVIDIA model card nvidia/Qwen3.8-Flash-Next-FP4-Local, DGX Spark section: every env var and flag as given, '
           'except host/port/served name, local path, offline mode, no HF token, no --security-opt '
           'seccomp/apparmor=unconfined (not used: our rule against weakening container security)')
fn_ck = {'target': 'nvidia/Qwen3.8-Flash-Next-FP4-Local@b9ce18a6887e18c089fdea8509a33e63429a3300'}
write(base('fn_fp4l_vllm_l1', 'Qwen3.8-Flash-Next', NIGHTLY, fn_ck, docker_args('fn', FN_ENV),
           [FN_PATH, *common('Qwen3.8-Flash-Next'), *fn_flags(32)], QWEN_SAMPLING, QWEN_EXTRA,
           'Reasoning effort is set to xhigh', FN_NOTE + '; on the unified vLLM nightly image; --max-num-seqs 32.'))
write(base('fn_fp4l_b12x_l2', 'Qwen3.8-Flash-Next', EUGR, fn_ck, docker_args('fn', FN_ENV, entrypoint='vllm'),
           ['serve', FN_PATH, *common('Qwen3.8-Flash-Next'), *fn_flags(32)], QWEN_SAMPLING, QWEN_EXTRA,
           'Reasoning effort is set to xhigh', FN_NOTE + '; community container named on the card; --max-num-seqs 32.'))
c3 = base('fn_fp4l_b12x_l3', 'Qwen3.8-Flash-Next', EUGR, fn_ck, docker_args('fn', FN_ENV, entrypoint='vllm'),
          ['serve', FN_PATH, *common('Qwen3.8-Flash-Next'), *fn_flags(8)], QWEN_SAMPLING, QWEN_EXTRA,
          'Reasoning effort is set to xhigh', FN_NOTE + '; community container; --max-num-seqs 8 as on the card.')
c3['parallel'] = 8
write(c3)
print('\n'.join(sorted(p.name for p in OUT.glob('*.json'))))
