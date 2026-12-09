"""Write the P1-E2 server configs (e2_speed/configs/*.json) from the E1-day0 level-1 configs.

  python3 make_configs.py

Only the E2a knobs differ from the day-0 recipe configs (harness/configs/q4fp8_vllm_nomtp.json, q4fp8_sglang_nomtp.json):
  vLLM:   MTP off, 1-5 draft tokens ({"method":"mtp","num_speculative_tokens":k,"index_share_for_mtp_iteration":true});
          each also without --disable-flashinfer-autotune (suffix _at).
  SGLang: NEXTN off, 1-5 steps (topk 1, draft tokens = steps + 1); DFlash2 (cookbook, DGX Spark FP8 cell).
`parallel` is 4 so that run blocks can include S4 (it is read only by the client; no server flag changes).
The reference configs are copied unchanged from harness/configs.
"""
import json
import shutil
from pathlib import Path

HERE = Path(__file__).resolve().parent
HC = Path(__file__).resolve().parent.parent / 'harness' / 'configs'
OUT = HERE / 'configs'
DFLASH2 = '/hf/hub/models--RadixArk--Qwen4-35B-A3B-Dflash2/snapshots/cb9d9b21871526620506c9a6fb4d3f5ffff1bdc7'
NOTE = ('P1-E2 (day-0 image, digest-locked). Derived by e2_speed/make_configs.py from the E1-day0 level-1 config {base}; '
        'only this knob differs: {knob}.')


def base(name):
    return json.loads((HC / f'{name}.json').read_text())


def write(cfg):
    OUT.mkdir(exist_ok=True)
    (OUT / f'{cfg["name"]}.json').write_text(json.dumps(cfg, indent=1) + '\n')


def vllm():
    for k in range(0, 6):
        for at in (False, True):
            c = base('q4fp8_vllm_nomtp')
            c['name'] = f'e2_vllm_{"off" if k == 0 else f"mtp{k}"}{"_at" if at else ""}'
            if k:
                c['cmd'] += ['--speculative-config', json.dumps(
                    {'method': 'mtp', 'num_speculative_tokens': k, 'index_share_for_mtp_iteration': True},
                    separators=(',', ':'))]
            if at:
                c['cmd'].remove('--disable-flashinfer-autotune')
            knob = (f'MTP {k} draft tokens' if k else 'MTP off') + ('; flashinfer autotune on' if at else '')
            c['note'] = NOTE.format(base='q4fp8_vllm_nomtp', knob=knob)
            c['parallel'] = 4
            c['proposals'] = k
            write(c)


def sglang():
    for k in range(0, 6):
        c = base('q4fp8_sglang_nomtp')
        c['name'] = f'e2_sglang_{"off" if k == 0 else f"nextn{k}"}'
        if k:
            c['cmd'] += ['--speculative-algorithm', 'NEXTN', '--speculative-num-steps', str(k),
                         '--speculative-eagle-topk', '1', '--speculative-num-draft-tokens', str(k + 1)]
        c['note'] = NOTE.format(base='q4fp8_sglang_nomtp', knob=f'NEXTN {k} steps' if k else 'speculative decoding off')
        c['parallel'] = 4
        c['proposals'] = k
        write(c)
    c = base('q4fp8_sglang_nomtp')
    c['name'] = 'e2_sglang_dflash2'
    i = c['cmd'].index('--mem-fraction-static')
    assert c['cmd'][i + 1] == '0.60'
    c['cmd'][i + 1] = '0.65'
    c['cmd'] += ['--speculative-algorithm', 'DFLASH', '--speculative-draft-model-path', DFLASH2,
                 '--speculative-dflash-block-size', '8', '--speculative-draft-kv-cache-dtype', 'bf16',
                 '--speculative-use-block-verification']
    c['checkpoint']['drafter'] = 'RadixArk/Qwen4-35B-A3B-Dflash2@cb9d9b21871526620506c9a6fb4d3f5ffff1bdc7'
    c['note'] = NOTE.format(base='q4fp8_sglang_nomtp', knob='DFlash2 drafter (block 8, draft KV bf16, block verification) '
                            'with --mem-fraction-static 0.65, as in the cookbook DGX Spark FP8 DFlash2 cell')
    c['parallel'] = 4
    c['proposals'] = 7
    write(c)


def refs():
    for n in ('ref_q27_tf060_p1', 'ref_q27_tf060_p4'):
        shutil.copyfile(HC / f'{n}.json', OUT / f'{n}.json')


if __name__ == '__main__':
    vllm()
    sglang()
    refs()
    print('\n'.join(sorted(p.name for p in OUT.glob('*.json'))))
