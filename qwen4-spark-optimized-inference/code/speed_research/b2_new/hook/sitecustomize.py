"""Distribution hook (PYTHONPATH=/hook, KD_CAP=vllm|b2). While /hook/run/cmd.json says {"on": true, "tag": t, "n": n}, every row of a single request's prompt is
written to /hook/run/<t>.*.npy: the 64 best target tokens with their logits (fp32) and the log-sum-exp over the vocabulary, from the engine's final hidden state
and the checkpoint's BF16 output head in fp32; and the token ids read (written last). Nothing the engine computes is changed. private/ only.
  vllm  the stock engine with Qwen's FP8 checkpoint: read at the target model's forward (started with --enforce-eager, no speculation)
  b2    B2, B2-opt and the author's new version: read at the DFlash2 speculator, as in ../drafter_ft/hook"""
import importlib.abc
import importlib.util
import json
import os
import sys

RUN, C, KIND, K = '/hook/run', {'tag': None}, os.environ.get('KD_CAP'), 64


def cmd():
    try:
        return json.load(open(f'{RUN}/cmd.json'))
    except (OSError, ValueError):
        return {}


def close():
    for k in ('top', 'val', 'lse', 'ids'):
        if k in C:
            C.pop(k).flush()
            os.chown(f'{RUN}/{C["tag"]}.{k}.npy', 1000, 1000)


def head(dev):
    from pathlib import Path
    from safetensors import safe_open
    d = Path(os.environ['KD_CKPT'])
    with safe_open(str(d / json.loads((d / 'model.safetensors.index.json').read_text())['weight_map']['lm_head.weight']), 'pt') as f:
        return f.get_tensor('lm_head.weight').to(dev).float()


def write(c, ids, positions, hidden, n):
    import numpy as np
    import torch
    if c['tag'] != C['tag']:
        close()
        C.update(tag=c['tag'], n=c['n'])
        mk = lambda k, dt, *s: np.lib.format.open_memmap(f'{RUN}/{c["tag"]}.{k}.npy', mode='w+', dtype=dt, shape=(c['n'], *s))
        C.update(top=mk('top', np.int32, K), val=mk('val', np.float32, K), lse=mk('lse', np.float32), ids=mk('ids', np.int32))
        C['ids'][:] = -1
    pos = (positions[0] if positions.ndim == 2 else positions)[:n].cpu().numpy()
    m = int((pos < C['n']).sum())
    if m == 0 or not (np.diff(pos[:m]) == 1).all():
        return
    if 'head' not in C:
        C['head'] = head(hidden.device)
    a0 = int(pos[0])
    for s in range(0, m, 1024):
        z = hidden[s:min(m, s + 1024)].float() @ C['head'].T
        v, i = z.topk(K, dim=-1)
        e = a0 + s + len(v)
        C['top'][a0 + s:e], C['val'][a0 + s:e], C['lse'][a0 + s:e] = i.int().cpu().numpy(), v.cpu().numpy(), z.logsumexp(-1).cpu().numpy()
    C['ids'][a0:a0 + m] = ids[:m].int().cpu().numpy()
    if a0 + m == C['n']:
        close()


def p_vllm(mod):
    import torch
    cls = mod.Qwen4ExpModel
    orig = cls.forward

    @torch.inference_mode()
    def forward(self, input_ids, positions, *a, **kw):
        out = orig(self, input_ids, positions, *a, **kw)
        c = cmd()
        if c.get('on') and input_ids is not None and input_ids.shape[0] > 1:
            h = out[0] if isinstance(out, tuple) else out
            write(c, input_ids, positions, h, input_ids.shape[0])
        return out
    cls.forward = forward


def p_b2(mod):
    import torch
    cls = mod.DFlash2Speculator
    orig = cls.propose

    @torch.inference_mode()
    def propose(self, input_batch, attn_metadata, slot_mappings, last_hidden_states, *a, **kw):
        out = orig(self, input_batch, attn_metadata, slot_mappings, last_hidden_states, *a, **kw)
        if kw.get('dummy_run') or input_batch.num_reqs != 1:
            return out
        c = cmd()
        if c.get('on'):
            write(c, input_batch.input_ids, input_batch.positions, last_hidden_states, input_batch.num_tokens)
        return out
    cls.propose = propose


PATCH = {'vllm': {'vllm.models.qwen4_exp.nvidia.model': p_vllm}, 'b2': {'vllm.v1.worker.gpu.spec_decode.dflash2.speculator': p_b2}}.get(KIND, {})


class Finder(importlib.abc.MetaPathFinder):
    busy = set()

    def find_spec(self, name, path=None, target=None):
        if name not in PATCH or name in self.busy:
            return None
        self.busy.add(name)
        try:
            spec = importlib.util.find_spec(name)
        finally:
            self.busy.discard(name)
        orig = spec.loader.exec_module

        def exec_module(module):
            orig(module)
            PATCH[name](module)
            sys.stderr.write(f'KD-CAP patched {name} in pid {os.getpid()}\n')
        spec.loader.exec_module = exec_module
        return spec


if PATCH:
    sys.meta_path.insert(0, Finder())
