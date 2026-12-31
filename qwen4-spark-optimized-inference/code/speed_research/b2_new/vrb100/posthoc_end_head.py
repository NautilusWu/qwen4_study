"""Added after seeing the results (report only): do the output heads offer </think> as often as they should? Rows of posthoc_end_rows.py: every position of the 14 public
texts where the new version's own hidden state gives </think> at least 0.1%. Reference: the checkpoint's BF16 head summed in fp32. Heads as in ../head_check.py.
Sampled probability: temperature 1, top-k 20, top-p 0.95. Prints counts and numbers only."""
import json
from pathlib import Path

import torch
from safetensors import safe_open
from vllm import campaign_w8_gemv as w8
from vllm import vp_weights as V

END, CK = 248069, Path('/models/Qwen4-35B-A3B-NVFP4')
idx = json.loads((CK / 'model.safetensors.index.json').read_text())['weight_map']
key = next(k for k in idx if k.endswith('lm_head.weight'))
with safe_open(str(CK / idx[key]), 'pt') as f:
    W = f.get_tensor(key).cuda()
Wf = W.float()
s = Wf.abs().amax(dim=1).clamp_min(1e-12) / 127.0
q8, s8 = torch.clamp(torch.round(Wf / s[:, None]), -128, 127).to(torch.int8).contiguous(), s.to(torch.bfloat16).float().contiguous()
D = V.Dense()
name = next(n for n, fmt in D.formats.items() if fmt == 'int3')
H = V.HeadMethod(V._layer('int3', V.G, W.shape[0], W.shape[1], D.file.layer(name), W.device), W, D.low_head(W))
assert H.low is not None and (V.TOPK, V.LOW_K) == (256, 512)


def p_end(ids, v):
    """sampled probability of </think>, given (ids, logits) of a head; and whether the head offered it at all"""
    there = (ids == END).any(-1)
    v, o = v.float().sort(dim=-1, descending=True, stable=True)
    ids, p = ids.gather(-1, o)[:, :20], torch.softmax(v[:, :20], -1)
    p = torch.where((p.cumsum(-1) - p) < 0.95, p, torch.zeros_like(p))
    return ((p / p.sum(-1, keepdim=True)) * (ids == END)).sum(-1), there


def full(z):
    v, i = z.float().topk(512, dim=-1)
    return i, v


T, rows = {}, []
with torch.inference_mode():
    for f in sorted(Path('/w/private/kd/end_all').glob('*.end.pt')):
        d = torch.load(f, map_location='cuda')
        X = d['h'].to(torch.bfloat16)
        rows.append(len(X))
        for a in range(0, len(X), 8):                                            # a verification step has at most 8 rows
            x = X[a:a + 8]
            z = x.float() @ Wf.T
            full_p = torch.softmax(z, -1)[:, END]
            got = {'BF16, fp32 sums (reference)': full(z)}
            V.COMPACT.want = True; H.scores(x); got['new, one request (compact)'] = (V.COMPACT.ids.long(), V.COMPACT.vals)
            V.COMPACT.want = False; got['new, other'] = full(H.scores(x))
            got["B2 and B2-opt's INT8"] = full(w8.w8_linear(x, q8, s8))
            got['BF16 as the official engine'] = full(torch.nn.functional.linear(x, W))
            for n, (i, v) in got.items():
                p, there = p_end(i, v)
                T.setdefault(n, []).append(torch.stack([p, there.float(), full_p], 1))
print(f'{sum(rows)} rows from {len(rows)} texts')
R = {n: torch.cat(v) for n, v in T.items()}
ref = R['BF16, fp32 sums (reference)']
out = {'rows': sum(rows)}
for n, r in R.items():
    lost, gap = (~r[:, 1].bool()), (r[:, 0] - ref[:, 0])
    out[n] = {'sum_sampled': float(r[:, 0].sum()), 'not_offered': int(lost.sum()), 'p_not_offered': float(ref[lost, 0].sum()), 'largest_gap': float(gap.abs().max())}
    print(f'{n:32s} sum of sampled probability of ending {r[:, 0].sum():8.3f}   not offered in {int(lost.sum())} rows (their probability {ref[lost, 0].sum():.4f})   '
          f'largest difference in one row {gap.abs().max():.4f}')
g = Path('/w/vrb100/private/p3/combined/posthoc_end_head.json'); g.write_text(json.dumps(out, indent=1)); g.chmod(0o644)
