"""../../hook with another write(): keeps the engine's final hidden state (BF16) of every position where </think> gets at least 0.1% under the checkpoint's BF16
output head (fp32 sums), as /hook/run/<tag>.end.pt, plus the token ids read. Nothing the engine computes is changed. Public texts only."""
import math
exec(compile(open('/hook_orig/sitecustomize.py').read(), '/hook_orig/sitecustomize.py', 'exec'), globals())
END = 248069


def write(c, ids, positions, hidden, n):
    import numpy as np
    import torch
    if c['tag'] != C['tag']:
        close()
        C.update(tag=c['tag'], n=c['n'], ids=np.lib.format.open_memmap(f'{RUN}/{c["tag"]}.ids.npy', mode='w+', dtype=np.int32, shape=(c['n'],)), pos=[], h=[])
        C['ids'][:] = -1
    pos = (positions[0] if positions.ndim == 2 else positions)[:n].cpu().numpy()
    m = int((pos < C['n']).sum())
    if m == 0 or not (np.diff(pos[:m]) == 1).all():
        return
    if 'head' not in C:
        C['head'] = head(hidden.device)
    a0 = int(pos[0])
    for s in range(0, m, 1024):
        x = hidden[s:min(m, s + 1024)]
        z = x.float() @ C['head'].T
        k = (z[:, END] - z.logsumexp(-1) > math.log(1e-3)).nonzero()[:, 0]
        if len(k):
            C['pos'].append((k + a0 + s).cpu()); C['h'].append(x[k].cpu())
    if a0 + m == C['n']:
        f = f'{RUN}/{C["tag"]}.end.pt'
        torch.save({'pos': torch.cat(C['pos']) if C['pos'] else torch.zeros(0), 'h': torch.cat(C['h']) if C['h'] else torch.zeros(0, x.shape[1])}, f)
        os.chown(f, 1000, 1000)
    C['ids'][a0:a0 + m] = ids[:m].int().cpu().numpy()
    if a0 + m == C['n']:
        close()
