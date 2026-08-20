"""Empirical memory probe.

The v1 launcher guessed at batch sizes and capped GPU memory by fraction. Both
were wrong (RUNBOOK sec.1). This measures the two numbers that actually matter:

  1. the node-count distribution of the scene corpus -- because a "batch of 64
     scenes" is NOT a fixed amount of work; scene density varies several-fold,
     so a scene-count batch size has an unbounded memory tail;
  2. peak allocated bytes per node for the heaviest model config, measured by
     running real forward+backward passes at increasing node budgets.

Output: bytes/node slope -> the node budget that fits a given VRAM ceiling.
"""
import argparse, json, time
import numpy as np
import torch

import train_v2 as T


def corpus_stats(blob):
    n = np.array([s['x'].size(0) for s in blob['scenes']])
    e = np.array([s['edge_index'].size(1) for s in blob['scenes']])
    print('[corpus] scenes            =', len(n))
    print('[corpus] nodes/scene       : min=%d  p50=%d  p90=%d  p99=%d  max=%d'
          % (n.min(), np.percentile(n, 50), np.percentile(n, 90),
             np.percentile(n, 99), n.max()))
    print('[corpus] edges/scene       : p50=%d  p99=%d  max=%d'
          % (np.percentile(e, 50), np.percentile(e, 99), e.max()))
    print('[corpus] nodes in 64 random scenes: p50=%d  max-possible=%d'
          % (64 * np.percentile(n, 50), 64 * n.max()))
    return n, e


def probe(device, budgets):
    """Peak allocated bytes for a fwd+bwd of the heaviest config at N nodes."""
    rows = []
    for nb in budgets:
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        # heaviest catalogue cell: attn encoder + gatv2 + clifford + K=6
        model = T.Net('attn', 'gatv2', True, 6, False).to(device)
        opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
        # worst-case topology: every node has MAX_NEIGHBORS=8 edges
        x = torch.randn(nb, T.HIST * T.NODE_IN, device=device)
        ei = torch.randint(0, nb, (2, nb * 8), device=device)
        ea = torch.randn(nb * 8, T.EDGE_IN, device=device)
        y = torch.randn(nb, T.FUT * 2, device=device)
        mask = torch.ones(nb, dtype=torch.bool, device=device)
        d = type('D', (), dict(x=x, edge_index=ei, edge_attr=ea, y=y, mask=mask))()
        try:
            for _ in range(2):
                opt.zero_grad(set_to_none=True)
                pred, logits = model(d)
                loss = T.loss_fn(pred, logits, y, mask)
                loss.backward()
                opt.step()
            peak = torch.cuda.max_memory_allocated()
            resv = torch.cuda.max_memory_reserved()
            rows.append((nb, peak, resv))
            print(f'[probe] nodes={nb:7d}  peak_alloc={peak/2**30:6.3f} GiB  '
                  f'peak_reserved={resv/2**30:6.3f} GiB  '
                  f'bytes/node={peak/nb:,.0f}', flush=True)
        except torch.OutOfMemoryError:
            print(f'[probe] nodes={nb:7d}  OOM', flush=True)
            break
        finally:
            del model, opt, x, ei, ea, y, d
            torch.cuda.empty_cache()
    return rows


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--data', default='scenes_r50.pt')
    ap.add_argument('--out', default='probe_mem.json')
    a = ap.parse_args()

    dev = torch.device('cuda')
    print('[probe] device =', torch.cuda.get_device_name(0))
    total = torch.cuda.get_device_properties(0).total_memory
    print(f'[probe] total VRAM = {total/2**30:.2f} GiB', flush=True)

    t0 = time.time()
    blob = torch.load(a.data, weights_only=False)
    print(f'[probe] loaded corpus in {time.time()-t0:.1f}s', flush=True)
    n, e = corpus_stats(blob)
    del blob

    rows = probe(dev, [2000, 4000, 8000, 16000, 32000, 64000, 128000])
    if len(rows) >= 2:
        # linear fit peak = a*nodes + b
        xs = np.array([r[0] for r in rows], float)
        ys = np.array([r[1] for r in rows], float)
        slope, intercept = np.polyfit(xs, ys, 1)
        print(f'\n[fit] peak_alloc = {slope:,.0f} B/node + {intercept/2**20:,.0f} MiB')
        for ceil_gib in (4, 6, 8, 12):
            budget = (ceil_gib * 2**30 - intercept) / slope
            print(f'[fit] node budget for {ceil_gib:2d} GiB ceiling: {budget:,.0f} nodes')
        json.dump(dict(slope=slope, intercept=intercept,
                       nodes_p50=float(np.percentile(n, 50)),
                       nodes_max=int(n.max()), rows=rows),
                  open(a.out, 'w'), indent=2)
        print('[probe] ->', a.out)
