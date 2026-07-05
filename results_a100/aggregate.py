"""Aggregate results.json -> mean +/- std tables across seeds, per horizon.
Produces a Markdown report and a machine-readable summary.json."""
import json, argparse
from collections import defaultdict
import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument('--inp', default='results.json')
ap.add_argument('--md', default='RESULTS_TABLE.md')
ap.add_argument('--summary', default='summary.json')
a = ap.parse_args()

runs = json.load(open(a.inp))
horizons = ['1.0', '2.0', '3.0', '4.0', '5.0']

# group by config name -> list of per-seed metric dicts
by_name = defaultdict(list)
meta = {}
for r in runs:
    by_name[r['cfg']['name']].append(r)
    meta[r['cfg']['name']] = r['cfg']

order = ['B0_baseline', 'E1_attn', 'E2_gatv2', 'E3_clifford', 'E4_integrate', 'E5_multimodal']
order = [n for n in order if n in by_name] + [n for n in by_name if n not in order]

def agg(runs, h, key):
    vals = [rr['metrics'][h][key] for rr in runs]
    return np.mean(vals), np.std(vals)

summary = {}
lines = []
lines.append('# NGSIM US-101 — Clifford-Aware Social GNN: Ablation Results\n')
lines.append(f'Multi-seed ({len(next(iter(by_name.values())))} seeds) mean ± std. '
             'K=1 configs report ADE/FDE; K>1 reports minADE_K / minFDE_K.\n')

# ADE table
lines.append('## ADE (m) — cumulative average displacement error\n')
hdr = '| Config | params | ' + ' | '.join(f'{h}s' for h in horizons) + ' |'
lines.append(hdr)
lines.append('|' + '---|' * (len(horizons) + 2))
for n in order:
    rs = by_name[n]
    K = meta[n].get('K', 1)
    tag = f'{n} (K={K})' if K > 1 else n
    cells = []
    srec = {}
    for h in horizons:
        m, s = agg(rs, h, 'ade')
        cells.append(f'{m:.3f}±{s:.3f}')
        srec[h] = dict(ade_mean=round(m, 4), ade_std=round(s, 4))
    lines.append(f"| {tag} | {rs[0]['nparam']:,} | " + ' | '.join(cells) + ' |')
    summary.setdefault(n, {})['ade'] = srec

# FDE table
lines.append('\n## FDE (m) — final displacement error at horizon\n')
lines.append(hdr)
lines.append('|' + '---|' * (len(horizons) + 2))
for n in order:
    rs = by_name[n]
    K = meta[n].get('K', 1)
    tag = f'{n} (K={K})' if K > 1 else n
    cells = []
    srec = {}
    for h in horizons:
        m, s = agg(rs, h, 'fde')
        cells.append(f'{m:.3f}±{s:.3f}')
        srec[h] = dict(fde_mean=round(m, 4), fde_std=round(s, 4))
    lines.append(f"| {tag} | {rs[0]['nparam']:,} | " + ' | '.join(cells) + ' |')
    summary[n]['fde'] = srec

# improvement vs baseline at 5s
b_ade = np.mean([r['metrics']['5.0']['ade'] for r in by_name['B0_baseline']])
lines.append('\n## Improvement vs B0 baseline @ 5s ADE\n')
lines.append('| Config | ADE@5s | Δ vs baseline |')
lines.append('|---|---|---|')
for n in order:
    m = np.mean([r['metrics']['5.0']['ade'] for r in by_name[n]])
    d = (m - b_ade) / b_ade * 100
    lines.append(f'| {n} | {m:.3f} | {d:+.1f}% |')

open(a.md, 'w').write('\n'.join(lines))
json.dump(summary, open(a.summary, 'w'), indent=2)
print('\n'.join(lines))
print(f'\n[agg] wrote {a.md} and {a.summary}')
