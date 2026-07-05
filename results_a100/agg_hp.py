"""Aggregate hyperparameter + radius ablations into mean±std sensitivity tables."""
import json, glob, os
from collections import defaultdict
import numpy as np

def load(p):
    return json.load(open(p)) if os.path.exists(p) else []

def stat(runs, h, key):
    v = [r['metrics'][h][key] for r in runs]
    return np.mean(v), np.std(v)

hp = load('results_hp.json')
by = defaultdict(list)
for r in hp:
    by[r['cfg']['name']].append(r)

lines = ['# Hyperparameter Sensitivity (mean ± std over seeds, minADE/minFDE/RMSE @ 5 s)\n']

# layers
lines.append('## GAT depth (heads=4, radius=50 m)\n')
lines.append('| # layers | params | minADE@5s | minFDE@5s | RMSE@5s |')
lines.append('|---|---|---|---|---|')
for name, lab in [('L1_layers1', 1), ('L2_layers2', 2), ('L3_layers3', 3)]:
    if name not in by: continue
    rs = by[name]
    a = stat(rs, '5.0', 'ade'); f = stat(rs, '5.0', 'fde'); rm = stat(rs, '5.0', 'rmse')
    lines.append(f"| {lab} | {rs[0]['nparam']:,} | {a[0]:.3f}±{a[1]:.3f} | "
                 f"{f[0]:.3f}±{f[1]:.3f} | {rm[0]:.3f}±{rm[1]:.3f} |")

# heads
lines.append('\n## Attention heads (3 layers, radius=50 m)\n')
lines.append('| # heads | params | minADE@5s | minFDE@5s | RMSE@5s |')
lines.append('|---|---|---|---|---|')
for name, lab in [('H1_heads1', 1), ('H2_heads2', 2), ('H4_heads4', 4), ('H8_heads8', 8)]:
    if name not in by: continue
    rs = by[name]
    a = stat(rs, '5.0', 'ade'); f = stat(rs, '5.0', 'fde'); rm = stat(rs, '5.0', 'rmse')
    lines.append(f"| {lab} | {rs[0]['nparam']:,} | {a[0]:.3f}±{a[1]:.3f} | "
                 f"{f[0]:.3f}±{f[1]:.3f} | {rm[0]:.3f}±{rm[1]:.3f} |")

# radius
lines.append('\n## Edge distance threshold (3 layers, 4 heads)\n')
lines.append('| radius (m) | avg degree | minADE@5s | minFDE@5s | RMSE@5s |')
lines.append('|---|---|---|---|---|')
deg_map = {20: '~5', 30: '~7', 50: '~8', 75: '~8'}
for R in [20, 30, 50, 75]:
    rs = load(f'results_radius_r{R}.json')
    if not rs: continue
    a = stat(rs, '5.0', 'ade'); f = stat(rs, '5.0', 'fde'); rm = stat(rs, '5.0', 'rmse')
    lines.append(f"| {R} | {deg_map.get(R,'?')} | {a[0]:.3f}±{a[1]:.3f} | "
                 f"{f[0]:.3f}±{f[1]:.3f} | {rm[0]:.3f}±{rm[1]:.3f} |")

out = '\n'.join(lines)
open('HP_TABLE.md', 'w').write(out)
print(out)
print('\n[agg_hp] wrote HP_TABLE.md')
