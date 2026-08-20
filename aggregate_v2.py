"""
Aggregates results_v2_shard*.json into publication tables.

Produces:
  1. Protocol table   -- the headline: identical model, three splits.
  2. Leakage penalty  -- random vs temporal / agent, with paired stats.
  3. Ablation ordering per protocol -- does protocol choice change the ranking?
  4. Baseline table   -- constant-velocity / constant-acceleration, in-pipeline.

Significance: Welch's t-test (unequal variance, unpaired across seeds) plus
bootstrap 95% CI on the mean. Reported alongside effect size, never alone.
"""
import glob, json, itertools
import numpy as np
from scipy import stats

HOR = ['1.0', '2.0', '3.0', '4.0', '5.0']
PROTO_ORDER = ['random', 'temporal', 'agent']
PROTO_LABEL = {'random': 'Random (leaky, legacy)',
               'temporal': 'Temporal blocks (+80f buffer)',
               'agent': 'Agent-disjoint'}


def load():
    rows = []
    for f in sorted(glob.glob('results_v2_shard*.json')):
        rows += json.load(open(f))
    return rows


def collect(rows, split='test'):
    """(protocol, name) -> horizon -> metric -> list over seeds"""
    d = {}
    for r in rows:
        if split not in r:
            continue
        k = (r['cfg']['protocol'], r['cfg']['name'])
        d.setdefault(k, {})
        for h in HOR:
            if h not in r[split]:
                continue
            for m, v in r[split][h].items():
                d[k].setdefault(h, {}).setdefault(m, []).append(v)
    return d


def ci95(v):
    v = np.asarray(v, float)
    if len(v) < 2:
        return (float('nan'), float('nan'))
    bs = np.random.default_rng(0).choice(v, (4000, len(v)), replace=True).mean(1)
    return tuple(np.percentile(bs, [2.5, 97.5]))


def ms(v):
    v = np.asarray(v, float)
    return f'{v.mean():.3f} ± {v.std(ddof=1) if len(v) > 1 else 0:.3f}'


def main():
    rows = load()
    if not rows:
        print('no results yet'); return
    d = collect(rows)
    names = sorted({k[1] for k in d})
    learned = [n for n in names if not n.startswith(('CV_', 'CA_'))]
    lines = []
    P = lines.append

    P('# Leakage-controlled NGSIM benchmark — results\n')
    n_seeds = max((len(v['5.0']['ade']) for v in d.values() if '5.0' in v), default=0)
    P(f'Runs aggregated: {len(rows)} · seeds per cell: up to {n_seeds}\n')

    # ---- 1. headline: protocol effect on the full model -------------------- #
    P('\n## 1. The same model under three evaluation protocols\n')
    P('minADE_6 / minFDE_6 / most-probable RMSE at 5 s, test set, mean ± sd over seeds.\n')
    P('| Protocol | minADE@5s | minFDE@5s | mpRMSE@5s | 95% CI (minADE) |')
    P('|---|---|---|---|---|')
    for p in PROTO_ORDER:
        k = (p, 'F_full')
        if k not in d:
            continue
        a = d[k]['5.0']['ade']; lo, hi = ci95(a)
        P(f'| {PROTO_LABEL[p]} | {ms(a)} | {ms(d[k]["5.0"]["fde"])} | '
          f'{ms(d[k]["5.0"]["rmse"])} | [{lo:.3f}, {hi:.3f}] |')

    # ---- 2. leakage penalty ------------------------------------------------ #
    P('\n## 2. Leakage penalty\n')
    P('How much of the reported accuracy is an artefact of the random split?\n')
    P('| Config | random | temporal | Δ% | p (Welch) | agent | Δ% | p (Welch) |')
    P('|---|---|---|---|---|---|---|---|')
    for n in learned:
        base = d.get(('random', n), {}).get('5.0', {}).get('ade')
        if not base:
            continue
        cells = [f'| {n} | {ms(base)} ']
        for p in ('temporal', 'agent'):
            v = d.get((p, n), {}).get('5.0', {}).get('ade')
            if not v:
                cells.append('| — | — | — ')
                continue
            delta = 100 * (np.mean(v) - np.mean(base)) / np.mean(base)
            pv = stats.ttest_ind(v, base, equal_var=False).pvalue if len(v) > 1 else float('nan')
            cells.append(f'| {ms(v)} | {delta:+.1f}% | {pv:.2g} ')
        P(''.join(cells) + '|')

    # ---- 3. does the protocol change the ablation ordering? ---------------- #
    P('\n## 3. Ablation ordering by protocol\n')
    P('Configs ranked by test minADE@5s (best first). If the ordering differs '
      'between protocols, protocol choice manufactures architectural conclusions.\n')
    ranks = {}
    for p in PROTO_ORDER:
        got = [(np.mean(d[(p, n)]['5.0']['ade']), n) for n in learned if (p, n) in d]
        if not got:
            continue
        got.sort()
        ranks[p] = [n for _, n in got]
        P(f'\n**{PROTO_LABEL[p]}**\n')
        P('| rank | config | minADE@5s | mpRMSE@5s |')
        P('|---|---|---|---|')
        for i, (val, n) in enumerate(got, 1):
            P(f'| {i} | {n} | {ms(d[(p, n)]["5.0"]["ade"])} | '
              f'{ms(d[(p, n)]["5.0"]["rmse"])} |')
    if len(ranks) > 1:
        P('\n**Rank correlation between protocols (Kendall τ):**\n')
        P('| pair | τ | p |')
        P('|---|---|---|')
        for a, b in itertools.combinations(ranks, 2):
            common = [n for n in ranks[a] if n in ranks[b]]
            ra = [ranks[a].index(n) for n in common]
            rb = [ranks[b].index(n) for n in common]
            t, pv = stats.kendalltau(ra, rb)
            P(f'| {a} vs {b} | {t:.3f} | {pv:.3g} |')

    # ---- 4. baselines ------------------------------------------------------ #
    P('\n## 4. In-pipeline kinematic baselines (test set, identical targets)\n')
    P('| Protocol | model | ADE@5s | RMSE@1s | RMSE@2s | RMSE@3s | RMSE@4s | RMSE@5s |')
    P('|---|---|---|---|---|---|---|---|')
    for p in PROTO_ORDER:
        for n in ['CV_constant_velocity', 'CA_constant_accel', 'F_full']:
            k = (p, n)
            if k not in d:
                continue
            r = [ms(d[k][h]['rmse']) for h in HOR]
            P(f'| {p} | {n} | {ms(d[k]["5.0"]["ade"])} | ' + ' | '.join(r) + ' |')

    # ---- 5. full horizon table for the full model -------------------------- #
    P('\n## 5. Full-model per-horizon detail\n')
    P('| Protocol | metric | 1 s | 2 s | 3 s | 4 s | 5 s |')
    P('|---|---|---|---|---|---|---|')
    for p in PROTO_ORDER:
        k = (p, 'F_full')
        if k not in d:
            continue
        for m in ('ade', 'fde', 'rmse'):
            P(f'| {p} | {m} | ' + ' | '.join(ms(d[k][h][m]) for h in HOR) + ' |')

    txt = '\n'.join(lines)
    open('RESULTS_V2.md', 'w', encoding='utf-8').write(txt)
    print(txt)
    print('\n-> written to RESULTS_V2.md')


if __name__ == '__main__':
    main()
