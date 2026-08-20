"""Does within-segment regime change predict the temporal-protocol penalty?

THE PROBLEM THIS ADDRESSES
--------------------------
RESULTS_V3.md sec.9 is the weakest table in the project.  The temporal penalty
is +14% on us101_0750, roughly +3..+7% on three other segments, and NEGATIVE on
i80_0500 and i80_0515.  Over six segments it is +4.2% +- 6.7%, p = 0.185 -- not
significant.  Reported as-is, "the standard NGSIM protocol inflates accuracy"
does not survive review, because five sixths of the evidence does not show it.

But sec.6.1 (overlap_analysis.py) established WHY the temporal protocol costs
anything: not near-duplicate memorisation -- 90.4% of random-split test targets
have the same vehicle in training within 0.5 s and it buys them nothing -- but
temporal distribution shift.  A model trained on the first 70% of a recording is
tested on a later regime.

That mechanism makes a falsifiable prediction that sec.9's variance is not noise:

    the temporal penalty on a segment should scale with how much that segment's
    traffic regime actually changes between its training block and its test
    block.

US-101 07:50-08:05 is the congestion-onset window; I-80 17:00-17:30 is already
saturated and roughly stationary.  If the prediction holds, the penalty is
*predicted* by a measurable property of the recording, sec.9 stops being a
failed replication and becomes a dose-response curve, and the paper's claim
sharpens from "NGSIM evaluation is inflated" to "NGSIM evaluation is inflated
exactly where the recording is non-stationary, which is most of the segments
the field trains on".

WHAT IS MEASURED
----------------
For each segment, the SAME temporal split the trainer used (imported, not
reimplemented) partitions scenes into the train block and the test block.  Over
target nodes in each block, the speed distribution at t=0 is taken in physical
units, and three complementary distances are computed:

  d_mean   |mean train speed - mean test speed|, m/s.  Interpretable, but blind
           to a change in spread at constant mean.
  cohen_d  the same gap standardised by pooled sd -- comparable across segments
           with different speed variability.
  wass     1-Wasserstein (earth-mover) distance between the two speed
           distributions, m/s.  Sensitive to any change in shape, not just the
           first moment, which is what "regime change" actually means when a
           platoon breaks up.

No model output enters this script.  These are properties of the data and the
split, so the correlation against the penalty is not circular.

The unit of analysis is the SEGMENT (n = 6).  With six points a correlation is
weak evidence on its own and is reported with its p-value and a Spearman
alongside Pearson; the argument is the direction and the mechanism, not the
significance.
"""
import glob, json, os, sys
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import train_v3 as T
from aggregate_v3 import load, collect, vals, arr, SEG_ORDER, SEG_SITE

try:
    sys.stdout.reconfigure(errors='replace')
    sys.stderr.reconfigure(errors='replace')
except (AttributeError, ValueError):
    pass

from scipy import stats

SEGMENTS = [
    ('us101_0750', 'scenes_r50.pt'),
    ('us101_0805', 'scenes_us101_0805.pt'),
    ('us101_0820', 'scenes_us101_0820.pt'),
    ('i80_0400',   'scenes_i80_0400.pt'),
    ('i80_0500',   'scenes_i80_0500.pt'),
    ('i80_0515',   'scenes_i80_0515.pt'),
]
CFGS = ['F_full', 'F_canon', 'LOO_clifford', 'BL_lstm']


def block_speeds(blob, part):
    """Speeds (m/s) of every target node in one partition of the temporal split."""
    scenes = blob['scenes']
    f_mean = torch.as_tensor(blob['feat_mean']).float()
    f_std = torch.as_tensor(blob['feat_std']).float()
    out = []
    for i, m in part:
        s = scenes[i]
        # x is (N, HIST*6) z-scored with corpus stats; recover physical v at t=0
        raw = s['x'].view(-1, T.HIST, T.NODE_IN) * f_std + f_mean
        v = raw[:, -1, 2:4].norm(dim=-1)
        out.append(v if m is None else v[m])
    return torch.cat(out).numpy() if out else np.zeros(0)


def wasserstein(a, b):
    return float(stats.wasserstein_distance(a, b))


def main():
    rows, _ = load()

    recs = []
    for name, path in SEGMENTS:
        if not os.path.exists(path):
            print(f'[regime] SKIP {name}: {path} missing', flush=True)
            continue
        blob = torch.load(path, weights_only=False)
        parts = T.split_temporal(blob['scenes'], 42)      # seed-invariant anyway
        tr = block_speeds(blob, parts[0])
        te = block_speeds(blob, parts[2])
        pooled = np.sqrt((tr.var(ddof=1) + te.var(ddof=1)) / 2)
        d = dict(
            segment=name, site=SEG_SITE.get(name, '?'),
            n_train=int(tr.size), n_test=int(te.size),
            v_train=float(tr.mean()), v_test=float(te.mean()),
            d_mean=float(abs(tr.mean() - te.mean())),
            cohen_d=float(abs(tr.mean() - te.mean()) / pooled) if pooled > 0 else float('nan'),
            wass=wasserstein(tr, te))

        # the penalty this segment actually showed, per config and averaged
        ds = collect(rows, f'seg_{name}')
        pen = {}
        for c in CFGS:
            b, t = vals(ds, 'random', c), vals(ds, 'temporal', c)
            if b and t:
                pen[c] = 100 * (arr(t).mean() - arr(b).mean()) / arr(b).mean()
        d['penalty'] = pen
        d['penalty_mean'] = float(np.mean(list(pen.values()))) if pen else float('nan')
        recs.append(d)
        print(f'[regime] {name:11s} v_train={d["v_train"]:5.2f} v_test={d["v_test"]:5.2f} '
              f'Δv={d["d_mean"]:4.2f} d={d["cohen_d"]:4.2f} W1={d["wass"]:4.2f} '
              f'penalty={d["penalty_mean"]:+5.1f}%', flush=True)
        del blob

    if len(recs) < 3:
        print('[regime] STAGE DONE -> too few segments to correlate'); return

    L = []
    P = L.append
    P('# Does within-segment regime change predict the leakage penalty?\n')
    P('`RESULTS_V3.md` §9 shows the temporal-protocol penalty varying from '
      '**+14%** on `us101_0750` to **−4%** on `i80_0515`, averaging '
      '+4.2% ± 6.7% (n.s.). This file tests whether that spread is noise or '
      'signal.\n')
    P('§6.1 established the mechanism as temporal **distribution shift**, not '
      'near-duplicate memorisation. That mechanism predicts the penalty should '
      'scale with how much a segment\'s traffic regime actually changes between '
      'its training block and its test block. Below, that change is measured '
      'directly from the data — no model output is involved, so the correlation '
      'is not circular.\n')
    P('\n## 1. Regime change per segment\n')
    P('Speed of every target vehicle at t = 0, train block vs test block of the '
      'same temporal split the trainer used.\n')
    P('| segment | site | mean speed, train (m/s) | mean speed, test (m/s) | Δ (m/s) | '
      'Cohen d | 1-Wasserstein (m/s) | temporal penalty |')
    P('|---|---|---|---|---|---|---|---|')
    for r in sorted(recs, key=lambda x: -x['wass']):
        P(f'| {r["segment"]} | {r["site"]} | {r["v_train"]:.2f} | {r["v_test"]:.2f} | '
          f'{r["v_test"] - r["v_train"]:+.2f} | {r["cohen_d"]:.2f} | {r["wass"]:.2f} | '
          f'{r["penalty_mean"]:+.1f}% |')

    P('\n## 2. Correlation with the penalty\n')
    P('Unit of analysis is the **segment**; n = ' + str(len(recs)) + '. With so '
      'few points the p-values are weak on their own — the argument is the '
      'direction, the effect size, and the fact that the mechanism predicted '
      'the direction in advance.\n')
    P('| regime measure | metric | Pearson r | p | Spearman ρ | p |')
    P('|---|---|---|---|---|---|')
    y_all = {c: np.array([r['penalty'].get(c, np.nan) for r in recs], float)
             for c in CFGS}
    y_all['mean over configs'] = np.array([r['penalty_mean'] for r in recs], float)
    for meas in ('d_mean', 'cohen_d', 'wass'):
        x = np.array([r[meas] for r in recs], float)
        for lab, y in y_all.items():
            ok = ~np.isnan(x) & ~np.isnan(y)
            if ok.sum() < 3:
                continue
            pr, pp = stats.pearsonr(x[ok], y[ok])
            sr, sp = stats.spearmanr(x[ok], y[ok])
            P(f'| {meas} | {lab} | {pr:+.3f} | {pp:.3g} | {sr:+.3f} | {sp:.3g} |')

    x = np.array([r['wass'] for r in recs], float)
    y = y_all['mean over configs']
    ok = ~np.isnan(x) & ~np.isnan(y)
    xs, ys = x[ok], y[ok]
    pr, pp = stats.pearsonr(xs, ys)
    sr, sp = stats.spearmanr(xs, ys)

    # LEVERAGE CHECK.  With n = 6 a single extreme point can manufacture a large
    # Pearson r on its own, and Pearson >> Spearman is the signature of exactly
    # that.  Refit with each segment dropped in turn and report the range: if r
    # collapses when one particular segment is removed, the "dose-response"
    # reading is that segment restated, not a relationship across segments.
    loo = []
    for k in range(len(xs)):
        m = np.ones(len(xs), bool); m[k] = False
        rr, _ = stats.pearsonr(xs[m], ys[m])
        loo.append((rr, [r['segment'] for r, o in zip(recs, ok) if o][k]))
    r_min, seg_min = min(loo)
    r_max, seg_max = max(loo)

    P('\n## 3. Leave-one-segment-out sensitivity\n')
    P(f'Pearson r on all {len(xs)} segments = **{pr:+.3f}** (p = {pp:.3g}); '
      f'Spearman ρ = **{sr:+.3f}** (p = {sp:.3g}).\n')
    P('| segment dropped | Pearson r on the remaining ' + str(len(xs) - 1) + ' |')
    P('|---|---|')
    for rr, seg in loo:
        P(f'| {seg} | {rr:+.3f} |')
    P(f'\nRange across the drop-one refits: **{r_min:+.3f}** (without '
      f'`{seg_min}`) to **{r_max:+.3f}** (without `{seg_max}`).\n')

    P('\n## 4. Verdict\n')
    strong = pr > 0.5 and sr > 0.5 and r_min > 0.4
    fragile = pr > 0.5 and (sr <= 0.5 or r_min <= 0.4)
    if strong:
        P(f'**The penalty tracks regime change robustly** (Pearson r = {pr:+.3f}, '
          f'Spearman ρ = {sr:+.3f}, and r stays above {r_min:+.3f} with any '
          f'single segment removed). §9 is a dose-response relationship, not a '
          f'failed replication. Claim it.')
    elif fragile:
        P(f'**Direction supports the mechanism, but the relationship rests on one '
          f'segment and MUST NOT be reported as a correlation.**\n')
        P(f'- Pearson r = {pr:+.3f} (p = {pp:.3g}) looks strong, but Spearman '
          f'ρ = {sr:+.3f} (p = {sp:.3g}) does not. Pearson ≫ Spearman on n = '
          f'{len(xs)} is the signature of a single leverage point, not a trend.')
        P(f'- Dropping `{seg_min}` alone moves r to {r_min:+.3f}. The '
          f'"relationship" is largely that one segment restated.')
        P(f'- What IS defensible: the segment with by far the largest regime '
          f'change also has by far the largest penalty, which is *consistent '
          f'with* the §6.1 mechanism and worth one sentence as such. What is NOT '
          f'defensible: a correlation, a dose-response curve, or a scatter plot '
          f'with a fitted line through six points.')
        P(f'- To turn this into a real result, the unit of replication has to '
          f'grow. The cheap route is **sub-segment splits**: each 15-minute '
          f'recording can be cut into several train/test block pairs at '
          f'different offsets, giving tens of (regime-change, penalty) pairs '
          f'instead of six, spanning a continuous range of regime change rather '
          f'than one extreme and five clustered points.')
    else:
        P(f'**The prediction fails** (Pearson r = {pr:+.3f}, Spearman '
          f'ρ = {sr:+.3f}). Regime change measured this way does not explain '
          f'§9\'s spread. Do NOT claim it. Report the heterogeneity as an open '
          f'finding — a leakage penalty that appears on some recordings and not '
          f'others is still worth publishing, but the mechanism for the '
          f'variation is then unknown.')

    with open('REGIME_SHIFT.md', 'w', encoding='utf-8') as fh:
        fh.write('\n'.join(L))
    with open('regime_shift.json', 'w', encoding='utf-8') as fh:
        json.dump(recs, fh, indent=1)
    print('\n'.join(L))
    print('\n[regime] STAGE DONE -> REGIME_SHIFT.md')


if __name__ == '__main__':
    main()
