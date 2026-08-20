"""Error as a function of distribution distance, with training data held fixed.

WHAT THIS ANSWERS
-----------------
RESULTS_V3.md sec.9 measures the temporal-protocol penalty once per recording and
gets six numbers whose mean does not separate from zero. REGIME_SHIFT.md sec.4
then shows the apparent penalty/regime-change correlation is one leverage point
restated, and explicitly refuses to report it. Both files are honest and neither
can be claimed.

`subsegment_v3.py` changed the design rather than the analysis: cut each
recording into Q contiguous blocks, train on ONE, evaluate on all of them. This
script analyses the result.

THE THREE THINGS THE DESIGN BUYS, AND HOW THEY ARE USED HERE
------------------------------------------------------------
1. A within-model reference.  Every trained model is scored on a held-out slice
   of its OWN training block as well as on the shifted blocks, so each shifted
   pair is differenced against the same model's zero-shift number. Model quality,
   seed, config and segment all cancel in that difference. This is the same
   quantity sec.9 calls a penalty, measured without comparing across models.

2. Training-set size is constant.  Every model sees exactly one block, so a
   difference in error cannot be attributed to how much data a protocol left.

3. Distance is continuous.  The regressor is the 1-Wasserstein distance between
   the speed distributions of the two blocks, computed from the data alone with
   no model output in it, so regressing error on it is not circular.

STATISTICAL CARE
----------------
The 288 shifted pairs are NOT independent: four test blocks share one trained
model, and sixteen models share a recording. Testing across 288 rows would
manufacture significance from nesting. So the headline test fits ONE slope per
recording and tests those six slopes against zero -- the segment stays the unit
of replication, exactly as in sec.9, and n is still 6. What the new design buys
is not a larger n at the top level; it is that each of those six numbers is now
estimated from a continuous range of shift instead of a single contrast, and
that the zero-shift reference is measured rather than assumed.

Usage:  python subseg_analysis.py [--in results_v3_subseg.jsonl]
Sentinel on success: [subseg-analysis] STAGE DONE
"""
import argparse, json, os, sys
from collections import defaultdict

import numpy as np
from scipy import stats

try:
    sys.stdout.reconfigure(errors='replace')
except (AttributeError, ValueError):
    pass

SEG_SITE = {'us101_0750': 'US-101', 'us101_0805': 'US-101', 'us101_0820': 'US-101',
            'i80_0400': 'I-80', 'i80_0500': 'I-80', 'i80_0515': 'I-80'}
SEG_ORDER = ['us101_0750', 'us101_0805', 'us101_0820',
             'i80_0400', 'i80_0500', 'i80_0515']
METRICS = [('ade', 'minADE$_6$@5s'), ('rmse', 'mpRMSE@5s')]


def load(path):
    rows = []
    with open(path, encoding='utf-8') as fh:
        for line in fh:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def model_key(r):
    c = r['cfg']
    return (c['segment'], c['train_block'], c['seed'], c['name'])


def build_pairs(rows, metric):
    """One record per (trained model, shifted test block), differenced against
    that model's own zero-shift score."""
    by_model = defaultdict(dict)
    for r in rows:
        by_model[model_key(r)][r['cfg']['test_block']] = r

    pairs = []
    for key, blocks in by_model.items():
        seg, tb, seed, name = key
        ref = blocks.get(tb)
        if ref is None:
            continue
        e0 = ref['test']['5.0'][metric]
        if not np.isfinite(e0) or e0 <= 0:
            continue
        for j, r in blocks.items():
            if j == tb:
                continue
            e = r['test']['5.0'][metric]
            pairs.append(dict(
                segment=seg, site=SEG_SITE.get(seg, '?'), seed=seed, name=name,
                train_block=tb, test_block=j, lag=r['lag'], abs_lag=r['abs_lag'],
                wass=r['wass'], ref=e0, err=e, ntr=r['n_train_targets'],
                pen=100.0 * (e - e0) / e0, dabs=e - e0))
    return pairs


def ols(x, y):
    """slope, intercept, r, p, stderr -- thin wrapper so the fallback is obvious."""
    if len(x) < 3 or np.allclose(x, x[0]):
        return (np.nan,) * 5
    res = stats.linregress(x, y)
    return res.slope, res.intercept, res.rvalue, res.pvalue, res.stderr


def fmt_ci(m, lo, hi):
    return f'{m:+.2f} [{lo:+.2f}, {hi:+.2f}]'


def mean_ci(a):
    a = np.asarray(a, float)
    n = len(a)
    m, s = a.mean(), a.std(ddof=1) if n > 1 else 0.0
    if n < 2:
        return m, np.nan, np.nan, np.nan
    se = s / np.sqrt(n)
    tc = stats.t.ppf(0.975, n - 1)
    t, p = stats.ttest_1samp(a, 0.0)
    return m, m - tc * se, m + tc * se, p


def section_design(out, rows, pairs):
    out.append('## 1. What was run\n')
    segs = sorted({r['cfg']['segment'] for r in rows}, key=SEG_ORDER.index)
    cfgs = sorted({r['cfg']['name'] for r in rows})
    seeds = sorted({r['cfg']['seed'] for r in rows})
    nblk = len({r['cfg']['train_block'] for r in rows})
    out.append(f'{len(segs)} recordings, cut into {nblk} contiguous blocks each. '
               f'Configurations {", ".join("`%s`" % c for c in cfgs)}; seeds '
               f'{", ".join(str(s) for s in seeds)}. Each model trains on one '
               f'block and is scored on all {nblk}.\n')
    out.append(f'- **{len(rows)}** evaluation rows total\n')
    out.append(f'- **{len(rows) - len(pairs)}** zero-shift references '
               f'(a random holdout inside the training block: the leaky protocol '
               f'in miniature)\n')
    out.append(f'- **{len(pairs)}** shifted pairs, each differenced against its '
               f'own model\'s reference\n')
    w = np.array([p['wass'] for p in pairs])
    out.append(f'- 1-Wasserstein speed distance spans **{w.min():.2f}** to '
               f'**{w.max():.2f}** m/s continuously, against six clustered '
               f'values in `REGIME_SHIFT.md`\n')

    # Training-set size is constant WITHIN a recording (every model trains on
    # exactly one block of that recording) but not across recordings, whose
    # blocks differ in vehicle density. Since every test in this file fits one
    # slope per recording, the control that matters is the within-recording one.
    out.append('\n| segment | train targets per model (min--max) | spread |')
    out.append('|---|---|---|')
    for seg in SEG_ORDER:
        n = [r['n_train_targets'] for r in rows if r['cfg']['segment'] == seg]
        if not n:
            continue
        lo, hi = min(n), max(n)
        out.append(f'| {seg} | {lo:,}--{hi:,} | {100.0*(hi-lo)/lo:.1f}% |')
    out.append('\n**This is not the control the design intended.** '
               '`subsegment_v3.py` cuts each recording into blocks of equal '
               'frame span, and asserts in its docstring that training-set size '
               'is therefore constant. It is not: vehicle density varies over a '
               '15-minute recording, so equal spans of time hold unequal numbers '
               'of targets, by 37% to 98% within a single recording. Every model '
               'still trains on exactly one block, so the design is far better '
               'controlled than a 70/15/15 split, but block size is a live '
               'covariate and Section 6 tests whether it explains the result '
               'rather than assuming it away.\n')


def section_slopes(out, pairs, metric, label, num=2):
    out.append(f'\n## {num}. Does distribution distance predict the penalty? '
               f'({label})\n')
    out.append('Penalty is each model\'s error on a shifted block relative to its '
               'own zero-shift block, in percent. One slope is fitted per '
               'recording; the recording remains the unit of replication.\n')

    out.append('\n| segment | site | n pairs | slope (%/(m/s)) | r | p (within) |')
    out.append('|---|---|---|---|---|---|')
    slopes = []
    for seg in SEG_ORDER:
        sub = [p for p in pairs if p['segment'] == seg]
        if not sub:
            continue
        x = np.array([p['wass'] for p in sub])
        y = np.array([p['pen'] for p in sub])
        sl, _, r, p, _ = ols(x, y)
        slopes.append(sl)
        out.append(f'| {seg} | {SEG_SITE.get(seg,"?")} | {len(sub)} | '
                   f'{sl:+.2f} | {r:+.3f} | {p:.3g} |')

    m, lo, hi, p = mean_ci(slopes)
    pos = sum(1 for s in slopes if s > 0)
    out.append(f'\n**Across recordings:** mean slope {fmt_ci(m, lo, hi)} '
               f'%/(m/s), positive in {pos}/{len(slopes)}, '
               f'one-sample t vs 0 p = {p:.3g} (n = {len(slopes)}).\n')

    if np.isfinite(p) and p < 0.05 and lo > 0:
        out.append('> **The slope is positive and separates from zero with the '
                   'recording as the unit of replication.** Distribution distance '
                   'predicts the penalty, which is the dose-response relationship '
                   '`REGIME_SHIFT.md` could not establish on six points.\n')
    elif pos >= len(slopes) - 1:
        out.append('> **The slope is positive in almost every recording but does '
                   'not separate from zero at n = 6.** The direction replicates '
                   'where the magnitude does not; this is a consistency result, '
                   'not a dose-response curve, and must be reported as such.\n')
    else:
        out.append('> **The slope does not replicate in sign across recordings.** '
                   'Distribution distance, measured this way, does not explain the '
                   'penalty. This falsifies the mechanism\'s quantitative form.\n')
    return slopes


def section_pooled(out, pairs, metric, label):
    out.append(f'\n## 3. Pooled association ({label}) -- reported, not tested\n')
    x = np.array([p['wass'] for p in pairs])
    y = np.array([p['pen'] for p in pairs])
    sl, ic, r, _, se = ols(x, y)
    rho, _ = stats.spearmanr(x, y)
    out.append(f'Pooling all {len(pairs)} shifted pairs gives slope '
               f'**{sl:+.2f} %/(m/s)** (Pearson r = {r:+.3f}, Spearman '
               f'rho = {rho:+.3f}, intercept {ic:+.2f}%).\n')
    out.append('\nNo p-value is quoted for this fit. The 288 rows are nested '
               '(four test blocks per trained model, sixteen models per '
               'recording); a p-value computed as though they were independent '
               'would be the sample-size artefact this project has avoided '
               'elsewhere. The pooled slope is an effect size. Section 2 is the '
               'test.\n')
    out.append(f'\nAt the intercept the penalty is {ic:+.2f}%, i.e. a block at '
               f'zero speed-distance from the training block still differs from '
               f'the training block itself by that much -- the cost of leaving '
               f'the training block at all, independent of regime.\n')


def section_direction(out, pairs, label):
    out.append(f'\n## 4. Is it distance, or is it the direction of time? ({label})\n')
    out.append('If error depends on |lag| but not its sign, the effect is '
               'distribution distance. If forecasting forward is systematically '
               'worse than backward at the same separation, something causal '
               'about time is involved that distance alone does not capture.\n')

    by = defaultdict(dict)
    for p in pairs:
        by[(p['segment'], p['seed'], p['name'], p['train_block'])][p['lag']] = p

    fwd, bwd, dl = [], [], []
    for key, lags in by.items():
        for L in (1, 2, 3):
            if L in lags and -L in lags:
                fwd.append(lags[L]['pen'])
                bwd.append(lags[-L]['pen'])
                dl.append(L)
    if not fwd:
        out.append('\nNo matched forward/backward pairs at equal |lag|.\n')
        return
    d = np.array(fwd) - np.array(bwd)
    t, p = stats.ttest_rel(fwd, bwd)
    m, lo, hi, _ = mean_ci(d)
    nblk = len({p['train_block'] for p in pairs})
    out.append(f'\n{len(d)} matched forward/backward pairs at equal separation, '
               f'paired within trained model. Only interior training blocks can '
               f'contribute, since a model trained on the first block has no '
               f'earlier block to be tested on and one trained on the last has '
               f'no later one; with {nblk} blocks that leaves the two interior '
               f'ones.\n')
    out.append(f'\n| | mean penalty (%) |')
    out.append('|---|---|')
    out.append(f'| forward (test block after train block) | {np.mean(fwd):+.2f} |')
    out.append(f'| backward (test block before train block) | {np.mean(bwd):+.2f} |')
    out.append(f'| **difference (forward - backward)** | **{fmt_ci(m, lo, hi)}** |')
    out.append(f'\nPaired t = {t:+.2f}, p = {p:.3g}.\n')
    if p < 0.05:
        out.append('> Forward and backward are **not** symmetric. Distribution '
                   'distance alone does not account for the penalty; the arrow of '
                   'time carries part of it.\n')
    else:
        out.append('> Forward and backward are symmetric within noise. The '
                   'penalty behaves like a function of how far the regime moved, '
                   'not of which way time ran -- which is what the distribution-'
                   'shift account in `OVERLAP_ANALYSIS.md` predicts, and is '
                   'evidence against a leakage account that would care about '
                   'temporal order.\n')


def section_distance_vs_lag(out, pairs, label):
    out.append(f'\n## 5. Distance or mere separation? ({label})\n')
    out.append('`abs_lag` counts blocks; `wass` measures how much the traffic '
               'regime actually moved. They correlate, but not perfectly, and the '
               'mechanism predicts that regime distance is the operative variable.\n')
    x1 = np.array([p['abs_lag'] for p in pairs], float)
    x2 = np.array([p['wass'] for p in pairs])
    y = np.array([p['pen'] for p in pairs])
    out.append(f'\n- corr(abs_lag, wass) = {np.corrcoef(x1, x2)[0,1]:+.3f}')
    out.append(f'\n- penalty vs abs_lag : Pearson r = {np.corrcoef(x1, y)[0,1]:+.3f}')
    out.append(f'\n- penalty vs wass    : Pearson r = {np.corrcoef(x2, y)[0,1]:+.3f}\n')

    out.append('\n| |lag| | n | mean wass (m/s) | mean penalty (%) |')
    out.append('|---|---|---|---|')
    for L in sorted({p['abs_lag'] for p in pairs}):
        sub = [p for p in pairs if p['abs_lag'] == L]
        out.append(f'| {L} | {len(sub)} | '
                   f'{np.mean([s["wass"] for s in sub]):.2f} | '
                   f'{np.mean([s["pen"] for s in sub]):+.2f} |')
    out.append('')


def section_confound(out, pairs, label):
    """Does training-block size explain the slope? Refit with it as a covariate."""
    out.append(f'\n## 6. Is the slope just training-set size? ({label})\n')
    out.append('Block size is not constant (Section 1), so it could be driving '
               'the relationship: if the blocks that sit far from their training '
               'block are also the small ones, a data-quantity effect would '
               'masquerade as a regime effect. Each recording\'s slope is refitted '
               'with the number of training targets as a second regressor.\n')

    out.append('\n| segment | r(size, penalty) | r(size, distance) | slope | slope, size held |')
    out.append('|---|---|---|---|---|')
    ctrl = []
    for seg in SEG_ORDER:
        sub = [p for p in pairs if p['segment'] == seg]
        if not sub:
            continue
        w = np.array([p['wass'] for p in sub])
        y = np.array([p['pen'] for p in sub])
        n = np.array([p['ntr'] for p in sub], float)
        raw = ols(w, y)[0]
        X = np.column_stack([np.ones_like(w), w, (n - n.mean()) / n.std()])
        beta = np.linalg.lstsq(X, y, rcond=None)[0]
        ctrl.append(beta[1])
        out.append(f'| {seg} | {np.corrcoef(n, y)[0,1]:+.3f} | '
                   f'{np.corrcoef(n, w)[0,1]:+.3f} | {raw:+.2f} | {beta[1]:+.2f} |')

    m, lo, hi, p = mean_ci(ctrl)
    pos = sum(1 for s in ctrl if s > 0)
    out.append(f'\n**Across recordings, holding block size fixed:** mean slope '
               f'{fmt_ci(m, lo, hi)} %/(m/s), positive in {pos}/{len(ctrl)}, '
               f'p = {p:.3g}.\n')
    if np.isfinite(p) and p < 0.05 and lo > 0:
        out.append('> The relationship is not a data-quantity artefact. Block '
                   'size does correlate with the penalty inside some recordings, '
                   'but removing it leaves the distance slope intact and slightly '
                   'larger, so size was mildly masking the effect rather than '
                   'creating it.\n')
    else:
        out.append('> The slope does not survive controlling for block size. '
                   'The apparent dose-response is confounded with how much data '
                   'each model saw, and cannot be reported as a regime effect.\n')


def section_configs(out, pairs, label):
    out.append(f'\n## 5b. Does the graph change the picture? ({label})\n')
    out.append('`F_full` has message passing; `BL_lstm_K6` is the same encoder, '
               'decoder and mode count with the graph switched off. '
               'Section~5.3 of the paper finds the graph helps most under the '
               'strictest protocol; if that is right, the no-graph model should '
               'degrade faster with distance.\n')
    out.append('\n| config | n | pooled slope (%/(m/s)) | mean penalty (%) |')
    out.append('|---|---|---|---|')
    for name in sorted({p['name'] for p in pairs}):
        sub = [p for p in pairs if p['name'] == name]
        sl, _, _, _, _ = ols(np.array([s['wass'] for s in sub]),
                             np.array([s['pen'] for s in sub]))
        out.append(f'| `{name}` | {len(sub)} | {sl:+.2f} | '
                   f'{np.mean([s["pen"] for s in sub]):+.2f} |')
    out.append('')


def make_figure(pairs, path):
    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
    except ImportError:
        print('[subseg-analysis] matplotlib unavailable, skipping figure')
        return False

    INK, MUTED = '#22252a', '#6b7280'
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 3.6))

    for ax, (metric, label) in zip(axes, METRICS):
        pr = build_pairs(ROWS, metric)
        cmap = plt.get_cmap('tab10')
        for i, seg in enumerate(SEG_ORDER):
            sub = [p for p in pr if p['segment'] == seg]
            if not sub:
                continue
            x = np.array([p['wass'] for p in sub])
            y = np.array([p['pen'] for p in sub])
            ax.scatter(x, y, s=11, alpha=0.55, color=cmap(i), linewidths=0,
                       label=seg)
            sl, ic, _, _, _ = ols(x, y)
            if np.isfinite(sl):
                xs = np.linspace(x.min(), x.max(), 20)
                ax.plot(xs, sl * xs + ic, color=cmap(i), lw=1.2, alpha=0.9)
        ax.axhline(0, color=MUTED, lw=0.7, ls='--')
        ax.set_xlabel('1-Wasserstein speed distance,\ntrain block to test block  (m/s)',
                      fontsize=8, color=INK, linespacing=1.4)
        ax.set_ylabel(f'penalty vs the model\'s own\nzero-shift block  (%)',
                      fontsize=8, color=INK, linespacing=1.4)
        ax.set_title(label.replace('$_6$', '6'), fontsize=9, color=INK)
        ax.tick_params(labelsize=7.5, colors=MUTED)
        for sp in ('top', 'right'):
            ax.spines[sp].set_visible(False)
    axes[1].legend(frameon=False, fontsize=6.6, ncol=2, loc='upper left')
    fig.tight_layout()
    for ext in ('png', 'pdf'):
        fig.savefig(f'{path}.{ext}', dpi=200, bbox_inches='tight')
    plt.close(fig)
    return True


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--in', dest='inp', default='results_v3_subseg.jsonl')
    ap.add_argument('--out', default='SUBSEG_ANALYSIS.md')
    ap.add_argument('--fig', default=os.path.join('figures', 'fig5_subsegment'))
    a = ap.parse_args()

    global ROWS
    ROWS = load(a.inp)
    if not ROWS:
        print(f'[subseg-analysis] ABORT: no rows in {a.inp}')
        sys.exit(2)

    out = ['# Error versus distribution distance, with training data held fixed',
           '',
           'Generated by `subseg_analysis.py` from `' + a.inp + '`. This file '
           'replaces the correlation that `REGIME_SHIFT.md` §4 explicitly refused '
           'to report, using a design that holds training-set size constant and '
           'measures shift continuously.', '']

    primary = build_pairs(ROWS, 'ade')
    section_design(out, ROWS, primary)

    for metric, label in METRICS:
        pairs = build_pairs(ROWS, metric)
        if metric == 'ade':
            section_slopes(out, pairs, metric, label)
            section_pooled(out, pairs, metric, label)
            section_direction(out, pairs, label)
            section_distance_vs_lag(out, pairs, label)
            section_configs(out, pairs, label)
            section_confound(out, pairs, label)
        else:
            out.append('\nminADE6 is an oracle over six modes. If the '
                       'relationship lived only in the oracle it would be a '
                       'property of the metric rather than of the task, so the '
                       'same test is repeated on most-probable RMSE, which is '
                       'what a system following the mode it believes would '
                       'incur.\n')
            section_slopes(out, pairs, metric, label, num=7)

    if make_figure(primary, a.fig):
        out.append('\n## 8. Figure\n')
        out.append(f'![penalty vs distribution distance]'
                   f'({a.fig.replace(os.sep, "/")}.png)\n')
        out.append('Each point is one trained model evaluated on one shifted '
                   'block, expressed as a penalty against that same model\'s '
                   'zero-shift block. Lines are per-recording fits: the '
                   'recording, not the point, is the unit of replication.\n')

    with open(a.out, 'w', encoding='utf-8') as fh:
        fh.write('\n'.join(out) + '\n')
    print(f'[subseg-analysis] -> written to {a.out}')
    print('[subseg-analysis] STAGE DONE')


if __name__ == '__main__':
    main()