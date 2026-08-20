"""Aggregates results_v3_*.jsonl into the tables the paper needs.

Statistical conventions, chosen deliberately:

  * Comparing PROTOCOLS (random vs temporal vs agent) -- unpaired Welch t-test.
    The splits are different objects; a seed does not pair across them.
  * Comparing CONFIGS within a protocol -- PAIRED t-test over seeds, because a
    seed fixes the split, so config A and config B at seed s saw identical
    data. Pairing removes split variance and is the more powerful, more honest
    test. Wilcoxon signed-rank is reported alongside for n=10, where normality
    is not something to assume.
  * Multiplicity -- Holm-Bonferroni within each family of comparisons. The
    leave-one-out table is 4+ simultaneous tests; uncorrected p-values there
    would be exactly the sin AUDIT D8 objects to.
  * Every p-value is reported with an effect size and a bootstrap CI. A p-value
    alone is not a result.

TWO CORRECTIONS TO THE PREVIOUS VERSION OF THIS FILE
----------------------------------------------------
HANDOFF sec.6.3 -- THE TEMPORAL SPLIT IS SEED-INVARIANT BY CONSTRUCTION
    `split_temporal` is a deterministic function of the anchor range
    (train_v3.py:70-88); the seed does not enter it.  Two consequences, both of
    which the previous tables got wrong.

    (a) A temporal cell's spread across seeds is TRAINING variance only.  A
        random or agent cell's spread is training + split variance.  These are
        different quantities and printing them in adjacent columns as though
        they were comparable invites a reviewer to conclude the temporal
        protocol is more stable, which is an artefact of what is being varied.
        Every temporal figure is now marked with a dagger and the footnote is
        printed under each table that contains one.

    (b) The analytic baselines have no training variance either, so under
        `temporal` their across-seed standard deviation is exactly zero -- ten
        identical numbers.  Feeding that into a Welch test produces p = 1.5e-129
        and p = 2.9e-64, which are not small p-values, they are a divide-by-zero
        wearing a lab coat.  `welch()` now refuses any comparison in which an
        arm has zero variance, and every such cell prints "n/a (deg.)".

HANDOFF sec.6.4 -- minADE_K IS AN ORACLE OVER K MODES
    Ranking a K=1 cell against a K=6 cell on minADE_6 scores the first on its
    only guess and the second on its best of six.  The old sec.3 ranking and
    sec.4 leave-one-out table did exactly that, which is why "removing
    multimodality" appeared to be the dominant ablation at +0.76 m -- and why
    that finding REVERSES sign on most-probable RMSE, where the K=1 cell wins.
    Architectural tables are therefore now (i) restricted to a single K, using
    the K-matched ladder from night 2, and (ii) reported on mpRMSE as well as
    minADE, with the two placed side by side wherever they disagree.  The
    multimodality question gets its own section rather than being smuggled into
    an architecture ranking.
    Note the two free cells: `E2_gatv2` at K=6 IS `LOO_clifford`, and
    `E3_clifford` at K=6 IS `F_full`, so the K-matched ladder reuses those rows
    rather than re-running 60 duplicate jobs.

Tolerates partial input, so it is safe to run mid-flight.
"""
import glob, json, itertools, os, sys
import numpy as np
from scipy import stats

# The tables contain typographic characters (subscripts, ±, ×, —) that the
# Windows console code page cannot encode. RESULTS_V3.md is written as UTF-8
# regardless, but an unguarded print() to a cp1252 console raises
# UnicodeEncodeError *before* the completion sentinel is emitted -- which would
# make the scheduler record a successful stage as failed.
try:
    sys.stdout.reconfigure(errors='replace')
    sys.stderr.reconfigure(errors='replace')
except (AttributeError, ValueError):
    pass

HOR = ['1.0', '2.0', '3.0', '4.0', '5.0']
PROTO_ORDER = ['random', 'temporal', 'agent']
PROTO_LABEL = {'random': 'Random over overlapping scenes (leaky, legacy)',
               'temporal': 'Temporal blocks, 80-frame buffer',
               'agent': 'Agent-disjoint'}
BASELINES = ['CV_constant_velocity', 'CA_constant_accel']
LADDER = ['B0_baseline', 'E1_attn', 'E2_gatv2', 'E3_clifford', 'E4_integrate',
          'E5_multimodal', 'F_full']
LOO = ['LOO_attn', 'LOO_gatv2', 'LOO_clifford', 'LOO_multimodal']

# The K-matched ladder (HANDOFF sec.6.4).  Left column is the legacy rung, right
# column is the same architecture at K=6.  Two of them already existed under
# other names, which is why they are aliases rather than new cells.
KMATCHED = [('B0_baseline', 'B0_baseline_K6', 'gat + last-state encoder'),
            ('E1_attn', 'E1_attn_K6', '+ attention pooling'),
            ('E2_gatv2', 'LOO_clifford', '+ GATv2  (= LOO_clifford at K=6)'),
            ('E3_clifford', 'F_full', '+ "Clifford" lift  (= F_full at K=6)'),
            ('E4_integrate', 'E4_integrate_K6', '+ cumulative integration')]

SEG_ORDER = ['us101_0750', 'us101_0805', 'us101_0820',
             'i80_0400', 'i80_0500', 'i80_0515']
SEG_SITE = {s: ('US-101' if s.startswith('us101') else 'I-80') for s in SEG_ORDER}

# Marks a figure whose across-seed spread is training variance only, because the
# split it was measured on does not depend on the seed.
DAGGER = '†'
VARNOTE = (f'\n{DAGGER} `temporal` is seed-invariant by construction '
           f'(`train_v3.py:70-88`): the split is a deterministic function of the '
           f'anchor range. Its ± is **training variance only**, whereas `random` '
           f'and `agent` ± include split variance as well. The two are not the '
           f'same quantity and should not be compared as though they were.\n')


def load():
    rows, failed = [], []
    for f in sorted(glob.glob('results_v3_*.jsonl')):
        with open(f, encoding='utf-8') as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                try:
                    r = json.loads(line)
                except json.JSONDecodeError:
                    continue          # torn final line from an interrupted write
                (failed if 'failed' in r else rows).append(r)
    return rows, failed


def collect(rows, tag='raw', split='test'):
    """(protocol, name) -> horizon -> metric -> {seed: value}"""
    d = {}
    for r in rows:
        c = r['cfg']
        if c.get('tag', 'raw') != tag or split not in r:
            continue
        k = (c['protocol'], c['name'])
        for h in HOR:
            if h not in r[split]:
                continue
            for m, v in r[split][h].items():
                d.setdefault(k, {}).setdefault(h, {}).setdefault(m, {})[c['seed']] = v
    return d


def config_K(rows):
    """name -> K, read off the records themselves rather than re-importing the
    catalogue (which would drag torch into a pure-numpy script)."""
    out = {}
    for r in rows:
        c = r['cfg']
        if 'K' in c:
            out[c['name']] = int(c['K'])
    return out


def vals(d, p, n, h='5.0', m='ade'):
    return d.get((p, n), {}).get(h, {}).get(m, {})


def arr(x):
    return np.array([x[s] for s in sorted(x)], float)


def sd0(x, rtol=1e-9):
    """True when the sample is degenerate: every seed produced the same number.

    Under `temporal` this is the expected state for the analytic baselines --
    the split does not depend on the seed and the predictor is deterministic
    given a split, so all ten values are the same float.

    The comparison MUST be a tolerance, not `== 0.0`.  Measured on the current
    corpus: CA under temporal has sd exactly 0.0, but CV under temporal has sd
    = 4.7e-16 across ten *bit-identical* values -- catastrophic cancellation
    inside the variance computation, not real spread.  An exact test passes CV
    through and it then earns a Welch p of 8e-07, which is precisely the
    fictitious certainty this guard exists to prevent.  Relative tolerance
    because the quantities are metres of order 1-10; the gap between numerical
    noise (~1e-16 relative) and the smallest real effect here (~1e-2 relative)
    is seven orders of magnitude, so nothing genuine is at risk of being
    suppressed.
    """
    v = arr(x) if isinstance(x, dict) else np.asarray(x, float)
    if v.size < 2:
        return True
    return bool(v.std(ddof=1) <= rtol * max(abs(float(v.mean())), 1.0))


def ms(x, mark=''):
    v = arr(x) if isinstance(x, dict) else np.asarray(x, float)
    if v.size == 0:
        return '—'
    sd = v.std(ddof=1) if v.size > 1 else 0.0
    return f'{v.mean():.3f} ± {sd:.3f}{mark}'


def msp(d, p, n, h='5.0', m='ade'):
    """`ms` with the seed-invariance dagger applied automatically."""
    return ms(vals(d, p, n, h, m), DAGGER if p == 'temporal' else '')


def ci95(x):
    v = arr(x) if isinstance(x, dict) else np.asarray(x, float)
    if v.size < 2:
        return float('nan'), float('nan')
    bs = np.random.default_rng(0).choice(v, (4000, v.size), replace=True).mean(1)
    return tuple(np.percentile(bs, [2.5, 97.5]))


def welch(a, b):
    """Unpaired Welch p-value, or nan when an arm has no variance.

    HANDOFF sec.6.3: with a zero-variance arm the pooled standard error collapses
    and the test reports certainty it has not earned -- the two offending values
    in the previous tables were 1.5e-129 and 2.9e-64, both computed against ten
    identical numbers. There is no correct p-value to print here, so nothing is
    printed.
    """
    if len(a) < 2 or len(b) < 2 or sd0(a) or sd0(b):
        return float('nan')
    return stats.ttest_ind(arr(a), arr(b), equal_var=False).pvalue


def pfmt(p):
    return 'n/a (deg.)' if (p is None or np.isnan(p)) else f'{p:.2g}'


def holm(pv):
    """Holm-Bonferroni adjusted p-values, order preserved."""
    pv = np.asarray(pv, float)
    ok = ~np.isnan(pv)
    out = np.full(pv.shape, np.nan)
    idx = np.where(ok)[0]
    order = idx[np.argsort(pv[idx])]
    m, run = len(order), 0.0
    for i, j in enumerate(order):
        run = max(run, (m - i) * pv[j])
        out[j] = min(run, 1.0)
    return out


def paired(a, b):
    """Paired comparison of dicts keyed by seed. Returns (n, mean_diff, t_p, w_p, d)."""
    ks = sorted(set(a) & set(b))
    if len(ks) < 2:
        return 0, float('nan'), float('nan'), float('nan'), float('nan')
    x = np.array([a[k] for k in ks], float)
    y = np.array([b[k] for k in ks], float)
    dif = x - y
    if sd0(dif):
        # Identical in every seed: the paired difference has no variance, so the
        # paired t is 0/0. Report the effect, refuse the p-value. Same tolerance
        # rationale as sd0() -- an exact test lets numerical noise through.
        return len(ks), dif.mean(), float('nan'), float('nan'), float('nan')
    tp = stats.ttest_rel(x, y).pvalue
    try:
        wp = stats.wilcoxon(x, y).pvalue
    except ValueError:                       # all differences identical/zero
        wp = float('nan')
    sd = dif.std(ddof=1)
    return len(ks), dif.mean(), tp, wp, (dif.mean() / sd if sd > 0 else float('nan'))


def penalty_row(d, n, metric='ade'):
    """random -> {temporal,agent} -> (values, delta%, raw p) for one config."""
    base = vals(d, 'random', n, m=metric)
    if not base:
        return None, {}
    cells = {}
    for p in ('temporal', 'agent'):
        v = vals(d, p, n, m=metric)
        if len(v) < 1 or len(base) < 1:
            cells[p] = ({}, float('nan'), float('nan'))
            continue
        delta = 100 * (arr(v).mean() - arr(base).mean()) / arr(base).mean()
        cells[p] = (v, delta, welch(v, base))
    return base, cells


# --------------------------------------------------------------------------- #
def section_penalty(P, d, learned, metric):
    """The central result, on one metric."""
    raw_p = {p: [] for p in ('temporal', 'agent')}
    cells, bases = {}, {}
    for n in learned:
        base, c = penalty_row(d, n, metric)
        if base is None:
            continue
        bases[n], cells[n] = base, c
        for p in ('temporal', 'agent'):
            raw_p[p].append(c[p][2])
    adj = {p: holm(raw_p[p]) for p in raw_p}
    P(f'| Config | random | temporal{DAGGER} | Δ% | p_holm | agent | Δ% | p_holm |')
    P('|---|---|---|---|---|---|---|---|')
    order = [n for n in learned if n in cells]
    for i, n in enumerate(order):
        line = f'| {n} | {ms(bases[n])} '
        for p in ('temporal', 'agent'):
            v, delta, _ = cells[n][p]
            ap = adj[p][i] if i < len(adj[p]) else float('nan')
            line += (f'| {ms(v, DAGGER if p == "temporal" else "")} | {delta:+.1f}% '
                     f'| {pfmt(ap)} ' if v else '| — | — | — ')
        P(line + '|')
    P(VARNOTE)
    return cells


def main():
    rows, failed = load()
    if not rows:
        print('no results yet'); return
    L = []
    P = L.append
    tags = sorted({r['cfg'].get('tag', 'raw') for r in rows})
    d = collect(rows, 'raw')
    KOF = config_K(rows)
    names = sorted({k[1] for k in d})
    learned = [n for n in names if n not in BASELINES]

    P('# Leakage-controlled NGSIM benchmark — results\n')
    P(f'Runs aggregated: **{len(rows)}** across tags {tags}. '
      f'Failed jobs: **{len(failed)}**.\n')
    P('All numbers are on the **test** partition, evaluated once at the '
      'best-validation epoch. Selection never touched test.\n')
    P('Two conventions matter for reading every table below, and both were '
      'wrong in earlier versions of this file:\n')
    P(f'1. **{DAGGER} marks a seed-invariant protocol.** `temporal` splits do not '
      'depend on the seed, so their ± is training variance alone while '
      '`random`/`agent` ± also contains split variance.\n')
    P('2. **minADE₆ is an oracle over K modes.** It is never used to rank cells '
      'with different K. Architecture tables are K-matched (§3, §4); the effect '
      'of K itself is §11.\n')

    # ---- 0. completeness --------------------------------------------------- #
    P('\n## 0. Run completeness\n')
    P('| Protocol | configs | seeds per cell (min/median/max) |')
    P('|---|---|---|')
    for p in PROTO_ORDER:
        cnt = [len(vals(d, p, n)) for n in learned if (p, n) in d]
        if not cnt:
            continue
        P(f'| {p} | {len(cnt)} | {min(cnt)} / {int(np.median(cnt))} / {max(cnt)} |')
    seg_tags = sorted(t for t in tags if t.startswith('seg_'))
    if seg_tags:
        P(f'\nPer-segment replication tags present: {", ".join(seg_tags)}.\n')
    if failed:
        P('\n**Failed jobs (excluded from every table above and below):**\n')
        P('| protocol | config | seed | reason |')
        P('|---|---|---|---|')
        for r in failed[:40]:
            c = r['cfg']
            P(f"| {c.get('protocol')} | {c.get('name')} | {c.get('seed')} | "
              f"`{r['failed'][:80]}` |")

    # ---- 1. headline ------------------------------------------------------- #
    P('\n## 1. The same model under three evaluation protocols\n')
    P('minADE₆ / minFDE₆ / most-probable RMSE at 5 s. `F_full` is the published '
      'architecture; `F_canon` is the SE(2)-equivariant variant.\n')
    P('| Protocol | Model | minADE@5s | minFDE@5s | mpRMSE@5s | 95% CI (minADE) | n |')
    P('|---|---|---|---|---|---|---|')
    for p in PROTO_ORDER:
        for n in ('F_full', 'F_canon'):
            a = vals(d, p, n)
            if not a:
                continue
            lo, hi = ci95(a)
            P(f'| {PROTO_LABEL[p]} | {n} | {msp(d, p, n)} | {msp(d, p, n, m="fde")} | '
              f'{msp(d, p, n, m="rmse")} | [{lo:.3f}, {hi:.3f}] | {len(a)} |')
    P(VARNOTE)

    # ---- 2. leakage penalty ------------------------------------------------ #
    P('\n## 2. Leakage penalty — the central result\n')
    P('Δ% is the change in test error when the leaky random split is replaced by '
      'a leakage-free one. Positive = the honest protocol is worse, i.e. that '
      'much of the reported accuracy was leakage. Welch (unpaired): the splits '
      'are different objects, so seeds do not pair across them. p-values are '
      'Holm-corrected within each protocol column. Comparisons in which either '
      'arm has zero across-seed variance are reported as `n/a (deg.)` rather '
      'than as an astronomically small p-value (see the module docstring).\n')
    P('\n### 2a. On minADE₆@5 s\n')
    section_penalty(P, d, learned, 'ade')
    P('\n### 2b. On most-probable RMSE@5 s — the deployable metric\n')
    P('minADE₆ flatters K=6 cells. mpRMSE is what a system following the mode it '
      'believes would actually incur, and is the number comparable to '
      'deterministic literature baselines. **If the penalty survives here it is '
      'not an artefact of the oracle.**\n')
    section_penalty(P, d, learned, 'rmse')

    # ---- 3. K-matched architecture ranking --------------------------------- #
    P('\n## 3. Does the protocol manufacture architectural conclusions? (K-matched)\n')
    P('Configs ranked by test error, best first — **restricted to K=6 cells**, so '
      'minADE₆ scores every row on six guesses and the ranking is about the '
      'architecture rather than about K (HANDOFF §6.4). Both metrics are shown '
      'because they do not always agree, and where they disagree that is the '
      'finding.\n')
    k6 = [n for n in learned if KOF.get(n) == 6]
    k1 = [n for n in learned if KOF.get(n) == 1]
    ranks = {}
    for p in PROTO_ORDER:
        got = sorted((arr(vals(d, p, n)).mean(), n) for n in k6 if vals(d, p, n))
        if not got:
            continue
        ranks[p] = [n for _, n in got]
        by_rmse = sorted((arr(vals(d, p, n, m='rmse')).mean(), n)
                         for n in k6 if vals(d, p, n, m='rmse'))
        rmse_rank = {n: i + 1 for i, (_, n) in enumerate(by_rmse)}
        P(f'\n**{PROTO_LABEL[p]}** (K=6 cells only)\n')
        P('| rank (minADE₆) | config | minADE@5s | mpRMSE@5s | rank (mpRMSE) |')
        P('|---|---|---|---|---|')
        for i, (_, n) in enumerate(got, 1):
            P(f'| {i} | {n} | {msp(d, p, n)} | {msp(d, p, n, m="rmse")} | '
              f'{rmse_rank.get(n, "—")} |')
    if len(ranks) > 1:
        P('\n**Rank correlation between protocols (Kendall τ)** — τ well below 1 '
          'is the finding: the same experiment, ranked differently. Computed on '
          'K-matched cells only; the earlier version of this table was partly '
          'measuring the K=1/K=6 boundary.\n')
        P('| pair | τ | p | n configs |')
        P('|---|---|---|---|')
        for a, b in itertools.combinations(ranks, 2):
            common = [n for n in ranks[a] if n in ranks[b]]
            if len(common) < 3:
                continue
            t, pv = stats.kendalltau([ranks[a].index(n) for n in common],
                                     [ranks[b].index(n) for n in common])
            P(f'| {a} vs {b} | {t:.3f} | {pv:.3g} | {len(common)} |')
    if k1:
        P(f'\nK=1 cells excluded from the ranking above: {", ".join(sorted(k1))}. '
          'They appear in §6 and §11.\n')
    P(VARNOTE)

    # ---- 4. real ablation --------------------------------------------------- #
    P('\n## 4. Leave-one-out ablation (paired over seeds)\n')
    P('Each row removes ONE component from `F_full`. Δ = LOO − F_full; positive '
      'means removing it hurt, i.e. the component earns its place. Paired over '
      'seeds (a seed fixes the split, so both cells saw identical data); '
      'Holm-corrected within each protocol.\n')
    P(f'`LOO_multimodal` is K=1 against `F_full`\'s K=6 and is therefore **not a '
      f'component ablation** on minADE₆ — it is the oracle changing size. Its '
      f'minADE row is marked ‡ and should be read from §11 instead. The other '
      f'three rows are K-matched.\n')
    for p in PROTO_ORDER:
        base = vals(d, p, 'F_full')
        if not base:
            continue
        got = [(n, paired(vals(d, p, n), base),
                paired(vals(d, p, n, m='rmse'), vals(d, p, 'F_full', m='rmse')))
               for n in LOO if vals(d, p, n)]
        if not got:
            continue
        ap = holm([g[1][2] for g in got])
        apr = holm([g[2][2] for g in got])
        P(f'\n**{PROTO_LABEL[p]}** (F_full = {ms(base, DAGGER if p == "temporal" else "")} '
          f'minADE, {msp(d, p, "F_full", m="rmse")} mpRMSE)\n')
        P('| removed | K | Δ minADE (m) | d_z | p (Holm) | Δ mpRMSE (m) | d_z | p (Holm) | n |')
        P('|---|---|---|---|---|---|---|---|---|')
        for (n, (k, md, tp, wp, dz), (k2, md2, tp2, wp2, dz2)), a, a2 in zip(got, ap, apr):
            flag = '‡' if KOF.get(n) != KOF.get('F_full') else ''
            P(f'| {n.replace("LOO_", "")}{flag} | {KOF.get(n, "—")} | {md:+.4f} | '
              f'{dz:+.2f} | {pfmt(a)} | {md2:+.4f} | {dz2:+.2f} | {pfmt(a2)} | {k} |')
        P(f'\n‡ K differs from `F_full`; the minADE column is an oracle-size '
          f'comparison, not an ablation. See §11.\n')

    # ---- 5. equivariance ---------------------------------------------------- #
    P('\n## 5. Does a genuine SE(2)-equivariant encoder help? (AUDIT D4)\n')
    P('`F_full` uses the gated "Clifford" edge lift, which has no equivariance '
      'property. `LOO_clifford` replaces it with a plain edge MLP. `F_canon` '
      'canonicalises into the ego-velocity frame and is exactly '
      'SE(2)-equivariant (verified numerically to 1.4e-5 by `verify_model.py`). '
      '`F_canon` vs `LOO_clifford` isolates canonicalisation; `F_full` vs '
      '`LOO_clifford` isolates the Clifford block. All three are K=6, so this '
      'comparison is K-matched by construction. Paired over seeds.\n')
    P('| Protocol | comparison | Δ minADE@5s (m) | d_z | p paired | Δ mpRMSE@5s (m) | d_z | p paired | n |')
    P('|---|---|---|---|---|---|---|---|---|')
    for p in PROTO_ORDER:
        for a, b, label in (('F_full', 'LOO_clifford', 'Clifford block vs plain MLP'),
                            ('F_canon', 'LOO_clifford', 'SE(2)-canonical vs plain MLP'),
                            ('F_canon', 'F_full', 'SE(2)-canonical vs Clifford')):
            va, vb = vals(d, p, a), vals(d, p, b)
            if not va or not vb:
                continue
            k, md, tp, wp, dz = paired(va, vb)
            _, md2, tp2, _, dz2 = paired(vals(d, p, a, m='rmse'),
                                         vals(d, p, b, m='rmse'))
            P(f'| {p}{DAGGER if p == "temporal" else ""} | {label} | {md:+.4f} | '
              f'{dz:+.2f} | {pfmt(tp)} | {md2:+.4f} | {dz2:+.2f} | {pfmt(tp2)} | {k} |')
    P(VARNOTE)

    # ---- 6. baselines ------------------------------------------------------- #
    P('\n## 6. In-pipeline baselines (identical test targets)\n')
    P('Constant-velocity is notoriously hard to beat on 5 s highway horizons; '
      '`BL_lstm` is the same encoder/decoder with the interaction graph removed '
      'entirely. Together they separate "the model works" from "the graph works". '
      'RMSE is of the most-probable mode — the number comparable to '
      'deterministic literature baselines. minADE₆ is an oracle-of-6 number and '
      'is NOT comparable to them.\n')
    P('| Protocol | model | K | minADE@5s | RMSE@1s | RMSE@2s | RMSE@3s | RMSE@4s | RMSE@5s |')
    P('|---|---|---|---|---|---|---|---|---|')
    for p in PROTO_ORDER:
        for n in BASELINES + ['BL_lstm', 'BL_lstm_K6', 'F_full', 'F_canon']:
            if (p, n) not in d:
                continue
            r = [msp(d, p, n, h, 'rmse') for h in HOR]
            P(f'| {p} | {n} | {KOF.get(n, "—")} | {msp(d, p, n)} | ' + ' | '.join(r) + ' |')
    P('\nThe analytic baselines are deterministic given a split, so under '
      f'`temporal` — which is itself seed-invariant — they are identical across '
      f'all seeds and their ± is exactly 0.000. That is the expected result, not '
      f'a suspiciously stable one, and it is why no p-value is computed against '
      f'them under `temporal`.\n')
    P(VARNOTE)

    # ---- 7. per-horizon detail ---------------------------------------------- #
    P('\n## 7. Full-model per-horizon detail\n')
    P('| Protocol | model | metric | 1 s | 2 s | 3 s | 4 s | 5 s |')
    P('|---|---|---|---|---|---|---|---|')
    for p in PROTO_ORDER:
        for n in ('F_full', 'F_canon'):
            if (p, n) not in d:
                continue
            for m in ('ade', 'fde', 'rmse'):
                P(f'| {p} | {n} | {m} | ' +
                  ' | '.join(msp(d, p, n, h, m) for h in HOR) + ' |')

    # ---- 8. D7 sensitivity --------------------------------------------------- #
    if 'sg' in tags:
        dsg = collect(rows, 'sg')
        P('\n## 8. Sensitivity to kinematic differentiation (AUDIT D7)\n')
        P('NGSIM positions carry ~10 cm tracking jitter; differencing twice at '
          'Δt = 0.1 s amplifies it 100×, and the ±5 m/s² clip in the published '
          'pipeline saturates the noise rather than removing it (Coifman & Li, '
          '2017). `sg` replaces finite differences with Savitzky–Golay '
          'differentiation over a 1.1 s cubic window. If the leakage penalty '
          'survives, the headline is robust to the standard NGSIM noise '
          'objection — which is the objection that caused Westny et al. (2025) '
          'to exclude NGSIM from their benchmark suite altogether.\n')
        P('| Protocol | config | raw minADE@5s | SG minADE@5s | Δ% | p (Welch) |')
        P('|---|---|---|---|---|---|')
        for p in PROTO_ORDER:
            for n in sorted({k[1] for k in dsg}):
                a, b = vals(d, p, n), vals(dsg, p, n)
                if not a or not b:
                    continue
                delta = 100 * (arr(b).mean() - arr(a).mean()) / arr(a).mean()
                P(f'| {p}{DAGGER if p == "temporal" else ""} | {n} | {ms(a)} | '
                  f'{ms(b)} | {delta:+.1f}% | {pfmt(welch(b, a))} |')
        P('\n**Leakage penalty recomputed on SG kinematics** (compare with §2a):\n')
        P('| Config | random | temporal | Δ% | agent | Δ% |')
        P('|---|---|---|---|---|---|')
        for n in sorted({k[1] for k in dsg}):
            base = vals(dsg, 'random', n)
            if not base:
                continue
            line = f'| {n} | {ms(base)} '
            for p in ('temporal', 'agent'):
                v = vals(dsg, p, n)
                if not v:
                    line += '| — | — '
                    continue
                line += (f'| {ms(v, DAGGER if p == "temporal" else "")} | '
                         f'{100*(arr(v).mean()-arr(base).mean())/arr(base).mean():+.1f}% ')
            P(line + '|')
        P(VARNOTE)

    # ---- 9. cross-segment replication --------------------------------------- #
    seg_tags = [t for t in tags if t.startswith('seg_')]
    if seg_tags:
        P('\n## 9. Does the leakage penalty replicate across freeway segments?\n')
        P('A penalty measured on one 15-minute recording is an anecdote. Each row '
          'is an independent replication on a different NGSIM freeway segment: '
          'its own vehicles, its own traffic regime, and for I-80 a different '
          'road entirely. Segments are never pooled — `Vehicle_ID` and `Frame_ID` '
          'are unique only within a segment, so concatenating them would fuse '
          'distinct vehicles.\n')
        segs = {t[4:]: collect(rows, t) for t in sorted(seg_tags)}
        seg_names = [s for s in SEG_ORDER if s in segs] + \
                    [s for s in sorted(segs) if s not in SEG_ORDER]
        cfgs = sorted({k[1] for s in segs.values() for k in s if k[1] not in BASELINES})
        for metric, mlabel in (('ade', 'minADE₆@5 s'), ('rmse', 'mpRMSE@5 s')):
            P(f'\n### 9{"ab"[metric == "rmse"]}. Temporal penalty on {mlabel}\n')
            P('| Segment | site | ' + ' | '.join(cfgs) + ' | mean |')
            P('|---' * (len(cfgs) + 3) + '|')
            per_cfg = {c: [] for c in cfgs}
            for s in seg_names:
                ds = segs[s]
                cells, vals_ = [], []
                for c in cfgs:
                    b, t = vals(ds, 'random', c, m=metric), vals(ds, 'temporal', c, m=metric)
                    if not b or not t:
                        cells.append('—'); continue
                    delta = 100 * (arr(t).mean() - arr(b).mean()) / arr(b).mean()
                    cells.append(f'{delta:+.1f}%')
                    vals_.append(delta)
                    per_cfg[c].append(delta)
                mean = f'**{np.mean(vals_):+.1f}%**' if vals_ else '—'
                P(f'| {s} | {SEG_SITE.get(s, "—")} | ' + ' | '.join(cells) + f' | {mean} |')
            P('| **mean over segments** | | ' + ' | '.join(
                f'**{np.mean(per_cfg[c]):+.1f}%**' if per_cfg[c] else '—' for c in cfgs)
              + ' | |')
            P('| **n segments** | | ' + ' | '.join(
                str(len(per_cfg[c])) for c in cfgs) + ' | |')
            # One-sample test over segments: is the penalty consistently positive?
            testable = [c for c in cfgs if len(per_cfg[c]) >= 2]
            if testable:
                P('\n| config | segments with a positive penalty | mean ± sd | '
                  't vs 0 over segments | p |')
                P('|---|---|---|---|---|')
                for c in testable:
                    v = np.array(per_cfg[c], float)
                    t, pv = stats.ttest_1samp(v, 0.0)
                    P(f'| {c} | {int((v > 0).sum())} / {v.size} | '
                      f'{v.mean():+.1f}% ± {v.std(ddof=1):.1f} | {t:+.2f} | {pv:.3g} |')
                nmax = max(len(per_cfg[c]) for c in testable)
                P(f'\nThis one-sample test treats the **segment** as the unit of '
                  f'replication, which is the right unit: seeds within a segment '
                  f'share a recording, so they are not independent evidence that '
                  f'the effect generalises across recordings. n is at most '
                  f'{nmax} here, so the test is deliberately conservative.\n')
            else:
                P('\n*(Per-segment significance test needs at least two completed '
                  'segments; only ' + str(max([len(per_cfg[c]) for c in cfgs] + [0]))
                  + ' available so far.)*\n')

        P('\n### 9c. Agent-disjoint penalty across segments\n')
        P('The counter-intuitive night-1 result — that agent-disjoint splitting '
          'recovers the random-split numbers — either replicates here or it does '
          'not. If it replicates on six segments it is the paper\'s strongest '
          'single claim, because it says the field\'s usual fix does not work.\n')
        P('| Segment | ' + ' | '.join(cfgs) + ' |')
        P('|---' * (len(cfgs) + 1) + '|')
        for s in seg_names:
            ds = segs[s]
            cells = []
            for c in cfgs:
                b, g = vals(ds, 'random', c), vals(ds, 'agent', c)
                if not b or not g:
                    cells.append('—'); continue
                delta = 100 * (arr(g).mean() - arr(b).mean()) / arr(b).mean()
                cells.append(f'{delta:+.1f}% ({pfmt(welch(g, b))})')
            P(f'| {s} | ' + ' | '.join(cells) + ' |')
        P('\nCells are Δ% with the Welch p in parentheses.\n')

    # ---- 10. cross-segment transfer ------------------------------------------ #
    dtr = [r for r in rows if r['cfg'].get('tag') == 'transfer']
    if dtr:
        P('\n## 10. Cross-segment transfer — what generalisation actually costs\n')
        P('A model trained on one segment, evaluated on another segment\'s own '
          'test partition, under the same protocol and seed. The input scalers '
          'travel with the weights: refitting them on the target would leak '
          'target-domain statistics into a number that exists to measure not '
          'having seen the target domain.\n')
        P('`self` (source = target) is the control — it must reproduce the '
          'in-domain number exactly, and if it does not, nothing else in this '
          'section is trustworthy.\n')
        acc = {}
        for r in dtr:
            c = r['cfg']
            key = (c['source'], c['target'], c['protocol'], c['name'])
            acc.setdefault(key, {})[c['seed']] = r['test']['5.0']
        srcs = sorted({k[0] for k in acc})
        tgts = [s for s in SEG_ORDER if s in {k[1] for k in acc}]
        cfgs_t = sorted({k[3] for k in acc})
        for c in cfgs_t:
            P(f'\n**{c}** — minADE₆@5 s, mean over seeds and protocols\n')
            P('| source \\ target | ' + ' | '.join(tgts) + ' |')
            P('|---' * (len(tgts) + 1) + '|')
            for s in srcs:
                cells = []
                for t in tgts:
                    v = [x['ade'] for (s2, t2, p2, c2), sd in acc.items()
                         if (s2, t2, c2) == (s, t, c) for x in sd.values()]
                    if not v:
                        cells.append('—')
                    else:
                        cells.append(f'**{np.mean(v):.3f}**' if s == t
                                     else f'{np.mean(v):.3f}')
                P(f'| {s} | ' + ' | '.join(cells) + ' |')
            P('\nBold = self-transfer control.\n')

        P('\n### 10a. The generalisation ladder\n')
        P('Three nested distances from the training distribution. If the '
          'temporal-protocol penalty is regime shift rather than a stricter '
          'split for its own sake, the temporal number should sit **between** '
          'the random number and the cross-site number — which would make the '
          'temporal protocol a calibrated lower bound on deployment error, not '
          'an arbitrary handicap.\n')
        P('| distance | pairs | minADE₆@5 s | mpRMSE@5 s | n |')
        P('|---|---|---|---|---|')
        def bucket(s, t):
            if s == t:
                return 'self (control)'
            return ('same site, different period' if SEG_SITE.get(s) == SEG_SITE.get(t)
                    else 'different site')
        for lab in ('self (control)', 'same site, different period', 'different site'):
            a = [x['ade'] for (s, t, p, c), sd in acc.items()
                 if bucket(s, t) == lab for x in sd.values()]
            rm = [x['rmse'] for (s, t, p, c), sd in acc.items()
                  if bucket(s, t) == lab for x in sd.values()]
            if not a:
                continue
            pairs = len({(s, t) for (s, t, p, c) in acc if bucket(s, t) == lab})
            P(f'| {lab} | {pairs} | {np.mean(a):.3f} ± {np.std(a, ddof=1):.3f} | '
              f'{np.mean(rm):.3f} ± {np.std(rm, ddof=1):.3f} | {len(a)} |')

        P('\n### 10b. Does the protocol still matter once the segment changes?\n')
        P('Under transfer the model has seen none of the target segment, so no '
          'protocol on the target can leak anything to it. If the random / '
          'temporal / agent spread collapses here while remaining large '
          'in-domain, that is direct evidence the in-domain spread was a '
          'property of the split rather than of the task.\n')
        P('| protocol (on target) | cross-segment minADE₆@5 s | n |')
        P('|---|---|---|')
        for p in PROTO_ORDER:
            v = [x['ade'] for (s, t, p2, c), sd in acc.items()
                 if p2 == p and s != t for x in sd.values()]
            if v:
                P(f'| {p} | {np.mean(v):.3f} ± {np.std(v, ddof=1):.3f} | {len(v)} |')

    # ---- 11. multimodality --------------------------------------------------- #
    P('\n## 11. What K buys, and what it costs (HANDOFF §6.4)\n')
    P('The single most misleading number in the earlier tables was the '
      '"removing multimodality" ablation, Δ = +0.76 m with d_z = 25.8. That is '
      'not an architecture result: it is minADE₆ scoring a K=6 model on its best '
      'of six guesses and a K=1 model on its only one. Below, the **same '
      'architecture** is run at K=1 and K=6, and the two metrics disagree in '
      'sign — which is the honest statement of the trade-off.\n')
    P('| Protocol | architecture | K=1 minADE | K=6 minADE | Δ | K=1 mpRMSE | '
      'K=6 mpRMSE | Δ | n |')
    P('|---|---|---|---|---|---|---|---|---|')
    for p in PROTO_ORDER:
        for lo, hi, label in KMATCHED + [('LOO_multimodal', 'F_full',
                                          'full model (attn+gatv2+clifford)')]:
            a1, a6 = vals(d, p, lo), vals(d, p, hi)
            if not a1 or not a6:
                continue
            r1, r6 = vals(d, p, lo, m='rmse'), vals(d, p, hi, m='rmse')
            n, da, *_ = paired(a6, a1)
            _, dr, *_ = paired(r6, r1)
            P(f'| {p}{DAGGER if p == "temporal" else ""} | {label} | '
              f'{ms(a1)} | {ms(a6)} | {da:+.3f} | {ms(r1)} | {ms(r6)} | '
              f'{dr:+.3f} | {n} |')
    P('\nΔ is K=6 − K=1, so **negative is better for that metric**. A negative Δ '
      'in the minADE column and a positive Δ in the mpRMSE column is the '
      'trade-off stated plainly: K=6 buys coverage of plausible futures and pays '
      'in top-1 accuracy. Reporting only the first half is what the earlier '
      'ladder did.\n')
    P(VARNOTE)

    # ---- 12. K-matched ladder ------------------------------------------------ #
    P('\n## 12. The published ladder, re-run at fixed K\n')
    P('The original cumulative ladder mixed K=1 and K=6 rungs. Below, every rung '
      'is at K=6, so the column is a pure architecture sequence. `E2_gatv2` at '
      'K=6 is `LOO_clifford` and `E3_clifford` at K=6 is `F_full`; those rows '
      'reuse existing cells rather than duplicating 60 jobs.\n')
    for p in PROTO_ORDER:
        got = [(lab, hi) for _, hi, lab in KMATCHED if vals(d, p, hi)]
        if not got:
            continue
        P(f'\n**{PROTO_LABEL[p]}**\n')
        P('| rung (at K=6) | cell | minADE@5s | mpRMSE@5s | Δ minADE vs previous |')
        P('|---|---|---|---|---|')
        prev = None
        for lab, hi in got:
            cur = arr(vals(d, p, hi)).mean()
            step = '—' if prev is None else f'{cur - prev:+.4f}'
            P(f'| {lab} | {hi} | {msp(d, p, hi)} | {msp(d, p, hi, m="rmse")} | {step} |')
            prev = cur
    P(VARNOTE)

    # ---- 13. companion analyses ---------------------------------------------- #
    P('\n## 13. Companion analyses\n')
    P('Two questions cannot be answered from aggregate metrics and have their '
      'own reports, generated from saved per-target predictions:\n')
    for f, what in (('OVERLAP_ANALYSIS.md',
                     'the **mechanism** (HANDOFF §6.1): every test target binned '
                     'by its distance to the nearest training example and by how '
                     'close in time the same vehicle appears in training, with '
                     'the protocol gap recomputed inside each bin. This is what '
                     'separates "the model memorised near-duplicates" from "the '
                     'model memorised the traffic regime".'),
                    ('MODES_ANALYSIS.md',
                     'whether the six modes are six futures or six copies '
                     '(HANDOFF §6.5): endpoint spread against a 3.7 m lane '
                     'width, effective number of modes, P(most-probable = best), '
                     'miss rate at 2 m, and calibration error.')):
        P(f'- [`{f}`]({f}) — ' + what + ('' if os.path.exists(f) else
                                         '  *(not yet generated)*'))

    txt = '\n'.join(L)
    with open('RESULTS_V3.md', 'w', encoding='utf-8') as fh:
        fh.write(txt)
    print(txt)
    print(f'\n-> written to RESULTS_V3.md  ({len(rows)} runs, {len(failed)} failed)')


if __name__ == '__main__':
    main()
