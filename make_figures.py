"""Publication figures for the leakage-controlled NGSIM benchmark.

Reads results_v3_*.jsonl directly (per-seed values, not the rounded markdown
tables) and writes vector PDF + 400-dpi PNG into figures/.

  fig1_leakage      (a) leakage penalty per config, with bootstrap CIs and the
                        physics baselines as a no-memorisation control
                    (b) rank slopegraph across the three protocols, Kendall tau
  fig2_robustness   the penalty recomputed on Savitzky-Golay kinematics

Colour: categorical slots 1-2 of the validated reference palette (blue/orange),
grey for de-emphasis. Identity is never colour-alone -- every mark is direct
labelled or legended.
"""
import itertools
import json
import os

import numpy as np
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from scipy import stats

from aggregate_v3 import (load, collect, vals, arr, holm, sd0, config_K,
                          PROTO_ORDER, BASELINES, SEG_ORDER, SEG_SITE)

OUT = 'figures'
RNG = np.random.default_rng(20260813)
NBOOT = 20000
# config name -> number of modes, filled in by main() from the result records.
# Needed because minADE_K is an oracle over K and must never rank across K.
KOF = {}

# --- palette (reference instance, light surface) ------------------------------ #
BLUE = '#2a78d6'     # slot 1 -- temporal protocol
ORANGE = '#eb6834'   # slot 2 -- agent-disjoint protocol
INK = '#0b0b0b'
INK2 = '#52514e'
MUTED = '#898781'
GRID = '#e1e0d9'
AXIS = '#c3c2b7'
SURFACE = '#ffffff'

PROTO_SHORT = {'random': 'Random\n(leaky)',
               'temporal': 'Temporal\nblocks',
               'agent': 'Agent-\ndisjoint'}

mpl.rcParams.update({
    'figure.facecolor': SURFACE,
    'axes.facecolor': SURFACE,
    'savefig.facecolor': SURFACE,
    'font.family': 'sans-serif',
    'font.sans-serif': ['DejaVu Sans', 'Arial', 'Helvetica'],
    'font.size': 8,
    'axes.labelsize': 8,
    'axes.titlesize': 8.5,
    'xtick.labelsize': 7.5,
    'ytick.labelsize': 7.5,
    'legend.fontsize': 7.5,
    'axes.edgecolor': AXIS,
    'axes.linewidth': 0.7,
    'xtick.color': MUTED,
    'ytick.color': MUTED,
    'xtick.major.width': 0.7,
    'ytick.major.width': 0.7,
    'text.color': INK,
    'axes.labelcolor': INK2,
    'pdf.fonttype': 42,          # embed TrueType, not Type 3 -- required by most venues
    'ps.fonttype': 42,
})


# --- statistics --------------------------------------------------------------- #
def pct_delta_ci(base, other, nboot=NBOOT):
    """Percent change of mean(other) vs mean(base), with a bootstrap 95% CI.

    The two arms are resampled independently: the splits are different objects,
    so a seed does not pair across them (same convention as aggregate_v3).

    The p-value is withheld (nan) when either arm has zero across-seed variance.
    That is not a hypothetical: `temporal` is seed-invariant and the analytic
    baselines are deterministic given a split, so CV and CA under `temporal` are
    ten identical numbers. A Welch test against a point mass reports certainty it
    has not earned. nan propagates to `sig = ph < 0.05` being False, so those
    marks render hollow -- which is the honest statement, since the physics
    baselines are drawn as a no-memorisation control, not as a tested claim.
    """
    b, o = arr(base), arr(other)
    point = 100 * (o.mean() - b.mean()) / b.mean()
    bb = RNG.choice(b, (nboot, b.size), replace=True).mean(1)
    oo = RNG.choice(o, (nboot, o.size), replace=True).mean(1)
    lo, hi = np.percentile(100 * (oo - bb) / bb, [2.5, 97.5])
    p = (float('nan') if (sd0(b) or sd0(o))
         else stats.ttest_ind(o, b, equal_var=False).pvalue)
    return point, lo, hi, p


def penalties(d, names):
    """name -> protocol -> (delta%, lo, hi, p_holm), Holm-corrected per protocol."""
    out = {n: {} for n in names}
    for p in ('temporal', 'agent'):
        raw = []
        for n in names:
            b, o = vals(d, 'random', n), vals(d, p, n)
            if len(b) < 2 or len(o) < 2:
                out[n][p] = None
                raw.append(np.nan)
                continue
            out[n][p] = list(pct_delta_ci(b, o))
            raw.append(out[n][p][3])
        for n, a in zip(names, holm(raw)):
            if out[n][p] is not None:
                out[n][p][3] = a
    return out


def label_of(n):
    """Config name exactly as it appears in the result tables."""
    return n


# --- figure 1 ----------------------------------------------------------------- #
def complete(d, names):
    """Configs with >=2 seeds under every protocol -- the file is appended to
    while experiments are still running, so half-finished cells must not enter
    a ranking or a penalty."""
    return [n for n in names
            if all(len(vals(d, p, n)) >= 2 for p in PROTO_ORDER)]


def fig1(d):
    names = complete(d, sorted({k[1] for k in d}))
    learned = [n for n in names if n not in BASELINES]
    pen = penalties(d, learned + [n for n in BASELINES if n in names])

    # order: biggest temporal penalty at the top
    learned = sorted(learned, key=lambda n: -pen[n]['temporal'][0])
    phys = [n for n in BASELINES if n in pen and pen[n]['temporal'] is not None]

    # y positions, with a gap between the learned block and the physics control
    ys, rows = {}, []
    y = 0.0
    for n in learned:
        ys[n] = y
        rows.append(n)
        y -= 1.0
    y -= 0.9
    sep = y + 0.45
    for n in phys:
        ys[n] = y
        rows.append(n)
        y -= 1.0

    fig = plt.figure(figsize=(7.16, 4.95))
    gs = fig.add_gridspec(1, 2, width_ratios=[1.06, 1.0], wspace=0.03,
                          left=0.176, right=0.997, top=0.822, bottom=0.135)
    ax = fig.add_subplot(gs[0, 0])
    bx = fig.add_subplot(gs[0, 1])

    # ---------------- panel (a): leakage penalty ---------------- #
    ax.axvspan(-100, 0, color=GRID, alpha=0.45, lw=0, zorder=0)
    for x in (10, 20, 30, 40):
        ax.axvline(x, color=GRID, lw=0.6, zorder=0)
    ax.axvline(0, color=AXIS, lw=1.0, zorder=1)

    off = 0.20
    for n in rows:
        for p, colour, s in (('temporal', BLUE, +off), ('agent', ORANGE, -off)):
            v = pen[n][p]
            if v is None:
                continue
            delta, lo, hi, ph = v
            yy = ys[n] + s
            sig = ph < 0.05
            ax.plot([lo, hi], [yy, yy], color=colour, lw=1.6, alpha=0.55,
                    solid_capstyle='round', zorder=2)
            ax.plot([delta], [yy], marker='o', ms=5.0, zorder=3,
                    mfc=colour if sig else SURFACE, mec=colour, mew=1.4)

    ax.axhline(sep, color=AXIS, lw=0.7, ls=(0, (3, 2)), zorder=1)
    ax.set_yticks([ys[n] for n in rows])
    ax.set_yticklabels([label_of(n) for n in rows], color=INK2)
    for t, n in zip(ax.get_yticklabels(), rows):
        if n in BASELINES:
            t.set_style('italic')
            t.set_color(MUTED)
    ax.set_ylim(min(ys.values()) - 0.8, max(ys.values()) + 1.7)
    ax.set_xlim(-17, 50)
    ax.set_xticks([-10, 0, 10, 20, 30, 40])
    ax.set_xticklabels(['−10', '0', '+10', '+20', '+30', '+40'])
    ax.set_xlabel('')
    ax.set_xlabel('change in test minADE$_6$ @ 5 s relative to the leaky random split  (%)\n'
                  'positive = the honest protocol is worse on this recording',
                  fontsize=7.6, linespacing=1.5)
    for sp in ('top', 'right', 'left'):
        ax.spines[sp].set_visible(False)
    ax.tick_params(axis='y', length=0)
    ax.tick_params(axis='x', length=3)

    # direct labels instead of a legend box -- placed in the clear band above
    # the first row, each over its own mark
    top = rows[0]
    ax.text(pen[top]['temporal'][0], ys[top] + 1.15, 'temporal blocks', color=BLUE,
            fontsize=7.8, ha='center', va='center', fontweight='bold')
    ax.text(pen[top]['agent'][0] - 1.2, ys[top] + 1.15, 'agent-disjoint', color=ORANGE,
            fontsize=7.8, ha='right', va='center', fontweight='bold')
    ax.text(49, sep - 1.0, 'physics baselines —\nnothing to memorise',
            fontsize=7, color=MUTED, style='italic', ha='right', va='center',
            linespacing=1.4)

    # ---------------- panel (b): rank slopegraph ---------------- #
    # K-MATCHED (HANDOFF sec.6.4).  minADE_6 is an oracle over K modes, so a
    # leaderboard mixing K=1 and K=6 cells is largely a leaderboard of K: every
    # K=6 cell outranks every K=1 cell by ~0.78 m regardless of architecture,
    # and a rank correlation computed over that mixture is partly measuring the
    # K=1/K=6 boundary rather than protocol-induced re-ordering.  Restricting to
    # K=6 makes the panel say what its caption claims it says.
    kranked = [n for n in learned if KOF.get(n) == 6] or learned
    ranks = {}
    for p in PROTO_ORDER:
        got = sorted((arr(vals(d, p, n)).mean(), n) for n in kranked)
        ranks[p] = {n: i + 1 for i, (_, n) in enumerate(got)}

    swing = {n: max(ranks[p][n] for p in PROTO_ORDER) -
                min(ranks[p][n] for p in PROTO_ORDER) for n in kranked}
    xs = [0, 1, 2]

    for n in kranked:
        y = [ranks[p][n] for p in PROTO_ORDER]
        big = swing[n] >= 3
        bx.plot(xs, y, color=BLUE if big else GRID, lw=1.7 if big else 1.2,
                zorder=3 if big else 2, solid_capstyle='round',
                alpha=1.0 if big else 0.95)
        bx.plot(xs, y, marker='o', ms=4.2 if big else 3.4, ls='none',
                mfc=BLUE if big else '#cfcec7', mec=SURFACE, mew=0.9,
                zorder=4 if big else 2)

    # every config labelled on the left; only the movers repeated on the right,
    # so identity is never carried by colour alone
    for n in kranked:
        big = swing[n] >= 3
        bx.text(-0.06, ranks['random'][n], f'{ranks["random"][n]}. {label_of(n)}',
                ha='right', va='center', fontsize=6.5,
                color=INK if big else MUTED, fontweight='bold' if big else 'normal')
        if big:
            bx.text(2.06, ranks['agent'][n], f'{ranks["agent"][n]}. {label_of(n)}',
                    ha='left', va='center', fontsize=6.5, color=INK,
                    fontweight='bold')

    for a, b in (('random', 'temporal'), ('temporal', 'agent')):
        t, _ = stats.kendalltau([ranks[a][n] for n in kranked],
                                [ranks[b][n] for n in kranked])
        bx.text((xs[PROTO_ORDER.index(a)] + xs[PROTO_ORDER.index(b)]) / 2, -0.25,
                f'$\\tau$ = {t:.2f}', ha='center', va='center',
                fontsize=8.2, color=INK2)

    bx.set_xlim(-1.28, 3.30)
    bx.set_ylim(len(kranked) + 1.1, -1.1)
    bx.set_xticks(xs)
    bx.set_xticklabels([PROTO_SHORT[p] for p in PROTO_ORDER], color=INK2,
                       fontsize=7.6)
    bx.set_yticks([])
    for sp in ('top', 'right', 'bottom', 'left'):
        bx.spines[sp].set_visible(False)
    bx.tick_params(length=0)
    bx.tick_params(axis='x', pad=7)

    fig.text(0.006, 0.955, '(a)', fontsize=9.5, fontweight='bold', color=INK)
    fig.text(0.041, 0.955, 'Splitting on identity costs nothing; splitting on time costs on this recording',
             fontsize=8.6, color=INK)
    fig.text(0.041, 0.908, 'mean Δ over 10 seeds, bootstrap 95% CI;\n'
             'hollow mark = n.s. after Holm correction',
             fontsize=7.1, color=MUTED, linespacing=1.45, va='top')
    fig.text(0.540, 0.955, '(b)', fontsize=9.5, fontweight='bold', color=INK)
    fig.text(0.575, 0.955, 'and it re-orders the leaderboard',
             fontsize=8.6, color=INK)
    fig.text(0.575, 0.908, 'rank 1 = best; bold = moves by ≥ 3 places;\n'
             'τ = Kendall rank correlation between protocols\n'
             'K-matched (K = 6 cells only)',
             fontsize=7.1, color=MUTED, linespacing=1.45, va='top')

    save(fig, 'fig1_leakage')
    return pen, ranks, swing


# --- figure 2 ----------------------------------------------------------------- #
def fig2(d, dsg):
    names = sorted({k[1] for k in dsg} & {k[1] for k in d})
    names = [n for n in complete(d, names) if n in complete(dsg, names)]
    praw = penalties(d, names)
    psg = penalties(dsg, names)
    keep = [n for n in names
            if praw[n]['temporal'] is not None and psg[n]['temporal'] is not None]
    keep.sort(key=lambda n: -praw[n]['temporal'][0])

    fig, ax = plt.subplots(figsize=(4.4, 3.0))
    fig.subplots_adjust(left=0.295, right=0.988, top=0.775, bottom=0.195)

    ax.axvspan(-100, 0, color=GRID, alpha=0.45, lw=0, zorder=0)
    for x in (10, 20, 30, 40, 50):
        ax.axvline(x, color=GRID, lw=0.6, zorder=0)
    ax.axvline(0, color=AXIS, lw=1.0, zorder=1)

    ys = np.arange(len(keep))[::-1].astype(float)
    for n, y in zip(keep, ys):
        a = praw[n]['temporal'][0]
        b = psg[n]['temporal'][0]
        ax.plot([a, b], [y, y], color='#cfcec7', lw=1.6, zorder=2,
                solid_capstyle='round')
        ax.plot([a], [y], marker='o', ms=5.0, mfc=SURFACE, mec=BLUE, mew=1.5,
                zorder=3)
        ax.plot([b], [y], marker='o', ms=5.0, mfc=BLUE, mec=SURFACE, mew=0.8,
                zorder=4)

    ax.set_yticks(ys)
    ax.set_yticklabels([label_of(n) for n in keep], color=INK2, fontsize=7.2)
    for t, n in zip(ax.get_yticklabels(), keep):
        if n in BASELINES:
            t.set_style('italic')
            t.set_color(MUTED)
    ax.set_ylim(-0.8, len(keep) + 0.5)
    ax.set_xlim(-16, 54)
    ax.set_xticks([-10, 0, 10, 20, 30, 40, 50])
    ax.set_xticklabels(['−10', '0', '+10', '+20', '+30', '+40', '+50'])
    ax.set_xlabel('temporal-split penalty in minADE$_6$ @ 5 s  (%)', fontsize=7.6)
    for sp in ('top', 'right', 'left'):
        ax.spines[sp].set_visible(False)
    ax.tick_params(axis='y', length=0)
    ax.tick_params(axis='x', length=3)

    ax.legend(handles=[
        Line2D([], [], ls='none', marker='o', ms=5, mfc=SURFACE, mec=BLUE,
               mew=1.5, label='finite differences (published)'),
        Line2D([], [], ls='none', marker='o', ms=5, mfc=BLUE, mec=SURFACE,
               mew=0.8, label='Savitzky–Golay, 1.1 s cubic')],
        loc='upper left', frameon=False, handlelength=0.9, borderpad=0.15,
        handletextpad=0.5, labelspacing=0.35, fontsize=7,
        labelcolor=INK2)

    fig.text(0.012, 0.955, 'The protocol gap survives de-noised kinematics',
             fontsize=8.6, color=INK, va='top')
    fig.text(0.012, 0.895, 'temporal-split penalty recomputed after replacing finite\n'
             'differences with Savitzky–Golay differentiation',
             fontsize=7.1, color=MUTED, va='top', linespacing=1.45)

    save(fig, 'fig2_robustness')
    return praw, psg, keep


# --- figure 3: does the penalty replicate across segments? -------------------- #
def fig3(rows):
    """One quarter hour of US-101 is an anecdote; six segments across two
    freeways is a result. Each mark is an independent replication of the
    temporal penalty on a different NGSIM recording."""
    seg_tags = sorted({r['cfg'].get('tag', '') for r in rows
                       if str(r['cfg'].get('tag', '')).startswith('seg_')})
    if not seg_tags:
        print('fig3 skipped: no per-segment results yet')
        return None
    segs = {t[4:]: collect(rows, t) for t in seg_tags}
    order = [s for s in SEG_ORDER if s in segs] + \
            [s for s in sorted(segs) if s not in SEG_ORDER]
    cfgs = sorted({k[1] for s in segs.values() for k in s if k[1] not in BASELINES})
    if not cfgs:
        print('fig3 skipped: no learned configs in the per-segment results')
        return None

    nrow = max(len(order), 2)
    fig, (ax, bx) = plt.subplots(
        1, 2, figsize=(7.16, 0.46 * nrow + 2.1),
        gridspec_kw=dict(width_ratios=[1.0, 1.0], wspace=0.14,
                         left=0.215, right=0.985,
                         top=1 - 1.35 / (0.46 * nrow + 2.1),
                         bottom=0.95 / (0.46 * nrow + 2.1)))

    for axis, metric, xlabel in (
            (ax, 'ade', 'Δ minADE$_6$ @ 5 s  (%)'),
            (bx, 'rmse', 'Δ most-probable RMSE @ 5 s  (%)')):
        # The "worse under the honest protocol" half is shaded, but the span is
        # drawn wide and the limits are set from the data afterwards: letting
        # axvspan drive autoscaling stretches the axis to -100% and squeezes
        # every real value into the right-hand tenth of the panel.
        axis.axvspan(-500, 0, color=GRID, alpha=0.45, lw=0, zorder=0)
        axis.axvline(0, color=AXIS, lw=1.0, zorder=1)
        allv = []
        seen = []
        for yi, s in enumerate(order):
            ds = segs[s]
            y = -yi
            per = []
            for ci, c in enumerate(cfgs):
                b = vals(ds, 'random', c, m=metric)
                t = vals(ds, 'temporal', c, m=metric)
                if not b or not t:
                    continue
                delta = 100 * (arr(t).mean() - arr(b).mean()) / arr(b).mean()
                per.append(delta)
                # jitter configs vertically inside the segment's row so that
                # every replication is visible rather than overplotted
                off = (ci - (len(cfgs) - 1) / 2) * 0.16
                axis.plot([delta], [y + off], marker='o', ms=3.4, ls='none',
                          mfc=SURFACE, mec=BLUE, mew=1.1, zorder=3)
            if per:
                allv += per
                seen += per
                axis.plot([np.mean(per)], [y], marker='D', ms=5.2, ls='none',
                          mfc=ORANGE, mec=SURFACE, mew=0.8, zorder=4)
        if allv:
            axis.axvline(np.mean(allv), color=ORANGE, lw=0.9,
                         ls=(0, (4, 2)), zorder=2, alpha=0.8)
        axis.set_yticks([-i for i in range(len(order))])
        axis.set_yticklabels([f'{s}  ({SEG_SITE.get(s, "?")})' for s in order],
                             color=INK2, fontsize=7.2)
        axis.set_ylim(-len(order) + 0.35, 0.75)
        if seen:
            lo, hi = min(seen + [0.0]), max(seen + [0.0])
            pad = max(0.08 * (hi - lo), 2.0)
            axis.set_xlim(lo - pad, hi + pad)
        axis.set_xlabel(xlabel, fontsize=7.6)
        for sp in ('top', 'right', 'left'):
            axis.spines[sp].set_visible(False)
        axis.tick_params(axis='y', length=0)
        axis.tick_params(axis='x', length=3)
    bx.set_yticklabels([])

    h = 0.46 * nrow + 2.1
    y1, y2 = 1 - 0.34 / h, 1 - 0.60 / h
    fig.text(0.006, y1, '(a)', fontsize=9.5, fontweight='bold', color=INK)
    fig.text(0.041, y1, 'The temporal penalty varies by segment and does not separate from zero',
             fontsize=8.6, color=INK)
    fig.text(0.041, y2,
             'hollow circle = one config; orange diamond = segment mean;\n'
             'dashed line = mean over all segments and configs',
             fontsize=7.1, color=MUTED, linespacing=1.45, va='top')
    fig.text(0.545, y1, '(b)', fontsize=9.5, fontweight='bold', color=INK)
    fig.text(0.580, y1, 'and it is not an artefact of the oracle metric',
             fontsize=8.6, color=INK)
    save(fig, 'fig3_cross_segment')
    return order


# --- figure 4: the mechanism -------------------------------------------------- #
def fig4(path='overlap_analysis.json'):
    """Error against distance-to-nearest-training-example, per protocol.

    This is the figure that decides between the paper's two candidate
    mechanisms. A random-protocol curve that rises steeply from left to right,
    with the protocol gap closing on the right, is memorisation of
    near-duplicates. Three roughly parallel curves are distribution shift --
    and then vehicle-ID splitting, the field's usual remedy, demonstrably does
    not address it.
    """
    if not os.path.exists(path):
        print(f'fig4 skipped: {path} not present yet')
        return None
    with open(path, encoding='utf-8') as fh:
        blob = json.load(fh)
    runs = blob.get('runs', [])
    if not runs:
        print('fig4 skipped: no runs in the overlap analysis')
        return None
    cfgs = sorted({r['config'] for r in runs})
    protos = [p for p in PROTO_ORDER if any(r['protocol'] == p for r in runs)]
    colours = {'random': MUTED, 'temporal': BLUE, 'agent': ORANGE}

    fig, axes = plt.subplots(1, len(cfgs), figsize=(2.4 * len(cfgs) + 0.9, 2.9),
                             squeeze=False, sharey=True)
    axes = axes[0]
    for axis, c in zip(axes, cfgs):
        for p in protos:
            sel = [r for r in runs if r['config'] == c and r['protocol'] == p]
            if not sel:
                continue
            per = np.array([[b['err'] for b in r['d_in_bins']] for r in sel], float)
            x = np.array([[b['x'] for b in r['d_in_bins']] for r in sel], float)
            with np.errstate(invalid='ignore'):
                mu, xx = np.nanmean(per, 0), np.nanmean(x, 0)
            ok = ~np.isnan(mu)
            axis.plot(xx[ok], mu[ok], color=colours.get(p, INK2), lw=1.6,
                      marker='o', ms=3.2, mec=SURFACE, mew=0.7,
                      label=p, zorder=3)
        axis.set_title(c, fontsize=8, color=INK)
        axis.set_xlabel('distance to nearest\ntraining example  (d$_{in}$)',
                        fontsize=7.3, linespacing=1.4)
        axis.grid(axis='y', color=GRID, lw=0.6)
        axis.set_axisbelow(True)
        for sp in ('top', 'right'):
            axis.spines[sp].set_visible(False)
    axes[0].set_ylabel('test minADE$_6$ @ 5 s  (m)', fontsize=7.6)
    axes[-1].legend(frameon=False, fontsize=7.2, loc='upper left')
    fig.suptitle('Error vs distance to the nearest training example',
                 fontsize=8.8, color=INK, x=0.01, ha='left', y=0.99)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    save(fig, 'fig4_overlap_mechanism')
    return cfgs


def save(fig, stem):
    os.makedirs(OUT, exist_ok=True)
    for ext, kw in (('pdf', {}), ('png', {'dpi': 400})):
        fig.savefig(os.path.join(OUT, f'{stem}.{ext}'), **kw)
    plt.close(fig)
    print(f'wrote {OUT}/{stem}.pdf and .png')


def main():
    global KOF
    rows, _ = load()
    KOF = config_K(rows)
    d, dsg = collect(rows, 'raw'), collect(rows, 'sg')
    pen, ranks, swing = fig1(d)
    fig2(d, dsg)
    fig3(rows)
    fig4()

    print('\ntemporal penalty (delta%, 95% CI, Holm p):')
    for n in sorted(pen, key=lambda n: -(pen[n]['temporal'] or [0])[0]):
        t, a = pen[n]['temporal'], pen[n]['agent']
        if t is None:
            continue
        print(f'  {n:<22} temporal {t[0]:+6.1f}% [{t[1]:+5.1f},{t[2]:+5.1f}] '
              f'p={t[3]:.2g}   agent {a[0]:+6.1f}% [{a[1]:+5.1f},{a[2]:+5.1f}] '
              f'p={a[3]:.2g}')
    print('\nrank swing:', {n: swing[n] for n in sorted(swing, key=lambda x: -swing[x])})
    # Completion sentinel: the scheduler decides success on a printed string,
    # never on the exit code (HANDOFF sec.5.2).
    print('[figures] FIGURES DONE', flush=True)


if __name__ == '__main__':
    main()
