"""Overlap stratification: does the leaky protocol win by memorising? (HANDOFF sec.6.1)

THE QUESTION
------------
The benchmark establishes that replacing the random split with a temporal one
costs 14-39% minADE, while replacing it with an agent-disjoint one costs
nothing.  HANDOFF sec.4.1 *infers* from that pattern that the penalty is
temporal distribution shift rather than near-duplicate memorisation.  Inference
is not demonstration, and a reviewer is entitled to say so.  This script
demonstrates it, by the method of

    Luca, Pappalardo, Lepri & Barlacchi, "Trajectory test-train overlap in
    next-location prediction datasets", Machine Learning 112 (2023) 4597-4634
    (arXiv:2203.03208)

transplanted from discrete next-location prediction to continuous vehicle
trajectories.  Luca et al. stratify a test set by how much each test trajectory
overlaps the training set (Jaccard, LCSS, overlap-from-the-end over discrete
location tokens) and show that predictors' apparent skill is concentrated in the
high-overlap stratum.  Continuous highway trajectories have no location tokens,
so the discrete similarity measures do not transfer; the continuous analogue is
distance to the nearest training example in the space the model actually reads.

THREE OVERLAP MEASURES, EACH ANSWERING A DIFFERENT OBJECTION
------------------------------------------------------------
d_in    Euclidean distance from a test target's 30-frame history to the nearest
        *training target's* history, in the corpus-standardised feature space --
        which is, channel for channel, the model's own input.  This is the
        retrieval key: the smaller it is, the more a nearest-neighbour lookup
        could substitute for prediction.  Reported per-channel (divided by
        sqrt(HIST*NODE_IN)) so the units are "standard deviations of a typical
        feature", not an arbitrary 180-dimensional norm.

d_fut   Distance between the test target's ground-truth future and the future of
        that same nearest neighbour, in metres, averaged over the 5 s horizon.
        This is what makes d_in mean something.  A small d_in with a large d_fut
        is a near-duplicate input with a different answer -- memorisation would
        not help.  A small d_in with a small d_fut is a copyable answer sitting
        in the training set.  d_fut is also the error a pure 1-NN retrieval
        predictor would make, so it is a genuine baseline, not just a diagnostic.

dt_vid  Minimum |anchor difference|, in frames, between a test target and any
        training scene in which the SAME vehicle is a target.  This is defect D1
        stated exactly: under `random` the same vehicle typically recurs 5 frames
        (0.5 s) away with 45 of its 50 future points identical; under `temporal`
        it is >= 80 frames away by construction; under `agent` it never occurs at
        all.  No modelling assumption enters this measure -- it is a fact about
        the split.

WHAT THE OUTCOMES MEAN
----------------------
Both are publishable, which is why this is worth running:

  * If error rises with d_in under `random` -- and especially if the random
    protocol's advantage is concentrated in the low-d_in / low-dt_vid strata --
    then the inflation is memorisation of near-duplicates, and vehicle-ID
    splitting is the right fix.
  * If error is flat in d_in, and the random-vs-temporal gap survives *within*
    every stratum, then near-duplicates are not the mechanism.  The penalty is
    then regime shift, and the field's usual fix -- splitting by vehicle ID --
    demonstrably does not address it.  The agent-protocol result (which costs
    nothing) already points this way; this makes it an argument instead of a
    coincidence.

Consumes the prediction dumps written by `train_v3.py --save-preds`, which carry
each test target's scene index and vehicle ID precisely so that it can be joined
back to the corpus here.  Splits are recomputed rather than stored: the
splitters are pure functions of (scenes, seed), so recomputation is exact and
costs a second.

Statistics: per-target errors within one run are not independent (targets share
scenes and vehicles), so no test is run over the ~30,000 rows -- that would
manufacture significance from sample size.  Every summary statistic is reduced
to ONE number per (protocol, config, seed) run, and the tests are across seeds.
"""
import argparse, glob, json, os, re, sys, warnings
import numpy as np
import torch

# The report contains typographic characters (₆, ±, ⇒, —) that the Windows
# console code page cannot encode. The .md file is written as UTF-8 regardless,
# but an unguarded print() of the same text to a cp1252 console raises
# UnicodeEncodeError *after* the file is written and *before* the completion
# sentinel is emitted -- so the scheduler records a finished stage as failed and
# re-runs it every 15 minutes for ever. That is not hypothetical: it is exactly
# what happened on the 2026-08-14 weekend run, and aggregate_v3.py carries the
# same guard for the same reason.
try:
    sys.stdout.reconfigure(errors='replace')
    sys.stderr.reconfigure(errors='replace')
except (AttributeError, ValueError):
    pass

# A protocol can leave a stratum empty -- that is a result, not a fault (the
# temporal split's 80-frame buffer empties the first five dt_vid columns by
# construction), and nanmean over it is exactly the intended behaviour.
warnings.filterwarnings('ignore', message='Mean of empty slice')

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import train_v3 as T

try:
    from scipy import stats as sstats
except ImportError:                                    # analysis degrades, not dies
    sstats = None

PRED_RE = re.compile(r'^(?P<tag>.+?)__(?P<protocol>[a-z]+)__(?P<name>.+?)__s(?P<seed>\d+)\.preds\.pt$')
NBINS = 10


def target_index(scenes, part):
    """(scene_idx, vid, anchor, row) for every target node in a split partition.

    `row` is the target's position within its scene's node ordering, which is
    what indexes into the scene's `x` and `y` tensors.
    """
    sidx, vids, anchors, rows = [], [], [], []
    for i, m in part:
        s = scenes[i]
        v = s['vid']
        sel = torch.arange(v.numel()) if m is None else torch.arange(v.numel())[m]
        if sel.numel() == 0:
            continue
        sidx.append(torch.full((sel.numel(),), i, dtype=torch.long))
        vids.append(v[sel])
        anchors.append(torch.full((sel.numel(),), int(s['anchor']), dtype=torch.long))
        rows.append(sel)
    if not sidx:
        return (torch.zeros(0, dtype=torch.long),) * 4
    return (torch.cat(sidx), torch.cat(vids), torch.cat(anchors), torch.cat(rows))


def gather_feats(scenes, sidx, rows):
    """Histories (n, HIST*NODE_IN) and futures (n, FUT*2) for a target list."""
    X = torch.empty(sidx.numel(), T.HIST * T.NODE_IN, dtype=torch.float32)
    Y = torch.empty(sidx.numel(), T.FUT * 2, dtype=torch.float32)
    order = torch.argsort(sidx)
    k = 0
    while k < order.numel():
        j = k
        i = int(sidx[order[k]])
        while j < order.numel() and int(sidx[order[j]]) == i:
            j += 1
        sel = order[k:j]
        r = rows[sel]
        X[sel] = scenes[i]['x'][r]
        Y[sel] = scenes[i]['y'][r]
        k = j
    return X, Y


@torch.no_grad()
def nearest(train_X, train_Y, test_X, test_Y, device, chunk=2048):
    """For each test row: nearest training row by history, and that neighbour's
    future error.  Brute force -- exact, and 30k x 140k x 180 is a few seconds
    of GPU time, which is cheaper than being asked at review time whether an
    approximate index changed the conclusion."""
    tr = train_X.to(device)
    trY = train_Y.to(device).view(train_Y.size(0), T.FUT, 2)
    tr_sq = (tr * tr).sum(1)
    d_in = torch.empty(test_X.size(0))
    d_fut = torch.empty(test_X.size(0))
    nn_idx = torch.empty(test_X.size(0), dtype=torch.long)
    scale = float(np.sqrt(T.HIST * T.NODE_IN))
    for k in range(0, test_X.size(0), chunk):
        q = test_X[k:k + chunk].to(device)
        qY = test_Y[k:k + chunk].to(device).view(-1, T.FUT, 2)
        # ||a-b||^2 = ||a||^2 - 2a.b + ||b||^2; clamp kills the -1e-6 that
        # catastrophic cancellation produces for exact duplicates.
        d2 = ((q * q).sum(1, keepdim=True) - 2 * q @ tr.T + tr_sq[None, :]).clamp_min_(0)
        best = d2.argmin(1)
        d_in[k:k + chunk] = (d2.gather(1, best[:, None]).squeeze(1).sqrt() / scale).cpu()
        d_fut[k:k + chunk] = torch.norm(qY - trY[best], dim=-1).mean(-1).cpu()
        nn_idx[k:k + chunk] = best.cpu()
        del d2
    del tr, trY, tr_sq
    if device.type == 'cuda':
        torch.cuda.empty_cache()
    return d_in, d_fut, nn_idx


def dt_same_vehicle(tr_vids, tr_anchors, te_vids, te_anchors):
    """Frames to the nearest training appearance of the SAME vehicle as a target.

    inf where the vehicle is never a training target -- which is the whole point
    of the agent protocol, and must stay distinguishable from "very far away"
    rather than being silently clipped to a large number.
    """
    by_vid = {}
    order = np.argsort(tr_vids)
    tv, ta = tr_vids[order], tr_anchors[order]
    start = 0
    for k in range(1, len(tv) + 1):
        if k == len(tv) or tv[k] != tv[start]:
            by_vid[int(tv[start])] = np.sort(ta[start:k])
            start = k
    out = np.full(len(te_vids), np.inf, dtype=np.float64)
    for k, (v, an) in enumerate(zip(te_vids, te_anchors)):
        arr = by_vid.get(int(v))
        if arr is None:
            continue
        j = np.searchsorted(arr, an)
        cands = []
        if j < len(arr):
            cands.append(abs(arr[j] - an))
        if j > 0:
            cands.append(abs(an - arr[j - 1]))
        out[k] = min(cands)
    return out


def binstats(x, err, edges):
    """Mean error and count per bin, with the bin's own mean x."""
    idx = np.clip(np.digitize(x, edges[1:-1]), 0, len(edges) - 2)
    rows = []
    for b in range(len(edges) - 1):
        m = idx == b
        rows.append(dict(bin=b, n=int(m.sum()),
                         x=float(np.mean(x[m])) if m.any() else float('nan'),
                         err=float(np.mean(err[m])) if m.any() else float('nan')))
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--pred-dir', required=True)
    ap.add_argument('--data', required=True, help='the corpus the dumps were produced from')
    ap.add_argument('--out', default='overlap_analysis.json')
    ap.add_argument('--md', default='OVERLAP_ANALYSIS.md')
    a = ap.parse_args()

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    blob = torch.load(a.data, weights_only=False)
    scenes = blob['scenes']
    print(f'[overlap] corpus={a.data} scenes={len(scenes)} device={device}', flush=True)

    files = sorted(glob.glob(os.path.join(a.pred_dir, '*.preds.pt')))
    jobs = []
    for p in files:
        m = PRED_RE.match(os.path.basename(p))
        if m:
            d = m.groupdict(); d['seed'] = int(d['seed']); d['path'] = p
            jobs.append(d)
    print(f'[overlap] prediction dumps={len(jobs)}', flush=True)
    if not jobs:
        print('[overlap] STAGE DONE -> nothing to do'); return

    # Overlap geometry depends on (protocol, seed) only, never on the config, so
    # the expensive nearest-neighbour pass is computed once per split and shared
    # by every config trained on it.
    geo = {}
    records = []
    for j in jobs:
        key = (j['protocol'], j['seed'])
        if key not in geo:
            parts = T.SPLITTERS[j['protocol']](scenes, j['seed'])
            tr_s, tr_v, tr_a, tr_r = target_index(scenes, parts[0])
            te_s, te_v, te_a, te_r = target_index(scenes, parts[2])
            trX, trY = gather_feats(scenes, tr_s, tr_r)
            teX, teY = gather_feats(scenes, te_s, te_r)
            d_in, d_fut, _ = nearest(trX, trY, teX, teY, device)
            dtv = dt_same_vehicle(tr_v.numpy(), tr_a.numpy(), te_v.numpy(), te_a.numpy())
            geo[key] = dict(
                sidx=te_s.numpy(), vid=te_v.numpy(),
                d_in=d_in.numpy(), d_fut=d_fut.numpy(), dt_vid=dtv,
                n_train=int(tr_s.numel()), n_test=int(te_s.numel()))
            frac_dup = float((dtv <= 5).mean())
            print(f'[overlap] {j["protocol"]:9s} seed={j["seed"]} '
                  f'train={tr_s.numel()} test={te_s.numel()} '
                  f'd_in p50={np.median(d_in.numpy()):.4f} '
                  f'd_fut p50={np.median(d_fut.numpy()):.3f} m '
                  f'same-vehicle-within-0.5s={100*frac_dup:.1f}%', flush=True)
        g = geo[key]

        pr = torch.load(j['path'], weights_only=False, map_location='cpu')
        # The dump and the recomputed split must describe the same target set in
        # the same order.  They are built by the same code path, but an assert is
        # cheap and a silently misaligned join would corrupt every number below
        # while still producing a plausible-looking table.
        if (len(pr['sidx']) != len(g['sidx'])
                or not np.array_equal(pr['sidx'].numpy(), g['sidx'])
                or not np.array_equal(pr['vid'].numpy(), g['vid'])):
            print(f'[overlap] SKIP {os.path.basename(j["path"])}: target list does '
                  f'not match the recomputed split '
                  f'({len(pr["sidx"])} vs {len(g["sidx"])})', flush=True)
            continue
        records.append(dict(j, err=pr['ade5'].numpy(), mp=pr['mp_fde5'].numpy(),
                            d_in=g['d_in'], d_fut=g['d_fut'], dt_vid=g['dt_vid']))

    if not records:
        print('[overlap] STAGE DONE -> no dumps could be joined to a split'); return

    # Shared bin edges across every protocol, so the curves are readable on one
    # axis.  Per-protocol deciles would put a different quantity on each x-axis
    # and the comparison -- which is the entire point -- would be meaningless.
    pooled = np.concatenate([r['d_in'] for r in records])
    edges = np.unique(np.quantile(pooled, np.linspace(0, 1, NBINS + 1)))
    edges[0], edges[-1] = -np.inf, np.inf
    # "never a training target" is mapped to the sentinel 1e9 and given its own
    # final bin: collapsing it into ">= 8 s" would merge the agent protocol's
    # entire test set with the temporal protocol's ordinary far-apart targets,
    # which are different conditions and the comparison of them is the result.
    NEVER = 1e9
    DT_EDGES = [-0.5, 5.5, 10.5, 20.5, 40.5, 79.5, 1e8, np.inf]
    DT_LABEL = ['<=0.5 s', '0.6-1.0 s', '1.1-2.0 s', '2.1-4.0 s', '4.1-7.9 s',
                '>=8.0 s', 'vehicle never in train']

    def dt_binned(r):
        return binstats(np.where(np.isinf(r['dt_vid']), NEVER, r['dt_vid']),
                        r['err'], np.array(DT_EDGES))

    def spearman(r):
        if sstats is None:
            return float('nan')
        return float(sstats.spearmanr(r['d_in'], r['err']).statistic)

    out = dict(corpus=a.data, n_bins=int(len(edges) - 1),
               bin_edges=[float(x) for x in edges], runs=[])
    for r in records:
        out['runs'].append(dict(
            protocol=r['protocol'], config=r['name'], seed=r['seed'], tag=r['tag'],
            n_test=int(len(r['err'])),
            mean_err=float(r['err'].mean()),
            retrieval_1nn_err=float(r['d_fut'].mean()),
            frac_dup_halfsec=float((r['dt_vid'] <= 5).mean()),
            frac_vehicle_unseen=float(np.isinf(r['dt_vid']).mean()),
            d_in_bins=binstats(r['d_in'], r['err'], edges),
            dt_bins=dt_binned(r),
            spearman_d_in=spearman(r)))
    with open(a.out, 'w', encoding='utf-8') as fh:
        json.dump(out, fh, indent=1)

    # ---------------------------------------------------------------- report -- #
    L = []
    P = L.append
    P('# Overlap stratification — is the leaky protocol memorising?\n')
    P(f'Corpus `{os.path.basename(a.data)}`. '
      f'Method after Luca et al., *Machine Learning* 112 (2023) '
      f'(arXiv:2203.03208), adapted from discrete next-location tokens to '
      f'continuous trajectories: each test target is scored by its distance to '
      f'the nearest **training** target in the model\'s own input space.\n')
    P('`d_in` is per-channel RMS distance in standardised history space '
      '(dimensionless). `d_fut` is the 5 s-averaged displacement between the '
      'test target\'s true future and its nearest training neighbour\'s future, '
      'in metres — i.e. the error a pure 1-nearest-neighbour retrieval '
      'predictor would make. Errors are minADE₆ over 5 s.\n')

    protos = [p for p in ('random', 'temporal', 'agent')
              if any(r['protocol'] == p for r in records)]
    cfgs = sorted({r['name'] for r in records})

    P('\n## 1. How much overlap does each protocol actually leave?\n')
    P('This table contains no model output. It is a property of the split.\n')
    P('| protocol | test targets | same vehicle within 0.5 s | vehicle never in train | '
      'median d_in | median d_fut (m) | 1-NN retrieval minADE (m) |')
    P('|---|---|---|---|---|---|---|')
    for p in protos:
        rs = [r for r in records if r['protocol'] == p]
        seen = {}
        for r in rs:                       # geometry is per (protocol, seed)
            seen[r['seed']] = r
        rr = list(seen.values())
        P(f'| {p} | {int(np.mean([len(r["err"]) for r in rr]))} | '
          f'{100*np.mean([(r["dt_vid"] <= 5).mean() for r in rr]):.1f}% | '
          f'{100*np.mean([np.isinf(r["dt_vid"]).mean() for r in rr]):.1f}% | '
          f'{np.mean([np.median(r["d_in"]) for r in rr]):.4f} | '
          f'{np.mean([np.median(r["d_fut"]) for r in rr]):.3f} | '
          f'{np.mean([r["d_fut"].mean() for r in rr]):.3f} |')

    P('\n## 2. Error vs distance-to-nearest-training-example (deciles of pooled d_in)\n')
    P('If the leaky protocol wins by memorising near-duplicates, its advantage '
      'must be concentrated in the left-hand bins and must shrink to nothing on '
      'the right. A flat profile falsifies the memorisation account.\n')
    for c in cfgs:
        P(f'\n**{c}** — mean minADE₆@5 s per decile (mean over seeds)\n')
        P('| protocol | ' + ' | '.join(f'D{i+1}' for i in range(len(edges) - 1))
          + ' | D10−D1 |')
        P('|---' * (len(edges) + 1) + '|')
        for p in protos:
            rs = [r for r in records if r['protocol'] == p and r['name'] == c]
            if not rs:
                continue
            per = np.array([[b['err'] for b in binstats(r['d_in'], r['err'], edges)]
                            for r in rs], float)
            mu = np.nanmean(per, 0)
            gap = mu[-1] - mu[0]
            P(f'| {p} | ' + ' | '.join('—' if np.isnan(v) else f'{v:.3f}' for v in mu)
              + f' | {gap:+.3f} |')
        P('\n| protocol | n per decile (mean over seeds) |')
        P('|---|---|')
        for p in protos:
            rs = [r for r in records if r['protocol'] == p and r['name'] == c]
            if not rs:
                continue
            per = np.array([[b['n'] for b in binstats(r['d_in'], r['err'], edges)]
                            for r in rs], float).mean(0)
            P(f'| {p} | ' + ', '.join(f'{int(v)}' for v in per) + ' |')

    P('\n## 3. Error vs proximity of the same vehicle in training (defect D1, directly)\n')
    P('`dt_vid` is how far, in time, the nearest training appearance of the '
      '*same vehicle* is. Under `random`, consecutive anchors are 0.5 s apart '
      'and share 45 of 50 future points, so most test targets sit in the first '
      'column. Under `temporal` the 80-frame buffer makes the first five columns '
      'empty by construction. Under `agent` every target is in the last column. '
      'The comparison that matters is **down** each column: same overlap '
      'condition, different protocol.\n')
    for c in cfgs:
        P(f'\n**{c}** — mean minADE₆@5 s\n')
        P('| protocol | ' + ' | '.join(DT_LABEL) + ' |')
        P('|---' * (len(DT_LABEL) + 1) + '|')
        for p in protos:
            rs = [r for r in records if r['protocol'] == p and r['name'] == c]
            if not rs:
                continue
            binned = [dt_binned(r) for r in rs]
            per = np.array([[b['err'] for b in bb] for bb in binned], float)
            n = np.array([[b['n'] for b in bb] for bb in binned], float).mean(0)
            mu = np.nanmean(per, 0)
            P(f'| {p} | ' + ' | '.join(
                '—' if (np.isnan(v) or c_ < 1) else f'{v:.3f} <sub>({int(c_)})</sub>'
                for v, c_ in zip(mu, n)) + ' |')

    P('\n## 4. Verdict\n')
    for c in cfgs:
        rows = []
        for p in protos:
            rs = [r for r in records if r['protocol'] == p and r['name'] == c]
            if not rs:
                continue
            per = np.array([[b['err'] for b in binstats(r['d_in'], r['err'], edges)]
                            for r in rs], float)
            d1 = np.nanmean(per[:, 0]); d10 = np.nanmean(per[:, -1])
            rho = float(np.nanmean([spearman(r) for r in rs]))
            rows.append((p, d1, d10, d10 - d1, rho))
        if not rows:
            continue
        P(f'\n**{c}**\n')
        P('| protocol | D1 (most overlapping) | D10 (least) | slope D10−D1 | Spearman ρ(d_in, err) |')
        P('|---|---|---|---|---|')
        for p, d1, d10, gap, rho in rows:
            P(f'| {p} | {d1:.3f} | {d10:.3f} | {gap:+.3f} | {rho:+.3f} |')
        rnd = next((r for r in rows if r[0] == 'random'), None)
        tmp = next((r for r in rows if r[0] == 'temporal'), None)
        if rnd and tmp:
            near = tmp[1] - rnd[1]
            far = tmp[2] - rnd[2]
            P(f'\nrandom→temporal penalty in the MOST-overlapping decile: '
              f'**{near:+.3f} m**; in the LEAST-overlapping decile: **{far:+.3f} m**. '
              + ('Concentrated in the overlapping stratum ⇒ memorisation.'
                 if near > 1.5 * max(far, 1e-9) else
                 'Present across strata ⇒ the penalty is not near-duplicate '
                 'memorisation; it is distribution shift, which vehicle-ID '
                 'splitting does not fix.'))

    with open(a.md, 'w', encoding='utf-8') as fh:
        fh.write('\n'.join(L))
    print('\n'.join(L))
    print(f'\n-> written to {a.md} and {a.out}')
    print(f'[overlap] STAGE DONE -> {a.md}')


if __name__ == '__main__':
    main()
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(0)
