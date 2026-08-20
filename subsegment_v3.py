"""Error as a function of distribution distance, one training block per model.

WHY THIS EXPERIMENT REPLACES THE WEAKEST TABLE IN THE PROJECT
-------------------------------------------------------------
RESULTS_V3.md sec.9 measures the temporal-protocol penalty once per segment and
gets +14%, +3.6%, +6.7%, +7.4%, -2.0%, -4.4%: mean +4.2% +- 6.7%, p = 0.185.
REGIME_SHIFT.md then asks whether that spread tracks how much each recording's
traffic regime changes, and finds Pearson r = +0.735 -- which collapses to
-0.549 when `us101_0750` alone is dropped. Six points, one of them extreme, is
not a dose-response curve. Both files are honest about this and neither can be
claimed.

The defect is the experimental design, not the analysis: one number per
recording gives n = 6, and the six values of the explanatory variable are one
extreme and five clustered points. So change the design.

    Cut each recording into Q contiguous blocks. Train on ONE block. Evaluate on
    every block, including a held-out slice of the training block itself.

Now every (train block, test block) pair is a data point and the distance
between their distributions is measured directly, spanning a continuous range
instead of six clustered values. With Q = 4 and six segments that is
6 x 4 x 3 = 72 shifted pairs plus 24 zero-shift references per (config, seed).

WHAT THIS CONTROLS THAT SEC.9 DOES NOT
--------------------------------------
* Training-set size, PARTIALLY -- read this before citing the design.  A
  70/15/15 temporal split trains on 70% of a recording; a random split trains on
  a differently-composed 70%. Here every model sees exactly one block, which is
  far better controlled, but NOT constant: `blocks()` below cuts equal FRAME
  SPANS, and vehicle density varies over a 15-minute recording, so equal spans
  of time hold unequal numbers of targets -- measured at 37% to 98% spread
  within a single recording (SUBSEG_ANALYSIS.md sec.1). Block size is therefore
  a live covariate, not a controlled one. subseg_analysis.py sec.6 tests it as a
  second regressor and the distance slope survives (+3.62 -> +4.51 %/(m/s), 6/6
  positive, p = 0.027), so size masks the effect mildly rather than causing it.
  A design wanting size held by construction would have to cut equal-count
  blocks, at the cost of unequal time spans.
* Regime, as a continuous variable rather than a binary protocol label. The
  question stops being "does the temporal protocol cost something" and becomes
  "how much does a given amount of distribution shift cost", which is the
  quantity a practitioner actually needs.
* Direction of time. Q_i -> Q_j for j > i is forecasting forward; j < i is
  backward. If error depends on |i-j| but not its sign, the effect is
  distribution distance; if forward is worse, something genuinely causal about
  time is involved. Sec.9 cannot separate these.

The zero-shift reference (a random holdout inside the training block, sharing
93.75%-overlapping windows with training) is the leaky protocol in miniature, so
each segment carries its own internal control.

METRICS come from the saved per-target predictions, bucketed by which block each
target came from -- which is what the `sidx` provenance field added for sec.6.1
is for. One training run therefore yields Q evaluation points instead of one.
"""
import argparse, json, os, sys, time
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import train_v3 as T
from regime_shift import block_speeds
from scipy import stats

try:
    sys.stdout.reconfigure(errors='replace')
    sys.stderr.reconfigure(errors='replace')
except (AttributeError, ValueError):
    pass

SPLIT_IN_BLOCK = (0.70, 0.15, 0.15)


def blocks(scenes, q):
    """Q contiguous anchor blocks, separated by a >= BUFFER_FRAMES gap.

    The buffer is what makes a block boundary meaningful: a scene anchored at
    frame a spans [a-HIST, a+FUT-1], so two scenes share no frame only when
    their anchors differ by at least HIST+FUT. Without the gap, adjacent blocks
    would share ground-truth future points and 'train on block i, test on block
    j' would smuggle the very leakage this measures.
    """
    a = np.array([s['anchor'] for s in scenes])
    lo, hi = a.min(), a.max()
    edges = np.linspace(lo, hi, q + 1)
    out = []
    for k in range(q):
        b_lo = edges[k] + (T.BUFFER_FRAMES if k else 0)
        b_hi = edges[k + 1]
        out.append([i for i in range(len(a)) if b_lo <= a[i] <= b_hi])
    return out


def make_splitter(train_block, other, seed):
    """train/val/in-block-test drawn at random INSIDE one block; the test
    partition additionally carries every scene of the other blocks, so a single
    trained model is evaluated on all of them at once."""
    def _split(scenes, _seed):
        g = torch.Generator().manual_seed(seed)
        perm = torch.randperm(len(train_block), generator=g).tolist()
        idx = [train_block[p] for p in perm]
        n = len(idx)
        n_tr = int(SPLIT_IN_BLOCK[0] * n)
        n_va = int((SPLIT_IN_BLOCK[0] + SPLIT_IN_BLOCK[1]) * n)
        tr, va, te_in = idx[:n_tr], idx[n_tr:n_va], idx[n_va:]
        te = sorted(te_in + list(other))
        return [[(i, None) for i in part] for part in (tr, va, te)]
    return _split


def load_done(path):
    done = set()
    if not os.path.exists(path):
        return done
    with open(path, encoding='utf-8') as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                c = json.loads(line)['cfg']
            except (json.JSONDecodeError, KeyError):
                continue
            done.add((c['segment'], c['train_block'], c['seed'], c['name']))
    return done


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--segments', required=True,
                    help='comma-separated name=path pairs')
    ap.add_argument('--quarters', type=int, default=4)
    ap.add_argument('--epochs', type=int, default=80)
    ap.add_argument('--node-budget', type=int, default=6144)
    ap.add_argument('--seeds', type=int, nargs='+', default=[42, 43])
    ap.add_argument('--configs', default='F_full,BL_lstm_K6')
    ap.add_argument('--out', default='results_v3_subseg.jsonl')
    a = ap.parse_args()

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    if device.type == 'cuda':
        free, _ = torch.cuda.mem_get_info()
        if free < 12 * 2**30:
            print('[subseg] ABORT: <12 GiB free -- another job is on the card.',
                  flush=True)
            sys.exit(2)

    segs = [s.split('=', 1) for s in a.segments.split(',')]
    cfgs = a.configs.split(',')
    done = load_done(a.out)
    Q = a.quarters
    total = len(segs) * Q * len(a.seeds) * len(cfgs)
    print(f'[subseg] segments={len(segs)} blocks={Q} seeds={a.seeds} '
          f'configs={cfgs} jobs={total} already-done={len(done)}', flush=True)

    k, t0 = 0, time.time()
    for sname, spath in segs:
        if not os.path.exists(spath):
            print(f'[subseg] SKIP {sname}: {spath} missing', flush=True)
            continue
        blob = torch.load(spath, weights_only=False)
        scenes = blob['scenes']
        bl = blocks(scenes, Q)
        # Speed distribution of each block, for the distance axis. Computed from
        # the data alone -- no model output -- so regressing error on it is not
        # circular.
        spd = [block_speeds(blob, [(i, None) for i in b]) for b in bl]
        print(f'[subseg] {sname}: block sizes={[len(b) for b in bl]} '
              f'mean speeds={[round(float(s.mean()), 2) for s in spd]}', flush=True)
        blk_of = {}
        for bi, b in enumerate(bl):
            for i in b:
                blk_of[i] = bi

        for i in range(Q):
            other = [j for jb in range(Q) if jb != i for j in bl[jb]]
            for seed in a.seeds:
                for name in cfgs:
                    k += 1
                    if (sname, i, seed, name) in done:
                        continue
                    T.SPLITTERS['__subseg'] = make_splitter(bl[i], other, seed)
                    tr, va, te, counts, norm = T.build_datasets(blob, '__subseg', seed)
                    cfg = dict(name=name, protocol='__subseg', seed=seed,
                               tag='subseg', segment=sname, train_block=i,
                               epochs=a.epochs, node_budget=a.node_budget,
                               **T.CATALOGUE[name])
                    # Ask for a prediction dump: its per-target `sidx` is what
                    # lets ONE trained model be scored separately on every block,
                    # instead of paying for Q training runs to get Q numbers.
                    tmp = os.path.join('artefacts', 'subseg_tmp')
                    stem = f'{sname}__b{i}__{name}__s{seed}'
                    try:
                        rec = T.run(cfg, tr, va, te, device, a.node_budget,
                                    save=dict(dir=tmp, ckpt=False, preds=True,
                                              stem=stem),
                                    norm=norm)
                    except Exception as e:                    # noqa: BLE001
                        print(f'[FAIL] {sname} block={i} {name} seed={seed} :: '
                              f'{type(e).__name__}: {e}', flush=True)
                        torch.cuda.empty_cache()
                        continue
                    ppath = os.path.join(tmp, stem + '.preds.pt')
                    if not os.path.exists(ppath):
                        print(f'[FAIL] {sname} block={i}: no prediction dump',
                              flush=True)
                        continue
                    pr = torch.load(ppath, weights_only=False, map_location='cpu')
                    blk = np.array([blk_of.get(int(s), -1)
                                    for s in pr['sidx'].numpy()])
                    ade = pr['ade5'].numpy()
                    fde = pr['fde5'].numpy()
                    mpf = pr['mp_fde5'].numpy()

                    for j in range(Q):
                        m = blk == j
                        if m.sum() < 50:
                            continue
                        # Distance between the block trained on and the block
                        # tested on, measured on the data alone.
                        w1 = float(stats.wasserstein_distance(spd[i], spd[j]))
                        row = dict(
                            cfg=dict(name=name, protocol='__subseg', seed=seed,
                                     tag='subseg', segment=sname, train_block=i,
                                     test_block=j, K=cfg['K']),
                            same_block=bool(i == j),
                            lag=int(j - i),
                            abs_lag=int(abs(j - i)),
                            wass=w1,
                            n_targets=int(m.sum()),
                            n_train_targets=int(counts[0]),
                            test={'5.0': dict(
                                ade=float(ade[m].mean()),
                                fde=float(fde[m].mean()),
                                rmse=float(np.sqrt((mpf[m] ** 2).mean())))})
                        with open(a.out, 'a', encoding='utf-8') as fh:
                            fh.write(json.dumps(row) + '\n')
                            fh.flush(); os.fsync(fh.fileno())
                    os.remove(ppath)          # ~40 MB each; the JSONL is the record
                    eta = (time.time() - t0) / max(k, 1) * (total - k) / 3600
                    # NB: rec's test metric pools every block, so it is not the
                    # in-block number; the per-block rows above are the record.
                    print(f'[subseg] {sname} train_block={i} {name} seed={seed} '
                          f'pooled minADE5={rec["test"]["5.0"]["ade"]:.4f} '
                          f'({rec["seconds"]}s) ETA={eta:.1f}h', flush=True)
                    torch.cuda.empty_cache()
        del blob
    print(f'[subseg] STAGE DONE -> {a.out}  elapsed={(time.time()-t0)/60:.1f} min',
          flush=True)


if __name__ == '__main__':
    main()
    sys.stdout.flush(); sys.stderr.flush()
    os._exit(0)
