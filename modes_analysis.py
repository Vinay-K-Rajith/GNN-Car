"""Are the six modes six futures, or six copies of one? (HANDOFF sec.6.5)

minADE_6 is an oracle: it scores a model on the best of its six guesses, with
hindsight the model does not have.  That is only a meaningful quantity if the
six guesses are genuinely different plausible futures -- lane-change versus
follow versus brake.  If they are six jittered copies of the same trajectory,
minADE_6 is measuring the jitter, the headline 0.609 m is an artefact of K, and
the paper's own sec.4.3 trade-off framing ("multimodality buys coverage") is
unsupported.

Nothing in the benchmark has tested this.  The reason is sec.6.2: predictions
were never saved.  They are now, so this script answers it directly from the
dumps written by `train_v3.py --save-preds`.

WHAT IS MEASURED
----------------
diversity     Mean pairwise distance between the K predicted endpoints at 5 s,
              in metres.  A lane change on US-101 displaces roughly one lane
              width, ~3.7 m, so a spread far below that means the modes do not
              span distinct manoeuvres.
n_eff         exp(entropy) of the softmax over modes: the effective number of
              modes the model actually puts probability on.  K=6 with n_eff near
              1 is a model that has collapsed to a single hypothesis and is
              being scored on five it does not believe.
oracle_gap    minADE_K minus the ADE of the most-probable mode.  This is exactly
              what the oracle buys, and it is the number that should never have
              been compared against a K=1 model (sec.6.4).
top1          How often the most-probable mode IS the best mode.  Chance is 1/K.
              At chance, the mode classifier is uninformative and the model
              cannot exploit its own multimodality at deployment.
miss_rate@2m  Fraction of targets whose best-of-K final displacement exceeds
              2 m -- the standard motion-forecasting coverage metric, and the
              one that rewards spread rather than punishing it.
ece           Expected calibration error of the mode probabilities against the
              empirical frequency of being the best mode, over 10 probability
              bins.  A confident-and-wrong mode head is worse than no mode head.

All of these are reported per protocol, because the interesting question is
whether the leaky protocol also inflates *coverage* -- if the modes only look
diverse when near-duplicate futures are available to memorise, that is a second,
independent leakage effect.
"""
import argparse, glob, json, os, re, sys
import numpy as np
import torch

# See the identical guard in aggregate_v3.py and overlap_analysis.py: printing
# the report's ₆/±/— to a cp1252 console raises UnicodeEncodeError after the .md
# is written but before the completion sentinel, which makes a finished stage
# look like a failed one to the scheduler.
try:
    sys.stdout.reconfigure(errors='replace')
    sys.stderr.reconfigure(errors='replace')
except (AttributeError, ValueError):
    pass

PRED_RE = re.compile(r'^(?P<tag>.+?)__(?P<protocol>[a-z]+)__(?P<name>.+?)__s(?P<seed>\d+)\.preds\.pt$')
PROTO_ORDER = ['random', 'temporal', 'agent']
MISS_M = 2.0
ECE_BINS = 10


def analyse(path):
    d = torch.load(path, weights_only=False, map_location='cpu')
    pred = d['pred'].float()                      # (n, K, FUT, 2)
    y = d['y'].float()                            # (n, FUT, 2)
    logits = d['logits'].float()                  # (n, K)
    n, K = pred.shape[0], pred.shape[1]
    dist = torch.norm(pred - y.unsqueeze(1), dim=-1)      # (n,K,FUT)
    ade = dist.mean(-1)                                   # (n,K)
    fde = dist[:, :, -1]                                  # (n,K)
    best = ade.argmin(1)

    if K > 1:
        p = torch.softmax(logits, 1)
        mp = p.argmax(1)
        ent = -(p.clamp_min(1e-12).log() * p).sum(1)
        n_eff = ent.exp().mean().item()
        # pairwise endpoint spread; K is 6, so the full K x K is trivial
        ep = pred[:, :, -1, :]                            # (n,K,2)
        pw = torch.cdist(ep, ep)                          # (n,K,K)
        iu = torch.triu_indices(K, K, offset=1)
        diversity = pw[:, iu[0], iu[1]].mean().item()
        # same, over the whole trajectory rather than just the endpoint
        div_ade = torch.cdist(pred.reshape(n, K, -1), pred.reshape(n, K, -1))
        div_ade = div_ade[:, iu[0], iu[1]].mean().item() / np.sqrt(pred.shape[2])
        top1 = (mp == best).float().mean().item()
        conf = p.gather(1, mp[:, None]).squeeze(1)
        correct = (mp == best).float()
        edges = torch.linspace(0, 1, ECE_BINS + 1)
        ece = 0.0
        for b in range(ECE_BINS):
            m = (conf > edges[b]) & (conf <= edges[b + 1]) if b else (conf <= edges[1])
            if m.any():
                ece += m.float().mean().item() * abs(
                    correct[m].mean().item() - conf[m].mean().item())
        nll = torch.nn.functional.cross_entropy(logits, best).item()
        mp_ade = ade.gather(1, mp[:, None]).squeeze(1).mean().item()
    else:
        p = torch.ones(n, 1)
        n_eff = 1.0
        diversity = div_ade = 0.0
        top1 = 1.0
        ece = float('nan')
        nll = float('nan')
        mp_ade = ade[:, 0].mean().item()

    return dict(
        n_targets=int(n), K=int(K),
        min_ade=ade.min(1)[0].mean().item(),
        mp_ade=mp_ade,
        oracle_gap=mp_ade - ade.min(1)[0].mean().item(),
        min_fde=fde.min(1)[0].mean().item(),
        diversity_endpoint_m=diversity,
        diversity_traj_m=div_ade,
        n_eff_modes=n_eff,
        top1_is_best=top1,
        mode_nll=nll,
        ece=ece,
        miss_rate_2m=(fde.min(1)[0] > MISS_M).float().mean().item())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--pred-dir', required=True)
    ap.add_argument('--out', default='modes_analysis.json')
    ap.add_argument('--md', default='MODES_ANALYSIS.md')
    a = ap.parse_args()

    rows = []
    for pth in sorted(glob.glob(os.path.join(a.pred_dir, '*.preds.pt'))):
        m = PRED_RE.match(os.path.basename(pth))
        if not m:
            continue
        r = m.groupdict()
        r['seed'] = int(r['seed'])
        r.update(analyse(pth))
        rows.append(r)
        print(f'[modes] {r["protocol"]:9s} {r["name"]:16s} seed={r["seed"]} '
              f'K={r["K"]} n_eff={r["n_eff_modes"]:.2f} '
              f'spread={r["diversity_endpoint_m"]:.2f} m '
              f'top1={100*r["top1_is_best"]:.1f}% '
              f'miss@2m={100*r["miss_rate_2m"]:.1f}%', flush=True)
    if not rows:
        print('[modes] STAGE DONE -> no prediction dumps found'); return

    with open(a.out, 'w', encoding='utf-8') as fh:
        json.dump(rows, fh, indent=1)

    def agg(sel, key):
        v = [r[key] for r in sel if not np.isnan(r[key])]
        if not v:
            return '—'
        return f'{np.mean(v):.3f}' + (f' ± {np.std(v, ddof=1):.3f}' if len(v) > 1 else '')

    L = []
    P = L.append
    P('# Mode diversity and calibration (HANDOFF §6.5)\n')
    P('Computed from saved test-set predictions. `minADE₆` is an oracle over K '
      'modes; the columns below say whether that oracle is buying coverage of '
      'genuinely distinct futures or is scoring six near-copies.\n')
    P('**Reference scale:** a US-101 lane is ≈ 3.7 m wide, so an endpoint spread '
      'well under that means the modes do not span a lane change.\n')
    P('| protocol | config | K | minADE₆ | most-probable ADE | oracle gap | '
      'endpoint spread (m) | n_eff modes | P(top-1 = best) | miss@2 m | ECE | n |')
    P('|---|---|---|---|---|---|---|---|---|---|---|---|')
    names = sorted({r['name'] for r in rows})
    for p in PROTO_ORDER:
        for nm in names:
            sel = [r for r in rows if r['protocol'] == p and r['name'] == nm]
            if not sel:
                continue
            P(f'| {p} | {nm} | {sel[0]["K"]} | {agg(sel, "min_ade")} | '
              f'{agg(sel, "mp_ade")} | {agg(sel, "oracle_gap")} | '
              f'{agg(sel, "diversity_endpoint_m")} | {agg(sel, "n_eff_modes")} | '
              f'{agg(sel, "top1_is_best")} | {agg(sel, "miss_rate_2m")} | '
              f'{agg(sel, "ece")} | {len(sel)} |')

    P('\n## Reading of the table\n')
    k6 = [r for r in rows if r['K'] > 1]
    if k6:
        spread = np.mean([r['diversity_endpoint_m'] for r in k6])
        neff = np.mean([r['n_eff_modes'] for r in k6])
        top1 = np.mean([r['top1_is_best'] for r in k6])
        kk = k6[0]['K']
        P(f'- Mean endpoint spread across the K={kk} modes is **{spread:.2f} m** '
          + ('— comfortably above a lane width, so the modes do span distinct '
             'manoeuvres and minADE₆ is measuring coverage.'
             if spread > 3.7 else
             '— **below a 3.7 m lane width**, so the modes are variations on one '
             'manoeuvre rather than distinct futures. minADE₆ is then largely an '
             'oracle over jitter, and should not be the headline metric.'))
        P(f'- Effective number of modes is **{neff:.2f}** of {kk}'
          + (' — the mode head puts real probability mass on several hypotheses.'
             if neff > 0.5 * kk else
             ' — the mode distribution has partially collapsed.'))
        P(f'- The most-probable mode is the best mode **{100*top1:.1f}%** of the '
          f'time (chance = {100/kk:.1f}%)'
          + ('. The model can therefore exploit its own multimodality at '
             'deployment time.' if top1 > 2.0 / kk else
             ' — barely above chance, so at deployment the model cannot tell '
             'which of its modes to use, and the oracle gap is unrealisable.'))
        P('- **oracle gap** is the metre difference between the reported minADE₆ '
          'and the ADE a deployed system would actually incur by following the '
          'mode it believes. It is the honest cost of the oracle, and it is the '
          'quantity §6.4 warns is compared away when a K=6 cell is ranked '
          'against a K=1 cell on minADE.')

    with open(a.md, 'w', encoding='utf-8') as fh:
        fh.write('\n'.join(L))
    print('\n'.join(L))
    print(f'\n-> written to {a.md}')
    print(f'[modes] STAGE DONE -> {a.md}')


if __name__ == '__main__':
    main()
