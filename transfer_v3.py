"""Cross-segment transfer: train on one freeway segment, test on another.

WHY THIS EXPERIMENT EXISTS
--------------------------
The benchmark's central claim is that the random-over-overlapping-scenes
protocol reports a number that is not generalisation.  The temporal protocol
costs 14-39% and the agent protocol costs nothing, from which HANDOFF sec.4.1
infers temporal distribution shift.  Cross-segment transfer is the other end of
that same axis and the one a practitioner actually cares about: a model trained
on one quarter hour of US-101 is asked about a different quarter hour, and then
about a different freeway entirely.  Three nested distances:

    same segment            -- the in-domain number the paper already reports
    same site, later period -- US-101 07:50 -> US-101 08:05 (regime shift only)
    different site          -- US-101 -> I-80 (geometry, lane count, demand)

If the temporal penalty is regime memorisation, these three should form a
monotone ladder, and the temporal-protocol number should sit *between* the
random number and the cross-site number.  That makes the temporal protocol a
calibrated lower bound on deployment error rather than an arbitrary stricter
split, which is the strongest form of the paper's argument.

WHAT IS HELD FIXED
------------------
The transfer model is evaluated on *exactly* the target segment's own test
partition, for the same protocol and seed as the in-domain run.  Same targets,
same masks, same metric -- the only thing that changes is which segment the
weights came from.  Anything else would confound the transfer gap with a change
of evaluation set.

Input scalers travel with the weights (train_v3.build_datasets(norm=...)).
Refitting them on the target segment would leak target-domain statistics into a
number that is supposed to measure not having seen the target domain, and would
flatter transfer by exactly the amount the target's own mean and variance
differ -- which on I-80 vs US-101 is not small.

Self-transfer (source == target, same protocol and seed) is run as a control:
it must reproduce the in-domain JSONL row to within float noise.  If it does
not, the checkpoint or the scaler handling is wrong, and the whole table is
wrong with it.
"""
import argparse, glob, json, os, re, sys, time
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import train_v3 as T

# Checkpoints are named  <tag>__<protocol>__<config>__s<seed>.ckpt.pt
CKPT_RE = re.compile(r'^(?P<tag>.+?)__(?P<protocol>[a-z]+)__(?P<name>.+?)__s(?P<seed>\d+)\.ckpt\.pt$')


def parse_ckpts(ckpt_dir):
    out = []
    for p in sorted(glob.glob(os.path.join(ckpt_dir, '*.ckpt.pt'))):
        m = CKPT_RE.match(os.path.basename(p))
        if not m:
            print(f'[transfer] skipping unparseable checkpoint name: {p}', flush=True)
            continue
        d = m.groupdict()
        d['seed'] = int(d['seed'])
        # tag is "ckpt_seg_us101_0750" or similar; the segment is the informative part
        d['source'] = d['tag'].replace('ckpt_', '').replace('seg_', '')
        d['path'] = p
        out.append(d)
    return out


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
            done.add((c.get('source'), c.get('target'), c.get('protocol'),
                      c.get('seed'), c.get('name')))
    return done


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--ckpt-dir', required=True)
    ap.add_argument('--targets', required=True,
                    help='comma-separated name=path pairs, e.g. i80_0400=scenes_i80_0400.pt')
    ap.add_argument('--node-budget', type=int, default=6144)
    ap.add_argument('--out', default='results_v3_transfer.jsonl')
    a = ap.parse_args()

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    ckpts = parse_ckpts(a.ckpt_dir)
    targets = [t.split('=', 1) for t in a.targets.split(',')]
    done = load_done(a.out)
    print(f'[transfer] checkpoints={len(ckpts)} targets={len(targets)} '
          f'already-done={len(done)}', flush=True)
    if not ckpts:
        print('[transfer] STAGE DONE -> nothing to do (no checkpoints)', flush=True)
        return

    # Target outermost: building a split is the expensive part (a full
    # canonicalisation pass over ~1900 scenes), and every checkpoint sharing a
    # (target, protocol, seed) reuses the same one.
    n_ok = n_fail = 0
    t_start = time.time()
    for tname, tpath in targets:
        blob = torch.load(tpath, weights_only=False)
        print(f'[transfer] target={tname} scenes={len(blob["scenes"])}', flush=True)
        keys = sorted({(c['protocol'], c['seed']) for c in ckpts})
        for protocol, seed in keys:
            group = [c for c in ckpts if c['protocol'] == protocol and c['seed'] == seed
                     and (c['source'], tname, protocol, seed, c['name']) not in done]
            if not group:
                continue
            # Every checkpoint in this group was trained with its OWN scalers, so
            # the split has to be rebuilt per source.  The masks and the target
            # membership do not depend on the scalers, only the feature values
            # do, so this is pure arithmetic, not a different evaluation set.
            for c in group:
                t0 = time.time()
                ck = torch.load(c['path'], weights_only=False, map_location='cpu')
                cfg = ck['cfg']
                _, _, te, counts, _ = T.build_datasets(blob, protocol, seed,
                                                       norm=ck['norm'])
                model = T.Net(cfg['enc'], cfg['conv'], cfg['clifford'], cfg['K'],
                              cfg['integrate'], cfg.get('n_layers', 3),
                              cfg.get('heads', T.HEADS), cfg.get('canon', False)).to(device)
                try:
                    model.load_state_dict(ck['state'])
                    m = T.evaluate(model, T.NodeBudgetLoader(te, a.node_budget), device)
                except Exception as e:                       # noqa: BLE001
                    print(f'[FAIL] {c["source"]}->{tname} {protocol} {c["name"]} '
                          f'seed={seed} :: {type(e).__name__}: {e}', flush=True)
                    n_fail += 1
                    del model
                    torch.cuda.empty_cache()
                    continue
                rec = dict(
                    cfg=dict(name=c['name'], protocol=protocol, seed=seed,
                             tag='transfer', source=c['source'], target=tname,
                             self_transfer=(c['source'] == tname),
                             **{k: v for k, v in cfg.items()
                                if k in ('enc', 'conv', 'clifford', 'K', 'integrate', 'canon')}),
                    nparam=ck.get('nparam', 0),
                    n_test_targets=counts[2],
                    test={f'{h * T.DT:.1f}': dict(ade=m[h][0], fde=m[h][1], rmse=m[h][2])
                          for h in T.EVAL_STEPS})
                with open(a.out, 'a', encoding='utf-8') as fh:
                    fh.write(json.dumps(rec) + '\n')
                    fh.flush()
                    os.fsync(fh.fileno())
                n_ok += 1
                t5 = rec['test']['5.0']
                print(f'[done] {c["source"]:11s} -> {tname:11s} {protocol:9s} '
                      f'{c["name"]:14s} seed={seed} minADE5={t5["ade"]:.4f} '
                      f'mpRMSE5={t5["rmse"]:.4f} ({time.time()-t0:.1f}s)', flush=True)
                del model, te
                torch.cuda.empty_cache()
        del blob
    print(f'[transfer] elapsed={(time.time()-t_start)/60:.1f} min', flush=True)
    print(f'[transfer] STAGE DONE -> {a.out}  ok={n_ok} failures={n_fail}', flush=True)


if __name__ == '__main__':
    main()
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(0)          # torch CUDA teardown faults 0xC0000409 here (RUNBOOK)
