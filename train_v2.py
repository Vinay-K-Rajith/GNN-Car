"""
Leakage-controlled NGSIM benchmark for social-GNN trajectory prediction.

Fixes, relative to results_a100/train.py, the defects that invalidate the
original numbers (see AUDIT.md):

  D1  train/val leakage via 93.75%-overlapping scenes
        -> three evaluation PROTOCOLS are implemented and run side by side:
             random    : legacy protocol -- uniform random over overlapping
                         scenes. This is the leaky protocol much of the NGSIM
                         literature uses. Kept deliberately, as the control.
             temporal  : contiguous frame blocks with a >=80-frame buffer, so
                         no train scene shares a single frame with a val/test
                         scene.
             agent     : agent-disjoint. Vehicle IDs are partitioned; a vehicle
                         is a *prediction target* in exactly one partition.
                         (Westny et al., arXiv:2405.00604, unified practices.)
  D2  no test set
        -> three-way split everywhere. Early stopping and every architectural
           choice use val only; test is evaluated once, at the best-val epoch.
  D3  node scalers fitted on the full dataset
        -> features are de-normalised back to physical units and re-standardised
           using TRAIN-partition statistics only. Edge scalers likewise.
  D5  no in-pipeline baselines
        -> constant-velocity and constant-acceleration are evaluated inside the
           identical pipeline, per protocol, on the identical test nodes.
  D8  cumulative ladder passed off as an ablation
        -> leave-one-out cells are added alongside the legacy ladder.

Metrics (per horizon 1..5 s):
  minADE_K / minFDE_K : min over the K hypotheses (multi-modal convention)
  mpRMSE              : RMSE of the most-probable mode -- the number that is
                        comparable to deterministic baselines (CS-LSTM etc.)

Node-level masking: every metric and the loss are computed only over nodes that
are prediction targets for the partition in question. For `random`/`temporal`
that is every node in the scene; for `agent` it is the subset owned by the
partition. This keeps the three protocols comparable at the node level.
"""
import argparse, json, math, os, random, time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.data import Data, InMemoryDataset
from torch_geometric.loader import DataLoader
from torch_geometric.nn import GATConv, GATv2Conv

HIST, FUT = 30, 50
NODE_IN, EDGE_IN, HID, HEADS = 6, 6, 128, 4
DT = 0.1
EVAL_STEPS = [10, 20, 30, 40, 50]
BUFFER_FRAMES = HIST + FUT          # 80: max temporal reach of one scene
SPLIT_FRAC = (0.70, 0.15, 0.15)     # train / val / test


# --------------------------------------------------------------------------- #
#  splits                                                                      #
# --------------------------------------------------------------------------- #
def split_random(scenes, seed):
    """Legacy leaky protocol: uniform random over overlapping scenes."""
    g = torch.Generator().manual_seed(seed)
    perm = torch.randperm(len(scenes), generator=g).tolist()
    n = len(perm)
    n_tr, n_va = int(SPLIT_FRAC[0] * n), int((SPLIT_FRAC[0] + SPLIT_FRAC[1]) * n)
    parts = (perm[:n_tr], perm[n_tr:n_va], perm[n_va:])
    return [[(i, None) for i in p] for p in parts]


def split_temporal(scenes, seed):
    """Contiguous frame blocks separated by a >=BUFFER_FRAMES gap.

    A scene anchored at frame a spans [a-HIST, a+FUT-1]. Two scenes share no
    frame iff their anchors differ by >= HIST+FUT. Enforcing that gap between
    blocks makes the partitions strictly disjoint in time, so no ground-truth
    future point can appear on both sides of the split. Seed-independent by
    construction -- the split is a property of the recording, not the draw.
    """
    a = np.array([s['anchor'] for s in scenes])
    lo, hi = a.min(), a.max()
    span = hi - lo
    tr_hi = lo + SPLIT_FRAC[0] * span
    va_hi = lo + (SPLIT_FRAC[0] + SPLIT_FRAC[1]) * span
    tr = [i for i in range(len(a)) if a[i] <= tr_hi]
    va = [i for i in range(len(a)) if tr_hi + BUFFER_FRAMES <= a[i] <= va_hi]
    te = [i for i in range(len(a)) if a[i] >= va_hi + BUFFER_FRAMES]
    return [[(i, None) for i in p] for p in (tr, va, te)]


def split_agent(scenes, seed):
    """Agent-disjoint: each vehicle is a prediction target in one partition only.

    Scenes are shared across partitions (a val target may be surrounded by
    train vehicles as *context*), but no vehicle's future is ever both trained
    on and evaluated. Node-level masks carry the assignment.
    """
    vids = sorted({int(v) for s in scenes for v in s['vid'].tolist()})
    g = torch.Generator().manual_seed(seed)
    perm = torch.randperm(len(vids), generator=g).tolist()
    n = len(vids)
    n_tr, n_va = int(SPLIT_FRAC[0] * n), int((SPLIT_FRAC[0] + SPLIT_FRAC[1]) * n)
    owner = {}
    for rank, j in enumerate(perm):
        owner[vids[j]] = 0 if rank < n_tr else (1 if rank < n_va else 2)
    out = [[], [], []]
    for i, s in enumerate(scenes):
        who = torch.tensor([owner[int(v)] for v in s['vid'].tolist()])
        for p in range(3):
            m = (who == p)
            if m.any():
                out[p].append((i, m))
    return out


SPLITTERS = {'random': split_random, 'temporal': split_temporal, 'agent': split_agent}


# --------------------------------------------------------------------------- #
#  data                                                                        #
# --------------------------------------------------------------------------- #
class SceneList(InMemoryDataset):
    def __init__(self, data_list):
        super().__init__(None)
        self.data, self.slices = self.collate(data_list)


def build_datasets(blob, protocol, seed):
    """Returns (train, val, test) SceneList plus bookkeeping.

    Node features arrive z-scored with FULL-dataset statistics (D3). They are
    de-normalised to physical units here and re-standardised on the training
    partition alone. Edge features are standardised on training edges alone.
    """
    scenes = blob['scenes']
    f_mean = torch.as_tensor(blob['feat_mean']).float()      # (6,)
    f_std = torch.as_tensor(blob['feat_std']).float()
    parts = SPLITTERS[protocol](scenes, seed)

    # ---- de-normalise once: (N, HIST*6) -> physical units ----
    raw = [s['x'].view(-1, HIST, NODE_IN) * f_std + f_mean for s in scenes]

    # ---- train-only node statistics, over TRAIN TARGET nodes only ----
    acc = []
    for i, m in parts[0]:
        acc.append(raw[i] if m is None else raw[i][m])
    cat = torch.cat(acc, 0).reshape(-1, NODE_IN)
    n_mean, n_std = cat.mean(0), cat.std(0).clamp_min(1e-6)

    # ---- train-only edge statistics ----
    tr_ids = sorted({i for i, _ in parts[0]})
    ea = torch.cat([scenes[i]['edge_attr'] for i in tr_ids], 0)
    e_mean, e_std = ea.mean(0), ea.std(0).clamp_min(1e-6)
    e_mean[5], e_std[5] = 0.0, 1.0                            # same_lane stays 0/1

    out, counts = [], []
    for p in parts:
        dl = []
        ntgt = 0
        for i, m in p:
            s = scenes[i]
            n = s['x'].size(0)
            mask = torch.ones(n, dtype=torch.bool) if m is None else m
            ntgt += int(mask.sum())
            dl.append(Data(
                x=((raw[i] - n_mean) / n_std).reshape(n, -1),
                edge_index=s['edge_index'],
                edge_attr=(s['edge_attr'] - e_mean) / e_std,
                y=s['y'],
                kin=raw[i][:, -1, 2:6].contiguous(),   # vx,vy,ax,ay at t=0, m/s, m/s^2
                mask=mask,
                num_nodes=n))
        out.append(SceneList(dl))
        counts.append(ntgt)
    return out[0], out[1], out[2], counts


# --------------------------------------------------------------------------- #
#  model  (architecture identical to results_a100/train.py -- only the         #
#          experimental protocol around it changes)                            #
# --------------------------------------------------------------------------- #
class Encoder(nn.Module):
    def __init__(self, mode='attn'):
        super().__init__()
        self.mode = mode
        self.lstm = nn.LSTM(NODE_IN, HID, num_layers=2, batch_first=True, dropout=0.1)
        if mode == 'attn':
            self.att = nn.Sequential(nn.Linear(HID, HID // 2), nn.Tanh(),
                                     nn.Linear(HID // 2, 1))
        self.norm = nn.LayerNorm(HID)

    def forward(self, x):
        x = x.view(-1, HIST, NODE_IN)
        out, (h_n, _) = self.lstm(x)
        if self.mode == 'attn':
            w = torch.softmax(self.att(out).squeeze(-1), dim=1)
            h = (out * w.unsqueeze(-1)).sum(1)
        else:
            h = h_n[-1]
        return self.norm(h)


class CliffordEdgeLift(nn.Module):
    """Grade-split gated edge lift. NOTE: this is a gated MLP, not a geometric
    product -- it carries no equivariance guarantee (AUDIT D4). Kept unchanged
    so the leakage comparison is like-for-like against the published cells."""
    def __init__(self):
        super().__init__()
        self.lift = nn.Sequential(nn.Linear(EDGE_IN, HID), nn.SiLU(),
                                  nn.Linear(HID, HID * 4))
        self.mix = nn.Sequential(nn.Linear(HID * 4, HID), nn.SiLU(),
                                 nn.Linear(HID, HID))
        self.norm = nn.LayerNorm(HID)

    def forward(self, ea):
        s, e1, e2, biv = self.lift(ea).chunk(4, -1)
        mixed = torch.cat([s, e1 * torch.tanh(e2), e2 * torch.tanh(s), biv], -1)
        return self.norm(self.mix(mixed))


class SocialGNN(nn.Module):
    def __init__(self, conv='gatv2', clifford=True, n_layers=3, heads=HEADS):
        super().__init__()
        Conv = GATv2Conv if conv == 'gatv2' else GATConv
        self.edge_enc = CliffordEdgeLift() if clifford else \
            nn.Sequential(nn.Linear(EDGE_IN, HID), nn.ReLU())
        per = HID // heads
        self.convs = nn.ModuleList([
            Conv(HID, per, heads=heads, concat=True, edge_dim=HID, dropout=0.1)
            for _ in range(n_layers)])
        self.norms = nn.ModuleList([nn.LayerNorm(HID) for _ in range(n_layers)])

    def forward(self, h, ei, ea):
        if ea is None or ea.size(0) == 0:
            return h
        e = self.edge_enc(ea)
        for conv, norm in zip(self.convs, self.norms):
            h = norm(F.elu(conv(h, ei, e)) + h)
        return h


class Decoder(nn.Module):
    def __init__(self, K=1, integrate=False):
        super().__init__()
        self.K, self.integrate = K, integrate
        self.trunk = nn.Sequential(nn.Linear(HID, 256), nn.ReLU(), nn.Dropout(0.1),
                                   nn.Linear(256, 256), nn.ReLU())
        self.traj = nn.Linear(256, K * FUT * 2)
        self.mode = nn.Linear(256, K) if K > 1 else None

    def forward(self, h):
        z = self.trunk(h)
        t = self.traj(z).view(-1, self.K, FUT, 2)
        if self.integrate:
            t = torch.cumsum(t, dim=2)
        return t, (self.mode(z) if self.mode is not None else None)


class Net(nn.Module):
    def __init__(self, enc='attn', conv='gatv2', clifford=True, K=1, integrate=False,
                 n_layers=3, heads=HEADS):
        super().__init__()
        self.encoder = Encoder(enc)
        self.gnn = SocialGNN(conv, clifford, n_layers, heads)
        self.decoder = Decoder(K, integrate)
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def forward(self, data):
        h = self.encoder(data.x)
        h = self.gnn(h, data.edge_index, data.edge_attr)
        return self.decoder(h)


# --------------------------------------------------------------------------- #
#  loss + metrics (mask-aware)                                                 #
# --------------------------------------------------------------------------- #
def loss_fn(pred, logits, y, mask):
    t = y.view(-1, FUT, 2).unsqueeze(1)
    perstep = torch.norm(pred - t, dim=-1)                    # (N,K,FUT)
    w = torch.linspace(1.0, 0.5, FUT, device=pred.device)
    ade_k = (perstep * w).sum(-1) / w.sum()
    ade_k = ade_k[mask]
    if ade_k.numel() == 0:
        return None
    best = ade_k.argmin(1)
    reg = ade_k.gather(1, best[:, None]).squeeze(1).mean()
    if logits is not None:
        reg = reg + 0.5 * F.cross_entropy(logits[mask], best)
    return reg


def _accumulate(tot, dist, mp_dist):
    for h in EVAL_STEPS:
        tot[h][0] += dist[:, :, :h].mean(-1).min(1)[0].sum().item()
        tot[h][1] += dist[:, :, h - 1].min(1)[0].sum().item()
        tot[h][2] += (mp_dist[:, h - 1] ** 2).sum().item()


def _finalise(tot, n):
    return {h: (tot[h][0] / n, tot[h][1] / n, math.sqrt(tot[h][2] / n))
            for h in EVAL_STEPS}


@torch.no_grad()
def evaluate(model, loader, device):
    model.eval()
    tot = {h: [0.0, 0.0, 0.0] for h in EVAL_STEPS}
    n = 0
    for b in loader:
        b = b.to(device, non_blocking=True)
        pred, logits = model(b)
        m = b.mask
        if not m.any():
            continue
        pred = pred[m]
        t = b.y.view(-1, FUT, 2)[m].unsqueeze(1)
        dist = torch.norm(pred - t, dim=-1)
        mp = logits[m].argmax(1) if logits is not None else torch.zeros(
            pred.size(0), dtype=torch.long, device=device)
        mp_dist = dist.gather(1, mp[:, None, None].expand(-1, 1, FUT)).squeeze(1)
        n += pred.size(0)
        _accumulate(tot, dist, mp_dist)
    return _finalise(tot, max(n, 1))


@torch.no_grad()
def evaluate_kinematic(loader, device, order):
    """Constant-velocity (order=1) / constant-acceleration (order=2) baselines,
    evaluated on exactly the same target nodes as the learned models."""
    tot = {h: [0.0, 0.0, 0.0] for h in EVAL_STEPS}
    n = 0
    ts = torch.arange(1, FUT + 1, device=device, dtype=torch.float32) * DT   # (FUT,)
    for b in loader:
        b = b.to(device, non_blocking=True)
        m = b.mask
        if not m.any():
            continue
        kin = b.kin[m]                                    # (N,4) vx,vy,ax,ay
        v = kin[:, :2].unsqueeze(1)                       # (N,1,2)
        pred = v * ts[None, :, None]
        if order == 2:
            a = kin[:, 2:].unsqueeze(1)
            pred = pred + 0.5 * a * (ts[None, :, None] ** 2)
        pred = pred.unsqueeze(1)                          # (N,1,FUT,2)
        t = b.y.view(-1, FUT, 2)[m].unsqueeze(1)
        dist = torch.norm(pred - t, dim=-1)
        n += pred.size(0)
        _accumulate(tot, dist, dist[:, 0])
    return _finalise(tot, max(n, 1))


# --------------------------------------------------------------------------- #
#  training                                                                    #
# --------------------------------------------------------------------------- #
def set_seed(s):
    random.seed(s); np.random.seed(s); torch.manual_seed(s); torch.cuda.manual_seed_all(s)


def run(cfg, tr, va, te, device):
    set_seed(cfg['seed'])
    tl = DataLoader(tr, batch_size=cfg['bs'], shuffle=True)
    vl = DataLoader(va, batch_size=cfg['bs'], shuffle=False)
    el = DataLoader(te, batch_size=cfg['bs'], shuffle=False)
    model = Net(cfg['enc'], cfg['conv'], cfg['clifford'], cfg['K'], cfg['integrate'],
                cfg.get('n_layers', 3), cfg.get('heads', HEADS)).to(device)
    nparam = sum(p.numel() for p in model.parameters())
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    sch = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, 'min', factor=0.5, patience=5)

    best, best_state, best_ep, patience = float('inf'), None, 0, 0
    best_val = None
    t0 = time.time()
    for ep in range(1, cfg['epochs'] + 1):
        model.train()
        for b in tl:
            b = b.to(device, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            pred, logits = model(b)
            l = loss_fn(pred, logits, b.y, b.mask)
            if l is None:
                continue
            l.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
        m = evaluate(model, vl, device)          # SELECTION signal -- val only
        ade5 = m[50][0]
        sch.step(ade5)
        if ade5 < best - 1e-4:
            best, best_val, best_ep, patience = ade5, m, ep, 0
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        else:
            patience += 1
            if patience >= 12:
                break
    model.load_state_dict(best_state)
    test = evaluate(model, el, device)           # touched once, at best-val epoch
    dur = time.time() - t0

    def pack(mm):
        return {f'{h * DT:.1f}': dict(ade=mm[h][0], fde=mm[h][1], rmse=mm[h][2])
                for h in EVAL_STEPS}
    return dict(cfg=cfg, nparam=nparam, best_ep=best_ep, epochs_run=ep,
                val=pack(best_val), test=pack(test), seconds=round(dur, 1))


# --------------------------------------------------------------------------- #
CATALOGUE = {
    # legacy cumulative ladder (kept for comparability with results_a100)
    'B0_baseline':   dict(enc='last', conv='gat',   clifford=False, K=1, integrate=False),
    'E1_attn':       dict(enc='attn', conv='gat',   clifford=False, K=1, integrate=False),
    'E2_gatv2':      dict(enc='attn', conv='gatv2', clifford=False, K=1, integrate=False),
    'E3_clifford':   dict(enc='attn', conv='gatv2', clifford=True,  K=1, integrate=False),
    'E4_integrate':  dict(enc='attn', conv='gatv2', clifford=True,  K=1, integrate=True),
    'E5_multimodal': dict(enc='attn', conv='gatv2', clifford=True,  K=6, integrate=True),
    'F_full':        dict(enc='attn', conv='gatv2', clifford=True,  K=6, integrate=False),
    # leave-one-out from F_full (a real ablation, cf. AUDIT D8)
    'LOO_attn':      dict(enc='last', conv='gatv2', clifford=True,  K=6, integrate=False),
    'LOO_gatv2':     dict(enc='attn', conv='gat',   clifford=True,  K=6, integrate=False),
    'LOO_clifford':  dict(enc='attn', conv='gatv2', clifford=False, K=6, integrate=False),
    'LOO_multimodal':dict(enc='attn', conv='gatv2', clifford=True,  K=1, integrate=False),
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data', required=True)
    ap.add_argument('--epochs', type=int, default=80)
    ap.add_argument('--bs', type=int, default=64)
    ap.add_argument('--seeds', type=int, nargs='+', default=[42, 43, 44, 45, 46])
    ap.add_argument('--protocols', default='random,temporal,agent')
    ap.add_argument('--configs', default='all')
    ap.add_argument('--out', default='results_v2.json')
    ap.add_argument('--shard', type=int, default=0)
    ap.add_argument('--nshards', type=int, default=1)
    ap.add_argument('--max-hours', type=float, default=9.0,
                    help='stop launching new jobs past this wall-clock budget')
    ap.add_argument('--memfrac', type=float, default=0.0,
                    help='cap this process at a fraction of GPU memory; keeps '
                         'concurrent shards from starving each other')
    a = ap.parse_args()

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    if a.memfrac > 0 and device.type == 'cuda':
        torch.cuda.set_per_process_memory_fraction(a.memfrac)
    cat = CATALOGUE if a.configs == 'all' else {k: CATALOGUE[k] for k in a.configs.split(',')}
    protocols = a.protocols.split(',')

    print(f'[v2] device={device} shard={a.shard}/{a.nshards} '
          f'protocols={protocols} configs={len(cat)} seeds={a.seeds}', flush=True)
    blob = torch.load(a.data, weights_only=False)
    print(f'[v2] scenes={len(blob["scenes"])}', flush=True)

    # Job order: seed OUTERMOST, protocol innermost. Whenever the run is stopped
    # -- deadline, crash, power cut -- every completed seed is a full, balanced
    # protocol x config matrix, so the headline comparison is never half-missing.
    jobs = [(p, s, n) for s in a.seeds for n in cat for p in protocols]
    jobs = jobs[a.shard::a.nshards]
    deadline = time.time() + a.max_hours * 3600
    print(f'[v2] this shard runs {len(jobs)} jobs, wall-clock cap '
          f'{a.max_hours}h', flush=True)

    results, cache, done, seen_bl = [], {}, 0, set()
    for protocol, seed, name in jobs:
        if time.time() > deadline:
            print(f'[v2] wall-clock cap reached after {done} jobs -- stopping '
                  f'cleanly with a balanced matrix', flush=True)
            break
        key = (protocol, seed)
        if key not in cache:
            cache.clear()
            t0 = time.time()
            tr, va, te, counts = build_datasets(blob, protocol, seed)
            cache[key] = (tr, va, te)
            print(f'[split] {protocol} seed={seed} target-nodes '
                  f'train/val/test = {counts[0]}/{counts[1]}/{counts[2]} '
                  f'({time.time()-t0:.1f}s)', flush=True)
        if key not in seen_bl:                # analytic baselines: once per split
            seen_bl.add(key)
            for order, bname in ((1, 'CV_constant_velocity'), (2, 'CA_constant_accel')):
                bl = evaluate_kinematic(DataLoader(cache[key][2], batch_size=256),
                                        device, order)
                results.append(dict(
                    cfg=dict(name=bname, protocol=protocol, seed=seed), nparam=0,
                    test={f'{h * DT:.1f}': dict(ade=bl[h][0], fde=bl[h][1], rmse=bl[h][2])
                          for h in EVAL_STEPS}))
        tr, va, te = cache[key]
        print(f'[start {done + 1}/{len(jobs)}] {protocol} {name} seed={seed}', flush=True)
        cfg = dict(name=name, protocol=protocol, seed=seed,
                   epochs=a.epochs, bs=a.bs, **cat[name])
        r = run(cfg, tr, va, te, device)
        results.append(r)
        done += 1
        v, t = r['val']['5.0'], r['test']['5.0']
        print(f"[done {done}/{len(jobs)}] {protocol:9s} {name:15s} seed={seed} "
              f"val_ade5={v['ade']:.4f} TEST_ade5={t['ade']:.4f} "
              f"TEST_rmse5={t['rmse']:.4f} ep={r['best_ep']}/{r['epochs_run']} "
              f"({r['seconds']}s)", flush=True)
        json.dump(results, open(a.out, 'w'), indent=2)
    print('[v2] SHARD DONE ->', a.out, flush=True)


if __name__ == '__main__':
    main()
