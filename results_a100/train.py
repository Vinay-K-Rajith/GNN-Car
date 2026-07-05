"""
Clifford-aware social GNN for NGSIM trajectory prediction — config-driven so a
single script runs every ablation cell (baseline .. full-enhanced) reproducibly.

First-principles enhancements over the notebook baseline, each individually
switchable so the ablation isolates its effect:

  enc = last  : LSTM, final hidden state only          (notebook baseline)
        attn  : LSTM + learned temporal-attention pool  (uses all 30 steps)
  gnn = gat    : GATConv        (static attention ranking)
        gatv2  : GATv2Conv      (dynamic attention)
  clifford     : geometric-algebra-inspired edge lift before message passing
  modes K      : K=1 single-mode (horizon-weighted ADE / L2 regression)
                 K>1 multi-modal head + Winner-Takes-All (minADE) + mode CE
  integrate    : decoder emits per-step displacements, cumsum -> trajectory
                 (kinematic continuity / smoothness prior)

Metrics: cumulative ADE and endpoint FDE at 1/2/3/4/5 s. For K>1 we report
minADE_K / minFDE_K (min over modes), the standard multi-modal convention.
"""
import argparse, json, time, random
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


# --------------------------------------------------------------------------- #
#  data                                                                       #
# --------------------------------------------------------------------------- #
class SceneList(InMemoryDataset):
    def __init__(self, scenes):
        super().__init__(None)
        data_list = [Data(x=s['x'], edge_index=s['edge_index'],
                          edge_attr=s['edge_attr'], y=s['y'],
                          num_nodes=s['x'].size(0)) for s in scenes]
        self.data, self.slices = self.collate(data_list)


def load_data(path, seed, edge_stats=None):
    blob = torch.load(path, weights_only=False)
    scenes = blob['scenes']
    # train/val split on scenes (80/20), deterministic per seed
    g = torch.Generator().manual_seed(seed)
    perm = torch.randperm(len(scenes), generator=g).tolist()
    n_tr = int(0.8 * len(scenes))
    tr_idx, va_idx = perm[:n_tr], perm[n_tr:]

    # standardise edge features using TRAIN edges only (no leakage)
    if edge_stats is None:
        ea = torch.cat([scenes[i]['edge_attr'] for i in tr_idx], 0)
        e_mean = ea.mean(0); e_std = ea.std(0).clamp_min(1e-6)
        e_mean[5] = 0.0; e_std[5] = 1.0            # keep same_lane flag as 0/1
        edge_stats = (e_mean, e_std)
    e_mean, e_std = edge_stats
    for s in scenes:
        s['edge_attr'] = (s['edge_attr'] - e_mean) / e_std

    tr = SceneList([scenes[i] for i in tr_idx])
    va = SceneList([scenes[i] for i in va_idx])
    return tr, va, edge_stats


# --------------------------------------------------------------------------- #
#  model                                                                       #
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
        out, (h_n, _) = self.lstm(x)                 # out:(N,T,H)
        if self.mode == 'attn':
            w = torch.softmax(self.att(out).squeeze(-1), dim=1)   # (N,T)
            h = (out * w.unsqueeze(-1)).sum(1)                    # (N,H)
        else:
            h = h_n[-1]
        return self.norm(h)


class CliffordEdgeLift(nn.Module):
    """Geometric-algebra-inspired lift: split into scalar/e1/e2/bivector
    channels and mix with grade-coupling nonlinearities before projecting."""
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
            t = torch.cumsum(t, dim=2)               # per-step deltas -> path
        logits = self.mode(z) if self.mode is not None else None
        return t, logits                              # (N,K,FUT,2), (N,K)|None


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
#  loss + metrics                                                             #
# --------------------------------------------------------------------------- #
def _hweights(device):
    return torch.linspace(1.0, 0.5, FUT, device=device)


def loss_fn(pred, logits, y):
    """Winner-Takes-All horizon-weighted ADE (+ mode CE for K>1)."""
    t = y.view(-1, FUT, 2).unsqueeze(1)              # (N,1,FUT,2)
    perstep = torch.norm(pred - t, dim=-1)           # (N,K,FUT)
    w = _hweights(pred.device)
    ade_k = (perstep * w).sum(-1) / w.sum()          # (N,K)
    best = ade_k.argmin(1)                           # (N,)
    reg = ade_k.gather(1, best[:, None]).squeeze(1).mean()
    if logits is not None:
        reg = reg + 0.5 * F.cross_entropy(logits, best)
    return reg


@torch.no_grad()
def evaluate(model, loader, device):
    """Returns per-horizon (minADE_K, minFDE_K, mpRMSE).
    minADE/minFDE : min over the K hypotheses (multi-modal convention).
    mpRMSE        : instantaneous RMSE at the horizon of the MOST-PROBABLE mode
                    (K=1 for single-mode) — this is the number directly
                    comparable to deterministic NGSIM baselines (CS-LSTM, GRIP++)."""
    model.eval()
    tot = {h: [0.0, 0.0, 0.0] for h in EVAL_STEPS}   # ade_sum, fde_sum, sq_sum
    n = 0
    for b in loader:
        b = b.to(device)
        pred, logits = model(b)                   # (N,K,FUT,2)
        t = b.y.view(-1, FUT, 2).unsqueeze(1)     # (N,1,FUT,2)
        dist = torch.norm(pred - t, dim=-1)       # (N,K,FUT)
        # most-probable mode index
        mp = logits.argmax(1) if logits is not None else torch.zeros(
            pred.size(0), dtype=torch.long, device=pred.device)
        mp_dist = dist.gather(1, mp[:, None, None].expand(-1, 1, FUT)).squeeze(1)  # (N,FUT)
        bn = pred.size(0); n += bn
        for h in EVAL_STEPS:
            tot[h][0] += dist[:, :, :h].mean(-1).min(1)[0].sum().item()   # minADE_K
            tot[h][1] += dist[:, :, h - 1].min(1)[0].sum().item()         # minFDE_K
            tot[h][2] += (mp_dist[:, h - 1] ** 2).sum().item()            # sq err @ h
    return {h: (tot[h][0] / n, tot[h][1] / n, (tot[h][2] / n) ** 0.5)
            for h in EVAL_STEPS}


# --------------------------------------------------------------------------- #
#  train                                                                       #
# --------------------------------------------------------------------------- #
def set_seed(s):
    random.seed(s); np.random.seed(s); torch.manual_seed(s); torch.cuda.manual_seed_all(s)


def run(cfg, data_path, device):
    set_seed(cfg['seed'])
    tr, va, _ = load_data(data_path, cfg['seed'])
    tl = DataLoader(tr, batch_size=cfg['bs'], shuffle=True)
    vl = DataLoader(va, batch_size=cfg['bs'], shuffle=False)
    model = Net(cfg['enc'], cfg['conv'], cfg['clifford'], cfg['K'], cfg['integrate'],
                cfg.get('n_layers', 3), cfg.get('heads', HEADS)).to(device)
    nparam = sum(p.numel() for p in model.parameters())
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    sch = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, 'min', factor=0.5, patience=5)

    best = float('inf'); best_metrics = None; best_ep = 0; patience = 0
    t0 = time.time()
    for ep in range(1, cfg['epochs'] + 1):
        model.train()
        for b in tl:
            b = b.to(device)
            opt.zero_grad()
            pred, logits = model(b)
            l = loss_fn(pred, logits, b.y)
            l.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
        m = evaluate(model, vl, device)
        ade5 = m[50][0]
        sch.step(ade5)
        if ade5 < best - 1e-4:
            best, best_metrics, best_ep, patience = ade5, m, ep, 0
        else:
            patience += 1
            if patience >= 12:
                break
    dur = time.time() - t0
    return dict(cfg=cfg, nparam=nparam, best_ep=best_ep, best_ade5=best,
                metrics={str(h * DT): dict(ade=best_metrics[h][0], fde=best_metrics[h][1],
                                           rmse=best_metrics[h][2])
                         for h in EVAL_STEPS},
                seconds=round(dur, 1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data', required=True)
    ap.add_argument('--epochs', type=int, default=80)
    ap.add_argument('--bs', type=int, default=64)
    ap.add_argument('--seeds', type=int, nargs='+', default=[42, 43, 44])
    ap.add_argument('--configs', default='all')
    ap.add_argument('--out', default='results.json')
    a = ap.parse_args()
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f'[train] device={device}  epochs={a.epochs}  seeds={a.seeds}', flush=True)

    # ablation matrix: name -> architecture switches
    catalogue = {
        'B0_baseline':      dict(enc='last', conv='gat',   clifford=False, K=1, integrate=False),
        'E1_attn':          dict(enc='attn', conv='gat',   clifford=False, K=1, integrate=False),
        'E2_gatv2':         dict(enc='attn', conv='gatv2', clifford=False, K=1, integrate=False),
        'E3_clifford':      dict(enc='attn', conv='gatv2', clifford=True,  K=1, integrate=False),
        'E4_integrate':     dict(enc='attn', conv='gatv2', clifford=True,  K=1, integrate=True),
        'E5_multimodal':    dict(enc='attn', conv='gatv2', clifford=True,  K=6, integrate=True),
        'E6_mm_noint':      dict(enc='attn', conv='gatv2', clifford=True,  K=6, integrate=False),
        # ---- hyperparameter ablations (all on the E6 winning backbone) ----
        'L1_layers1':       dict(enc='attn', conv='gatv2', clifford=True, K=6, integrate=False, n_layers=1),
        'L2_layers2':       dict(enc='attn', conv='gatv2', clifford=True, K=6, integrate=False, n_layers=2),
        'L3_layers3':       dict(enc='attn', conv='gatv2', clifford=True, K=6, integrate=False, n_layers=3),
        'H1_heads1':        dict(enc='attn', conv='gatv2', clifford=True, K=6, integrate=False, heads=1),
        'H2_heads2':        dict(enc='attn', conv='gatv2', clifford=True, K=6, integrate=False, heads=2),
        'H4_heads4':        dict(enc='attn', conv='gatv2', clifford=True, K=6, integrate=False, heads=4),
        'H8_heads8':        dict(enc='attn', conv='gatv2', clifford=True, K=6, integrate=False, heads=8),
    }
    if a.configs != 'all':
        catalogue = {k: catalogue[k] for k in a.configs.split(',')}

    results = []
    for name, arch in catalogue.items():
        for seed in a.seeds:
            cfg = dict(name=name, seed=seed, epochs=a.epochs, bs=a.bs, **arch)
            r = run(cfg, a.data, device)
            results.append(r)
            m5 = r['metrics']['5.0']
            print(f"[done] {name:16s} seed={seed} ade5={m5['ade']:.4f} "
                  f"fde5={m5['fde']:.4f} ep={r['best_ep']} ({r['seconds']}s) "
                  f"params={r['nparam']:,}", flush=True)
            json.dump(results, open(a.out, 'w'), indent=2)
    print('[train] ALL DONE ->', a.out, flush=True)


if __name__ == '__main__':
    main()
