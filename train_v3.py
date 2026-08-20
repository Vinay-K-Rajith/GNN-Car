"""
Leakage-controlled NGSIM benchmark -- serial, OOM-proof runner.

Supersedes train_v2.py. train_v2.py is left untouched as the record of what
produced results_v2_shard*.json (that run died; see RUNBOOK.md sec.1).

WHAT CHANGED AND WHY
--------------------
1. Batching by NODE BUDGET, not scene count.  A "batch of 64 scenes" is not a
   fixed amount of work: scene density on US-101 ranges 2..176 vehicles, so the
   memory of a scene-count batch is a random variable with a long tail.  Measured
   (probe_mem.py): 574 KB peak VRAM per node for the heaviest cell, linear.
   bs=64 therefore ranges 1.1 -> 6.5 GiB allocated (~11 GiB reserved) batch to
   batch.  Batching to a fixed node budget makes peak memory constant and known,
   and -- because every allocation is the same size -- the caching allocator
   reuses blocks instead of fragmenting.  This matters on Windows, where
   PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True is NOT supported (verified;
   torch prints "expandable_segments not supported on this platform").
2. No torch.cuda.set_per_process_memory_fraction.  That cap, not the card, was
   the binding constraint in the failed run.
3. Per-job fault isolation.  v2 called run() bare inside the job loop, so one
   OOM destroyed every remaining job in the shard.  Here each job is wrapped:
   on OOM the node budget is halved and the job retried (twice), then recorded
   as failed and the queue continues.
4. Resume.  Results are appended to a JSONL; on start, completed
   (protocol, seed, name) keys are skipped.  Relaunching is idempotent.
5. New cells (AUDIT D4, D5):
     BL_lstm / BL_lstm_K6  -- no graph at all.  A trajectory predictor that
        never sees a neighbour.  Mandatory reference point: it separates "the
        interaction model works" from "multi-modality works".
     F_canon               -- genuinely SE(2)-equivariant, by canonicalisation
        into the ego-velocity frame.  Unlike CliffordEdgeLift (AUDIT D4) this
        has an actual equivariance property, and it is *simpler*, not more
        complex.  See canonicalise().  Verified numerically by verify_model.py;
        the scheduler refuses to launch the matrix if that check fails.

Protocols, splits, metrics and the legacy ladder are unchanged from v2 so the
leakage comparison stays like-for-like.
"""
import argparse, json, math, os, random, sys, time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.data import Data, Batch
from torch_geometric.nn import GATConv, GATv2Conv

HIST, FUT = 30, 50
NODE_IN, EDGE_IN, HID, HEADS = 6, 6, 128, 4
DT = 0.1
EVAL_STEPS = [10, 20, 30, 40, 50]
BUFFER_FRAMES = HIST + FUT          # 80: max temporal reach of one scene
SPLIT_FRAC = (0.70, 0.15, 0.15)     # train / val / test
STOPPED_MS = 0.5                    # |v| below this -> heading is undefined


# --------------------------------------------------------------------------- #
#  splits  (unchanged from v2)                                                 #
# --------------------------------------------------------------------------- #
def split_random(scenes, seed):
    """Legacy leaky protocol: uniform random over 93.75%-overlapping scenes."""
    g = torch.Generator().manual_seed(seed)
    perm = torch.randperm(len(scenes), generator=g).tolist()
    n = len(perm)
    n_tr, n_va = int(SPLIT_FRAC[0] * n), int((SPLIT_FRAC[0] + SPLIT_FRAC[1]) * n)
    parts = (perm[:n_tr], perm[n_tr:n_va], perm[n_va:])
    return [[(i, None) for i in p] for p in parts]


def split_temporal(scenes, seed):
    """Contiguous frame blocks separated by a >=BUFFER_FRAMES gap.

    A scene anchored at frame a spans [a-HIST, a+FUT-1]; two scenes share no
    frame iff their anchors differ by >= HIST+FUT.  Enforcing that gap between
    blocks makes the partitions strictly disjoint in time, so no ground-truth
    future point can appear on both sides of the split.  Seed-independent by
    construction -- across seeds this cell measures training variance alone,
    which is the correct decomposition to report.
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

    Scenes are shared across partitions (a val target may be surrounded by train
    vehicles as *context*), but no vehicle's future is ever both trained on and
    evaluated.  Node-level masks carry the assignment.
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
#  SE(2) canonicalisation                                                      #
# --------------------------------------------------------------------------- #
def heading(vel):
    """Unit heading per node from velocity at t=0.

    Degenerate when the vehicle is stopped, so below STOPPED_MS fall back to the
    NGSIM longitudinal axis (+y).  The fallback is a fixed global direction, so
    it is *not* equivariant for stopped vehicles -- that is a deliberate,
    documented limitation: a stopped vehicle has no intrinsic frame, and the
    alternative (an arbitrary frame) is worse.  Congested US-101 has few
    genuinely stopped targets; the fraction is reported by verify_model.py.
    """
    n = vel.norm(dim=-1, keepdim=True)
    u = torch.where(n > STOPPED_MS, vel / n.clamp_min(1e-6),
                    torch.tensor([0.0, 1.0], device=vel.device).expand_as(vel))
    return u


def to_local(w, u):
    """Global 2-vectors -> ego frame.  w:(...,2)  u:(...,2) broadcastable."""
    ux, uy = u[..., 0], u[..., 1]
    return torch.stack([w[..., 0] * ux + w[..., 1] * uy,
                        -w[..., 0] * uy + w[..., 1] * ux], -1)


def to_global(w, u):
    """Ego-frame 2-vectors -> global.  Exact inverse of to_local."""
    ux, uy = u[..., 0], u[..., 1]
    return torch.stack([w[..., 0] * ux - w[..., 1] * uy,
                        w[..., 0] * uy + w[..., 1] * ux], -1)


def canonicalise(raw, ea_phys, edge_index):
    """Build SE(2)-invariant node and edge features, plus the per-node frame.

    raw       : (N, HIST, 6) physical units [x, y, vx, vy, ax, ay], global frame
    ea_phys   : (E, 6) [dx, dy, dvx, dvy, dist, same_lane], physical, global
    edge_index: (2, E) -- PyG source_to_target, so edge_index[1] is the node
                that receives the message and whose frame the edge is expressed
                in.

    Returns (xc, eac, u):
      xc  (N, HIST, 6) : position history made relative to the current position
                         and rotated into the ego frame; velocity and
                         acceleration likewise rotated.  Every channel is
                         invariant to a global rotation + translation.
      eac (E, 6)       : relative position/velocity rotated into the *target*
                         node's frame; dist and same_lane are already invariant.
      u   (N, 2)       : the frame, so the decoder's ego-frame output can be
                         rotated back to global -- which is what makes the whole
                         model equivariant rather than merely invariant.
    """
    u = heading(raw[:, -1, 2:4])                       # (N,2)
    uu = u.unsqueeze(1)                                # (N,1,2) broadcast over HIST
    p_rel = raw[:, :, 0:2] - raw[:, -1:, 0:2]          # translation-invariant
    xc = torch.cat([to_local(p_rel, uu),
                    to_local(raw[:, :, 2:4], uu),
                    to_local(raw[:, :, 4:6], uu)], -1)
    ud = u[edge_index[1]]                              # frame of the receiver
    eac = torch.cat([to_local(ea_phys[:, 0:2], ud),
                     to_local(ea_phys[:, 2:4], ud),
                     ea_phys[:, 4:6]], -1)
    return xc, eac, u


# --------------------------------------------------------------------------- #
#  data                                                                        #
# --------------------------------------------------------------------------- #
def build_datasets(blob, protocol, seed, norm=None):
    """Returns (train, val, test) lists of Data, target-node counts, and stats.

    Node features arrive z-scored with FULL-dataset statistics (AUDIT D3).  They
    are de-normalised to physical units here and re-standardised on the training
    partition alone; edge features likewise.  Both the global-frame features
    (`x`, `edge_attr`) and the canonicalised ones (`xc`, `edge_attrc`) are
    carried on every Data object so that F_canon and the global-frame cells see
    the identical split, identical scenes and identical target masks -- the only
    difference between them is the frame.

    `norm`: when None (the default, and what every training run uses) the
    standardisation statistics are fitted on this corpus's own train partition.
    When a dict is supplied they are used verbatim instead of being refitted.
    That is the cross-segment transfer case: a model deployed on a new road
    cannot re-fit its input scalers on that road's ground truth, so evaluating a
    US-101 model on I-80 must apply the US-101 scalers.  Refitting would leak
    target-domain statistics into the transfer number and flatter it.
    """
    scenes = blob['scenes']
    f_mean = torch.as_tensor(blob['feat_mean']).float()      # (6,)
    f_std = torch.as_tensor(blob['feat_std']).float()
    parts = SPLITTERS[protocol](scenes, seed)

    # de-normalise once: (N, HIST*6) -> physical units
    raw = [s['x'].view(-1, HIST, NODE_IN) * f_std + f_mean for s in scenes]
    # edge dvx,dvy are differences of *z-scored* velocities (preprocess.py:84);
    # rescale to m/s so rotating them is meaningful.
    ea_phys = []
    for s in scenes:
        e = s['edge_attr'].clone()
        e[:, 2:4] = e[:, 2:4] * f_std[2:4]
        ea_phys.append(e)
    canon = [canonicalise(raw[i], ea_phys[i], scenes[i]['edge_index'])
             for i in range(len(scenes))]

    # ---- train-only statistics, over TRAIN TARGET nodes only ---------------- #
    if norm is None:
        accg, accc = [], []
        for i, m in parts[0]:
            accg.append(raw[i] if m is None else raw[i][m])
            accc.append(canon[i][0] if m is None else canon[i][0][m])
        g_mean, g_std = _stats(accg)
        c_mean, c_std = _stats(accc)

        tr_ids = sorted({i for i, _ in parts[0]})
        eg = torch.cat([scenes[i]['edge_attr'] for i in tr_ids], 0)
        eg_mean, eg_std = eg.mean(0), eg.std(0).clamp_min(1e-6)
        eg_mean[5], eg_std[5] = 0.0, 1.0                      # same_lane stays 0/1
        ec = torch.cat([canon[i][1] for i in tr_ids], 0)
        ec_mean, ec_std = ec.mean(0), ec.std(0).clamp_min(1e-6)
        ec_mean[5], ec_std[5] = 0.0, 1.0
        norm = dict(g_mean=g_mean, g_std=g_std, c_mean=c_mean, c_std=c_std,
                    eg_mean=eg_mean, eg_std=eg_std, ec_mean=ec_mean, ec_std=ec_std)
    else:
        norm = {k: torch.as_tensor(v).float() for k, v in norm.items()}
        g_mean, g_std = norm['g_mean'], norm['g_std']
        c_mean, c_std = norm['c_mean'], norm['c_std']
        eg_mean, eg_std = norm['eg_mean'], norm['eg_std']
        ec_mean, ec_std = norm['ec_mean'], norm['ec_std']

    out, counts = [], []
    for p in parts:
        dl, ntgt = [], 0
        for i, m in p:
            s = scenes[i]
            n = s['x'].size(0)
            mask = torch.ones(n, dtype=torch.bool) if m is None else m
            ntgt += int(mask.sum())
            xc, eac, u = canon[i]
            dl.append(Data(
                x=((raw[i] - g_mean) / g_std).reshape(n, -1),
                xc=((xc - c_mean) / c_std).reshape(n, -1),
                edge_index=s['edge_index'],
                edge_attr=(s['edge_attr'] - eg_mean) / eg_std,
                edge_attrc=(eac - ec_mean) / ec_std,
                y=s['y'],
                kin=raw[i][:, -1, 2:6].contiguous(),   # vx,vy,ax,ay at t=0 (m/s, m/s^2)
                frame=u,
                mask=mask,
                # Provenance, carried per node so it survives Batch collation.
                # Without these a saved prediction is an anonymous row and
                # cannot be joined back to the scene it came from, which is
                # what every post-hoc analysis needs (overlap stratification,
                # per-vehicle error, mode diversity).
                sidx=torch.full((n,), i, dtype=torch.long),
                vid=s['vid'].clone(),
                num_nodes=n))
        out.append(dl)
        counts.append(ntgt)
    return out[0], out[1], out[2], counts, norm


def _stats(acc):
    cat = torch.cat(acc, 0).reshape(-1, NODE_IN)
    return cat.mean(0), cat.std(0).clamp_min(1e-6)


# --------------------------------------------------------------------------- #
#  node-budget loader                                                          #
# --------------------------------------------------------------------------- #
class NodeBudgetLoader:
    """Yields Batches whose total node count never exceeds `budget`.

    This is the whole OOM story.  Peak VRAM is linear in nodes (574 KB/node
    measured for the heaviest cell), so a fixed node budget is a fixed memory
    ceiling -- independent of how dense the sampled scenes happen to be.  A
    scene larger than the budget would be emitted alone; the corpus maximum is
    176 nodes against a budget in the thousands, so that never fires.
    """
    def __init__(self, data_list, budget, shuffle=False, seed=0):
        self.d = data_list
        self.budget = budget
        self.shuffle = shuffle
        self.n = [int(x.num_nodes) for x in data_list]
        self.epoch = 0
        self.seed = seed

    def _order(self):
        if not self.shuffle:
            return list(range(len(self.d)))
        g = torch.Generator().manual_seed(self.seed * 100003 + self.epoch)
        return torch.randperm(len(self.d), generator=g).tolist()

    def batches(self):
        cur, cur_n, out = [], 0, []
        for i in self._order():
            if cur and cur_n + self.n[i] > self.budget:
                out.append(cur); cur, cur_n = [], 0
            cur.append(i); cur_n += self.n[i]
        if cur:
            out.append(cur)
        return out

    def __iter__(self):
        for idx in self.batches():
            yield Batch.from_data_list([self.d[i] for i in idx])
        self.epoch += 1

    def __len__(self):
        return len(self.batches())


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
        out, (h_n, _) = self.lstm(x)
        if self.mode == 'attn':
            w = torch.softmax(self.att(out).squeeze(-1), dim=1)
            h = (out * w.unsqueeze(-1)).sum(1)
        else:
            h = h_n[-1]
        return self.norm(h)


class CliffordEdgeLift(nn.Module):
    """Grade-split gated edge lift.  NOTE: a gated MLP, not a geometric product
    -- it carries no equivariance guarantee (AUDIT D4).  Kept bit-identical to
    v2 so the leakage comparison is like-for-like against the published cells.
    F_canon is the honest equivariant alternative."""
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
        self.enabled = conv != 'none'
        if not self.enabled:
            return
        Conv = GATv2Conv if conv == 'gatv2' else GATConv
        self.edge_enc = CliffordEdgeLift() if clifford else \
            nn.Sequential(nn.Linear(EDGE_IN, HID), nn.ReLU())
        per = HID // heads
        self.convs = nn.ModuleList([
            Conv(HID, per, heads=heads, concat=True, edge_dim=HID, dropout=0.1)
            for _ in range(n_layers)])
        self.norms = nn.ModuleList([nn.LayerNorm(HID) for _ in range(n_layers)])

    def forward(self, h, ei, ea):
        if not self.enabled or ea is None or ea.size(0) == 0:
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
                 n_layers=3, heads=HEADS, canon=False):
        super().__init__()
        self.canon = canon
        self.encoder = Encoder(enc)
        self.gnn = SocialGNN(conv, clifford, n_layers, heads)
        self.decoder = Decoder(K, integrate)
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def forward(self, data):
        # Canonicalised cells read the ego-frame views; everything else is
        # bit-identical to v2.  Predictions are produced in the ego frame and
        # rotated back, so the model is equivariant, not merely invariant, and
        # the loss/metrics stay in the global frame for every cell alike.
        x = data.xc if self.canon else data.x
        ea = data.edge_attrc if self.canon else data.edge_attr
        h = self.gnn(self.encoder(x), data.edge_index, ea)
        t, logits = self.decoder(h)
        if self.canon:
            t = to_global(t, data.frame[:, None, None, :])
        return t, logits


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
def collect_predictions(model, loader, device):
    """Every test target's full K-mode prediction, joined to its provenance.

    This is the artefact AUDIT/HANDOFF sec.6.2 says is missing: `run()` used to
    throw the trained model away, so overlap stratification (sec.6.1),
    calibration and mode-diversity (sec.6.5) all required a full re-run.  Stored
    in fp16 -- these are metres at decimetre resolution, so fp16's ~3 decimal
    digits are two orders of magnitude finer than the quantity's own noise, and
    it halves a 36 MB dump per job.  The scalar per-target errors are kept in
    fp32 because they get averaged over tens of thousands of rows.
    """
    model.eval()
    P, Y, LG, SI, VI, AD, FD, MR = [], [], [], [], [], [], [], []
    for b in loader:
        b = b.to(device, non_blocking=True)
        pred, logits = model(b)
        m = b.mask
        if not m.any():
            continue
        pred = pred[m]                                     # (n,K,FUT,2)
        t = b.y.view(-1, FUT, 2)[m]                        # (n,FUT,2)
        dist = torch.norm(pred - t.unsqueeze(1), dim=-1)   # (n,K,FUT)
        lg = (logits[m] if logits is not None
              else torch.zeros(pred.size(0), 1, device=device))
        mp = lg.argmax(1)
        mp_dist = dist.gather(1, mp[:, None, None].expand(-1, 1, FUT)).squeeze(1)
        P.append(pred.half().cpu())
        Y.append(t.half().cpu())
        LG.append(lg.float().cpu())
        SI.append(b.sidx[m].cpu())
        VI.append(b.vid[m].cpu())
        AD.append(dist.mean(-1).min(1)[0].float().cpu())   # minADE_K @5s
        FD.append(dist[:, :, -1].min(1)[0].float().cpu())  # minFDE_K @5s
        MR.append(mp_dist[:, -1].float().cpu())            # most-probable FDE @5s
    if not P:
        return None
    return dict(pred=torch.cat(P), y=torch.cat(Y), logits=torch.cat(LG),
                sidx=torch.cat(SI), vid=torch.cat(VI),
                ade5=torch.cat(AD), fde5=torch.cat(FD), mp_fde5=torch.cat(MR))


@torch.no_grad()
def evaluate_kinematic(loader, device, order):
    """Constant-velocity (order=1) / constant-acceleration (order=2), evaluated
    on exactly the same target nodes as the learned models."""
    tot = {h: [0.0, 0.0, 0.0] for h in EVAL_STEPS}
    n = 0
    ts = torch.arange(1, FUT + 1, device=device, dtype=torch.float32) * DT
    for b in loader:
        b = b.to(device, non_blocking=True)
        m = b.mask
        if not m.any():
            continue
        kin = b.kin[m]                                    # (N,4) vx,vy,ax,ay
        pred = kin[:, :2].unsqueeze(1) * ts[None, :, None]
        if order == 2:
            pred = pred + 0.5 * kin[:, 2:].unsqueeze(1) * (ts[None, :, None] ** 2)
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


def run(cfg, tr, va, te, device, budget, save=None, norm=None):
    set_seed(cfg['seed'])
    tl = NodeBudgetLoader(tr, budget, shuffle=True, seed=cfg['seed'])
    vl = NodeBudgetLoader(va, budget)
    el = NodeBudgetLoader(te, budget)
    model = Net(cfg['enc'], cfg['conv'], cfg['clifford'], cfg['K'], cfg['integrate'],
                cfg.get('n_layers', 3), cfg.get('heads', HEADS),
                cfg.get('canon', False)).to(device)
    nparam = sum(p.numel() for p in model.parameters())
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    sch = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, 'min', factor=0.5, patience=5)

    best, best_state, best_ep, best_val, patience = float('inf'), None, 0, None, 0
    t0 = time.time()
    ep = 0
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
            # keep the checkpoint on the host: a GPU-resident copy of every
            # best-so-far state is dead VRAM for the whole run.
            best_state = {k: v.detach().to('cpu', copy=True)
                          for k, v in model.state_dict().items()}
        else:
            patience += 1
            if patience >= 12:
                break
    model.load_state_dict(best_state)
    test = evaluate(model, el, device)           # touched once, at best-val epoch
    dur = time.time() - t0

    # ---- persist, if asked (sec.6.2) ------------------------------------- #
    # Default-off: every night-1/night-2 job ran without this and stays
    # bit-identical.  The checkpoint carries the input scalers alongside the
    # weights, because weights alone are useless on a different corpus -- the
    # transfer evaluation has to reproduce the source segment's normalisation.
    artefacts = {}
    if save:
        os.makedirs(save['dir'], exist_ok=True)
        stem = os.path.join(save['dir'], save['stem'])
        if save.get('ckpt'):
            torch.save(dict(state=best_state, cfg=cfg, nparam=nparam,
                            best_ep=best_ep, norm=norm), stem + '.ckpt.pt')
            artefacts['ckpt'] = stem + '.ckpt.pt'
        if save.get('preds'):
            pr = collect_predictions(model, el, device)
            if pr is not None:
                pr['cfg'] = cfg
                torch.save(pr, stem + '.preds.pt')
                artefacts['preds'] = stem + '.preds.pt'
    del model, opt, sch, best_state

    def pack(mm):
        return {f'{h * DT:.1f}': dict(ade=mm[h][0], fde=mm[h][1], rmse=mm[h][2])
                for h in EVAL_STEPS}
    return dict(cfg=cfg, nparam=nparam, best_ep=best_ep, epochs_run=ep,
                val=pack(best_val), test=pack(test), seconds=round(dur, 1),
                **({'artefacts': artefacts} if artefacts else {}))


# --------------------------------------------------------------------------- #
CATALOGUE = {
    # --- legacy cumulative ladder (comparability with results_a100) --------- #
    'B0_baseline':    dict(enc='last', conv='gat',   clifford=False, K=1, integrate=False),
    'E1_attn':        dict(enc='attn', conv='gat',   clifford=False, K=1, integrate=False),
    'E2_gatv2':       dict(enc='attn', conv='gatv2', clifford=False, K=1, integrate=False),
    'E3_clifford':    dict(enc='attn', conv='gatv2', clifford=True,  K=1, integrate=False),
    'E4_integrate':   dict(enc='attn', conv='gatv2', clifford=True,  K=1, integrate=True),
    'E5_multimodal':  dict(enc='attn', conv='gatv2', clifford=True,  K=6, integrate=True),
    'F_full':         dict(enc='attn', conv='gatv2', clifford=True,  K=6, integrate=False),
    # --- leave-one-out from F_full: a real ablation (AUDIT D8) -------------- #
    'LOO_attn':       dict(enc='last', conv='gatv2', clifford=True,  K=6, integrate=False),
    'LOO_gatv2':      dict(enc='attn', conv='gat',   clifford=True,  K=6, integrate=False),
    'LOO_clifford':   dict(enc='attn', conv='gatv2', clifford=False, K=6, integrate=False),
    'LOO_multimodal': dict(enc='attn', conv='gatv2', clifford=True,  K=1, integrate=False),
    # --- no-graph references (AUDIT D5) ------------------------------------ #
    # Same encoder and decoder, zero neighbour information.  Separates "the
    # interaction model works" from "multi-modality works".
    'BL_lstm':        dict(enc='attn', conv='none',  clifford=False, K=1, integrate=False),
    'BL_lstm_K6':     dict(enc='attn', conv='none',  clifford=False, K=6, integrate=False),
    # --- genuinely SE(2)-equivariant (AUDIT D4) ---------------------------- #
    # Differs from LOO_clifford in the frame alone, so that pair isolates
    # canonicalisation exactly; LOO_clifford vs F_full isolates the fake
    # Clifford block.
    'F_canon':        dict(enc='attn', conv='gatv2', clifford=False, K=6, integrate=False,
                           canon=True),
    # --- K-matched ladder --------------------------------------------------- #
    # The ladder above mixes K=1 and K=6 cells, and minADE_K is an oracle over K
    # modes: a K=6 cell is scored on its best of six guesses, a K=1 cell on its
    # only one.  Ranking them against each other therefore measures the number
    # of modes, not the architecture -- which is exactly what the raw-run tables
    # did, and why removing multimodality appeared to be the dominant ablation
    # while REVERSING sign on most-probable RMSE.  These cells re-run the K=1
    # rungs at K=6 so that every architectural comparison holds K fixed and
    # minADE_6 is finally an apples-to-apples number across the whole ladder.
    # Only three cells are actually new: the K=6 forms of E2 and E3 are already
    # in the catalogue under other names -- E2 at K=6 is exactly LOO_clifford
    # (attn/gatv2/no-clifford/K=6) and E3 at K=6 is exactly F_full -- so the
    # aggregator reuses those rather than paying for 60 duplicate jobs.
    'B0_baseline_K6':  dict(enc='last', conv='gat',   clifford=False, K=6, integrate=False),
    'E1_attn_K6':      dict(enc='attn', conv='gat',   clifford=False, K=6, integrate=False),
    'E4_integrate_K6': dict(enc='attn', conv='gatv2', clifford=True,  K=6, integrate=True),
}


# --------------------------------------------------------------------------- #
def load_done(path):
    """Completed (protocol, seed, name) keys from a JSONL, tolerating a torn
    final line (a crash mid-write leaves at most one)."""
    done = set()
    if not os.path.exists(path):
        return done
    with open(path, 'r', encoding='utf-8') as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                continue
            c = r.get('cfg', {})
            done.add((c.get('protocol'), c.get('seed'), c.get('name')))
    return done


def append(path, rec):
    with open(path, 'a', encoding='utf-8') as fh:
        fh.write(json.dumps(rec) + '\n')
        fh.flush()
        os.fsync(fh.fileno())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data', required=True)
    ap.add_argument('--epochs', type=int, default=80)
    ap.add_argument('--node-budget', type=int, default=6144,
                    help='max nodes per batch; peak VRAM is linear in this '
                         '(~574 KB/node for the heaviest cell)')
    ap.add_argument('--seeds', type=int, nargs='+',
                    default=[42, 43, 44, 45, 46, 47, 48, 49, 50, 51])
    ap.add_argument('--protocols', default='random,temporal,agent')
    ap.add_argument('--configs', default='all')
    ap.add_argument('--out', default='results_v3.jsonl')
    ap.add_argument('--tag', default='raw', help='data-variant label carried into cfg')
    ap.add_argument('--dry-run', action='store_true')
    # Artefact saving is opt-in so that re-running any night-1/night-2 stage
    # reproduces it exactly.  A prediction dump is ~35 MB per job; do not turn
    # it on for a 216-job matrix without checking the disk.
    ap.add_argument('--save-dir', default=None,
                    help='directory for checkpoints / prediction dumps')
    ap.add_argument('--save-ckpt', action='store_true',
                    help='write best-val weights + input scalers per job')
    ap.add_argument('--save-preds', action='store_true',
                    help='write every test target\'s K-mode prediction per job')
    a = ap.parse_args()
    if (a.save_ckpt or a.save_preds) and not a.save_dir:
        ap.error('--save-ckpt/--save-preds require --save-dir')

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    # Deliberately NOT calling set_per_process_memory_fraction: that cap, not the
    # hardware, is what killed the v2 run (RUNBOOK sec.1).

    cat = CATALOGUE if a.configs == 'all' else {k: CATALOGUE[k] for k in a.configs.split(',')}
    protocols = a.protocols.split(',')
    done = load_done(a.out)

    # Job order: seed OUTERMOST, protocol innermost.  However the run ends --
    # crash, power cut, manual stop -- every completed seed is a full, balanced
    # protocol x config matrix, so the headline comparison is never half-missing.
    jobs = [(p, s, n) for s in a.seeds for n in cat for p in protocols]
    todo = [j for j in jobs if (j[0], j[1], j[2]) not in done]
    print(f'[v3] tag={a.tag} device={device} protocols={protocols} '
          f'configs={len(cat)} seeds={a.seeds}', flush=True)
    print(f'[v3] node_budget={a.node_budget} '
          f'(~{a.node_budget * 574e3 / 2**30:.2f} GiB peak alloc, measured)', flush=True)
    print(f'[v3] jobs total={len(jobs)} already-done={len(jobs) - len(todo)} '
          f'to-run={len(todo)}', flush=True)
    if a.dry_run:
        for j in todo[:20]:
            print('   ', j)
        return

    if device.type == 'cuda':
        free, total = torch.cuda.mem_get_info()
        print(f'[v3] VRAM free={free/2**30:.2f} GiB of {total/2**30:.2f} GiB', flush=True)
        if free < 12 * 2**30:
            print('[v3] ABORT: <12 GiB free -- another job is probably still '
                  'running. Serial execution is the whole point.', flush=True)
            sys.exit(2)

    blob = torch.load(a.data, weights_only=False)
    print(f'[v3] scenes={len(blob["scenes"])}', flush=True)

    # Protocol is the innermost loop, so a single-slot cache would rebuild the
    # split on every job. Hold all three protocols for the CURRENT seed and drop
    # them when the seed advances: ~2.3 GiB of host RAM against 40 GiB free, and
    # it removes ~16 min of redundant rebuilds across the matrix.
    splits, cur_seed, nfail, t_start = {}, None, 0, time.time()
    for k, (protocol, seed, name) in enumerate(todo, 1):
        if seed != cur_seed:
            splits.clear()
            cur_seed = seed
        key = (protocol, seed)
        if key not in splits:
            t0 = time.time()
            tr, va, te, counts, nrm = build_datasets(blob, protocol, seed)
            splits[key] = (tr, va, te, nrm)
            print(f'[split] {protocol} seed={seed} target-nodes '
                  f'train/val/test = {counts[0]}/{counts[1]}/{counts[2]} '
                  f'({time.time()-t0:.1f}s)', flush=True)
            # analytic baselines: once per split, on the identical test targets.
            # `done` must be updated here, not just read: it is the only guard
            # against re-appending these rows every time a split is rebuilt.
            for order, bname in ((1, 'CV_constant_velocity'), (2, 'CA_constant_accel')):
                if (protocol, seed, bname) in done:
                    continue
                done.add((protocol, seed, bname))
                bl = evaluate_kinematic(NodeBudgetLoader(te, a.node_budget), device, order)
                append(a.out, dict(
                    cfg=dict(name=bname, protocol=protocol, seed=seed, tag=a.tag),
                    nparam=0,
                    test={f'{h * DT:.1f}': dict(ade=bl[h][0], fde=bl[h][1], rmse=bl[h][2])
                          for h in EVAL_STEPS}))
        tr, va, te, nrm = splits[key]
        cfg = dict(name=name, protocol=protocol, seed=seed, tag=a.tag,
                   epochs=a.epochs, node_budget=a.node_budget, **cat[name])
        print(f'[start {k}/{len(todo)}] {protocol} {name} seed={seed}', flush=True)
        save = None
        if a.save_dir and (a.save_ckpt or a.save_preds):
            save = dict(dir=a.save_dir, ckpt=a.save_ckpt, preds=a.save_preds,
                        stem=f'{a.tag}__{protocol}__{name}__s{seed}')

        # ---- fault isolation: one bad job must never cost the queue -------- #
        rec, budget = None, a.node_budget
        for attempt in range(3):
            try:
                rec = run(dict(cfg, node_budget=budget), tr, va, te, device, budget,
                          save=save, norm=nrm)
                break
            except torch.OutOfMemoryError as e:
                torch.cuda.empty_cache()
                budget //= 2
                print(f'[OOM] {protocol} {name} seed={seed} attempt={attempt+1} '
                      f'-> retrying at node_budget={budget} :: '
                      f'{str(e).splitlines()[0]}', flush=True)
            except Exception as e:                       # noqa: BLE001 -- deliberate
                print(f'[FAIL] {protocol} {name} seed={seed} :: '
                      f'{type(e).__name__}: {e}', flush=True)
                rec = dict(cfg=cfg, failed=f'{type(e).__name__}: {e}')
                break
            finally:
                torch.cuda.empty_cache()
        if rec is None:
            rec = dict(cfg=cfg, failed='oom')
            print(f'[FAIL] {protocol} {name} seed={seed} :: OOM after 3 attempts',
                  flush=True)
        if 'failed' in rec:
            nfail += 1
            append(a.out, rec)
            continue

        append(a.out, rec)
        v, t = rec['val']['5.0'], rec['test']['5.0']
        eta = (time.time() - t_start) / k * (len(todo) - k) / 3600
        print(f"[done {k}/{len(todo)}] {protocol:9s} {name:15s} seed={seed} "
              f"val_ade5={v['ade']:.4f} TEST_ade5={t['ade']:.4f} "
              f"TEST_rmse5={t['rmse']:.4f} ep={rec['best_ep']}/{rec['epochs_run']} "
              f"({rec['seconds']}s) ETA={eta:.1f}h", flush=True)
    print(f'[v3] STAGE DONE -> {a.out}  failures={nfail}', flush=True)
    if nfail:
        print('[v3] WARNING: this stage finished WITH HOLES -- do not read the '
              'tables as a clean run.', flush=True)


if __name__ == '__main__':
    main()
    # Torch's CUDA teardown faults on this machine with 0xC0000409 after main()
    # returns cleanly, which would report a successful stage as failed. Skip the
    # faulting teardown; every result is already fsync'd to the JSONL.
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(0)
