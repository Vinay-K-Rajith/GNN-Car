"""Train the winning E6 config on scenes_r50 (saves checkpoint), then render the
research-figure set the reviewer asked for:
  fig_scenario_freeflow.png / _lanechange.png / _congestion.png
    -> focal vehicle history + K=6 hypotheses + ground truth + social context
Scene labelling uses denormalised kinematics (NGSIM: x=lateral, y=longitudinal)."""
import numpy as np, torch, torch.nn as nn
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from torch_geometric.data import Data
from torch_geometric.loader import DataLoader
from train import (Net, SceneList, load_data, loss_fn, evaluate, set_seed,
                   FUT, HIST, NODE_IN)

DEV = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
CKPT = 'e6_r50.pt'
set_seed(42)
blob = torch.load('scenes_r50.pt', weights_only=False)
scenes = blob['scenes']; fmean = blob['feat_mean']; fstd = blob['feat_std']

# reproduce the exact 80/20 split train.load_data uses (seed 42)
g = torch.Generator().manual_seed(42)
perm = torch.randperm(len(scenes), generator=g).tolist()
n_tr = int(0.8 * len(scenes)); va_idx = perm[n_tr:]

# ---- train checkpoint (or load) ----
model = Net(enc='attn', conv='gatv2', clifford=True, K=6, integrate=False).to(DEV)
try:
    model.load_state_dict(torch.load(CKPT, weights_only=True)); print('loaded', CKPT, flush=True)
except Exception:
    tr, va, _ = load_data('scenes_r50.pt', 42)      # this standardises edge_attr in-place
    tl = DataLoader(tr, batch_size=64, shuffle=True)
    vl = DataLoader(va, batch_size=64, shuffle=False)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    sch = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, 'min', factor=0.5, patience=5)
    best = 1e9; patience = 0
    for ep in range(1, 81):
        model.train()
        for b in tl:
            b = b.to(DEV); opt.zero_grad()
            pred, logits = model(b); l = loss_fn(pred, logits, b.y); l.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 5.0); opt.step()
        a5 = evaluate(model, vl, DEV)[50][0]; sch.step(a5)
        if a5 < best - 1e-4:
            best = a5; patience = 0; torch.save(model.state_dict(), CKPT)
        else:
            patience += 1
            if patience >= 12: break
        print(f'ep{ep} minADE5={a5:.4f} best={best:.4f}', flush=True)
    model.load_state_dict(torch.load(CKPT, weights_only=True))
    print(f'trained, best minADE5={best:.4f}', flush=True)
model.eval()

# ---- edge standardisation stats (train-only) to normalise scenes for inference ----
_, _, estats = load_data('scenes_r50.pt', 42)   # returns edge_stats; but load_data mutated a fresh blob
# reload clean scenes + apply same standardisation for plotting inference
blob2 = torch.load('scenes_r50.pt', weights_only=False); scenes2 = blob2['scenes']
e_mean, e_std = estats
for s in scenes2:
    s['edge_attr'] = (s['edge_attr'] - e_mean) / e_std

def denorm_hist(x):                              # x:(N,HIST*6) -> abs lat/lon history
    f = x.view(-1, HIST, NODE_IN).cpu().numpy()
    lat = f[:, :, 0] * fstd[0] + fmean[0]
    lon = f[:, :, 1] * fstd[1] + fmean[1]
    lon_speed = f[:, -1, 3] * fstd[3] + fmean[3]  # current longitudinal speed
    return lat, lon, lon_speed

# ---- classify val scenes, collect a focal node per scenario ----
picks = {'freeflow': None, 'lanechange': None, 'congestion': None}
for si in va_idx:
    s = scenes2[si]
    y = s['y'].view(-1, FUT, 2).numpy()          # rel [lat,lon]
    lat, lon, spd = denorm_hist(s['x'])
    N = s['x'].size(0)
    if N < 4:
        continue
    lat_disp = np.abs(y[:, -1, 0])               # |final lateral displacement|
    for i in range(N):
        if picks['lanechange'] is None and lat_disp[i] > 2.0 and spd[i] > 3:
            picks['lanechange'] = (si, i)
        if picks['freeflow'] is None and spd[i] > 12.0 and lat_disp[i] < 0.8:
            picks['freeflow'] = (si, i)
        if picks['congestion'] is None and spd[i] < 4.0 and N >= 8:
            picks['congestion'] = (si, i)
    if all(v is not None for v in picks.values()):
        break

@torch.no_grad()
def predict(s):
    d = Data(x=s['x'], edge_index=s['edge_index'], edge_attr=s['edge_attr'],
             y=s['y'], num_nodes=s['x'].size(0)).to(DEV)
    d.batch = torch.zeros(d.num_nodes, dtype=torch.long, device=DEV)
    pred, logits = model(d)
    return pred.cpu().numpy(), torch.softmax(logits, -1).cpu().numpy()

titles = {'freeflow': 'Free-flow (high speed, straight)',
          'lanechange': 'Lane-change maneuver',
          'congestion': 'Congestion (low speed, dense)'}
for key, pk in picks.items():
    if pk is None:
        print('no scene for', key, flush=True); continue
    si, i = pk
    s = scenes2[si]
    pred, probs = predict(s)                      # (N,K,FUT,2)
    lat, lon, spd = denorm_hist(s['x'])
    pos = s['pos'].numpy()                         # abs [lat,lon] current
    y = s['y'].view(-1, FUT, 2).numpy()
    cx, cy = pos[i]
    # local window around focal: history behind + 5 s ahead longitudinally,
    # a few lanes laterally. Not equal-aspect (road is ~40:1) — use a fixed
    # data window so the lateral lane-change is visible.
    lon_lo, lon_hi = cy - 25, cy + max(80, y[i, :, 1].max() + 10)
    lat_c = cx
    lat_lo, lat_hi = lat_c - 9, lat_c + 9
    fig, ax = plt.subplots(figsize=(6.5, 7.5))
    ax.set_facecolor('#f7f7f9')
    # lane guide lines every ~3.7 m
    for lane_x in np.arange(np.floor(lat_lo / 3.7) * 3.7, lat_hi, 3.7):
        ax.axvline(lane_x, color='#e2e8f0', lw=8, zorder=0)
    # neighbours within window (social context)
    inwin = (pos[:, 1] > lon_lo) & (pos[:, 1] < lon_hi) & \
            (pos[:, 0] > lat_lo) & (pos[:, 0] < lat_hi)
    ax.scatter(pos[inwin, 0], pos[inwin, 1], s=45, c='#94a3b8', edgecolors='w',
               zorder=1, label='neighbours (t=0)')
    ax.plot(lat[i], lon[i], 'o-', color='#111', ms=3, lw=1.6, zorder=3, label='history (3 s)')
    ax.plot(cx + y[i, :, 0], cy + y[i, :, 1], '--', color='#16a34a', lw=3,
            zorder=4, label='ground truth (5 s)')
    for k in range(pred.shape[1]):
        a = 0.2 + 0.75 * probs[i, k] / probs[i].max()
        ax.plot(cx + pred[i, k, :, 0], cy + pred[i, k, :, 1], '-', color='#2563eb',
                lw=1.7, alpha=a, zorder=2, label='K=6 hypotheses' if k == 0 else '_')
    ax.scatter([cx], [cy], s=110, c='#dc2626', edgecolors='k', zorder=5, label='focal (t=0)')
    ax.set_xlim(lat_lo, lat_hi); ax.set_ylim(lon_lo, lon_hi)
    ax.set_xlabel('lateral position (m)'); ax.set_ylabel('longitudinal position (m)')
    ax.set_title(f'{titles[key]}\nfocal speed={spd[i]:.1f} m/s, '
                 f'|Δlat|={abs(y[i,-1,0]):.1f} m, {int(inwin.sum())} agents in view')
    ax.legend(loc='upper left', fontsize=8); ax.grid(alpha=.25)
    plt.tight_layout(); plt.savefig(f'fig_scenario_{key}.png', dpi=150)
    print('saved fig_scenario_%s.png' % key, flush=True)
print('FIGURES_DONE', flush=True)
