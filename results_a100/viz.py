"""Train the winning E5 config once, save checkpoint, and render:
  (1) training curve (minADE@5s vs epoch)
  (2) qualitative K=6 multimodal predictions vs ground truth for several vehicles
These are the figures for the write-up."""
import json, time
import numpy as np, torch, torch.nn as nn
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from torch_geometric.loader import DataLoader
from train import Net, load_data, loss_fn, evaluate, set_seed, FUT, HIST, NODE_IN, EVAL_STEPS, DT

DEV = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
DATA = 'scenes.pt'
set_seed(42)
tr, va, _ = load_data(DATA, 42)
tl = DataLoader(tr, batch_size=64, shuffle=True)
vl = DataLoader(va, batch_size=64, shuffle=False)
model = Net(enc='attn', conv='gatv2', clifford=True, K=6, integrate=False).to(DEV)
opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
sch = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, 'min', factor=0.5, patience=5)

curve = []; best = 1e9; patience = 0
for ep in range(1, 61):
    model.train()
    for b in tl:
        b = b.to(DEV); opt.zero_grad()
        pred, logits = model(b)
        l = loss_fn(pred, logits, b.y); l.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 5.0); opt.step()
    m = evaluate(model, vl, DEV); ade5 = m[50][0]; sch.step(ade5)
    curve.append(ade5)
    if ade5 < best - 1e-4:
        best = ade5; patience = 0
        torch.save(model.state_dict(), 'e6_best.pt')
    else:
        patience += 1
        if patience >= 12: break
    print(f'ep {ep:2d} minADE5={ade5:.4f} best={best:.4f}', flush=True)
print(f'BEST minADE@5s = {best:.4f}', flush=True)

model.load_state_dict(torch.load('e6_best.pt'))
model.eval()

# ---- figure 1: training curve ----
plt.figure(figsize=(6, 4))
plt.plot(range(1, len(curve) + 1), curve, lw=2, color='#2563eb')
plt.axhline(1.359, ls='--', color='#888', label='B0 baseline ADE@5s (1.36)')
plt.xlabel('Epoch'); plt.ylabel('Val minADE@5s (m)')
plt.title('E6 multimodal (K=6, no-integrate) — validation minADE@5s')
plt.legend(); plt.grid(alpha=.3); plt.tight_layout()
plt.savefig('fig_training_curve.png', dpi=150)

# ---- figure 2: qualitative multimodal predictions ----
# find a validation batch with a reasonably sized scene
sample = None
for b in vl:
    sample = b; break
b = sample.to(DEV)
with torch.no_grad():
    pred, logits = model(b)                    # (N,K,FUT,2)
    probs = torch.softmax(logits, -1)
pred = pred.cpu().numpy(); probs = probs.cpu().numpy()
y = b.y.view(-1, FUT, 2).cpu().numpy()
# pick up to 6 nodes from graph 0
mask = (b.batch == 0).cpu().numpy()
idx = np.where(mask)[0][:6]

fig, ax = plt.subplots(figsize=(11, 7))
ax.set_facecolor('#f7f7f9')
cols = plt.cm.tab10.colors
for c, i in enumerate(idx):
    col = cols[c % 10]
    # ground truth (relative displacement path from origin)
    ax.plot(y[i, :, 0], y[i, :, 1], '--', color=col, lw=2.5, zorder=3,
            label='ground truth' if c == 0 else '_')
    # K modes, alpha by probability
    for k in range(pred.shape[1]):
        a = 0.25 + 0.6 * probs[i, k] / probs[i].max()
        ax.plot(pred[i, k, :, 0], pred[i, k, :, 1], '-', color=col, lw=1.3,
                alpha=a, zorder=2, label='K=6 hypotheses' if (c == 0 and k == 0) else '_')
    ax.scatter(0, 0, color=col, s=60, edgecolors='k', zorder=4)
ax.set_xlabel('lateral displacement (m)'); ax.set_ylabel('longitudinal displacement (m)')
ax.set_title('E6 multimodal predictions: 6 hypotheses (opacity∝prob) vs ground truth')
ax.legend(loc='best'); ax.grid(alpha=.3); plt.tight_layout()
plt.savefig('fig_multimodal_predictions.png', dpi=150)
print('saved fig_training_curve.png, fig_multimodal_predictions.png', flush=True)
