"""Maneuver-stratified evaluation + inference-speed benchmark for the E6 model.
Directly answers the reviewer's 'class imbalance' and 'inference speed' points.
Run on an IDLE GPU for clean timing. -> prints + writes bench.json"""
import json, time
import numpy as np, torch
from torch_geometric.data import Data
from train import Net, load_data, FUT, HIST, NODE_IN

DEV = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
blob = torch.load('scenes_r50.pt', weights_only=False)
scenes = blob['scenes']; fmean = blob['feat_mean']; fstd = blob['feat_std']
g = torch.Generator().manual_seed(42)
perm = torch.randperm(len(scenes), generator=g).tolist()
va_idx = perm[int(0.8 * len(scenes)):]

# edge standardisation identical to training
_, _, (e_mean, e_std) = load_data('scenes_r50.pt', 42)
for s in scenes:
    s['edge_attr'] = (s['edge_attr'] - e_mean) / e_std

model = Net(enc='attn', conv='gatv2', clifford=True, K=6, integrate=False).to(DEV)
model.load_state_dict(torch.load('e6_r50.pt', weights_only=True)); model.eval()
nparam = sum(p.numel() for p in model.parameters())

# ---------- maneuver-stratified accuracy ----------
buckets = {'straight (<1 m)': [], 'moderate (1-2 m)': [], 'lane-change (>2 m)': []}
@torch.no_grad()
def infer(s):
    d = Data(x=s['x'], edge_index=s['edge_index'], edge_attr=s['edge_attr'],
             y=s['y'], num_nodes=s['x'].size(0)).to(DEV)
    pred, logits = model(d)
    return pred, logits

for si in va_idx:
    s = scenes[si]
    pred, _ = infer(s)
    t = s['y'].view(-1, FUT, 2).to(DEV).unsqueeze(1)
    dist = torch.norm(pred - t, dim=-1)                 # (N,K,FUT)
    minade5 = dist.mean(-1).min(1)[0].cpu().numpy()     # (N,)
    minfde5 = dist[:, :, -1].min(1)[0].cpu().numpy()
    latdisp = np.abs(s['y'].view(-1, FUT, 2).numpy()[:, -1, 0])
    for i in range(len(minade5)):
        b = ('lane-change (>2 m)' if latdisp[i] > 2 else
             'moderate (1-2 m)' if latdisp[i] > 1 else 'straight (<1 m)')
        buckets[b].append((minade5[i], minfde5[i]))

strat = {}
print('=== maneuver-stratified minADE5 / minFDE5 (K=6) ===')
for b, v in buckets.items():
    a = np.array(v)
    strat[b] = dict(n=len(v), frac=round(len(v) / sum(len(x) for x in buckets.values()), 4),
                    minADE5=round(float(a[:, 0].mean()), 4),
                    minFDE5=round(float(a[:, 1].mean()), 4))
    print(f'  {b:20s} n={len(v):6d} ({strat[b]["frac"]*100:5.1f}%)  '
          f'minADE5={strat[b]["minADE5"]:.3f}  minFDE5={strat[b]["minFDE5"]:.3f}')

# ---------- inference-speed benchmark ----------
def bench(scene_list, reps=3):
    # warmup
    for _ in range(5):
        infer(scene_list[0])
    torch.cuda.synchronize()
    # per-scene latency
    lat = []
    for s in scene_list[:200]:
        torch.cuda.synchronize(); t0 = time.perf_counter()
        infer(s)
        torch.cuda.synchronize(); lat.append((time.perf_counter() - t0) * 1e3)
    lat = np.array(lat)
    nveh = np.mean([s['x'].size(0) for s in scene_list[:200]])
    return lat.mean(), lat.std(), nveh

val_scenes = [scenes[i] for i in va_idx]
ms, sd, nveh = bench(val_scenes)
throughput_scene = 1000.0 / ms
throughput_veh = throughput_scene * nveh
print('\n=== inference speed (A100, per scene = one full traffic graph) ===')
print(f'  latency         : {ms:.2f} ± {sd:.2f} ms / scene')
print(f'  avg vehicles    : {nveh:.1f} / scene')
print(f'  throughput      : {throughput_scene:.0f} scenes/s  = {throughput_veh:.0f} vehicles/s')
print(f'  params          : {nparam:,}')

json.dump(dict(params=nparam, stratified=strat,
               latency_ms_per_scene=round(ms, 3), latency_std=round(sd, 3),
               avg_vehicles_per_scene=round(float(nveh), 2),
               throughput_scenes_per_s=round(throughput_scene, 1),
               throughput_vehicles_per_s=round(throughput_veh, 1),
               device=torch.cuda.get_device_name(0)),
          open('bench.json', 'w'), indent=2)
print('\nsaved bench.json')
