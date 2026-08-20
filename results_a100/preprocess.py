"""
NGSIM US-101 preprocessing -> cached scene-graph tensors.

Replaces the original O(N^2) pandas-per-vehicle pipeline with vectorised
per-vehicle numpy arrays + frame-index lookups. Builds every scene graph once
and caches to a single .pt file so training is I/O-cheap and reproducible.

Scene definition (unchanged from the notebook, for comparability):
  * nodes            = vehicles present at the anchor frame with a full
                       HISTORY_STEPS history AND full FUTURE_STEPS future
  * node features    = HISTORY_STEPS x [x,y,vx,vy,ax,ay]   (z-scored)
  * edges            = <=MAX_NEIGHBORS nearest within PROX_RADIUS metres
  * edge features    = [dx,dy,dvx,dvy,dist,same_lane]      (z-scored, train-only)
  * target           = FUTURE_STEPS x [dx,dy] relative to current position (metres)
"""
import argparse, os, time, json
import numpy as np
import pandas as pd
import torch

# ---- constants (match the notebook) ----------------------------------------
DT = 0.1
HISTORY_STEPS = 30
FUTURE_STEPS = 50
PROX_RADIUS = 50.0          # metres (overridable via --radius)
MAX_NEIGHBORS = 8
SUBSAMPLE = 5
FEAT_COLS = ['x', 'y', 'vx', 'vy', 'ax', 'ay']
F2M = 0.3048
COLUMNS = ['Vehicle_ID', 'Frame_ID', 'Total_Frames', 'Global_Time',
           'Local_X', 'Local_Y', 'Global_X', 'Global_Y',
           'v_Length', 'v_Width', 'v_Class', 'v_Vel', 'v_Acc',
           'Lane_ID', 'Preceding', 'Following', 'Space_Headway', 'Time_Headway']


def load_clean(path):
    print(f'[parse] reading {path} ...', flush=True)
    raw = pd.read_csv(path, sep=r'\s+', header=None, names=COLUMNS,
                      on_bad_lines='skip', low_memory=False)
    raw = raw[pd.to_numeric(raw['Vehicle_ID'], errors='coerce').notna()].copy()
    for c in raw.columns:
        raw[c] = pd.to_numeric(raw[c], errors='coerce')
    raw = raw.dropna(subset=['Local_X', 'Local_Y', 'v_Vel', 'Lane_ID'])
    for c in ['Local_X', 'Local_Y', 'v_Length', 'v_Width', 'Space_Headway']:
        raw[c] *= F2M
    raw['v_Vel'] *= F2M
    raw['v_Acc'] *= F2M
    raw['Vehicle_ID'] = raw['Vehicle_ID'].astype(int)
    raw['Frame_ID'] = raw['Frame_ID'].astype(int)
    raw['Lane_ID'] = raw['Lane_ID'].astype(int)
    raw = raw[raw['Lane_ID'].between(1, 7)]
    raw = raw[raw['v_Vel'] >= 0]
    raw = raw.sort_values(['Vehicle_ID', 'Frame_ID']).reset_index(drop=True)

    g = raw.groupby('Vehicle_ID')
    raw['vx'] = g['Local_X'].diff() / DT
    raw['vy'] = g['Local_Y'].diff() / DT
    raw['ax'] = g['vx'].diff() / DT
    raw['ay'] = g['vy'].diff() / DT
    raw = raw.dropna(subset=['vx', 'vy', 'ax', 'ay'])
    raw['ax'] = raw['ax'].clip(-5.0, 5.0)
    raw['ay'] = raw['ay'].clip(-5.0, 5.0)
    raw['x'] = raw['Local_X']
    raw['y'] = raw['Local_Y']
    raw = raw.sort_values(['Frame_ID', 'Vehicle_ID']).reset_index(drop=True)
    print(f'[parse] rows={len(raw):,} vehicles={raw.Vehicle_ID.nunique():,} '
          f'frames={raw.Frame_ID.nunique():,}', flush=True)
    return raw


def build(df, out_path, radius=PROX_RADIUS):
    t0 = time.time()
    # z-score node features on the FULL set (matches notebook; stats saved)
    feat_mean = df[FEAT_COLS].mean().values.astype(np.float32)
    feat_std = df[FEAT_COLS].std().clip(lower=1e-6).values.astype(np.float32)

    # per-vehicle contiguous arrays keyed by frame for O(1) window slicing
    veh = {}
    for vid, sub in df.groupby('Vehicle_ID'):
        frames = sub['Frame_ID'].values.astype(np.int64)
        feat = sub[FEAT_COLS].values.astype(np.float32)
        feat_n = (feat - feat_mean) / feat_std
        xy = sub[['x', 'y']].values.astype(np.float32)          # raw metres
        vxy = feat_n[:, 2:4]                                     # normalised vel
        lane = sub['Lane_ID'].values.astype(np.int64)
        f2i = {int(f): i for i, f in enumerate(frames)}
        veh[vid] = dict(frames=frames, feat_n=feat_n, xy=xy, vxy=vxy,
                        lane=lane, f2i=f2i, fmin=int(frames[0]), fmax=int(frames[-1]))

    present = {int(f): sub['Vehicle_ID'].values
               for f, sub in df.groupby('Frame_ID')}
    all_frames = np.array(sorted(present.keys()))
    f_lo = all_frames[0] + HISTORY_STEPS
    f_hi = all_frames[-1] - FUTURE_STEPS
    anchors = [int(f) for f in all_frames[::SUBSAMPLE] if f_lo <= f <= f_hi]
    print(f'[build] candidate anchors={len(anchors):,}', flush=True)

    scenes = []
    for anchor in anchors:
        h_s, h_e = anchor - HISTORY_STEPS, anchor - 1
        f_s, f_e = anchor, anchor + FUTURE_STEPS - 1
        feats, cpos, cvel, clane, tgts, vids = [], [], [], [], [], []
        for vid in present[anchor]:
            v = veh.get(vid)
            if v is None:
                continue
            f2i = v['f2i']
            # need every history + future frame present and consecutive
            if h_s not in f2i or (anchor - 1) not in f2i:
                continue
            i0 = f2i[h_s]
            if v['frames'][i0 + HISTORY_STEPS - 1] != h_e:      # contiguous hist
                continue
            if anchor not in f2i:
                continue
            j0 = f2i[anchor]
            if j0 + FUTURE_STEPS > len(v['frames']):
                continue
            if v['frames'][j0 + FUTURE_STEPS - 1] != f_e:       # contiguous fut
                continue
            feat = v['feat_n'][i0:i0 + HISTORY_STEPS]           # (30,6)
            cur_x, cur_y = v['xy'][j0 - 1]                      # last hist pos
            fut_xy = v['xy'][j0:j0 + FUTURE_STEPS]              # (50,2) metres
            rel = fut_xy - np.array([cur_x, cur_y], np.float32)
            feats.append(feat.reshape(-1))
            cpos.append([cur_x, cur_y])
            cvel.append(v['vxy'][j0 - 1])
            clane.append(int(v['lane'][j0 - 1]))
            tgts.append(rel.reshape(-1))
            vids.append(int(vid))
        if len(feats) < 2:
            continue
        N = len(feats)
        pos = np.array(cpos, np.float32)
        vel = np.array(cvel, np.float32)
        lane = np.array(clane, np.int64)
        # k-NN edges within radius (vectorised distance matrix)
        d = np.sqrt(((pos[:, None, :] - pos[None, :, :]) ** 2).sum(-1))
        np.fill_diagonal(d, np.inf)
        src, dst, ea = [], [], []
        for i in range(N):
            cand = np.where(d[i] < radius)[0]
            cand = cand[np.argsort(d[i, cand])][:MAX_NEIGHBORS]
            for j in cand:
                src.append(i); dst.append(int(j))
                ea.append([pos[j, 0] - pos[i, 0], pos[j, 1] - pos[i, 1],
                           vel[j, 0] - vel[i, 0], vel[j, 1] - vel[i, 1],
                           d[i, j], float(lane[j] == lane[i])])
        if not src:
            continue
        scenes.append(dict(
            anchor=int(anchor),                           # anchor frame -> temporal split
            vid=torch.tensor(vids, dtype=torch.long),     # per-node vehicle id -> agent-disjoint split
            x=torch.tensor(np.array(feats), dtype=torch.float32),
            edge_index=torch.tensor([src, dst], dtype=torch.long),
            edge_attr=torch.tensor(np.array(ea), dtype=torch.float32),
            y=torch.tensor(np.array(tgts), dtype=torch.float32),
            pos=torch.tensor(pos, dtype=torch.float32),   # abs current xy (metres)
        ))
    print(f'[build] valid scenes={len(scenes):,}  in {time.time()-t0:.1f}s', flush=True)

    torch.save(dict(scenes=scenes, feat_mean=feat_mean, feat_std=feat_std,
                    HISTORY_STEPS=HISTORY_STEPS, FUTURE_STEPS=FUTURE_STEPS),
               out_path)
    print(f'[build] saved -> {out_path} ({os.path.getsize(out_path)/1e6:.1f} MB)', flush=True)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--data', required=True)
    ap.add_argument('--out', default='scenes.pt')
    ap.add_argument('--radius', type=float, default=PROX_RADIUS)
    a = ap.parse_args()
    df = load_clean(a.data)
    build(df, a.out, radius=a.radius)
