"""NGSIM preprocessing with selectable kinematic differentiation (AUDIT D7).

Identical to results_a100/preprocess.py in every respect except how vx,vy,ax,ay
are obtained from position, which is the one thing D7 is about:

  --kin raw   first/second finite differences of raw 10 Hz Local_X/Local_Y,
              then clip to +-5 m/s^2.  This is the published pipeline.
  --kin sg    Savitzky-Golay differentiation: fit a local polynomial over an
              11-frame (1.1 s) window and read its analytic first and second
              derivatives.

Why this matters.  NGSIM positions carry tracking jitter of order +-10 cm.
Differencing twice at dt = 0.1 s amplifies it by 1/dt^2 = 100, so the raw
acceleration channel is largely noise; Coifman & Li (2017), Transportation
Research Part B, showed NGSIM contains non-physical acceleration spikes absent
from manually re-extracted trajectories from the same video.  The +-5 clip in
the published pipeline saturates that noise rather than removing it, and
destroys genuine hard-braking signal at the same time.  SG differentiation
attenuates the jitter before it is amplified.

Running the benchmark on both variants turns "your acceleration features are
noise" from a reviewer's objection into a reported sensitivity analysis.  The
clip is retained in both arms so that the differentiation scheme is the only
variable.
"""
import argparse, os, time
import numpy as np
import pandas as pd
import torch
from scipy.signal import savgol_filter

DT = 0.1
HISTORY_STEPS = 30
FUTURE_STEPS = 50
PROX_RADIUS = 50.0
MAX_NEIGHBORS = 8
SUBSAMPLE = 5
SG_WINDOW, SG_POLY = 11, 3        # 1.1 s cubic -- long enough to suppress 10 cm
                                  # jitter, short enough to keep a 1 s brake
FEAT_COLS = ['x', 'y', 'vx', 'vy', 'ax', 'ay']
F2M = 0.3048
COLUMNS = ['Vehicle_ID', 'Frame_ID', 'Total_Frames', 'Global_Time',
           'Local_X', 'Local_Y', 'Global_X', 'Global_Y',
           'v_Length', 'v_Width', 'v_Class', 'v_Vel', 'v_Acc',
           'Lane_ID', 'Preceding', 'Following', 'Space_Headway', 'Time_Headway']


def sg_derivs(pos):
    """(v, a) for one vehicle's 1-D position track, via SG differentiation.

    Falls back to finite differences for tracks shorter than the window; such
    tracks cannot supply a 30+50-frame scene anyway, so the fallback never
    reaches the training data -- it exists so the pass does not crash.
    """
    n = len(pos)
    if n < SG_WINDOW:
        v = np.gradient(pos, DT) if n > 1 else np.zeros(n)
        return v, (np.gradient(v, DT) if n > 1 else np.zeros(n))
    v = savgol_filter(pos, SG_WINDOW, SG_POLY, deriv=1, delta=DT, mode='interp')
    a = savgol_filter(pos, SG_WINDOW, SG_POLY, deriv=2, delta=DT, mode='interp')
    return v, a


def load_clean(path, kin):
    print(f'[parse] reading {path} (kin={kin}) ...', flush=True)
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

    if kin == 'raw':
        g = raw.groupby('Vehicle_ID')
        raw['vx'] = g['Local_X'].diff() / DT
        raw['vy'] = g['Local_Y'].diff() / DT
        raw['ax'] = g['vx'].diff() / DT
        raw['ay'] = g['vy'].diff() / DT
        raw = raw.dropna(subset=['vx', 'vy', 'ax', 'ay'])
    else:
        cols = {k: np.empty(len(raw), np.float64) for k in ('vx', 'vy', 'ax', 'ay')}
        for _, idx in raw.groupby('Vehicle_ID').indices.items():
            vx, ax = sg_derivs(raw['Local_X'].values[idx])
            vy, ay = sg_derivs(raw['Local_Y'].values[idx])
            cols['vx'][idx], cols['ax'][idx] = vx, ax
            cols['vy'][idx], cols['ay'][idx] = vy, ay
        for k, v in cols.items():
            raw[k] = v
    raw['ax'] = raw['ax'].clip(-5.0, 5.0)
    raw['ay'] = raw['ay'].clip(-5.0, 5.0)
    raw['x'] = raw['Local_X']
    raw['y'] = raw['Local_Y']
    raw = raw.sort_values(['Frame_ID', 'Vehicle_ID']).reset_index(drop=True)
    print(f'[parse] rows={len(raw):,} vehicles={raw.Vehicle_ID.nunique():,} '
          f'frames={raw.Frame_ID.nunique():,}', flush=True)
    print(f'[parse] |a| p50={np.abs(raw.ay).median():.3f} '
          f'p99={np.percentile(np.abs(raw.ay), 99):.3f} '
          f'clipped={100*np.mean(np.abs(raw.ay) >= 4.999):.2f}%  '
          f'(the clip rate is the D7 evidence)', flush=True)
    return raw


def build(df, out_path, radius=PROX_RADIUS):
    t0 = time.time()
    feat_mean = df[FEAT_COLS].mean().values.astype(np.float32)
    feat_std = df[FEAT_COLS].std().clip(lower=1e-6).values.astype(np.float32)

    veh = {}
    for vid, sub in df.groupby('Vehicle_ID'):
        frames = sub['Frame_ID'].values.astype(np.int64)
        feat = sub[FEAT_COLS].values.astype(np.float32)
        feat_n = (feat - feat_mean) / feat_std
        xy = sub[['x', 'y']].values.astype(np.float32)
        vxy = feat_n[:, 2:4]
        lane = sub['Lane_ID'].values.astype(np.int64)
        f2i = {int(f): i for i, f in enumerate(frames)}
        veh[vid] = dict(frames=frames, feat_n=feat_n, xy=xy, vxy=vxy,
                        lane=lane, f2i=f2i)

    present = {int(f): sub['Vehicle_ID'].values for f, sub in df.groupby('Frame_ID')}
    all_frames = np.array(sorted(present.keys()))
    f_lo = all_frames[0] + HISTORY_STEPS
    f_hi = all_frames[-1] - FUTURE_STEPS
    anchors = [int(f) for f in all_frames[::SUBSAMPLE] if f_lo <= f <= f_hi]
    print(f'[build] candidate anchors={len(anchors):,}', flush=True)

    scenes = []
    for anchor in anchors:
        h_s, h_e = anchor - HISTORY_STEPS, anchor - 1
        f_e = anchor + FUTURE_STEPS - 1
        feats, cpos, cvel, clane, tgts, vids = [], [], [], [], [], []
        for vid in present[anchor]:
            v = veh.get(vid)
            if v is None:
                continue
            f2i = v['f2i']
            if h_s not in f2i or (anchor - 1) not in f2i or anchor not in f2i:
                continue
            i0 = f2i[h_s]
            if v['frames'][i0 + HISTORY_STEPS - 1] != h_e:
                continue
            j0 = f2i[anchor]
            if j0 + FUTURE_STEPS > len(v['frames']):
                continue
            if v['frames'][j0 + FUTURE_STEPS - 1] != f_e:
                continue
            cur_x, cur_y = v['xy'][j0 - 1]
            rel = v['xy'][j0:j0 + FUTURE_STEPS] - np.array([cur_x, cur_y], np.float32)
            feats.append(v['feat_n'][i0:i0 + HISTORY_STEPS].reshape(-1))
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
            anchor=int(anchor),
            vid=torch.tensor(vids, dtype=torch.long),
            x=torch.tensor(np.array(feats), dtype=torch.float32),
            edge_index=torch.tensor([src, dst], dtype=torch.long),
            edge_attr=torch.tensor(np.array(ea), dtype=torch.float32),
            y=torch.tensor(np.array(tgts), dtype=torch.float32),
            pos=torch.tensor(pos, dtype=torch.float32),
        ))
    print(f'[build] valid scenes={len(scenes):,}  in {time.time()-t0:.1f}s', flush=True)
    torch.save(dict(scenes=scenes, feat_mean=feat_mean, feat_std=feat_std,
                    HISTORY_STEPS=HISTORY_STEPS, FUTURE_STEPS=FUTURE_STEPS),
               out_path)
    print(f'[build] saved -> {out_path} '
          f'({os.path.getsize(out_path)/1e6:.1f} MB)', flush=True)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--data', required=True)
    ap.add_argument('--out', default='scenes.pt')
    ap.add_argument('--radius', type=float, default=PROX_RADIUS)
    ap.add_argument('--kin', choices=['raw', 'sg'], default='raw')
    a = ap.parse_args()
    build(load_clean(a.data, a.kin), a.out, radius=a.radius)
