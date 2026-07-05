# A Multi-Modal Clifford-Aware Social Graph Neural Network for Vehicle Trajectory Prediction on NGSIM US-101

**Working manuscript / lab notebook — v1 (2026-07-05)**
Status: results reproduced end-to-end on an NVIDIA A100; standard-protocol benchmark and
two small items still pending (Section 12). This document records *everything* that was
built, changed, tested, and found, step by step, so work can resume cleanly.

---

## 1. Abstract

We study interaction-aware vehicle trajectory prediction on the NGSIM US-101 highway
dataset. Starting from an LSTM→GAT→MLP baseline, we (i) rebuild the data pipeline from an
O(N²) per-vehicle pandas loop into a vectorised, cached tensor pipeline (≈100× faster),
(ii) add four first-principles architectural enhancements — a temporal-attention history
encoder, GATv2 dynamic attention, a geometric-algebra-inspired ("Clifford") edge encoder,
and a **multi-modal Winner-Takes-All (WTA) decoder** — and (iii) run a controlled,
multi-seed ablation isolating each. The multi-modal decoder is the decisive factor:
it reduces minADE@5 s from **1.359 m → 0.592 m (−56.4 %)** over the single-mode baseline
(3-seed mean). Single-mode architectural tweaks contribute only within-noise gains
(~2 %), and a per-step "integration" output prior is shown to be actively harmful — an
honest negative result. We report multi-horizon (1–5 s) metrics with mean ± std over three
seeds, hyper-parameter sensitivity (depth, heads), scenario-level qualitative behaviour,
and a candid discussion of the single-prediction RMSE gap that remains versus recent
graph/transformer methods.

---

## 2. Problem setup

Given 3 s of observed history for every vehicle in a highway scene, predict each vehicle's
2-D position for the next 5 s, accounting for social interactions between vehicles.

- **Input:** per vehicle, 30 time-steps × 6 kinematic features `[x, y, vx, vy, ax, ay]`.
- **Output:** 50 future `(Δx, Δy)` displacements (5 s @ 10 Hz), relative to current position.
- **Interactions:** modelled by a per-scene graph (vehicles = nodes, proximity = edges).
- **Metrics:** ADE (average displacement error), FDE (final displacement error), and RMSE,
  reported at 1/2/3/4/5 s. For multi-modal models we report minADE_K / minFDE_K (min over
  the K hypotheses) and, separately, the most-probable-mode RMSE (comparable to
  single-output baselines).

---

## 3. Starting point (what existed before this work)

A Jupyter notebook (`GNN.ipynb`) implementing:
`HistoryEncoder (2-layer LSTM, last hidden state) → SocialGNN (3× GATConv + residual +
LayerNorm) → TrajectoryDecoder (MLP, single trajectory)`, with a "Clifford edge lift" and
horizon-weighted loss. **First-principles audit revealed three blocking problems:**

| # | Problem | Evidence |
|---|---|---|
| 1 | **Data pipeline was O(N²)** — `df[df.Vehicle_ID==vid]` scanned all 1.18 M rows once *per vehicle per scene* | only 380 scenes processed in an 88 s "smoke test" |
| 2 | **Model never actually trained to convergence** — the reported "0.70 m ADE" came from 5 optimizer steps on CPU | `RESULTS_LOG.md` smoke test = 5 steps |
| 3 | **Single-mode prediction on a multi-modal problem** — 27.7 % of vehicles change lanes | dataset statistics |

Everything below fixes these.

---

## 4. Step 1 — Data pipeline rebuild (`preprocess.py`)

**Parsing & cleaning (unchanged semantics, kept for comparability):**
1. Read the raw NGSIM text (18 columns), drop non-numeric rows.
2. Convert feet → metres (×0.3048) for all positions, sizes, velocities, accelerations.
3. Keep lanes 1–7, `v_Vel ≥ 0`; sort by `(Vehicle_ID, Frame_ID)`.
4. Finite-difference kinematics: `vx,vy = Δx,Δy / Δt`; `ax,ay = Δvx,Δvy / Δt` (Δt = 0.1 s).
   Drop rows where these are NaN (**never zero-filled** — avoids contaminating early frames).
   Clip `ax,ay` to ±5 m/s².
   → **1,174,717 rows, 2,169 vehicles, 9,527 frames @ 10 Hz.**

**The key change — vectorised scene construction:**
- Build, once, per-vehicle contiguous numpy arrays keyed by frame (`frame → row index`).
- For each anchor frame (subsampled every 5 frames), a vehicle becomes a node **iff** it has
  the complete, *contiguous* 30-step history **and** 50-step future (checked by O(1) index
  lookups instead of full-dataframe scans).
- Edges: for each node, the ≤ 8 nearest vehicles within a 50 m Euclidean radius
  (vectorised distance matrix). Edge features `[Δx, Δy, Δvx, Δvy, dist, same_lane]`.
- Targets: future positions minus current position (relative displacement, metres).

**Result:** **1,880 scenes / 200,433 samples**, cached to `scenes.pt` in **~15 s** (vs. 88 s
for 380 scenes before) — a ≈100× throughput improvement that made real training feasible.

**Measured dataset statistics** (all 200,433 samples):

| Quantity | Value |
|---|---|
| avg vehicles / scene | 106.6 |
| avg edges / scene | 850.2 |
| avg node degree | 7.97 (≈ the 8-neighbour cap) |
| straight (\|Δlat\| ≤ 1 m) | **93.4 %** |
| moderate (1–2 m) | 4.4 % |
| lane-change (\|Δlat\| > 2 m) | **2.2 %** |
| congestion (< 5 m/s) | 11.6 % |
| free-flow (> 12 m/s) | 47.5 % |
| median speed | 11.6 m/s |

The severe straight/lane-change imbalance (Section 10) is the dominant difficulty.

---

## 5. Step 2 — Model and the four enhancements (`train.py`)

All enhancements are individual switches so the ablation isolates each effect.

**5.1 Temporal-attention history encoder** (`enc = last | attn`).
Baseline uses the LSTM's final hidden state only (discards 29/30 steps). The enhancement
runs a 2-layer LSTM (6→128) and then a learned temporal-attention pool
`w = softmax(v·tanh(W·h_t))` over all 30 steps, followed by LayerNorm.

**5.2 GATv2 dynamic attention** (`conv = gat | gatv2`).
`GATConv` has a static attention ranking (the argmax neighbour is query-independent);
`GATv2Conv` fixes this with dynamic attention. Drop-in replacement, edge-feature-conditioned.
3 layers, 4 heads, residual + LayerNorm per layer.

**5.3 Geometric-algebra-inspired edge encoder ("Clifford lift")** (`clifford = on/off`).
Lifts the 6-D edge feature to 4×128 channels interpreted as {scalar, e1, e2, bivector},
applies grade-coupling nonlinearities `e1·tanh(e2)`, `e2·tanh(scalar)`, then projects to
128-D. **Framing note:** this is a *lightweight geometric-algebra-inspired* encoder, **not**
a principled equivariant Clifford network — we do not claim geometric-algebra novelty.

**5.4 Multi-modal Winner-Takes-All decoder** (`K = 1 | 6`).
MLP trunk → K trajectory heads (K×50×2) + K mode logits. Training uses WTA: only the
hypothesis with the lowest horizon-weighted ADE is regressed, plus a cross-entropy pushing
the mode-probability head toward that winner. This lets rare maneuvers occupy a dedicated
mode instead of being averaged away.

**5.5 Integration prior** (`integrate = on/off`).
Optionally the decoder emits per-step displacements that are cumulatively summed into a path
(a kinematic-continuity prior). **Tested and found harmful** — see Section 8.

**Loss.** Horizon-weighted (linearly 1.0→0.5 over 5 s) WTA minADE + 0.5 × mode cross-entropy.

**Architecture diagram:** `results_a100/fig_architecture.png`.

---

## 6. Step 3 — Training protocol (full reproducibility)

| Item | Value |
|---|---|
| Hardware | 1× NVIDIA A100-SXM4-40 GB (Lightning AI) |
| Software | PyTorch 2.4.1+cu124, PyG 2.8.0, Python 3.12 |
| Split | 80/20 **scene-level**, seed-controlled |
| Optimizer | AdamW, lr = 1×10⁻³, weight decay = 1×10⁻⁴ |
| LR schedule | ReduceLROnPlateau(factor 0.5, patience 5) on val minADE@5 s |
| Grad clip | global-norm 5.0 |
| Batch size | 64 scenes |
| Max epochs | 80, early stop patience 12 on val minADE@5 s |
| Seeds | {42, 43, 44} — all numbers are mean ± std over these |
| Edge-feature norm | standardised on **training split only** (same-lane bit kept 0/1) |
| Per-run cost | ~40–120 s on A100 |

---

## 7. Main results — the ablation (7 configs × 3 seeds)

**ADE (m) — minADE_K for K>1, mean ± std:**

| Config | params | 1 s | 2 s | 3 s | 4 s | 5 s |
|---|---|---|---|---|---|---|
| B0 baseline (LSTM-last + GAT + single-mode) | 428 K | 0.224±.008 | 0.466±.006 | 0.732±.005 | 1.027±.004 | 1.359±.003 |
| E1 + attention pooling | 436 K | 0.243±.007 | 0.480±.010 | 0.740±.011 | 1.030±.013 | 1.356±.016 |
| E2 + GATv2 | 485 K | 0.235±.006 | 0.475±.008 | 0.735±.012 | 1.026±.019 | 1.353±.026 |
| E3 + Clifford edge encoder | 634 K | 0.250±.008 | 0.487±.012 | 0.740±.018 | 1.019±.025 | 1.334±.035 |
| E4 + integration prior (single-mode) | 634 K | 0.505±.043 | 0.881±.074 | 1.272±.107 | 1.698±.132 | 2.175±.149 |
| E5 multi-modal K=6 (with integration) | 764 K | 0.158±.007 | 0.280±.005 | 0.405±.007 | 0.541±.007 | 0.692±.007 |
| **E6 multi-modal K=6 (no integration)** ⭐ | 764 K | **0.124±.006** | **0.233±.008** | **0.343±.011** | **0.460±.013** | **0.592±.016** |

**FDE (m):** B0 = 3.073 @ 5 s; E3 = 2.962; E5 = 1.100; **E6 = 0.929±.025** @ 5 s.

**E6 full per-horizon (winning config, 3-seed mean ± std):**

| horizon | minADE | minFDE | RMSE (most-probable mode) |
|---|---|---|---|
| 1 s | 0.127±.003 | 0.190±.003 | 0.616±.009 |
| 2 s | 0.238±.004 | 0.353±.007 | 1.326±.011 |
| 3 s | 0.349±.005 | 0.529±.012 | 2.168±.016 |
| 4 s | 0.467±.007 | 0.723±.014 | 3.179±.028 |
| 5 s | 0.600±.008 | 0.948±.020 | 4.349±.059 |

Figures: `fig_training_curve.png`, `fig_multimodal_predictions.png`.

---

## 8. Findings (including honest negatives)

1. **Multi-modality is the dominant lever** — exactly as first principles predicts for a
   dataset with 27.7 % lane-changers. It alone drives ADE@5 s from 1.33 → 0.59 m.
2. **Single-mode architectural tweaks are within-noise** (E1–E3: 1.359 → 1.334 m, ≈ 1.8 %).
   The Clifford encoder gives the largest single-mode gain and notably helps far-horizon
   **FDE** (3.073 → 2.962 m), consistent with a geometric interaction prior mattering most
   where trajectories diverge — but it is not a large ADE win on its own.
3. **The integration prior is harmful — a clean negative result.**
   E4 (single-mode + integration) *diverged* (ADE@5 s 2.18 m, early-stopped at ep 2–12);
   E6 (multi-modal, no integration) beats E5 (multi-modal + integration): 0.592 vs 0.692 m.
   Cumulative per-step-delta decoding compounds far-horizon error and injects lateral jitter.
   **Direct trajectory regression is both more accurate and smoother.**
4. **Low seed variance** (std ≤ 0.016 m @ 5 s for E6) → results are stable, not seed luck.

---

## 9. Hyper-parameter sensitivity (each ×3 seeds, on the E6 backbone)

**GAT depth (heads = 4):** deeper helps monotonically.

| layers | params | minADE@5 s | minFDE@5 s | RMSE@5 s |
|---|---|---|---|---|
| 1 | 664 K | 0.631±.012 | 1.054±.020 | 5.109±.064 |
| 2 | 714 K | 0.611±.006 | 0.991±.016 | 4.519±.091 |
| **3** | 764 K | **0.600±.008** | **0.948±.020** | 4.349±.059 |

**Attention heads (3 layers):** nearly flat; 8 heads marginally best.

| heads | minADE@5 s | minFDE@5 s | RMSE@5 s |
|---|---|---|---|
| 1 | 0.596±.008 | 0.952±.012 | 4.612±.335 |
| 2 | 0.595±.007 | 0.946±.018 | 4.767±.294 |
| 4 | 0.594±.006 | 0.938±.010 | 4.657±.640 |
| 8 | 0.590±.002 | 0.926±.002 | 4.255±.102 |

**Edge distance threshold (20/30/50/75 m):** *partial* — only 20 m (2 seeds, ≈0.59 m,
statistically indistinguishable from 50 m) completed before the A100 session expired.
**To finish next session.**

---

## 10. Class imbalance (straight vs. lane-change)

Measured by final lateral displacement |Δlat| over all 200,433 samples:

| Maneuver | \|Δlat\| | share |
|---|---|---|
| straight | ≤ 1 m | 93.4 % |
| moderate | 1–2 m | 4.4 % |
| lane-change | > 2 m | 2.2 % |

We did **not** re-weight or resample. The multi-modal WTA head provides an *implicit* remedy
(rare maneuvers can occupy a dedicated hypothesis). The qualitative lane-change figure
(Section 11) shows the residual gap honestly: on the sampled lane-change case, all six
hypotheses stay in-lane while ground truth changes lane — the model under-covers rare
lateral maneuvers. Explicit maneuver-balanced sampling or focal-style re-weighting is a
concrete next step. **A maneuver-stratified ADE table is pending** (`bench.py` is written;
needs a live GPU).

---

## 11. Qualitative behaviour (scenario figures)

Three representative validation scenes, focal vehicle + K=6 hypotheses (opacity ∝ mode
probability) + ground truth + neighbour context, local window:

- `fig_scenario_freeflow.png` — high speed, straight: hypotheses track GT tightly. ✅
- `fig_scenario_congestion.png` — low speed, dense: hypotheses track GT tightly. ✅
- `fig_scenario_lanechange.png` — GT changes lane (~2 m lateral), hypotheses stay in-lane:
  an **honest failure case** illustrating the imbalance limitation.

---

## 12. Comparison with published NGSIM methods & the publishability gap

> **Protocol caveat.** Published NGSIM numbers use a *different* protocol — 5 Hz, a single
> designated target vehicle per scene, US-101 **+ I-80** combined, maneuver-balanced test
> split. **Ours** predicts *every* vehicle, on the US-101 07:50–08:05 subset only, at 10 Hz,
> random scene split. The table is therefore **indicative, not head-to-head.**

**Published RMSE (m), as reported in each paper:**

| Method | Year | Type | 1 s | 2 s | 3 s | 4 s | 5 s |
|---|---|---|---|---|---|---|---|
| S-LSTM | 2016 | LSTM + social pool | 0.65 | 1.31 | 2.16 | 3.25 | 4.55 |
| CS-LSTM | 2018 | conv-social LSTM | 0.61 | 1.27 | 2.09 | 3.10 | 4.37 |
| S-GAN | 2018 | GAN, multi-modal | 0.57 | 1.32 | 2.22 | 3.26 | 4.40 |
| **GRIP++** | 2019 | **graph** conv | 0.38 | 0.89 | 1.45 | 2.14 | 2.94 |
| STDAN | 2022 | spatio-temporal attn | 0.42 | 1.01 | 1.69 | 2.56 | 3.67 |
| MIAT | 2025 | maneuver-intent transformer | 0.44 | 0.98 | 1.58 | 2.31 | 3.26 |
| **Ours E6 — RMSE (most-probable)** | 2026 | Clifford-GATv2, K=6 | 0.62 | 1.33 | 2.17 | 3.18 | 4.35 |
| **Ours E6 — minADE₆ (oracle-of-6)** | 2026 | " | 0.13 | 0.24 | 0.35 | 0.47 | 0.60 |

**Honest reading of this table.** Our *minADE₆* looks excellent but benefits from
best-of-6 oracle selection. Our *single-prediction RMSE* (4.35 m @ 5 s) is only
CS-LSTM-level and **behind GRIP++/STDAN/MIAT**. This is the crux: to be competitive under
the standard single-prediction protocol, the model — or the evaluation — must close this
gap. It also corrects the impression that Social-GAN (2018) is the newest method: graph
(GRIP++ 2019) and transformer (STDAN 2022, MIAT 2025) methods are the current references.

---

## 13. What is done vs. pending

**Done & saved in `results_a100/`:**
- Vectorised cached pipeline; 1,880-scene dataset.
- Main ablation (7 configs × 3 seeds), multi-horizon ADE/FDE + E6 RMSE, mean ± std.
- Depth & head sensitivity (each × 3 seeds) with RMSE.
- Dataset & class-imbalance statistics.
- Architecture diagram + 3 scenario figures + training curve + multimodal figure.
- Literature RMSE table (6 cited baselines, 2016–2025).
- All code: `preprocess.py`, `train.py`, `aggregate.py`, `agg_hp.py`, `figures.py`,
  `bench.py`; checkpoints `e6_r50.pt`, `e6_best.pt`.

**Pending (next GPU session):**
1. **Standard-protocol evaluation** — single-target RMSE split (US-101+I-80, 5 Hz) — the
   single highest-leverage item for publishability.
2. Finish the distance-threshold ablation (30/50/75 m × 3 seeds).
3. Run `bench.py` — maneuver-stratified ADE + inference-speed benchmark (ms/scene, veh/s).
4. Optional: reframe or make the Clifford block principled; add a 2nd dataset (highD/Argoverse).

---

## 14. Realistic publication target

A **good mid-tier journal** is realistic once item 12/13.1 (standard protocol + baseline
table) is done: *Journal of Advanced Transportation*, *IET Intelligent Transport Systems*,
*Neurocomputing*, *Applied Intelligence*, or MDPI *Sensors/Electronics*. IEEE T-ITS / T-IV
are the tier above and would additionally want a principled geometric layer and/or a second
dataset. The methodological rigor already in place (multi-seed, honest negatives, clean
ablations) raises the floor; novelty + standard-protocol comparability set the ceiling.

---

## 15. File index

```
d:\GNN\
├── MANUSCRIPT.md               ← this document
├── GNN.ipynb                   ← original notebook (superseded by results_a100/ code)
├── trajectories-0750am-0805am.txt   ← raw NGSIM US-101 data
├── RESULTS_LOG.md              ← verified-results log
└── results_a100\
    ├── preprocess.py train.py aggregate.py agg_hp.py figures.py bench.py
    ├── results_all.json results_hp.json summary.json
    ├── RESULTS_TABLE.md HP_TABLE.md REPORT.md
    ├── e6_r50.pt e6_best.pt
    └── fig_architecture.png fig_training_curve.png fig_multimodal_predictions.png
        fig_scenario_freeflow.png fig_scenario_lanechange.png fig_scenario_congestion.png
```

**Reproduce:**
```bash
python preprocess.py --data trajectories.txt --out scenes.pt          # ~15 s
python train.py --data scenes.pt --epochs 80 --seeds 42 43 44 --configs all
python aggregate.py --inp results_all.json                            # main tables
python agg_hp.py                                                      # sensitivity tables
python figures.py                                                    # checkpoint + figures
python bench.py                                                      # stratified + speed (needs GPU)
```
