# Leakage-controlled NGSIM benchmark — results

Runs aggregated: **2856** across tags ['ckpt_seg_i80_0400', 'ckpt_seg_i80_0500', 'ckpt_seg_us101_0750', 'ckpt_seg_us101_0805', 'raw', 'seg_i80_0400', 'seg_i80_0500', 'seg_i80_0515', 'seg_us101_0750', 'seg_us101_0805', 'seg_us101_0820', 'sg', 'transfer']. Failed jobs: **0**.

All numbers are on the **test** partition, evaluated once at the best-validation epoch. Selection never touched test.

Two conventions matter for reading every table below, and both were wrong in earlier versions of this file:

1. **† marks a seed-invariant protocol.** `temporal` splits do not depend on the seed, so their ± is training variance alone while `random`/`agent` ± also contains split variance.

2. **minADE₆ is an oracle over K modes.** It is never used to rank cells with different K. Architecture tables are K-matched (§3, §4); the effect of K itself is §11.


## 0. Run completeness

| Protocol | configs | seeds per cell (min/median/max) |
|---|---|---|
| random | 17 | 10 / 10 / 10 |
| temporal | 17 | 10 / 10 / 10 |
| agent | 17 | 10 / 10 / 10 |

Per-segment replication tags present: seg_i80_0400, seg_i80_0500, seg_i80_0515, seg_us101_0750, seg_us101_0805, seg_us101_0820.


## 1. The same model under three evaluation protocols

minADE₆ / minFDE₆ / most-probable RMSE at 5 s. `F_full` is the published architecture; `F_canon` is the SE(2)-equivariant variant.

| Protocol | Model | minADE@5s | minFDE@5s | mpRMSE@5s | 95% CI (minADE) | n |
|---|---|---|---|---|---|---|
| Random over overlapping scenes (leaky, legacy) | F_full | 0.609 ± 0.013 | 0.959 ± 0.021 | 4.466 ± 0.202 | [0.601, 0.616] | 10 |
| Random over overlapping scenes (leaky, legacy) | F_canon | 0.628 ± 0.012 | 1.052 ± 0.036 | 4.630 ± 0.121 | [0.621, 0.635] | 10 |
| Temporal blocks, 80-frame buffer | F_full | 0.693 ± 0.013† | 1.146 ± 0.031† | 5.502 ± 0.273† | [0.686, 0.701] | 10 |
| Temporal blocks, 80-frame buffer | F_canon | 0.662 ± 0.015† | 1.155 ± 0.044† | 5.073 ± 0.163† | [0.654, 0.671] | 10 |
| Agent-disjoint | F_full | 0.590 ± 0.019 | 0.934 ± 0.030 | 4.542 ± 0.310 | [0.580, 0.602] | 10 |
| Agent-disjoint | F_canon | 0.613 ± 0.014 | 1.019 ± 0.042 | 4.567 ± 0.143 | [0.605, 0.621] | 10 |

† `temporal` is seed-invariant by construction (`train_v3.py:70-88`): the split is a deterministic function of the anchor range. Its ± is **training variance only**, whereas `random` and `agent` ± include split variance as well. The two are not the same quantity and should not be compared as though they were.


## 2. Leakage penalty — the central result

Δ% is the change in test error when the leaky random split is replaced by a leakage-free one. Positive = the honest protocol is worse, i.e. that much of the reported accuracy was leakage. Welch (unpaired): the splits are different objects, so seeds do not pair across them. p-values are Holm-corrected within each protocol column. Comparisons in which either arm has zero across-seed variance are reported as `n/a (deg.)` rather than as an astronomically small p-value (see the module docstring).


### 2a. On minADE₆@5 s

| Config | random | temporal† | Δ% | p_holm | agent | Δ% | p_holm |
|---|---|---|---|---|---|---|---|
| B0_baseline | 1.379 ± 0.021 | 1.677 ± 0.041† | +21.7% | 2.4e-10 | 1.382 ± 0.026 | +0.2% | 1 |
| B0_baseline_K6 | 0.602 ± 0.007 | 0.679 ± 0.018† | +12.8% | 6.5e-07 | 0.582 ± 0.011 | -3.2% | 0.0034 |
| BL_lstm | 1.849 ± 0.015 | 2.570 ± 0.213† | +39.0% | 1.1e-05 | 1.838 ± 0.027 | -0.6% | 1 |
| BL_lstm_K6 | 0.691 ± 0.012 | 0.872 ± 0.064† | +26.1% | 3.3e-05 | 0.678 ± 0.012 | -1.8% | 0.3 |
| E1_attn | 1.392 ± 0.014 | 1.736 ± 0.065† | +24.7% | 2.1e-07 | 1.376 ± 0.037 | -1.2% | 1 |
| E1_attn_K6 | 0.607 ± 0.012 | 0.681 ± 0.020† | +12.3% | 6.5e-07 | 0.590 ± 0.012 | -2.8% | 0.085 |
| E2_gatv2 | 1.379 ± 0.024 | 1.768 ± 0.088† | +28.2% | 6.5e-07 | 1.374 ± 0.036 | -0.3% | 1 |
| E3_clifford | 1.356 ± 0.044 | 1.765 ± 0.089† | +30.2% | 9.5e-08 | 1.354 ± 0.024 | -0.1% | 1 |
| E4_integrate | 2.027 ± 0.312 | 1.915 ± 0.051† | -5.5% | 0.29 | 1.879 ± 0.081 | -7.3% | 1 |
| E4_integrate_K6 | 0.685 ± 0.019 | 0.733 ± 0.019† | +7.1% | 8.4e-05 | 0.705 ± 0.028 | +2.9% | 0.74 |
| E5_multimodal | 0.688 ± 0.028 | 0.739 ± 0.030† | +7.3% | 0.0021 | 0.705 ± 0.029 | +2.5% | 1 |
| F_canon | 0.628 ± 0.012 | 0.662 ± 0.015† | +5.5% | 8.4e-05 | 0.613 ± 0.014 | -2.4% | 0.28 |
| F_full | 0.609 ± 0.013 | 0.693 ± 0.013† | +13.9% | 2.2e-10 | 0.590 ± 0.019 | -3.0% | 0.29 |
| LOO_attn | 0.592 ± 0.011 | 0.688 ± 0.014† | +16.2% | 5.1e-11 | 0.579 ± 0.014 | -2.1% | 0.35 |
| LOO_clifford | 0.608 ± 0.007 | 0.681 ± 0.010† | +12.1% | 1.2e-11 | 0.582 ± 0.009 | -4.2% | 5.2e-05 |
| LOO_gatv2 | 0.607 ± 0.014 | 0.659 ± 0.011† | +8.5% | 6.5e-07 | 0.583 ± 0.012 | -3.9% | 0.012 |
| LOO_multimodal | 1.369 ± 0.029 | 1.759 ± 0.095† | +28.5% | 7.6e-07 | 1.354 ± 0.027 | -1.1% | 1 |

† `temporal` is seed-invariant by construction (`train_v3.py:70-88`): the split is a deterministic function of the anchor range. Its ± is **training variance only**, whereas `random` and `agent` ± include split variance as well. The two are not the same quantity and should not be compared as though they were.


### 2b. On most-probable RMSE@5 s — the deployable metric

minADE₆ flatters K=6 cells. mpRMSE is what a system following the mode it believes would actually incur, and is the number comparable to deterministic literature baselines. **If the penalty survives here it is not an artefact of the oracle.**

| Config | random | temporal† | Δ% | p_holm | agent | Δ% | p_holm |
|---|---|---|---|---|---|---|---|
| B0_baseline | 4.108 ± 0.076 | 5.241 ± 0.186† | +27.6% | 1e-08 | 4.111 ± 0.115 | +0.1% | 1 |
| B0_baseline_K6 | 4.466 ± 0.094 | 5.553 ± 0.271† | +24.4% | 1.3e-06 | 4.356 ± 0.145 | -2.4% | 1 |
| BL_lstm | 5.931 ± 0.056 | 7.644 ± 0.690† | +28.9% | 0.00012 | 5.901 ± 0.111 | -0.5% | 1 |
| BL_lstm_K6 | 6.524 ± 0.488 | 9.357 ± 1.677† | +43.4% | 0.00076 | 6.291 ± 0.141 | -3.6% | 1 |
| E1_attn | 4.109 ± 0.050 | 5.277 ± 0.198† | +28.4% | 7e-08 | 4.041 ± 0.139 | -1.6% | 1 |
| E1_attn_K6 | 4.446 ± 0.111 | 5.546 ± 0.229† | +24.7% | 7e-08 | 4.414 ± 0.189 | -0.7% | 1 |
| E2_gatv2 | 4.080 ± 0.077 | 5.400 ± 0.303† | +32.4% | 1.2e-06 | 4.052 ± 0.177 | -0.7% | 1 |
| E3_clifford | 3.975 ± 0.157 | 5.267 ± 0.354† | +32.5% | 1.6e-06 | 3.973 ± 0.130 | -0.0% | 1 |
| E4_integrate | 5.669 ± 0.645 | 5.543 ± 0.095† | -2.2% | 0.56 | 5.398 ± 0.166 | -4.8% | 1 |
| E4_integrate_K6 | 5.089 ± 0.217 | 5.712 ± 0.278† | +12.2% | 0.00013 | 5.295 ± 0.187 | +4.0% | 0.62 |
| E5_multimodal | 5.111 ± 0.360 | 5.782 ± 0.280† | +13.1% | 0.00069 | 5.365 ± 0.416 | +5.0% | 1 |
| F_canon | 4.630 ± 0.121 | 5.073 ± 0.163† | +9.6% | 2.3e-05 | 4.567 ± 0.143 | -1.3% | 1 |
| F_full | 4.466 ± 0.202 | 5.502 ± 0.273† | +23.2% | 4.5e-07 | 4.542 ± 0.310 | +1.7% | 1 |
| LOO_attn | 4.345 ± 0.079 | 5.497 ± 0.417† | +26.5% | 5.7e-05 | 4.288 ± 0.157 | -1.3% | 1 |
| LOO_clifford | 4.697 ± 0.342 | 5.556 ± 0.281† | +18.3% | 6e-05 | 4.482 ± 0.455 | -4.6% | 1 |
| LOO_gatv2 | 4.528 ± 0.183 | 5.481 ± 0.288† | +21.0% | 2.2e-06 | 4.546 ± 0.484 | +0.4% | 1 |
| LOO_multimodal | 4.027 ± 0.090 | 5.293 ± 0.358† | +31.4% | 6.1e-06 | 3.981 ± 0.139 | -1.1% | 1 |

† `temporal` is seed-invariant by construction (`train_v3.py:70-88`): the split is a deterministic function of the anchor range. Its ± is **training variance only**, whereas `random` and `agent` ± include split variance as well. The two are not the same quantity and should not be compared as though they were.


## 3. Does the protocol manufacture architectural conclusions? (K-matched)

Configs ranked by test error, best first — **restricted to K=6 cells**, so minADE₆ scores every row on six guesses and the ranking is about the architecture rather than about K (HANDOFF §6.4). Both metrics are shown because they do not always agree, and where they disagree that is the finding.


**Random over overlapping scenes (leaky, legacy)** (K=6 cells only)

| rank (minADE₆) | config | minADE@5s | mpRMSE@5s | rank (mpRMSE) |
|---|---|---|---|---|
| 1 | LOO_attn | 0.592 ± 0.011 | 4.345 ± 0.079 | 1 |
| 2 | B0_baseline_K6 | 0.602 ± 0.007 | 4.466 ± 0.094 | 3 |
| 3 | LOO_gatv2 | 0.607 ± 0.014 | 4.528 ± 0.183 | 5 |
| 4 | E1_attn_K6 | 0.607 ± 0.012 | 4.446 ± 0.111 | 2 |
| 5 | LOO_clifford | 0.608 ± 0.007 | 4.697 ± 0.342 | 7 |
| 6 | F_full | 0.609 ± 0.013 | 4.466 ± 0.202 | 4 |
| 7 | F_canon | 0.628 ± 0.012 | 4.630 ± 0.121 | 6 |
| 8 | E4_integrate_K6 | 0.685 ± 0.019 | 5.089 ± 0.217 | 8 |
| 9 | E5_multimodal | 0.688 ± 0.028 | 5.111 ± 0.360 | 9 |
| 10 | BL_lstm_K6 | 0.691 ± 0.012 | 6.524 ± 0.488 | 10 |

**Temporal blocks, 80-frame buffer** (K=6 cells only)

| rank (minADE₆) | config | minADE@5s | mpRMSE@5s | rank (mpRMSE) |
|---|---|---|---|---|
| 1 | LOO_gatv2 | 0.659 ± 0.011† | 5.481 ± 0.288† | 2 |
| 2 | F_canon | 0.662 ± 0.015† | 5.073 ± 0.163† | 1 |
| 3 | B0_baseline_K6 | 0.679 ± 0.018† | 5.553 ± 0.271† | 6 |
| 4 | LOO_clifford | 0.681 ± 0.010† | 5.556 ± 0.281† | 7 |
| 5 | E1_attn_K6 | 0.681 ± 0.020† | 5.546 ± 0.229† | 5 |
| 6 | LOO_attn | 0.688 ± 0.014† | 5.497 ± 0.417† | 3 |
| 7 | F_full | 0.693 ± 0.013† | 5.502 ± 0.273† | 4 |
| 8 | E4_integrate_K6 | 0.733 ± 0.019† | 5.712 ± 0.278† | 8 |
| 9 | E5_multimodal | 0.739 ± 0.030† | 5.782 ± 0.280† | 9 |
| 10 | BL_lstm_K6 | 0.872 ± 0.064† | 9.357 ± 1.677† | 10 |

**Agent-disjoint** (K=6 cells only)

| rank (minADE₆) | config | minADE@5s | mpRMSE@5s | rank (mpRMSE) |
|---|---|---|---|---|
| 1 | LOO_attn | 0.579 ± 0.014 | 4.288 ± 0.157 | 1 |
| 2 | B0_baseline_K6 | 0.582 ± 0.011 | 4.356 ± 0.145 | 2 |
| 3 | LOO_clifford | 0.582 ± 0.009 | 4.482 ± 0.455 | 4 |
| 4 | LOO_gatv2 | 0.583 ± 0.012 | 4.546 ± 0.484 | 6 |
| 5 | F_full | 0.590 ± 0.019 | 4.542 ± 0.310 | 5 |
| 6 | E1_attn_K6 | 0.590 ± 0.012 | 4.414 ± 0.189 | 3 |
| 7 | F_canon | 0.613 ± 0.014 | 4.567 ± 0.143 | 7 |
| 8 | BL_lstm_K6 | 0.678 ± 0.012 | 6.291 ± 0.141 | 10 |
| 9 | E4_integrate_K6 | 0.705 ± 0.028 | 5.295 ± 0.187 | 8 |
| 10 | E5_multimodal | 0.705 ± 0.029 | 5.365 ± 0.416 | 9 |

**Rank correlation between protocols (Kendall τ)** — τ well below 1 is the finding: the same experiment, ranked differently. Computed on K-matched cells only; the earlier version of this table was partly measuring the K=1/K=6 boundary.

| pair | τ | p | n configs |
|---|---|---|---|
| random vs temporal | 0.511 | 0.0466 | 10 |
| random vs agent | 0.778 | 0.000946 | 10 |
| temporal vs agent | 0.378 | 0.156 | 10 |

K=1 cells excluded from the ranking above: B0_baseline, BL_lstm, E1_attn, E2_gatv2, E3_clifford, E4_integrate, LOO_multimodal. They appear in §6 and §11.


† `temporal` is seed-invariant by construction (`train_v3.py:70-88`): the split is a deterministic function of the anchor range. Its ± is **training variance only**, whereas `random` and `agent` ± include split variance as well. The two are not the same quantity and should not be compared as though they were.


## 4. Leave-one-out ablation (paired over seeds)

Each row removes ONE component from `F_full`. Δ = LOO − F_full; positive means removing it hurt, i.e. the component earns its place. Paired over seeds (a seed fixes the split, so both cells saw identical data); Holm-corrected within each protocol.

`LOO_multimodal` is K=1 against `F_full`'s K=6 and is therefore **not a component ablation** on minADE₆ — it is the oracle changing size. Its minADE row is marked ‡ and should be read from §11 instead. The other three rows are K-matched.


**Random over overlapping scenes (leaky, legacy)** (F_full = 0.609 ± 0.013 minADE, 4.466 ± 0.202 mpRMSE)

| removed | K | Δ minADE (m) | d_z | p (Holm) | Δ mpRMSE (m) | d_z | p (Holm) | n |
|---|---|---|---|---|---|---|---|---|
| attn | 6 | -0.0168 | -1.50 | 0.0032 | -0.1207 | -0.61 | 0.26 | 10 |
| gatv2 | 6 | -0.0016 | -0.11 | 1 | +0.0628 | +0.23 | 0.48 | 10 |
| clifford | 6 | -0.0009 | -0.07 | 1 | +0.2315 | +0.50 | 0.3 | 10 |
| multimodal‡ | 1 | +0.7600 | +25.79 | 1.3e-13 | -0.4387 | -2.55 | 8.4e-05 | 10 |

‡ K differs from `F_full`; the minADE column is an oracle-size comparison, not an ablation. See §11.


**Temporal blocks, 80-frame buffer** (F_full = 0.693 ± 0.013† minADE, 5.502 ± 0.273† mpRMSE)

| removed | K | Δ minADE (m) | d_z | p (Holm) | Δ mpRMSE (m) | d_z | p (Holm) | n |
|---|---|---|---|---|---|---|---|---|
| attn | 6 | -0.0052 | -0.35 | 0.3 | -0.0045 | -0.01 | 1 | 10 |
| gatv2 | 6 | -0.0345 | -1.98 | 0.00045 | -0.0202 | -0.04 | 1 | 10 |
| clifford | 6 | -0.0117 | -0.83 | 0.056 | +0.0545 | +0.15 | 1 | 10 |
| multimodal‡ | 1 | +1.0663 | +11.40 | 1.9e-10 | -0.2090 | -0.45 | 0.76 | 10 |

‡ K differs from `F_full`; the minADE column is an oracle-size comparison, not an ablation. See §11.


**Agent-disjoint** (F_full = 0.590 ± 0.019 minADE, 4.542 ± 0.310 mpRMSE)

| removed | K | Δ minADE (m) | d_z | p (Holm) | Δ mpRMSE (m) | d_z | p (Holm) | n |
|---|---|---|---|---|---|---|---|---|
| attn | 6 | -0.0111 | -0.88 | 0.064 | -0.2545 | -0.72 | 0.15 | 10 |
| gatv2 | 6 | -0.0068 | -0.49 | 0.17 | +0.0041 | +0.01 | 1 | 10 |
| clifford | 6 | -0.0079 | -0.61 | 0.17 | -0.0605 | -0.10 | 1 | 10 |
| multimodal‡ | 1 | +0.7634 | +37.50 | 4.4e-15 | -0.5613 | -1.72 | 0.0017 | 10 |

‡ K differs from `F_full`; the minADE column is an oracle-size comparison, not an ablation. See §11.


## 5. Does a genuine SE(2)-equivariant encoder help? (AUDIT D4)

`F_full` uses the gated "Clifford" edge lift, which has no equivariance property. `LOO_clifford` replaces it with a plain edge MLP. `F_canon` canonicalises into the ego-velocity frame and is exactly SE(2)-equivariant (verified numerically to 1.4e-5 by `verify_model.py`). `F_canon` vs `LOO_clifford` isolates canonicalisation; `F_full` vs `LOO_clifford` isolates the Clifford block. All three are K=6, so this comparison is K-matched by construction. Paired over seeds.

| Protocol | comparison | Δ minADE@5s (m) | d_z | p paired | Δ mpRMSE@5s (m) | d_z | p paired | n |
|---|---|---|---|---|---|---|---|---|
| random | Clifford block vs plain MLP | +0.0009 | +0.07 | 0.83 | -0.2315 | -0.50 | 0.15 | 10 |
| random | SE(2)-canonical vs plain MLP | +0.0203 | +1.81 | 0.00029 | -0.0676 | -0.16 | 0.62 | 10 |
| random | SE(2)-canonical vs Clifford | +0.0193 | +1.08 | 0.0077 | +0.1639 | +0.65 | 0.072 | 10 |
| temporal† | Clifford block vs plain MLP | +0.0117 | +0.83 | 0.028 | -0.0545 | -0.15 | 0.65 | 10 |
| temporal† | SE(2)-canonical vs plain MLP | -0.0193 | -1.14 | 0.0057 | -0.4826 | -1.35 | 0.0021 | 10 |
| temporal† | SE(2)-canonical vs Clifford | -0.0309 | -1.69 | 0.00047 | -0.4281 | -1.19 | 0.0044 | 10 |
| agent | Clifford block vs plain MLP | +0.0079 | +0.61 | 0.087 | +0.0605 | +0.10 | 0.76 | 10 |
| agent | SE(2)-canonical vs plain MLP | +0.0306 | +2.81 | 9.5e-06 | +0.0854 | +0.16 | 0.63 | 10 |
| agent | SE(2)-canonical vs Clifford | +0.0227 | +1.73 | 0.0004 | +0.0249 | +0.08 | 0.82 | 10 |

† `temporal` is seed-invariant by construction (`train_v3.py:70-88`): the split is a deterministic function of the anchor range. Its ± is **training variance only**, whereas `random` and `agent` ± include split variance as well. The two are not the same quantity and should not be compared as though they were.


## 6. In-pipeline baselines (identical test targets)

Constant-velocity is notoriously hard to beat on 5 s highway horizons; `BL_lstm` is the same encoder/decoder with the interaction graph removed entirely. Together they separate "the model works" from "the graph works". RMSE is of the most-probable mode — the number comparable to deterministic literature baselines. minADE₆ is an oracle-of-6 number and is NOT comparable to them.

| Protocol | model | K | minADE@5s | RMSE@1s | RMSE@2s | RMSE@3s | RMSE@4s | RMSE@5s |
|---|---|---|---|---|---|---|---|---|
| random | CV_constant_velocity | — | 2.348 ± 0.015 | 0.733 ± 0.011 | 1.869 ± 0.017 | 3.350 ± 0.025 | 5.200 ± 0.034 | 7.388 ± 0.046 |
| random | CA_constant_accel | — | 7.296 ± 0.058 | 1.223 ± 0.013 | 4.676 ± 0.036 | 10.324 ± 0.072 | 18.214 ± 0.119 | 28.351 ± 0.178 |
| random | BL_lstm | 1 | 1.849 ± 0.015 | 0.623 ± 0.012 | 1.502 ± 0.017 | 2.673 ± 0.023 | 4.159 ± 0.036 | 5.931 ± 0.056 |
| random | BL_lstm_K6 | 6 | 0.691 ± 0.012 | 0.658 ± 0.036 | 1.646 ± 0.134 | 2.965 ± 0.263 | 4.604 ± 0.386 | 6.524 ± 0.488 |
| random | F_full | 6 | 0.609 ± 0.013 | 0.629 ± 0.030 | 1.366 ± 0.066 | 2.239 ± 0.106 | 3.269 ± 0.149 | 4.466 ± 0.202 |
| random | F_canon | 6 | 0.628 ± 0.012 | 0.607 ± 0.016 | 1.366 ± 0.040 | 2.270 ± 0.068 | 3.356 ± 0.095 | 4.630 ± 0.121 |
| temporal | CV_constant_velocity | — | 2.274 ± 0.000† | 0.718 ± 0.000† | 1.860 ± 0.000† | 3.343 ± 0.000† | 5.185 ± 0.000† | 7.357 ± 0.000† |
| temporal | CA_constant_accel | — | 6.366 ± 0.000† | 1.113 ± 0.000† | 4.273 ± 0.000† | 9.435 ± 0.000† | 16.646 ± 0.000† | 25.922 ± 0.000† |
| temporal | BL_lstm | 1 | 2.570 ± 0.213† | 0.933 ± 0.122† | 2.169 ± 0.227† | 3.687 ± 0.315† | 5.530 ± 0.447† | 7.644 ± 0.690† |
| temporal | BL_lstm_K6 | 6 | 0.872 ± 0.064† | 0.943 ± 0.122† | 2.378 ± 0.457† | 4.292 ± 0.812† | 6.643 ± 1.250† | 9.357 ± 1.677† |
| temporal | F_full | 6 | 0.693 ± 0.013† | 0.743 ± 0.024† | 1.616 ± 0.040† | 2.684 ± 0.094† | 3.972 ± 0.171† | 5.502 ± 0.273† |
| temporal | F_canon | 6 | 0.662 ± 0.015† | 0.645 ± 0.015† | 1.487 ± 0.043† | 2.489 ± 0.076† | 3.687 ± 0.118† | 5.073 ± 0.163† |
| agent | CV_constant_velocity | — | 2.348 ± 0.036 | 0.737 ± 0.022 | 1.879 ± 0.041 | 3.358 ± 0.064 | 5.206 ± 0.102 | 7.393 ± 0.152 |
| agent | CA_constant_accel | — | 7.304 ± 0.058 | 1.226 ± 0.019 | 4.683 ± 0.046 | 10.335 ± 0.086 | 18.230 ± 0.140 | 28.375 ± 0.207 |
| agent | BL_lstm | 1 | 1.838 ± 0.027 | 0.626 ± 0.019 | 1.501 ± 0.031 | 2.662 ± 0.052 | 4.137 ± 0.078 | 5.901 ± 0.111 |
| agent | BL_lstm_K6 | 6 | 0.678 ± 0.012 | 0.633 ± 0.020 | 1.576 ± 0.032 | 2.835 ± 0.056 | 4.418 ± 0.098 | 6.291 ± 0.141 |
| agent | F_full | 6 | 0.590 ± 0.019 | 0.624 ± 0.039 | 1.385 ± 0.095 | 2.283 ± 0.170 | 3.330 ± 0.246 | 4.542 ± 0.310 |
| agent | F_canon | 6 | 0.613 ± 0.014 | 0.604 ± 0.023 | 1.356 ± 0.041 | 2.252 ± 0.071 | 3.321 ± 0.106 | 4.567 ± 0.143 |

The analytic baselines are deterministic given a split, so under `temporal` — which is itself seed-invariant — they are identical across all seeds and their ± is exactly 0.000. That is the expected result, not a suspiciously stable one, and it is why no p-value is computed against them under `temporal`.


† `temporal` is seed-invariant by construction (`train_v3.py:70-88`): the split is a deterministic function of the anchor range. Its ± is **training variance only**, whereas `random` and `agent` ± include split variance as well. The two are not the same quantity and should not be compared as though they were.


## 7. Full-model per-horizon detail

| Protocol | model | metric | 1 s | 2 s | 3 s | 4 s | 5 s |
|---|---|---|---|---|---|---|---|
| random | F_full | ade | 0.132 ± 0.004 | 0.243 ± 0.007 | 0.355 ± 0.009 | 0.475 ± 0.011 | 0.609 ± 0.013 |
| random | F_full | fde | 0.195 ± 0.006 | 0.361 ± 0.011 | 0.535 ± 0.015 | 0.734 ± 0.018 | 0.959 ± 0.021 |
| random | F_full | rmse | 0.629 ± 0.030 | 1.366 ± 0.066 | 2.239 ± 0.106 | 3.269 ± 0.149 | 4.466 ± 0.202 |
| random | F_canon | ade | 0.116 ± 0.003 | 0.232 ± 0.004 | 0.351 ± 0.007 | 0.481 ± 0.010 | 0.628 ± 0.012 |
| random | F_canon | fde | 0.182 ± 0.004 | 0.366 ± 0.011 | 0.564 ± 0.019 | 0.791 ± 0.027 | 1.052 ± 0.036 |
| random | F_canon | rmse | 0.607 ± 0.016 | 1.366 ± 0.040 | 2.270 ± 0.068 | 3.356 ± 0.095 | 4.630 ± 0.121 |
| temporal | F_full | ade | 0.156 ± 0.008† | 0.271 ± 0.010† | 0.393 ± 0.011† | 0.531 ± 0.012† | 0.693 ± 0.013† |
| temporal | F_full | fde | 0.223 ± 0.011† | 0.398 ± 0.014† | 0.599 ± 0.017† | 0.844 ± 0.021† | 1.146 ± 0.031† |
| temporal | F_full | rmse | 0.743 ± 0.024† | 1.616 ± 0.040† | 2.684 ± 0.094† | 3.972 ± 0.171† | 5.502 ± 0.273† |
| temporal | F_canon | ade | 0.119 ± 0.004† | 0.236 ± 0.006† | 0.361 ± 0.008† | 0.501 ± 0.012† | 0.662 ± 0.015† |
| temporal | F_canon | fde | 0.184 ± 0.006† | 0.376 ± 0.013† | 0.593 ± 0.021† | 0.849 ± 0.030† | 1.155 ± 0.044† |
| temporal | F_canon | rmse | 0.645 ± 0.015† | 1.487 ± 0.043† | 2.489 ± 0.076† | 3.687 ± 0.118† | 5.073 ± 0.163† |
| agent | F_full | ade | 0.123 ± 0.006 | 0.232 ± 0.009 | 0.341 ± 0.013 | 0.458 ± 0.016 | 0.590 ± 0.019 |
| agent | F_full | fde | 0.186 ± 0.008 | 0.346 ± 0.014 | 0.517 ± 0.020 | 0.711 ± 0.024 | 0.934 ± 0.030 |
| agent | F_full | rmse | 0.624 ± 0.039 | 1.385 ± 0.095 | 2.283 ± 0.170 | 3.330 ± 0.246 | 4.542 ± 0.310 |
| agent | F_canon | ade | 0.112 ± 0.004 | 0.227 ± 0.005 | 0.344 ± 0.008 | 0.470 ± 0.011 | 0.613 ± 0.014 |
| agent | F_canon | fde | 0.178 ± 0.005 | 0.356 ± 0.011 | 0.545 ± 0.018 | 0.765 ± 0.027 | 1.019 ± 0.042 |
| agent | F_canon | rmse | 0.604 ± 0.023 | 1.356 ± 0.041 | 2.252 ± 0.071 | 3.321 ± 0.106 | 4.567 ± 0.143 |

## 8. Sensitivity to kinematic differentiation (AUDIT D7)

NGSIM positions carry ~10 cm tracking jitter; differencing twice at Δt = 0.1 s amplifies it 100×, and the ±5 m/s² clip in the published pipeline saturates the noise rather than removing it (Coifman & Li, 2017). `sg` replaces finite differences with Savitzky–Golay differentiation over a 1.1 s cubic window. If the leakage penalty survives, the headline is robust to the standard NGSIM noise objection — which is the objection that caused Westny et al. (2025) to exclude NGSIM from their benchmark suite altogether.

| Protocol | config | raw minADE@5s | SG minADE@5s | Δ% | p (Welch) |
|---|---|---|---|---|---|
| random | BL_lstm | 1.849 ± 0.015 | 1.469 ± 0.031 | -20.5% | 2e-06 |
| random | CA_constant_accel | 7.296 ± 0.058 | 3.504 ± 0.476 | -52.0% | 5.3e-05 |
| random | CV_constant_velocity | 2.348 ± 0.015 | 2.156 ± 0.102 | -8.2% | 0.013 |
| random | F_canon | 0.628 ± 0.012 | 0.545 ± 0.009 | -13.2% | 2e-08 |
| random | F_full | 0.609 ± 0.013 | 0.471 ± 0.046 | -22.6% | 0.0021 |
| random | LOO_clifford | 0.608 ± 0.007 | 0.526 ± 0.008 | -13.4% | 1.8e-07 |
| random | LOO_multimodal | 1.369 ± 0.029 | 1.136 ± 0.034 | -17.0% | 4e-06 |
| temporal† | BL_lstm | 2.570 ± 0.213 | 1.761 ± 0.431 | -31.5% | 0.011 |
| temporal† | CA_constant_accel | 6.366 ± 0.000 | 3.443 ± 0.234 | -45.9% | n/a (deg.) |
| temporal† | CV_constant_velocity | 2.274 ± 0.000 | 2.120 ± 0.068 | -6.7% | n/a (deg.) |
| temporal† | F_canon | 0.662 ± 0.015 | 0.565 ± 0.006 | -14.7% | 1.6e-10 |
| temporal† | F_full | 0.693 ± 0.013 | 0.516 ± 0.070 | -25.5% | 0.0046 |
| temporal† | LOO_clifford | 0.681 ± 0.010 | 0.584 ± 0.016 | -14.3% | 2.7e-05 |
| temporal† | LOO_multimodal | 1.759 ± 0.095 | 1.458 ± 0.040 | -17.1% | 1e-06 |
| agent | BL_lstm | 1.838 ± 0.027 | 1.466 ± 0.012 | -20.3% | 1.3e-14 |
| agent | CA_constant_accel | 7.304 ± 0.058 | 3.529 ± 0.469 | -51.7% | 5.1e-05 |
| agent | CV_constant_velocity | 2.348 ± 0.036 | 2.152 ± 0.051 | -8.4% | 0.00022 |
| agent | F_canon | 0.613 ± 0.014 | 0.537 ± 0.015 | -12.4% | 2.1e-05 |
| agent | F_full | 0.590 ± 0.019 | 0.470 ± 0.045 | -20.3% | 0.0028 |
| agent | LOO_clifford | 0.582 ± 0.009 | 0.515 ± 0.017 | -11.5% | 0.00035 |
| agent | LOO_multimodal | 1.354 ± 0.027 | 1.148 ± 0.031 | -15.2% | 3.9e-06 |

**Leakage penalty recomputed on SG kinematics** (compare with §2a):

| Config | random | temporal | Δ% | agent | Δ% |
|---|---|---|---|---|---|
| BL_lstm | 1.469 ± 0.031 | 1.761 ± 0.431† | +19.8% | 1.466 ± 0.012 | -0.3% |
| CA_constant_accel | 3.504 ± 0.476 | 3.443 ± 0.234† | -1.7% | 3.529 ± 0.469 | +0.7% |
| CV_constant_velocity | 2.156 ± 0.102 | 2.120 ± 0.068† | -1.7% | 2.152 ± 0.051 | -0.2% |
| F_canon | 0.545 ± 0.009 | 0.565 ± 0.006† | +3.5% | 0.537 ± 0.015 | -1.5% |
| F_full | 0.471 ± 0.046 | 0.516 ± 0.070† | +9.5% | 0.470 ± 0.045 | -0.2% |
| LOO_clifford | 0.526 ± 0.008 | 0.584 ± 0.016† | +11.0% | 0.515 ± 0.017 | -2.1% |
| LOO_multimodal | 1.136 ± 0.034 | 1.458 ± 0.040† | +28.4% | 1.148 ± 0.031 | +1.1% |

† `temporal` is seed-invariant by construction (`train_v3.py:70-88`): the split is a deterministic function of the anchor range. Its ± is **training variance only**, whereas `random` and `agent` ± include split variance as well. The two are not the same quantity and should not be compared as though they were.


## 9. Does the leakage penalty replicate across freeway segments?

A penalty measured on one 15-minute recording is an anecdote. Each row is an independent replication on a different NGSIM freeway segment: its own vehicles, its own traffic regime, and for I-80 a different road entirely. Segments are never pooled — `Vehicle_ID` and `Frame_ID` are unique only within a segment, so concatenating them would fuse distinct vehicles.


### 9a. Temporal penalty on minADE₆@5 s

| Segment | site | BL_lstm | F_canon | F_full | LOO_clifford | mean |
|---|---|---|---|---|---|---|
| us101_0750 | US-101 | +38.8% | +5.2% | +14.0% | +14.8% | **+18.2%** |
| us101_0805 | US-101 | +2.8% | +0.3% | +3.6% | +1.0% | **+1.9%** |
| us101_0820 | US-101 | +2.1% | +6.4% | +6.7% | +6.3% | **+5.4%** |
| i80_0400 | I-80 | +7.8% | +5.7% | +7.4% | +6.7% | **+6.9%** |
| i80_0500 | I-80 | -2.3% | +1.2% | -2.0% | -2.1% | **-1.3%** |
| i80_0515 | I-80 | -4.2% | -3.5% | -4.4% | -4.4% | **-4.1%** |
| **mean over segments** | | **+7.5%** | **+2.5%** | **+4.2%** | **+3.7%** | |
| **n segments** | | 6 | 6 | 6 | 6 | |

| config | segments with a positive penalty | mean ± sd | t vs 0 over segments | p |
|---|---|---|---|---|
| BL_lstm | 4 / 6 | +7.5% ± 15.9 | +1.16 | 0.3 |
| F_canon | 5 / 6 | +2.5% ± 3.9 | +1.60 | 0.169 |
| F_full | 4 / 6 | +4.2% ± 6.7 | +1.54 | 0.185 |
| LOO_clifford | 4 / 6 | +3.7% ± 7.0 | +1.30 | 0.25 |

This one-sample test treats the **segment** as the unit of replication, which is the right unit: seeds within a segment share a recording, so they are not independent evidence that the effect generalises across recordings. n is at most 6 here, so the test is deliberately conservative.


### 9b. Temporal penalty on mpRMSE@5 s

| Segment | site | BL_lstm | F_canon | F_full | LOO_clifford | mean |
|---|---|---|---|---|---|---|
| us101_0750 | US-101 | +32.8% | +7.9% | +21.7% | +24.4% | **+21.7%** |
| us101_0805 | US-101 | +1.4% | -0.6% | +2.5% | -0.7% | **+0.6%** |
| us101_0820 | US-101 | +0.6% | +8.0% | +8.1% | +8.9% | **+6.4%** |
| i80_0400 | I-80 | +5.6% | +7.8% | +6.3% | +6.1% | **+6.5%** |
| i80_0500 | I-80 | -6.6% | -5.4% | -3.3% | -4.3% | **-4.9%** |
| i80_0515 | I-80 | -2.9% | +1.2% | -1.1% | +0.8% | **-0.5%** |
| **mean over segments** | | **+5.1%** | **+3.2%** | **+5.7%** | **+5.9%** | |
| **n segments** | | 6 | 6 | 6 | 6 | |

| config | segments with a positive penalty | mean ± sd | t vs 0 over segments | p |
|---|---|---|---|---|
| BL_lstm | 4 / 6 | +5.1% ± 14.2 | +0.89 | 0.416 |
| F_canon | 4 / 6 | +3.2% ± 5.6 | +1.37 | 0.228 |
| F_full | 4 / 6 | +5.7% ± 8.9 | +1.57 | 0.178 |
| LOO_clifford | 4 / 6 | +5.9% ± 10.3 | +1.40 | 0.221 |

This one-sample test treats the **segment** as the unit of replication, which is the right unit: seeds within a segment share a recording, so they are not independent evidence that the effect generalises across recordings. n is at most 6 here, so the test is deliberately conservative.


### 9c. Agent-disjoint penalty across segments

The counter-intuitive night-1 result — that agent-disjoint splitting recovers the random-split numbers — either replicates here or it does not. If it replicates on six segments it is the paper's strongest single claim, because it says the field's usual fix does not work.

| Segment | BL_lstm | F_canon | F_full | LOO_clifford |
|---|---|---|---|---|
| us101_0750 | -1.1% (0.12) | -1.7% (0.39) | -2.7% (0.13) | -3.1% (0.014) |
| us101_0805 | -1.5% (0.2) | -2.1% (0.14) | -0.9% (0.44) | -3.1% (0.011) |
| us101_0820 | +2.2% (0.011) | -0.1% (0.93) | -0.3% (0.65) | -0.0% (0.97) |
| i80_0400 | +0.1% (0.92) | -1.3% (0.7) | +1.1% (0.063) | -0.3% (0.87) |
| i80_0500 | +1.7% (0.14) | +0.9% (0.76) | +0.3% (0.82) | +1.1% (0.35) |
| i80_0515 | +1.4% (0.11) | +1.5% (0.49) | +1.4% (0.33) | +0.4% (0.73) |

Cells are Δ% with the Welch p in parentheses.


## 10. Cross-segment transfer — what generalisation actually costs

A model trained on one segment, evaluated on another segment's own test partition, under the same protocol and seed. The input scalers travel with the weights: refitting them on the target would leak target-domain statistics into a number that exists to measure not having seen the target domain.

`self` (source = target) is the control — it must reproduce the in-domain number exactly, and if it does not, nothing else in this section is trustworthy.


**BL_lstm** — minADE₆@5 s, mean over seeds and protocols

| source \ target | us101_0750 | us101_0805 | us101_0820 | i80_0400 | i80_0500 | i80_0515 |
|---|---|---|---|---|---|---|
| i80_0400 | 2.653 | 2.205 | 2.191 | **1.797** | 1.786 | 1.842 |
| i80_0500 | 3.153 | 2.608 | 2.480 | 2.216 | **1.624** | 1.614 |
| us101_0750 | **2.067** | 1.995 | 2.132 | 3.193 | 2.734 | 2.992 |
| us101_0805 | 2.076 | **1.794** | 1.854 | 2.837 | 1.918 | 1.937 |

Bold = self-transfer control.


**F_full** — minADE₆@5 s, mean over seeds and protocols

| source \ target | us101_0750 | us101_0805 | us101_0820 | i80_0400 | i80_0500 | i80_0515 |
|---|---|---|---|---|---|---|
| i80_0400 | 0.778 | 0.627 | 0.625 | **0.630** | 0.561 | 0.551 |
| i80_0500 | 0.896 | 0.694 | 0.671 | 0.701 | **0.523** | 0.507 |
| us101_0750 | **0.627** | 0.573 | 0.593 | 1.013 | 0.849 | 0.788 |
| us101_0805 | 0.605 | **0.522** | 0.537 | 0.895 | 0.621 | 0.587 |

Bold = self-transfer control.


### 10a. The generalisation ladder

Three nested distances from the training distribution. If the temporal-protocol penalty is regime shift rather than a stricter split for its own sake, the temporal number should sit **between** the random number and the cross-site number — which would make the temporal protocol a calibrated lower bound on deployment error, not an arbitrary handicap.

| distance | pairs | minADE₆@5 s | mpRMSE@5 s | n |
|---|---|---|---|---|
| self (control) | 4 | 1.198 ± 0.649 | 5.165 ± 0.872 | 72 |
| same site, different period | 8 | 1.259 ± 0.699 | 5.453 ± 0.965 | 144 |
| different site | 12 | 1.664 ± 1.020 | 7.252 ± 1.525 | 216 |

### 10b. Does the protocol still matter once the segment changes?

Under transfer the model has seen none of the target segment, so no protocol on the target can leak anything to it. If the random / temporal / agent spread collapses here while remaining large in-domain, that is direct evidence the in-domain spread was a property of the split rather than of the task.

| protocol (on target) | cross-segment minADE₆@5 s | n |
|---|---|---|
| random | 1.440 ± 0.837 | 120 |
| temporal | 1.586 ± 1.059 | 120 |
| agent | 1.480 ± 0.867 | 120 |

## 11. What K buys, and what it costs (HANDOFF §6.4)

The single most misleading number in the earlier tables was the "removing multimodality" ablation, Δ = +0.76 m with d_z = 25.8. That is not an architecture result: it is minADE₆ scoring a K=6 model on its best of six guesses and a K=1 model on its only one. Below, the **same architecture** is run at K=1 and K=6, and the two metrics disagree in sign — which is the honest statement of the trade-off.

| Protocol | architecture | K=1 minADE | K=6 minADE | Δ | K=1 mpRMSE | K=6 mpRMSE | Δ | n |
|---|---|---|---|---|---|---|---|---|
| random | gat + last-state encoder | 1.379 ± 0.021 | 0.602 ± 0.007 | -0.777 | 4.108 ± 0.076 | 4.466 ± 0.094 | +0.358 | 10 |
| random | + attention pooling | 1.392 ± 0.014 | 0.607 ± 0.012 | -0.785 | 4.109 ± 0.050 | 4.446 ± 0.111 | +0.337 | 10 |
| random | + GATv2  (= LOO_clifford at K=6) | 1.379 ± 0.024 | 0.608 ± 0.007 | -0.771 | 4.080 ± 0.077 | 4.697 ± 0.342 | +0.617 | 10 |
| random | + "Clifford" lift  (= F_full at K=6) | 1.356 ± 0.044 | 0.609 ± 0.013 | -0.747 | 3.975 ± 0.157 | 4.466 ± 0.202 | +0.491 | 10 |
| random | + cumulative integration | 2.027 ± 0.312 | 0.685 ± 0.019 | -1.343 | 5.669 ± 0.645 | 5.089 ± 0.217 | -0.580 | 10 |
| random | full model (attn+gatv2+clifford) | 1.369 ± 0.029 | 0.609 ± 0.013 | -0.760 | 4.027 ± 0.090 | 4.466 ± 0.202 | +0.439 | 10 |
| temporal† | gat + last-state encoder | 1.677 ± 0.041 | 0.679 ± 0.018 | -0.998 | 5.241 ± 0.186 | 5.553 ± 0.271 | +0.312 | 10 |
| temporal† | + attention pooling | 1.736 ± 0.065 | 0.681 ± 0.020 | -1.054 | 5.277 ± 0.198 | 5.546 ± 0.229 | +0.269 | 10 |
| temporal† | + GATv2  (= LOO_clifford at K=6) | 1.768 ± 0.088 | 0.681 ± 0.010 | -1.087 | 5.400 ± 0.303 | 5.556 ± 0.281 | +0.156 | 10 |
| temporal† | + "Clifford" lift  (= F_full at K=6) | 1.765 ± 0.089 | 0.693 ± 0.013 | -1.072 | 5.267 ± 0.354 | 5.502 ± 0.273 | +0.234 | 10 |
| temporal† | + cumulative integration | 1.915 ± 0.051 | 0.733 ± 0.019 | -1.182 | 5.543 ± 0.095 | 5.712 ± 0.278 | +0.169 | 10 |
| temporal† | full model (attn+gatv2+clifford) | 1.759 ± 0.095 | 0.693 ± 0.013 | -1.066 | 5.293 ± 0.358 | 5.502 ± 0.273 | +0.209 | 10 |
| agent | gat + last-state encoder | 1.382 ± 0.026 | 0.582 ± 0.011 | -0.799 | 4.111 ± 0.115 | 4.356 ± 0.145 | +0.245 | 10 |
| agent | + attention pooling | 1.376 ± 0.037 | 0.590 ± 0.012 | -0.785 | 4.041 ± 0.139 | 4.414 ± 0.189 | +0.373 | 10 |
| agent | + GATv2  (= LOO_clifford at K=6) | 1.374 ± 0.036 | 0.582 ± 0.009 | -0.792 | 4.052 ± 0.177 | 4.482 ± 0.455 | +0.430 | 10 |
| agent | + "Clifford" lift  (= F_full at K=6) | 1.354 ± 0.024 | 0.590 ± 0.019 | -0.764 | 3.973 ± 0.130 | 4.542 ± 0.310 | +0.569 | 10 |
| agent | + cumulative integration | 1.879 ± 0.081 | 0.705 ± 0.028 | -1.175 | 5.398 ± 0.166 | 5.295 ± 0.187 | -0.103 | 10 |
| agent | full model (attn+gatv2+clifford) | 1.354 ± 0.027 | 0.590 ± 0.019 | -0.763 | 3.981 ± 0.139 | 4.542 ± 0.310 | +0.561 | 10 |

Δ is K=6 − K=1, so **negative is better for that metric**. A negative Δ in the minADE column and a positive Δ in the mpRMSE column is the trade-off stated plainly: K=6 buys coverage of plausible futures and pays in top-1 accuracy. Reporting only the first half is what the earlier ladder did.


† `temporal` is seed-invariant by construction (`train_v3.py:70-88`): the split is a deterministic function of the anchor range. Its ± is **training variance only**, whereas `random` and `agent` ± include split variance as well. The two are not the same quantity and should not be compared as though they were.


## 12. The published ladder, re-run at fixed K

The original cumulative ladder mixed K=1 and K=6 rungs. Below, every rung is at K=6, so the column is a pure architecture sequence. `E2_gatv2` at K=6 is `LOO_clifford` and `E3_clifford` at K=6 is `F_full`; those rows reuse existing cells rather than duplicating 60 jobs.


**Random over overlapping scenes (leaky, legacy)**

| rung (at K=6) | cell | minADE@5s | mpRMSE@5s | Δ minADE vs previous |
|---|---|---|---|---|
| gat + last-state encoder | B0_baseline_K6 | 0.602 ± 0.007 | 4.466 ± 0.094 | — |
| + attention pooling | E1_attn_K6 | 0.607 ± 0.012 | 4.446 ± 0.111 | +0.0055 |
| + GATv2  (= LOO_clifford at K=6) | LOO_clifford | 0.608 ± 0.007 | 4.697 ± 0.342 | +0.0006 |
| + "Clifford" lift  (= F_full at K=6) | F_full | 0.609 ± 0.013 | 4.466 ± 0.202 | +0.0009 |
| + cumulative integration | E4_integrate_K6 | 0.685 ± 0.019 | 5.089 ± 0.217 | +0.0761 |

**Temporal blocks, 80-frame buffer**

| rung (at K=6) | cell | minADE@5s | mpRMSE@5s | Δ minADE vs previous |
|---|---|---|---|---|
| gat + last-state encoder | B0_baseline_K6 | 0.679 ± 0.018† | 5.553 ± 0.271† | — |
| + attention pooling | E1_attn_K6 | 0.681 ± 0.020† | 5.546 ± 0.229† | +0.0027 |
| + GATv2  (= LOO_clifford at K=6) | LOO_clifford | 0.681 ± 0.010† | 5.556 ± 0.281† | -0.0001 |
| + "Clifford" lift  (= F_full at K=6) | F_full | 0.693 ± 0.013† | 5.502 ± 0.273† | +0.0117 |
| + cumulative integration | E4_integrate_K6 | 0.733 ± 0.019† | 5.712 ± 0.278† | +0.0404 |

**Agent-disjoint**

| rung (at K=6) | cell | minADE@5s | mpRMSE@5s | Δ minADE vs previous |
|---|---|---|---|---|
| gat + last-state encoder | B0_baseline_K6 | 0.582 ± 0.011 | 4.356 ± 0.145 | — |
| + attention pooling | E1_attn_K6 | 0.590 ± 0.012 | 4.414 ± 0.189 | +0.0082 |
| + GATv2  (= LOO_clifford at K=6) | LOO_clifford | 0.582 ± 0.009 | 4.482 ± 0.455 | -0.0081 |
| + "Clifford" lift  (= F_full at K=6) | F_full | 0.590 ± 0.019 | 4.542 ± 0.310 | +0.0079 |
| + cumulative integration | E4_integrate_K6 | 0.705 ± 0.028 | 5.295 ± 0.187 | +0.1143 |

† `temporal` is seed-invariant by construction (`train_v3.py:70-88`): the split is a deterministic function of the anchor range. Its ± is **training variance only**, whereas `random` and `agent` ± include split variance as well. The two are not the same quantity and should not be compared as though they were.


## 13. Companion analyses

Two questions cannot be answered from aggregate metrics and have their own reports, generated from saved per-target predictions:

- [`OVERLAP_ANALYSIS.md`](OVERLAP_ANALYSIS.md) — the **mechanism** (HANDOFF §6.1): every test target binned by its distance to the nearest training example and by how close in time the same vehicle appears in training, with the protocol gap recomputed inside each bin. This is what separates "the model memorised near-duplicates" from "the model memorised the traffic regime".
- [`MODES_ANALYSIS.md`](MODES_ANALYSIS.md) — whether the six modes are six futures or six copies (HANDOFF §6.5): endpoint spread against a 3.7 m lane width, effective number of modes, P(most-probable = best), miss rate at 2 m, and calibration error.