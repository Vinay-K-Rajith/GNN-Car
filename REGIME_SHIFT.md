# Does within-segment regime change predict the leakage penalty?

`RESULTS_V3.md` §9 shows the temporal-protocol penalty varying from **+14%** on `us101_0750` to **−4%** on `i80_0515`, averaging +4.2% ± 6.7% (n.s.). This file tests whether that spread is noise or signal.

§6.1 established the mechanism as temporal **distribution shift**, not near-duplicate memorisation. That mechanism predicts the penalty should scale with how much a segment's traffic regime actually changes between its training block and its test block. Below, that change is measured directly from the data — no model output is involved, so the correlation is not circular.


## 1. Regime change per segment

Speed of every target vehicle at t = 0, train block vs test block of the same temporal split the trainer used.

| segment | site | mean speed, train (m/s) | mean speed, test (m/s) | Δ (m/s) | Cohen d | 1-Wasserstein (m/s) | temporal penalty |
|---|---|---|---|---|---|---|---|
| us101_0750 | US-101 | 12.11 | 7.26 | -4.86 | 1.18 | 4.86 | +18.2% |
| us101_0805 | US-101 | 9.19 | 9.44 | +0.24 | 0.07 | 1.60 | +1.9% |
| i80_0500 | I-80 | 6.29 | 4.75 | -1.54 | 0.46 | 1.54 | -1.3% |
| us101_0820 | US-101 | 7.42 | 8.42 | +1.01 | 0.29 | 1.06 | +5.4% |
| i80_0515 | I-80 | 4.96 | 3.94 | -1.02 | 0.29 | 1.05 | -4.1% |
| i80_0400 | I-80 | 7.70 | 7.77 | +0.07 | 0.02 | 0.31 | +6.9% |

## 2. Correlation with the penalty

Unit of analysis is the **segment**; n = 6. With so few points the p-values are weak on their own — the argument is the direction, the effect size, and the fact that the mechanism predicted the direction in advance.

| regime measure | metric | Pearson r | p | Spearman ρ | p |
|---|---|---|---|---|---|
| d_mean | F_full | +0.538 | 0.27 | -0.029 | 0.957 |
| d_mean | F_canon | +0.239 | 0.649 | -0.200 | 0.704 |
| d_mean | LOO_clifford | +0.633 | 0.178 | -0.029 | 0.957 |
| d_mean | BL_lstm | +0.850 | 0.032 | -0.086 | 0.872 |
| d_mean | mean over configs | +0.716 | 0.11 | -0.029 | 0.957 |
| cohen_d | F_full | +0.486 | 0.329 | -0.029 | 0.957 |
| cohen_d | F_canon | +0.212 | 0.687 | -0.200 | 0.704 |
| cohen_d | LOO_clifford | +0.586 | 0.221 | -0.029 | 0.957 |
| cohen_d | BL_lstm | +0.808 | 0.0515 | -0.086 | 0.872 |
| cohen_d | mean over configs | +0.669 | 0.146 | -0.029 | 0.957 |
| wass | F_full | +0.587 | 0.221 | +0.257 | 0.623 |
| wass | F_canon | +0.188 | 0.721 | -0.143 | 0.787 |
| wass | LOO_clifford | +0.639 | 0.172 | +0.257 | 0.623 |
| wass | BL_lstm | +0.878 | 0.0213 | +0.371 | 0.468 |
| wass | mean over configs | +0.735 | 0.0958 | +0.257 | 0.623 |

## 3. Leave-one-segment-out sensitivity

Pearson r on all 6 segments = **+0.735** (p = 0.0958); Spearman ρ = **+0.257** (p = 0.623).

| segment dropped | Pearson r on the remaining 5 |
|---|---|
| us101_0750 | -0.549 |
| us101_0805 | +0.739 |
| us101_0820 | +0.765 |
| i80_0400 | +0.900 |
| i80_0500 | +0.767 |
| i80_0515 | +0.754 |

Range across the drop-one refits: **-0.549** (without `us101_0750`) to **+0.900** (without `i80_0400`).


## 4. Verdict

**Direction supports the mechanism, but the relationship rests on one segment and MUST NOT be reported as a correlation.**

- Pearson r = +0.735 (p = 0.0958) looks strong, but Spearman ρ = +0.257 (p = 0.623) does not. Pearson ≫ Spearman on n = 6 is the signature of a single leverage point, not a trend.
- Dropping `us101_0750` alone moves r to -0.549. The "relationship" is largely that one segment restated.
- What IS defensible: the segment with by far the largest regime change also has by far the largest penalty, which is *consistent with* the §6.1 mechanism and worth one sentence as such. What is NOT defensible: a correlation, a dose-response curve, or a scatter plot with a fitted line through six points.
- To turn this into a real result, the unit of replication has to grow. The cheap route is **sub-segment splits**: each 15-minute recording can be cut into several train/test block pairs at different offsets, giving tens of (regime-change, penalty) pairs instead of six, spanning a continuous range of regime change rather than one extreme and five clustered points.