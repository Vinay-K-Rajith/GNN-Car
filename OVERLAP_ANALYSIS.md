# Overlap stratification — is the leaky protocol memorising?

Corpus `scenes_r50.pt`. Method after Luca et al., *Machine Learning* 112 (2023) (arXiv:2203.03208), adapted from discrete next-location tokens to continuous trajectories: each test target is scored by its distance to the nearest **training** target in the model's own input space.

`d_in` is per-channel RMS distance in standardised history space (dimensionless). `d_fut` is the 5 s-averaged displacement between the test target's true future and its nearest training neighbour's future, in metres — i.e. the error a pure 1-nearest-neighbour retrieval predictor would make. Errors are minADE₆ over 5 s.


## 1. How much overlap does each protocol actually leave?

This table contains no model output. It is a property of the split.

| protocol | test targets | same vehicle within 0.5 s | vehicle never in train | median d_in | median d_fut (m) | 1-NN retrieval minADE (m) |
|---|---|---|---|---|---|---|
| random | 30042 | 90.4% | 0.0% | 0.4013 | 2.746 | 3.527 |
| temporal | 31708 | 0.0% | 100.0% | 0.4253 | 4.385 | 5.350 |
| agent | 30181 | 0.0% | 100.0% | 0.4012 | 2.781 | 3.558 |

## 2. Error vs distance-to-nearest-training-example (deciles of pooled d_in)

If the leaky protocol wins by memorising near-duplicates, its advantage must be concentrated in the left-hand bins and must shrink to nothing on the right. A flat profile falsifies the memorisation account.


**B0_baseline** — mean minADE₆@5 s per decile (mean over seeds)

| protocol | D1 | D2 | D3 | D4 | D5 | D6 | D7 | D8 | D9 | D10 | D10−D1 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| random | 1.192 | 1.241 | 1.262 | 1.290 | 1.332 | 1.362 | 1.392 | 1.444 | 1.496 | 1.733 | +0.541 |
| temporal | 1.401 | 1.472 | 1.475 | 1.543 | 1.601 | 1.629 | 1.715 | 1.862 | 2.019 | 2.222 | +0.821 |
| agent | 1.213 | 1.244 | 1.256 | 1.302 | 1.313 | 1.360 | 1.385 | 1.440 | 1.515 | 1.795 | +0.583 |

| protocol | n per decile (mean over seeds) |
|---|---|
| random | 3190, 3171, 3128, 3069, 2998, 2934, 2849, 2821, 2858, 3021 |
| temporal | 2800, 2799, 2960, 3057, 3152, 3314, 3441, 3505, 3477, 3203 |
| agent | 3202, 3222, 3105, 3066, 3043, 2944, 2901, 2868, 2857, 2968 |

**B0_baseline_K6** — mean minADE₆@5 s per decile (mean over seeds)

| protocol | D1 | D2 | D3 | D4 | D5 | D6 | D7 | D8 | D9 | D10 | D10−D1 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| random | 0.503 | 0.528 | 0.545 | 0.562 | 0.579 | 0.595 | 0.610 | 0.631 | 0.662 | 0.795 | +0.291 |
| temporal | 0.572 | 0.586 | 0.589 | 0.611 | 0.629 | 0.648 | 0.678 | 0.730 | 0.784 | 0.946 | +0.374 |
| agent | 0.492 | 0.514 | 0.525 | 0.547 | 0.560 | 0.573 | 0.596 | 0.619 | 0.652 | 0.795 | +0.303 |

| protocol | n per decile (mean over seeds) |
|---|---|
| random | 3190, 3171, 3128, 3069, 2998, 2934, 2849, 2821, 2858, 3021 |
| temporal | 2800, 2799, 2960, 3057, 3152, 3314, 3441, 3505, 3477, 3203 |
| agent | 3202, 3222, 3105, 3066, 3043, 2944, 2901, 2868, 2857, 2968 |

**BL_lstm** — mean minADE₆@5 s per decile (mean over seeds)

| protocol | D1 | D2 | D3 | D4 | D5 | D6 | D7 | D8 | D9 | D10 | D10−D1 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| random | 1.709 | 1.697 | 1.743 | 1.758 | 1.802 | 1.882 | 1.907 | 1.940 | 1.958 | 2.154 | +0.445 |
| temporal | 2.154 | 2.309 | 2.358 | 2.337 | 2.451 | 2.434 | 2.577 | 2.755 | 3.011 | 3.143 | +0.989 |
| agent | 1.673 | 1.662 | 1.701 | 1.760 | 1.775 | 1.854 | 1.882 | 1.900 | 1.967 | 2.175 | +0.502 |

| protocol | n per decile (mean over seeds) |
|---|---|
| random | 3190, 3171, 3128, 3069, 2998, 2934, 2849, 2821, 2858, 3021 |
| temporal | 2800, 2799, 2960, 3057, 3152, 3314, 3441, 3505, 3477, 3203 |
| agent | 3202, 3222, 3105, 3066, 3043, 2944, 2901, 2868, 2857, 2968 |

**F_canon** — mean minADE₆@5 s per decile (mean over seeds)

| protocol | D1 | D2 | D3 | D4 | D5 | D6 | D7 | D8 | D9 | D10 | D10−D1 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| random | 0.515 | 0.544 | 0.559 | 0.576 | 0.599 | 0.613 | 0.634 | 0.660 | 0.692 | 0.844 | +0.329 |
| temporal | 0.566 | 0.574 | 0.569 | 0.588 | 0.601 | 0.628 | 0.651 | 0.676 | 0.748 | 0.904 | +0.338 |
| agent | 0.509 | 0.531 | 0.548 | 0.568 | 0.583 | 0.604 | 0.625 | 0.655 | 0.692 | 0.851 | +0.342 |

| protocol | n per decile (mean over seeds) |
|---|---|
| random | 3190, 3171, 3128, 3069, 2998, 2934, 2849, 2821, 2858, 3021 |
| temporal | 2800, 2799, 2960, 3057, 3152, 3314, 3441, 3505, 3477, 3203 |
| agent | 3202, 3222, 3105, 3066, 3043, 2944, 2901, 2868, 2857, 2968 |

**F_full** — mean minADE₆@5 s per decile (mean over seeds)

| protocol | D1 | D2 | D3 | D4 | D5 | D6 | D7 | D8 | D9 | D10 | D10−D1 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| random | 0.502 | 0.529 | 0.546 | 0.562 | 0.583 | 0.597 | 0.614 | 0.639 | 0.674 | 0.818 | +0.316 |
| temporal | 0.582 | 0.616 | 0.598 | 0.626 | 0.641 | 0.658 | 0.679 | 0.732 | 0.790 | 0.963 | +0.381 |
| agent | 0.497 | 0.514 | 0.531 | 0.551 | 0.563 | 0.580 | 0.604 | 0.630 | 0.666 | 0.824 | +0.328 |

| protocol | n per decile (mean over seeds) |
|---|---|
| random | 3190, 3171, 3128, 3069, 2998, 2934, 2849, 2821, 2858, 3021 |
| temporal | 2800, 2799, 2960, 3057, 3152, 3314, 3441, 3505, 3477, 3203 |
| agent | 3202, 3222, 3105, 3066, 3043, 2944, 2901, 2868, 2857, 2968 |

## 3. Error vs proximity of the same vehicle in training (defect D1, directly)

`dt_vid` is how far, in time, the nearest training appearance of the *same vehicle* is. Under `random`, consecutive anchors are 0.5 s apart and share 45 of 50 future points, so most test targets sit in the first column. Under `temporal` the 80-frame buffer makes the first five columns empty by construction. Under `agent` every target is in the last column. The comparison that matters is **down** each column: same overlap condition, different protocol.


**B0_baseline** — mean minADE₆@5 s

| protocol | <=0.5 s | 0.6-1.0 s | 1.1-2.0 s | 2.1-4.0 s | 4.1-7.9 s | >=8.0 s | vehicle never in train |
|---|---|---|---|---|---|---|---|
| random | 1.367 <sub>(27145)</sub> | 1.404 <sub>(2596)</sub> | 1.416 <sub>(291)</sub> | 1.554 <sub>(9)</sub> | — | — | — |
| temporal | — | — | — | — | — | — | 1.707 <sub>(31708)</sub> |
| agent | — | — | — | — | — | — | 1.378 <sub>(30181)</sub> |

**B0_baseline_K6** — mean minADE₆@5 s

| protocol | <=0.5 s | 0.6-1.0 s | 1.1-2.0 s | 2.1-4.0 s | 4.1-7.9 s | >=8.0 s | vehicle never in train |
|---|---|---|---|---|---|---|---|
| random | 0.598 <sub>(27145)</sub> | 0.611 <sub>(2596)</sub> | 0.622 <sub>(291)</sub> | 0.717 <sub>(9)</sub> | — | — | — |
| temporal | — | — | — | — | — | — | 0.682 <sub>(31708)</sub> |
| agent | — | — | — | — | — | — | 0.585 <sub>(30181)</sub> |

**BL_lstm** — mean minADE₆@5 s

| protocol | <=0.5 s | 0.6-1.0 s | 1.1-2.0 s | 2.1-4.0 s | 4.1-7.9 s | >=8.0 s | vehicle never in train |
|---|---|---|---|---|---|---|---|
| random | 1.850 <sub>(27145)</sub> | 1.867 <sub>(2596)</sub> | 1.833 <sub>(291)</sub> | 1.520 <sub>(9)</sub> | — | — | — |
| temporal | — | — | — | — | — | — | 2.569 <sub>(31708)</sub> |
| agent | — | — | — | — | — | — | 1.830 <sub>(30181)</sub> |

**F_canon** — mean minADE₆@5 s

| protocol | <=0.5 s | 0.6-1.0 s | 1.1-2.0 s | 2.1-4.0 s | 4.1-7.9 s | >=8.0 s | vehicle never in train |
|---|---|---|---|---|---|---|---|
| random | 0.620 <sub>(27145)</sub> | 0.634 <sub>(2596)</sub> | 0.651 <sub>(291)</sub> | 0.700 <sub>(9)</sub> | — | — | — |
| temporal | — | — | — | — | — | — | 0.654 <sub>(31708)</sub> |
| agent | — | — | — | — | — | — | 0.614 <sub>(30181)</sub> |

**F_full** — mean minADE₆@5 s

| protocol | <=0.5 s | 0.6-1.0 s | 1.1-2.0 s | 2.1-4.0 s | 4.1-7.9 s | >=8.0 s | vehicle never in train |
|---|---|---|---|---|---|---|---|
| random | 0.603 <sub>(27145)</sub> | 0.619 <sub>(2596)</sub> | 0.631 <sub>(291)</sub> | 0.765 <sub>(9)</sub> | — | — | — |
| temporal | — | — | — | — | — | — | 0.693 <sub>(31708)</sub> |
| agent | — | — | — | — | — | — | 0.594 <sub>(30181)</sub> |

## 4. Verdict


**B0_baseline**

| protocol | D1 (most overlapping) | D10 (least) | slope D10−D1 | Spearman ρ(d_in, err) |
|---|---|---|---|---|
| random | 1.192 | 1.733 | +0.541 | +0.128 |
| temporal | 1.401 | 2.222 | +0.821 | +0.177 |
| agent | 1.213 | 1.795 | +0.583 | +0.125 |

random→temporal penalty in the MOST-overlapping decile: **+0.209 m**; in the LEAST-overlapping decile: **+0.489 m**. Present across strata ⇒ the penalty is not near-duplicate memorisation; it is distribution shift, which vehicle-ID splitting does not fix.

**B0_baseline_K6**

| protocol | D1 (most overlapping) | D10 (least) | slope D10−D1 | Spearman ρ(d_in, err) |
|---|---|---|---|---|
| random | 0.503 | 0.795 | +0.291 | +0.210 |
| temporal | 0.572 | 0.946 | +0.374 | +0.214 |
| agent | 0.492 | 0.795 | +0.303 | +0.214 |

random→temporal penalty in the MOST-overlapping decile: **+0.069 m**; in the LEAST-overlapping decile: **+0.152 m**. Present across strata ⇒ the penalty is not near-duplicate memorisation; it is distribution shift, which vehicle-ID splitting does not fix.

**BL_lstm**

| protocol | D1 (most overlapping) | D10 (least) | slope D10−D1 | Spearman ρ(d_in, err) |
|---|---|---|---|---|
| random | 1.709 | 2.154 | +0.445 | +0.096 |
| temporal | 2.154 | 3.143 | +0.989 | +0.124 |
| agent | 1.673 | 2.175 | +0.502 | +0.103 |

random→temporal penalty in the MOST-overlapping decile: **+0.445 m**; in the LEAST-overlapping decile: **+0.989 m**. Present across strata ⇒ the penalty is not near-duplicate memorisation; it is distribution shift, which vehicle-ID splitting does not fix.

**F_canon**

| protocol | D1 (most overlapping) | D10 (least) | slope D10−D1 | Spearman ρ(d_in, err) |
|---|---|---|---|---|
| random | 0.515 | 0.844 | +0.329 | +0.242 |
| temporal | 0.566 | 0.904 | +0.338 | +0.202 |
| agent | 0.509 | 0.851 | +0.342 | +0.241 |

random→temporal penalty in the MOST-overlapping decile: **+0.051 m**; in the LEAST-overlapping decile: **+0.060 m**. Present across strata ⇒ the penalty is not near-duplicate memorisation; it is distribution shift, which vehicle-ID splitting does not fix.

**F_full**

| protocol | D1 (most overlapping) | D10 (least) | slope D10−D1 | Spearman ρ(d_in, err) |
|---|---|---|---|---|
| random | 0.502 | 0.818 | +0.316 | +0.221 |
| temporal | 0.582 | 0.963 | +0.381 | +0.204 |
| agent | 0.497 | 0.824 | +0.328 | +0.224 |

random→temporal penalty in the MOST-overlapping decile: **+0.080 m**; in the LEAST-overlapping decile: **+0.145 m**. Present across strata ⇒ the penalty is not near-duplicate memorisation; it is distribution shift, which vehicle-ID splitting does not fix.