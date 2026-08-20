# Mode diversity and calibration (HANDOFF §6.5)

Computed from saved test-set predictions. `minADE₆` is an oracle over K modes; the columns below say whether that oracle is buying coverage of genuinely distinct futures or is scoring six near-copies.

**Reference scale:** a US-101 lane is ≈ 3.7 m wide, so an endpoint spread well under that means the modes do not span a lane change.

| protocol | config | K | minADE₆ | most-probable ADE | oracle gap | endpoint spread (m) | n_eff modes | P(top-1 = best) | miss@2 m | ECE | n |
|---|---|---|---|---|---|---|---|---|---|---|---|
| random | B0_baseline | 1 | 1.371 ± 0.012 | 1.371 ± 0.012 | 0.000 ± 0.000 | 0.000 ± 0.000 | 1.000 ± 0.000 | 1.000 ± 0.000 | 0.584 ± 0.004 | — | 5 |
| random | B0_baseline_K6 | 6 | 0.599 ± 0.009 | 1.531 ± 0.082 | 0.931 ± 0.076 | 6.704 ± 0.178 | 5.563 ± 0.070 | 0.261 ± 0.015 | 0.054 ± 0.001 | 0.018 ± 0.012 | 5 |
| random | BL_lstm | 1 | 1.851 ± 0.017 | 1.851 ± 0.017 | 0.000 ± 0.000 | 0.000 ± 0.000 | 1.000 ± 0.000 | 1.000 ± 0.000 | 0.710 ± 0.003 | — | 5 |
| random | F_canon | 6 | 0.622 ± 0.013 | 1.572 ± 0.071 | 0.950 ± 0.066 | 6.951 ± 0.197 | 5.484 ± 0.104 | 0.261 ± 0.016 | 0.063 ± 0.004 | 0.019 ± 0.012 | 5 |
| random | F_full | 6 | 0.605 ± 0.009 | 1.506 ± 0.029 | 0.901 ± 0.029 | 6.461 ± 0.120 | 5.593 ± 0.063 | 0.260 ± 0.010 | 0.056 ± 0.001 | 0.016 ± 0.009 | 5 |
| temporal | B0_baseline | 1 | 1.707 ± 0.099 | 1.707 ± 0.099 | 0.000 ± 0.000 | 0.000 ± 0.000 | 1.000 ± 0.000 | 1.000 ± 0.000 | 0.661 ± 0.022 | — | 5 |
| temporal | B0_baseline_K6 | 6 | 0.682 ± 0.012 | 1.804 ± 0.062 | 1.122 ± 0.072 | 6.811 ± 0.088 | 5.512 ± 0.052 | 0.258 ± 0.015 | 0.094 ± 0.008 | 0.019 ± 0.009 | 5 |
| temporal | BL_lstm | 1 | 2.569 ± 0.136 | 2.569 ± 0.136 | 0.000 ± 0.000 | 0.000 ± 0.000 | 1.000 ± 0.000 | 1.000 ± 0.000 | 0.790 ± 0.014 | — | 5 |
| temporal | F_canon | 6 | 0.654 ± 0.008 | 1.614 ± 0.018 | 0.960 ± 0.021 | 6.211 ± 0.129 | 5.544 ± 0.053 | 0.248 ± 0.009 | 0.088 ± 0.003 | 0.011 ± 0.003 | 5 |
| temporal | F_full | 6 | 0.693 ± 0.025 | 1.742 ± 0.064 | 1.049 ± 0.059 | 6.440 ± 0.471 | 5.510 ± 0.068 | 0.251 ± 0.016 | 0.098 ± 0.015 | 0.014 ± 0.005 | 5 |
| agent | B0_baseline | 1 | 1.378 ± 0.036 | 1.378 ± 0.036 | 0.000 ± 0.000 | 0.000 ± 0.000 | 1.000 ± 0.000 | 1.000 ± 0.000 | 0.581 ± 0.008 | — | 5 |
| agent | B0_baseline_K6 | 6 | 0.585 ± 0.020 | 1.488 ± 0.041 | 0.903 ± 0.028 | 6.397 ± 0.135 | 5.520 ± 0.069 | 0.261 ± 0.005 | 0.055 ± 0.005 | 0.008 ± 0.006 | 5 |
| agent | BL_lstm | 1 | 1.830 ± 0.021 | 1.830 ± 0.021 | 0.000 ± 0.000 | 0.000 ± 0.000 | 1.000 ± 0.000 | 1.000 ± 0.000 | 0.705 ± 0.006 | — | 5 |
| agent | F_canon | 6 | 0.614 ± 0.015 | 1.640 ± 0.126 | 1.025 ± 0.127 | 11.395 ± 10.686 | 5.413 ± 0.402 | 0.243 ± 0.027 | 0.065 ± 0.009 | 0.027 ± 0.011 | 5 |
| agent | F_full | 6 | 0.594 ± 0.023 | 1.522 ± 0.066 | 0.929 ± 0.053 | 6.294 ± 0.251 | 5.596 ± 0.145 | 0.247 ± 0.011 | 0.055 ± 0.005 | 0.013 ± 0.007 | 5 |

## Reading of the table

- Mean endpoint spread across the K=6 modes is **7.07 m** — comfortably above a lane width, so the modes do span distinct manoeuvres and minADE₆ is measuring coverage.
- Effective number of modes is **5.53** of 6 — the mode head puts real probability mass on several hypotheses.
- The most-probable mode is the best mode **25.5%** of the time (chance = 16.7%) — barely above chance, so at deployment the model cannot tell which of its modes to use, and the oracle gap is unrealisable.
- **oracle gap** is the metre difference between the reported minADE₆ and the ADE a deployed system would actually incur by following the mode it believes. It is the honest cost of the oracle, and it is the quantity §6.4 warns is compared away when a K=6 cell is ranked against a K=1 cell on minADE.