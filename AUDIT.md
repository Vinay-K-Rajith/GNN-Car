# First-Principles Audit — Publication Readiness

**Date:** 2026-08-03 · Auditor: fresh read of the cloned repo, no prior context
**Question asked:** is this publishable in a top-tier or respected mid-tier international journal?

**Verdict: not yet — and not for the reasons the manuscript thinks.**

`MANUSCRIPT.md` §13 lists the remaining work as "standard-protocol eval, finish a
threshold ablation, run bench.py." That triage is wrong. There is a **fatal
train/validation leakage defect** that invalidates every number currently reported,
including the headline −56.4 % result. It must be fixed before anything else is worth
running. Below, defects are ranked by how fast a competent reviewer kills the paper.

---

## 1. Blocking defects

### D1 — Train/validation leakage via overlapping scenes ★ FATAL

`preprocess.py:95`
```python
anchors = [int(f) for f in all_frames[::SUBSAMPLE] if f_lo <= f <= f_hi]   # SUBSAMPLE = 5
```
`train.py:53-56`
```python
perm = torch.randperm(len(scenes), generator=g).tolist()
n_tr = int(0.8 * len(scenes))
tr_idx, va_idx = perm[:n_tr], perm[n_tr:]
```

Anchors are placed every 5 frames = **0.5 s** apart. Each scene spans
`anchor-30 … anchor+49` = **80 frames = 8 s**, over the *same vehicles*.

Consequences, arithmetically:

| | |
|---|---|
| Overlap between consecutive scenes | **75/80 frames = 93.75 %** |
| Shared ground-truth future points between scene *t* and *t+5* | **45/50 identical** |
| Scenes generated | 1,880 across a single 9,527-frame recording — i.e. *every* anchor |
| Split | uniformly random over those 1,880 |

For a held-out scene at anchor *t*, the scenes at *t*±5, *t*±10, *t*±15 are each in the
training set with probability 0.8. The model has already been trained on essentially the
same vehicles executing essentially the same 8 s of motion, with 90 % of the same target
values. **The validation set is a paraphrase of the training set.**

This is not a subtle statistical concern; it is memorisation. It plausibly accounts for
most of the reported minADE of 0.592 m.

**It also contaminates the paper's central claim.** The headline finding is
"multi-modality is the dominant lever, −56.4 %." A K=6 Winner-Takes-All head has six
hypotheses and is scored on the best one — that is precisely the architecture that
benefits *most* from being able to memorise near-duplicate futures. The B0→E6 gap is
therefore confounded with leakage-exploitation capacity. The ordering of the ablation
may not survive a clean split.

**Fix:** split by **contiguous time blocks** (e.g. frames 0–65 % train, 68–78 % val,
81–100 % test) with a **buffer ≥ 80 frames** between blocks so no scene straddles a
boundary. Vehicle-disjoint splitting is a valid alternative but weaker here, since the
recording is only 15 minutes and vehicles co-occur.

**This makes the leakage itself a publishable result** — see §3, Path B.

---

### D2 — There is no test set ★ FATAL

`train.py:249-257` early-stops on `evaluate(...)[50][0]` — val minADE@5 s — and
`train.py:259-263` then reports the metrics from that same best epoch.

Model selection and reporting happen on the identical split. Every reported number is
optimistically biased by construction. Hyper-parameter selection (§9 of the manuscript:
depth, heads) compounds this — 7 configs × 3 seeds + 7 HP cells were all chosen on val.

**Fix:** three-way split. Select on val, report on test, touch test once.

---

### D3 — Node-feature normalisation fitted on the full dataset

`preprocess.py:74-75`
```python
feat_mean = df[FEAT_COLS].mean().values.astype(np.float32)
feat_std  = df[FEAT_COLS].std().clip(lower=1e-6).values.astype(np.float32)
```
Computed before any split. `REPORT.md` §7 already admits this. Minor next to D1, but it
is the same class of error and reviewers who find one look for the others. Edge features
are handled correctly (`train.py:58-62`), which makes the inconsistency conspicuous.

---

### D4 — The named contribution does not work, and is misnamed

`train.py:96-110`:
```python
s, e1, e2, biv = self.lift(ea).chunk(4, -1)
mixed = torch.cat([s, e1 * torch.tanh(e2), e2 * torch.tanh(s), biv], -1)
```

This is an MLP with a gated activation. There is **no geometric product, no grade
projection, no equivariance property**. Calling it "Clifford" — in the title — is a claim
the code does not support. Any reviewer who works on geometric deep learning
(CGENN, GATr, Clifford-group equivariant networks) will reject on this alone.
`MANUSCRIPT.md` §5.3 contains a disclaimer, but the disclaimer contradicts the title.

Worse, **it does not help**. From §7: E2 → E3 moves minADE@5 s from 0.353 ± 0.026 to
0.334 ± 0.035. The difference (0.019) is smaller than either standard deviation. With
n=3 that is not a result; it is noise. The paper's named novelty has no measured effect.

---

### D5 — Protocol non-comparability makes the baseline table meaningless

| | This work | Standard NGSIM benchmark |
|---|---|---|
| Sampling | 10 Hz | 5 Hz (downsampled) |
| Targets | *every* vehicle in scene | one designated target vehicle |
| Data | US-101 07:50–08:05 only (1 of 6 segments) | US-101 ×3 + I-80 ×3 |
| Split | random over overlapping scenes | fixed, published split |
| Metric | minADE₆ headline | RMSE |

`MANUSCRIPT.md` §12 flags this, then prints the table anyway. A caveat does not repair a
comparison; it documents that the comparison is invalid.

Additionally, **the literature numbers themselves are not stable across sources.** The
manuscript cites CS-LSTM at 0.61/1.27/2.09/3.10/4.37 m. X-TRACK (arXiv:2511.00266)
reports CS-LSTM at 0.68/1.78/3.25/4.80/6.67 m under *its* protocol. Copying numbers out
of papers inherits whichever protocol variant each author used. **Baselines must be
re-run inside your own pipeline** or the table is fiction.

---

### D6 — The honest single-prediction number is 8 years behind

RMSE@5 s = 4.35 m (most-probable mode) is CS-LSTM (2018) territory. Current NGSIM
work sits materially lower. The minADE₆ = 0.60 m headline is an oracle-of-6 number and
is not comparable to any deterministic baseline. The manuscript knows this (§12) but
still leads with it in §1 and §7.

---

### D7 — Acceleration features are mostly measurement noise

`preprocess.py:56-62` — velocity by first difference, acceleration by second difference of
raw 10 Hz NGSIM position, then `clip(-5, 5)`.

NGSIM position carries tracking jitter of order ±10 cm. Twice-differentiating at Δt = 0.1 s
amplifies it by 1/Δt² = 100. Coifman & Li (2017), *Transportation Research Part B* — the
canonical critique — showed NGSIM exhibits piecewise-constant speeds punctuated by
non-physical acceleration spikes that were absent when trajectories were manually
re-extracted from the same video, and concluded the errors *cannot* be repaired by
interpolation. The `clip(±5)` is a band-aid that saturates noise rather than removing it,
and simultaneously destroys genuine hard-braking signal.

Every ITS-domain reviewer knows this paper. Expect it to be raised. Standard remedies:
report on a reconstructed NGSIM variant (Montanino & Punzo), or apply Savitzky–Golay
smoothing before differentiation, and show a sensitivity analysis.

---

### D8 — The ablation is a cumulative ladder, not an ablation

`train.py:279-295`: B0 → E1 → E2 → E3 each *add* a component. This measures a path
through configuration space, not the contribution of each component. Standard practice
is leave-one-out from the full model. With cumulative addition, an effect that only
appears in combination — or one that is cancelled by a later addition — is invisible.

No significance testing anywhere. Differences of 0.02 m with σ = 0.035 are reported as
findings ("the Clifford encoder gives the largest single-mode gain").

---

### D9 — Reproducibility gaps

- `bench.py:10,17,22` load `scenes_r50.pt` and `e6_r50.pt`; neither exists in the repo
  (only `e6_best.pt`). This script has never run as committed.
- `viz.py` is listed in `REPORT.md` §6 as the figure generator; the directory contains
  `figures.py` *and* `viz.py`. The documented reproduce command references `viz.py`,
  `MANUSCRIPT.md` §15 references `figures.py`.
- No `requirements.txt` / lockfile. No seed for the dataloader worker order.
- `MANUSCRIPT.md` §15 documents paths as `d:\GNN\`; repo is at `e:\GNN-Car`.

---

## 2. What actually survives

Not everything is broken. These are real assets:

- **The negative results are genuine and valuable.** The integration prior harming both
  single-mode (divergence) and multi-modal (0.592 vs 0.692) configurations is a clean,
  well-isolated finding. Negative results are undersupplied in this literature.
- **Multi-seed discipline and honest self-criticism** are already habits here. The
  manuscript flags its own weaknesses (§10 failure case, §12 protocol caveat, REPORT §7
  leakage note). That instinct is exactly what peer review rewards — the problem is that
  the flags were written and then not acted on.
- **The vectorised preprocessing rewrite** (~100× throughput) is solid engineering.
- **Code is clean, small, and switch-driven** — genuinely easy to re-run correctly once
  the split is fixed.

The leakage defect is fixable in roughly 30 lines. The infrastructure to re-run
everything afterwards already exists.

---

## 3. Two honest paths to publication

The user's constraint: *good-quality peer-reviewed work, not an overengineered model.*
That rules out "stack more architecture until a number moves." Both paths below respect it.

### Path A — Methods paper
Requires a contribution that is real. The defensible version of what is already here is
to **replace the fake Clifford block with a genuine SE(2)-equivariant interaction
encoder**: highway interactions are naturally rotation/translation-equivariant in the
relative frame, the correct construction is small and principled, and it is *simpler*
than the current block, not more complex. Then show it wins on a **clean** benchmark.

Risk: "GATv2 + WTA on NGSIM" is a 2019-era recipe. Even with a correct equivariant layer,
novelty is thin for T-ITS/T-IV. Realistic landing: IET ITS, Journal of Advanced
Transportation, Neurocomputing, Applied Intelligence.

### Path B — Rigor / benchmark paper ★ recommended
**"How much of NGSIM trajectory-prediction progress is leakage?"**

The killer experiment is one you are uniquely positioned to run because you already have
the bug: train the *identical* model under (i) the random-overlapping-scene split that
much of this literature uses, and (ii) a leakage-free temporal-block split. Report the
gap. Then show how the *ablation ordering itself changes* between the two protocols —
i.e. that protocol choice can manufacture architectural conclusions.

Why this is strong:
- The community already knows this is a mess (Westny et al., arXiv:2405.00604, propose
  unified practices; the CS-LSTM number disagreeing across papers is direct evidence).
  Nobody has quantified the leakage penalty on NGSIM specifically.
- Your existing negative results become *features*, not apologies.
- It does not require beating SOTA — which, per D6, you currently cannot.
- Rigor papers are reviewed on rigor, which is this project's actual strength.

Realistic landing: **Transportation Research Part C** (high-quality, rigor-friendly),
IEEE T-ITS reproducibility track, or Journal of Advanced Transportation.

**A hybrid is natural and probably best:** fix the benchmark (mandatory either way),
publish the leakage finding as the primary contribution, and include the equivariant
encoder as the method that wins on the *corrected* benchmark.

---

## 4. Hardware — what "use the GPU fully" should mean here

Local GPU: **NVIDIA RTX 4500 Ada, 24 GB, sm_89** (driver 595.79 / CUDA 13.2).

The model is 764 K parameters; a batch of 64 scenes is ~6,800 nodes. This workload will
not saturate a 24 GB Ada card no matter how it is configured. **Scaling the model is the
wrong use of the hardware** — and would violate the "not overengineered" constraint.

The right use is *statistical and experimental breadth*, all of which is embarrassingly
parallel and fits several concurrent jobs in 24 GB:

1. **Full data** — all 3 US-101 segments + all 3 I-80 segments (currently 1 of 6).
2. **More seeds** — 10 instead of 3, enabling actual significance tests.
3. **Both protocols** for every config (the Path B experiment doubles the matrix).
4. **Real re-implemented baselines** in-pipeline: constant-velocity, constant-acceleration,
   vanilla LSTM, S-LSTM, CS-LSTM. *Constant-velocity is mandatory* — on 5 s highway
   horizons it is notoriously hard to beat and its absence is a standard reviewer question.
5. **Leave-one-out ablation** rather than the cumulative ladder.
6. **A second dataset** (highD) for generalisation.

Estimated: ~40–120 s per run on A100 → roughly 2–5 min on this card. The full corrected
matrix is hours, not days.

---

## 5. Environment status (this machine, set up 2026-08-03)

| Item | Status |
|---|---|
| Python | 3.12.10 user-scope at `%LOCALAPPDATA%\Programs\Python\Python312` |
| venv | `e:\GNN-Car\.venv` |
| PyTorch | CUDA 12.8 wheels (`--index-url .../whl/cu128`) |
| Dataset | `trajectories-0750am-0805am.txt` present (167 MB, 1,180,598 rows) |
| Missing data | US-101 0805–0820, 0820–0835; I-80 ×3 |

**Note on this machine:** Windows code-integrity policy blocks unsigned executables from
`%APPDATA%` — `uv`'s bundled python-build-standalone is refused (`0xc0e90002`). Use the
signed python.org installer. Machine-scope install and `Include_launcher=1` both trigger
UAC; user-scope without the launcher installs cleanly with no admin.

---

## 6. Recommended order of work

1. **Fix D1** (temporal-block split + buffer) and **D2** (three-way split). ~30 lines.
2. **Re-run the existing 7-config × 3-seed matrix** under both splits. This immediately
   tells you whether the ablation conclusions survive — and produces the Path B result.
3. Fix **D3** (fit scalers on train only).
4. Decide Path A / B / hybrid based on what step 2 shows.
5. Add constant-velocity + LSTM baselines in-pipeline (D5).
6. Convert the ablation to leave-one-out, add significance tests, raise seeds to 10 (D8).
7. Ingest remaining NGSIM segments; add standard 5 Hz single-target protocol (D5).
8. Address D7 with a smoothing sensitivity analysis.
9. Rename or genuinely fix the Clifford block (D4).

Steps 1–2 are the decision point. Everything after depends on their outcome.
