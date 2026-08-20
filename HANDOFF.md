# HANDOFF — leakage-controlled NGSIM benchmark

Written 2026-08-14. Rewritten 2026-08-17 17:00. **Updated 2026-08-18**, when the
sub-segment result was written into the paper. Read this before touching
anything.

> **Where the project stands.** Every experiment that was ever queued has run.
> Night 1, night 2 and night 3 are complete with zero failed jobs. The one
> remaining open question from the 08-14 revision — why the temporal penalty
> varies by recording — was answered on 08-17 by the sub-segment experiment
> (§4.9), and **that result is now in the paper as §8.2** (§9.1). The paper is
> written, has figures, has filled appendices, and **has still never been
> compiled** — that is now the single blocking item. **The critical path is
> compilation and citation verification, not compute.** See §9.

---

## 1. What this project is

A rigour/benchmark paper (AUDIT "Path B") about how the standard NGSIM
evaluation protocol is constructed. Three evaluation protocols on identical data
and identical models:

| protocol | construction | what it controls |
|---|---|---|
| `random` | uniform random over 93.75%-overlapping scenes | the legacy/leaky protocol, reproduces published practice |
| `temporal` | contiguous frame blocks, >=80-frame buffer between partitions | no ground-truth future point appears on both sides |
| `agent` | vehicle-partitioned; each vehicle is a prediction target in exactly one partition | no vehicle's future is both trained on and evaluated |

**Target venue: TMLR.** This changed on 08-17 and the change matters. The
earlier targets (Transportation Research Part C, T-ITS, JAT) were chosen before
the headline result turned out to be partly null. TMLR accepts on two criteria —
claims supported by evidence, and interest to some portion of its audience — and
applies **no significance or novelty bar**. A paper whose central number is
"+4.2% with a CI that includes zero" is publishable there and would be rejected
at NeurIPS/ICML for exactly the property that makes it honest. `paper/main.tex`
already uses `\usepackage{tmlr}`.

The nearest alternative is the NeurIPS/ICLR Datasets & Benchmarks track: better
prestige, literally the right track, but it does apply a significance bar and
the single-dataset scope is a real rejection risk. Transportation venues reach
the people who actually publish NGSIM numbers but are slow and undervalue the
ML framing.

**The contribution is methodological, not architectural.** Do not frame this as
a better predictor — the evidence says the opposite (§4.2, §4.5). One exception
now survives every control: message passing (§4.10).

---

## 2. Run history — all complete

### Night 1 — `run_all.ps1`, finished 2026-08-13 08:07. 495 jobs, 0 failures.

| stage | content | wall clock |
|---|---|---|
| `stage0_verify` | 12-check correctness gate | — |
| `stage1_core` | 3 protocols x 14 configs x 10 seeds, raw kinematics | 969.7 min |
| `stage2_preprocess_sg` | Savitzky-Golay corpus | 0.3 min |
| `stage3_sg` | 3 protocols x 5 configs x 5 seeds, SG kinematics | 199.8 min |

### Night 2 — `run_night2.ps1`, finished 2026-08-14 23:16.

`n2_stage1_kmatched` (87 jobs, 176.8 min), all six segment corpora built,
`n2_stage5_train_*` 216 jobs across 6 segments. `n2_stage2/3` were abandoned as
superseded (§5.1). `n2_stage6_aggregate` completed 08-17 11:00.

### Night 3 — `run_night3.ps1`, finished 2026-08-17 11:01.

All stages A–G carry `.done` markers under `logs\`. Stage F (seeds 45,46) —
which the 08-14 plan said would be cut first if the weekend ran short — did in
fact run, finishing 08-15 19:02.

| stage | content | finished |
|---|---|---|
| `n3_stage0_verify` | 12-check gate | 08-17 11:00 |
| `n3_stageA_artefacts` | us101_0750 with checkpoints + prediction dumps | 08-15 02:30 |
| `n3_stageB_overlap` | the mechanism analysis | 08-15 |
| `n3_stageC_modes` | mode diversity / calibration | 08-15 |
| `n3_stageD1/D2` | transfer sources + 4x6 transfer matrix | 08-17 11:01 |
| `n3_stageE_*` | SG corpora + training on the other five segments | 08-15 11:05 |
| `n3_stageF_seeds_*` | seeds 45,46 on the cross-segment matrix | 08-15 19:02 |
| `n3_stageG_*` | `RESULTS_V3.md` + figures | 08-17 11:01 |

### Sub-segment experiment — `subsegment_v3.py`, finished 2026-08-17 12:25.

Launched by hand, not by a scheduler. 96 training runs producing **384 rows** in
`results_v3_subseg.jsonl`, 71.6 min, zero failures, zero duplicate keys.
Analysed by `subseg_analysis.py` into `SUBSEG_ANALYSIS.md`. **This is the most
important result added since 08-14** — see §4.9.

**Nothing is running now.** The GPU is free. The scheduled task
`GNNCar_v3_matrix` (§5.7) points at `run_night3.ps1`, which is fully `.done`, so
a firing is a no-op; its 3-day repetition window from 08-14 has expired anyway.

---

## 3. Data on disk

All six NGSIM **freeway** segments in the original per-period `.txt` format under
`ngsim_raw\xy-trajectories\`:

| corpus | site / period | scenes | nodes/scene p50 |
|---|---|---|---|
| `scenes_r50.pt` | US-101 07:50–08:05 | 1,880 | 103 |
| `scenes_us101_0805.pt` | US-101 08:05–08:20 | 1,962 | 130 |
| `scenes_us101_0820.pt` | US-101 08:20–08:35 | 1,967 | 140 |
| `scenes_i80_0400.pt` | I-80 16:00–16:15 | 1,979 | 114 |
| `scenes_i80_0500.pt` | I-80 17:00–17:15 | 1,930 | 145 |
| `scenes_i80_0515.pt` | I-80 17:15–17:30 | built | — |

Each also has a `_sg.pt` Savitzky–Golay twin. Lankershim and Peachtree are in
the archive but **deliberately excluded** — signalised arterials, different task.

**Provenance:** the mirror's US-101 07:50 file is MD5-identical
(`E4D3B3922B1CA7D7AE9F4317CD5E7B77`) to the file the published results were
trained on. Only that one file has been checked; the paper claims no more.

**Segments are never pooled.** `Vehicle_ID` and `Frame_ID` are unique only
*within* a segment.

---

## 4. Results and what they actually mean

Full tables: `RESULTS_V3.md` (regenerated 08-17 11:01, current).
Companion reports: `OVERLAP_ANALYSIS.md`, `MODES_ANALYSIS.md`,
`REGIME_SHIFT.md`, `SUBSEG_ANALYSIS.md`.

### 4.1 Overlap is real, large, and harmless

90.4% of test targets under `random` have the same vehicle in training within
0.5 s. Partitioning by vehicle identity (`agent`) drives that to zero and moves
test error by **less than 3%, inconsistently in sign**, on all six segments.
This is the paper's strongest claim and it replicates everywhere.

### 4.2 The 1-NN result is the crispest single number

A 1-nearest-neighbour retrieval predictor scores **3.53 m** at 5 s. Constant
velocity, using no training data at all, scores **2.35 m**. The near-duplicates
are present, findable, and not worth copying.

**Known weakness:** 1-NN is not the ceiling on what memorisation buys — a model
interpolating over hundreds of near-duplicates is doing more than copying the
closest one. A k-NN or kernel-regression sweep would close this properly. It is
cheap (retrieval over saved artefacts, no GPU training) and it is the single
experiment I would add first. Now stated in the paper's Limitations.

### 4.3 The temporal penalty does not replicate as a constant

+14.0% on us101_0750, negative on two I-80 recordings, mean **+4.2%, 95% CI
[-2.8, +11.3]**, p = 0.18 with the segment as the unit of replication.

The paper now says "not resolvable at n = 6", **not** "indistinguishable from
zero". Those are different claims and the CI is what licenses the weaker one.
The interval cannot exclude a real 5–10% effect.

### 4.4 The mechanism is distribution shift, not memorisation

`OVERLAP_ANALYSIS.md`: stratifying test targets by distance to the nearest
training example, the random→temporal gap is **wider in the least-overlapping
decile than in the most** (+0.145 m vs +0.080 m for `F_full`). Error rises with
distance at the same rate under every protocol. Memorisation is falsified.

### 4.5 The architecture contributes ~nothing once K is held fixed

`B0_baseline_K6` beats the full model. The entire published ladder gain was the
number of modes. K=6 improves minADE6 by ~0.78 m and degrades mpRMSE by
0.16–0.62 m; **the sign reverses in every cell**.

### 4.6 The "Clifford" block does nothing

Removing it *helps* under `temporal` (+0.0117 m, p = 0.028). Clean negative
result about our own architecture. Appendix C of the paper.

### 4.7 Real SE(2) equivariance helps only under distribution shift

`F_canon` costs accuracy under `random`/`agent`, buys it under `temporal`, at
identical parameter count (615,519) to `LOO_clifford`. Coherent story; one
recording only.

### 4.8 The oracle is not collectable

Modes are genuinely spread (6.5 m endpoint spread, n_eff 5.5 of 6), but the model
picks its own best mode only **25.4%** of the time against 16.7% chance. A
reported minADE6 of 0.605 m is **1.506 m** in use. This is a known failure mode
of best-of-K reporting — Argoverse/WOMD moved to brier-minFDE for exactly this
reason and NGSIM did not. Our contribution is the magnitude, not the observation.

### 4.9 Regime distance predicts the penalty — dose-response established (08-17; in the paper as §8.2 since 08-18)

`REGIME_SHIFT.md` §4 refused to report a penalty/regime correlation because it
rested on one leverage point (Pearson +0.735 collapsing to −0.549 without
us101_0750). It named the fix: cut each recording into blocks, train on one,
evaluate on all. That is `subsegment_v3.py`, and it worked.

| test | result |
|---|---|
| slope, minADE6 | **+3.62 %/(m/s), CI [+1.88, +5.37], 6/6 positive, p = 0.0031** |
| slope, mpRMSE | +3.49 %/(m/s), CI [+1.02, +5.97], 5/6, p = 0.015 |
| slope, holding block size fixed | +4.51 %/(m/s), CI [+0.78, +8.25], 6/6, p = 0.027 |
| forward vs backward in time | −4.06%, p = 0.101 — **symmetric** |
| distance vs mere block-lag | r = +0.299 vs r = +0.134 |

Unit of replication is still the **recording**, n still 6. What the design buys
is not a bigger n — it is that each of the six numbers is now estimated over a
continuous range of shift, with a *measured* zero-shift reference per model
rather than an assumed one.

Symmetry in time is the important secondary result: a leakage account predicts
asymmetry, a distribution-shift account predicts symmetry, and the data give
symmetry. It corroborates §4.4 by an independent route.

**Caveat found while analysing, and it matters:** `subsegment_v3.py`'s docstring
claimed the design holds training-set size constant. **It does not.** `blocks()`
cuts equal *frame spans*, but vehicle density varies within a recording, so
block sizes differ by 37–98%. The slope survives controlling for it (row 3
above) and in fact gets larger, so the conclusion stands. **Fixed at the source
on 08-18** — the docstring now states the covariate, cites the control, and says
what an equal-count design would cost. The paper states it too, in §8.2 under
"It is not training-set size" and again in Limitations. Do not let it get
re-simplified back into a control it is not.

### 4.10 Message passing is the one component that survives everything

K-matched, capacity-controlled, on both metrics, under every protocol: −11.9%
under `random`, **−20.5% under `temporal`**. It is worth most where evaluation
is strictest. §4.9 confirms this independently — `BL_lstm_K6` degrades at
+5.70 %/(m/s) with regime distance against `F_full`'s +3.09, nearly twice as
sensitive.

Capacity confound is addressed: `LOO_clifford` at 616k params scores 0.608 vs
the 764k full model's 0.609, so ~150k extra parameters buy nothing while the
graph buys 12%.

---

## 5. Operational traps — read before running anything

### 5.1 Do NOT use data.transportation.gov for bulk download

Measured **0.0076 MB/s**, no byte-range support, so `curl -C -` cannot resume.
**Use the PPUU mirror**: Google Drive ID `1nWunYJonb0PhGluyc1-5B_SSgXaxBKGv`,
13.1 MB/s, whole 332 MB archive in 25 s. It carries the original per-segment
`.txt` release, so `split_segments.py` and the combined CSV are unnecessary and
dead.

### 5.2 Exit codes from torch CUDA processes are meaningless here

Every training stage exits `-1073740791` (`0xC0000409`) **after** completing all
work. **Success is decided by a sentinel string**, never an exit code:
`[v3] STAGE DONE`, `[build] saved ->`, `-> written to`, `[verify] gate OPEN`,
`[transfer] STAGE DONE`, `[overlap] STAGE DONE`, `[modes] STAGE DONE`,
`[subseg] STAGE DONE`, `[subseg-analysis] STAGE DONE`, `[figures] FIGURES DONE`.

### 5.3 The venv `python.exe` is a uv launcher stub

It re-execs the base interpreter, showing ~4 MB RSS and 0 s CPU while the real
worker does the work. **When checking liveness, match on the command line
containing the script name, never on the interpreter path.**

### 5.4 Windows PowerShell `>>` writes UTF-16

Use `Out-File -Encoding utf8`.

### 5.5 `expandable_segments:True` is a no-op on Windows

The actual fix is node-budget batching (§5.6).

### 5.6 OOM control is structural, not tuned

Peak VRAM is linear in node count: **573,715 B/node + 34 MiB**, measured. Node
budget **6144** → 3.3 GiB peak against ~22.7 GiB free. Largest single scene
across all six corpora: 237 nodes. On OOM the budget halves and retries twice.
**Zero OOM across 978 jobs to date.** One `i80_0515` sub-segment run took 205 s
against a ~35 s norm, which is the retry path working as designed.

### 5.7 Scheduled task

`GNNCar_v3_matrix` runs `run_night3.ps1` every 15 min via the `Schedule.Service`
COM API (`Set-ScheduledTask`/`New-ScheduledTaskTrigger` emit malformed XML on
this build). **Its 3-day window from 08-14 has now expired and every stage is
`.done`, so it is inert.** Do not reach for `schtasks /Create /F` — that deletes
and recreates the task, and re-creation needs admin.

`LogonType` is `Interactive`: **logging off or rebooting stops any run.** Lock
the screen instead. After a reboot, start by hand; everything resumes from
`.done` markers and JSONL keys.

### 5.8 Resume semantics

Every stage writes a `.done` marker under `logs\`; every trainer skips
`(protocol, seed, name)` keys already in its JSONL. Relaunching is idempotent.
`load_done` tolerates a torn final line.

### 5.9 Scalers travel with the weights, and must not be refitted

A checkpoint stores `norm` — the eight standardisation tensors fitted on the
source segment's *training targets only*. Refitting on the target would leak
target-domain statistics into a number whose purpose is to measure not having
seen the target. The self-transfer control catches this class of error.

Do not confuse `blob['feat_mean']/['feat_std']` (per-corpus, used only to recover
physical units, must NOT travel) with the train-fitted `norm` tensors (what the
model consumes, must travel).

### 5.10 There is no LaTeX toolchain on this machine

`pdflatex`, `xelatex`, `lualatex`, `latexmk`, `tectonic` and `bibtex` are all
absent. **`paper/main.tex` has never been compiled.** It contains two hand-written
TikZ figures and five equations, none of which have been rendered even once.
Install MiKTeX or TeX Live, or build in Overleaf, before believing any of it.

**One certain compile error was found and fixed on 08-18.** `\definecolor` for
`trcol`/`tecol`/`bufcol` sat at the head of Section 4, but the architecture
figure in Section 3 already used them — undefined colour, hard stop. They now
live in the preamble. Expect more of this class; nothing here has been rendered.

The static checker is now **`texcheck.py` in the repo root**, not in a scratchpad
where it evaporates between sessions (it did). Run `python texcheck.py
paper/main.tex`: it checks environment balance, duplicate and undefined labels,
refs, citation keys against `citations/references.bib`, missing graphics files,
non-ASCII, and tabular cell counts against the column spec. It reports clean as
of 08-18 apart from three unused section labels, which are harmless. **It cannot
catch TikZ semantics**, which is where the risk actually is.

### 5.11 The bibliography path — fixed 08-18, and it was silently eating the References section

`references.bib` lives in `citations/`, and `main.tex` used to say
`\bibliography{../citations/references}`. **That resolves in this repo and
nowhere else.** Compiled in Overleaf — where the project is flat, the tex is
`tmlr.tex` and the bib is `tmlr.bib` at the root — BibTeX found no database,
wrote no `.bbl`, and LaTeX printed **nothing at all** where the references
should be. Because `\bibliography` sits before `\appendix`, the failure is
invisible: the PDF just runs Conclusion → Appendix A → B → C → end, with no
error a reader would notice. It cost a compile cycle to spot.

Now: `\bibliographystyle{tmlr}` then `\bibliography{tmlr}`, and **`paper/tmlr.bib`
is a copy of `citations/references.bib`** sitting next to the tex so both a flat
Overleaf project and this repo resolve it.

**`citations/references.bib` remains the source of truth.** After editing it:

```
cp citations/references.bib paper/tmlr.bib
```

`texcheck.py` reads `citations/references.bib`, so a stale copy will not be
caught by it. If you add an entry and the citation still renders as `[?]`, the
copy is stale.

### 5.12 **NEW: the Bash tool mangles backslashes in heredocs**

Writing a Python script via `python - <<'PY'` corrupts regex escapes (`\\b`
arrives as something else and `re.compile` throws "bad escape"). Write the file
with an editor tool and run it by path instead. Cost me two failed runs.

---

## 6. Holes — status as of 2026-08-17

| # | hole | status |
|---|---|---|
| 6.1 | mechanism not demonstrated | **CLOSED** — `OVERLAP_ANALYSIS.md`, §4.4 |
| 6.2 | no checkpoints or predictions saved | **CLOSED** |
| 6.3 | invalid p-values on zero-variance samples | **CLOSED** |
| 6.4 | K-confounded ranking and ablation tables | **CLOSED** |
| 6.5 | multimodality unvalidated as coverage | **CLOSED** — `MODES_ANALYSIS.md`, §4.8 |
| 6.6 | cross-segment transfer, SG breadth, seed count | **CLOSED** |
| 6.7 | why the temporal penalty varies by recording | **CLOSED 08-17** — `SUBSEG_ANALYSIS.md`, §4.9 |
| 6.8 | 1-NN is not the ceiling on memorisation | **OPEN** — k-NN sweep, cheap, highest value (§4.2) |
| 6.9 | no second dataset (highD) | **OPEN** — not on disk, days of work, scoped in Limitations |
| 6.10 | 5 Hz single-target protocol (AUDIT D5) | **OPEN** — not addressed |
| 6.11 | `E4_integrate` anomaly | **OPEN** — worth one sentence as a negative result |
| 6.12 | paper never compiled | **OPEN** — see §5.10, blocks submission. One certain error found and fixed 08-18 |
| 6.13 | six new bib entries unverified | **CLOSED 08-18** — all 22 entries verified; two claims about cited work corrected (§7) |
| 6.14 | §4.9 not in the paper | **CLOSED 08-18** — now §8.2, `sec:subseg`, with Table 12 and Figure 5 |

---

## 7. Positioning and citations

`CITATIONS.md` is the current version and has a verification column. Read it
before citing. Three findings still govern how the paper is written:

1. **The niche is open.** No work quantifies test–train overlap leakage for
   vehicle trajectory prediction on NGSIM. Not scooped.
2. **Westny et al. (2025)** is *"…on Bird's-Eye-View Datasets"* and excludes
   NGSIM for **tracking noise**, not leakage. That is a gift: the field walked
   away over data quality, leaving thousands of NGSIM numbers unaudited, and our
   SG arm shows the noise objection does not explain the result.
3. **arXiv:2510.13654** independently names the exact sample-overlap vs
   temporal-overlap distinction this project draws. Cite it.

**Citation audit, 2026-08-18 — all 22 entries verified, two errors found.**
Preprints checked against arXiv abstract pages, the four journal articles against
Crossref, the six memory-written entries (`salzmann2020trajectron`,
`yuan2021agentformer`, `zhou2022hivt`, `shi2022mtr`, `chang2019argoverse`,
`ettinger2021womd`) against the proceedings record. All titles, author lists and
years were correct as written. `references.bib` now carries the audit date and
the arXiv IDs for the six. Bibliography-level fixes: `deo2018convolutional` was
an `@article` with the CVPR-Workshops venue crammed into its `journal` field, now
`@inproceedings` with `booktitle` and pages; ICLR/NeurIPS venue notes added to
the three ML preprints whose canonical venue postdates their arXiv year.

Two claims the paper made *about* cited work were wrong, and both are now fixed
in `main.tex`:

1. **The CS-LSTM number was wrong, and it was in the Related work paragraph the
   introduction leans on.** The paper said CS-LSTM is "quoted at 4.37 m in some
   papers and at 6.67 m in others", a 52% spread. Checked against both PDFs:
   Deo & Trivedi's own Table 1 gives CS-LSTM **4.37 m** at 5 s (correct), but
   X-TRACK's NGSIM table gives CS-LSTM **7.66 m** — **6.67 m is X-TRACK's own
   model's score on that row**, transposed digits. The real spread is **75%**,
   which is a stronger version of the same point. Paragraph rewritten to name
   the two sources explicitly rather than saying "some papers ... others".
2. **UniTraj standardises three datasets, not four.** WOMD, Argoverse 2 and
   nuScenes are the unified benchmark; nuPlan appears only in the cross-city
   generalisation study. Changed to "three".

Two claims that *did* check out and can be relied on: Westny et al. exclude
NGSIM on noise/tracking-error grounds, citing the same Coifman and Montanino
papers we do; and `lanechange2025split` really does split by recording location
"so that no vehicle trajectory appears in more than one partition" (its
Sec. V-D), which is exactly what our Figure 2(d) and introduction attribute to
it. That one matters — the paper's framing depends on the vehicle-disjoint fix
being something the field actually adopted.

**Do not claim deployment relevance for self-driving.** mpRMSE ≈ 4.5 m at 5 s is
more than a lane width; the architecture contributes nothing once K is fixed.
The value is as a benchmark/methodology contribution.

---

## 8. File map

| file | role |
|---|---|
| `train_v3.py` | main runner. CATALOGUE ~line 610, splitters ~line 60, model classes 334–460, loss 446 |
| `preprocess_v3.py` | NGSIM `.txt` → scene corpus. `--kin raw\|sg` |
| `verify_model.py` | 12-check pre-flight gate. Sentinel `[verify] gate OPEN` |
| `aggregate_v3.py` | builds `RESULTS_V3.md`, 13 sections |
| `make_figures.py` | fig1 leakage, fig2 SG, fig3 cross-segment, fig4 overlap mechanism |
| `transfer_v3.py` | cross-segment transfer |
| `overlap_analysis.py` | the mechanism → `OVERLAP_ANALYSIS.md` |
| `modes_analysis.py` | mode diversity/calibration → `MODES_ANALYSIS.md` |
| `regime_shift.py` | per-recording regime change → `REGIME_SHIFT.md` (superseded by below) |
| `subsegment_v3.py` | sub-segment block design. Docstring corrected 08-18 — it now states the size covariate instead of claiming the control (§4.9) |
| `subseg_analysis.py` | new 08-17 — analyses the above → `SUBSEG_ANALYSIS.md` + `fig5` |
| `run_all.ps1` / `run_night2.ps1` / `run_night3.ps1` | schedulers, all complete |
| **`texcheck.py`** | **new 08-18** — static LaTeX checker, repo root. `python texcheck.py paper/main.tex`. See §5.10 |
| `paper/main.tex` | the paper, 1,423 lines, 7 figures, 18 tables, 5 equations |
| `citations/references.bib` | 22 entries, 6 unverified |
| `figures/fig1..fig5` | png + pdf |
| `AUDIT.md` | the 9 original defects, two publication paths |
| `RUNBOOK.md` | v2 post-mortem + v3 launch notes |

Results JSONLs, keyed by **tag**, which is the aggregator's only filter — adding
a file is safe, reusing a tag is not:
`results_v3_core.jsonl` (`raw`), `results_v3_sg*.jsonl` (`sg`),
`results_v3_seg_*.jsonl` (`seg_<name>`), `results_v3_ckpt.jsonl` (`ckpt_seg_*`),
`results_v3_transfer.jsonl` (`transfer`), `results_v3_subseg.jsonl` (`subseg`).

Note: `results_v3_core.jsonl` contains ~840 duplicate CV/CA baseline rows from a
night-1 resume bug. **Numbers are unaffected** — the aggregator keys baselines by
seed, so duplicates overwrite identically.

---

## 9. What the paper looks like now, and what to do next

### 9.1 What changed on 08-18

`paper/main.tex` went from 1,286 to 1,423 lines. Nothing was re-run; this was
writing only.

- **§4.9 is now in the paper**, as §8.2 `Within recordings: penalty against
  regime distance` (label `sec:subseg`), with a per-recording slope table
  (minADE$_6$, mpRMSE, size-held) and `fig5_subsegment.pdf`. The three checks
  from `SUBSEG_ANALYSIS.md` §4–§6 are written as named paragraphs: training-set
  size, direction of time, separation against distance. The abstract, the
  contribution list, the Conclusion and the transfer subsection all point at it.
- **The Limitations paragraph that said the experiment "is in progress" is
  gone**, replaced by what remains true after it: n = 6 recordings is still the
  unit of replication and no design can fix that, and the equal-frame-span
  blocks carry a size covariate we would rather have controlled by construction.
- **A certain compile error was fixed** — see §5.10, the `\definecolor` ordering.
- **The Conclusion no longer says "indistinguishable from zero."** It said that
  while §7.1 correctly said "not resolvable at n = 6"; the two contradicted each
  other and the Conclusion had the wrong one. Same defect the 08-17 pass fixed
  elsewhere. **Grep for that phrase before submission.**
- **Redundancy pass.** The protocol construction was stated three times (figure
  caption, table caption, body); the `BL_lstm` ablation four times; the
  `d_in` finding twice verbatim; "one large, three modest, two negative" three
  times. Each is now stated once, at its most precise site, with the others
  trimmed to pointers.
- **Section titles rewritten to noun phrases.** They were assertions and
  questions — "The oracle is not collectable", "How much overlap is there, and
  does removing it matter?" — which read as blog headings. Bodies unchanged.
  Section *numbers* shifted as a result of the new subsection: the graph
  subsection is now §7.3 and the sub-segment one §8.2. `SUBSEG_ANALYSIS.md` §5b
  still refers to "Section 5.3 of the paper" and is stale; it is a generated
  file, so fix the string in `subseg_analysis.py` if it is regenerated.
- **All 22 citations verified and two claims about cited work corrected** —
  see §7. The CS-LSTM one was a real error in a load-bearing paragraph.

**Style constraint the author has stated (08-18), and it governs future edits:**
avoid the rule-of-three triplet list, avoid uniform sentence length, avoid
paragraph-initial `additionally / moreover / furthermore / however / notably`,
and keep section titles in conventional academic noun-phrase form. The connector
tic was audited on 08-18 and is absent (zero occurrences of any of those five in
`main.tex`); the triplets and the titles were real and were fixed. Re-audit after
any large generated insertion.

### What changed on 08-17

`paper/main.tex` went from 721 to 1,286 lines:

- **GNN formally defined** (§3.1) — scene graph notation, attention pooling,
  GATv2 coefficient, residual message-passing update, decoder, WTA objective.
  Five numbered equations, read off `train_v3.py`, not paraphrased.
- **Two new TikZ diagrams** — a four-panel protocol schematic (the paper's core
  construct, previously only a table) and an architecture diagram.
- **All four rendered figures included.** They were sitting unused in `figures/`.
- **Figure titles corrected.** `make_figures.py` had baked in
  *"The leakage penalty replicates on every segment"*, which Table 12 flatly
  contradicts. Five overclaiming title strings were patched and the figures
  regenerated.
- **Three empty appendices filled** from `RESULTS_V3.md` §8/§9c/§5.
- **CIs replace bare p-values** on the key null; "indistinguishable from zero"
  became "not resolvable at n = 6".
- **Three internal inconsistencies reconciled**: 0.605 vs 0.609 (5-seed artefact
  subset vs 10-seed core), 25.5% → 25.4% (mean over nine K=6 cells), and the
  transfer control's 1.198 m (pooled mean of `BL_lstm` 1.820 and `F_full` 0.575).
- **Related work extended** with the trajectory-prediction and metric lineage,
  conceding brier-minFDE precedence for §6.2.

### Do these in order

1. **Compile the paper.** Nothing else matters until this is done — see §5.10.
   The TikZ has never been rendered, and there are now two figures' worth of it
   plus a new table. Budget an hour for it to not work first try. Run
   `python texcheck.py paper/main.tex` first; it is free and catches the cheap
   class of error, but it does not know what TikZ means.
2. **Run the k-NN sweep** (hole 6.8) if you want the title fully earned. Cheap,
   no GPU training, retrieval over saved artefacts.
3. Then highD, the 5 Hz protocol, and `E4_integrate` — in that value order, none
   of them blocking.

Everything else on the 08-17 list is done: §4.9 is written into the paper, the
`subsegment_v3.py` docstring is corrected, and the citations are verified — see
§9.1 and §7. **Compilation is now the only thing between this and a submission.**

### What not to do

Do not run more training. Every architecture question this design can answer has
been answered at 10 seeds, and the remaining uncertainty is at n = 6 recordings,
which NGSIM cannot fix — it has only six freeway recordings and all six are used.
More seeds tighten the wrong error bar.
