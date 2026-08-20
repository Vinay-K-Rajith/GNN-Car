# Citations and positioning

Compiled 2026-08-14 from a literature sweep. **Audited 2026-08-18 — every
*snippet* below has now been checked against the source, and two of them were
wrong.** See section 7 for what the audit changed. The *snippet* labels in the
tables are left in place as a record of what each entry's status was before the
audit; treat the section 7 verdict as current.

The original warning still applies to anything added later: entries marked
*snippet* were seen only through a search-result summary, not the paper itself.
Do not put a *snippet* claim in a submitted manuscript without opening the PDF
first. The 08-18 audit is the case for that rule, not against it.

---

## 1. The gap this project fills

**Nobody has quantified test–train overlap leakage for vehicle trajectory
prediction on NGSIM**, the field's most-used highway benchmark. The sweep found
no paper that does this, and found the surrounding literature arranged in a way
that makes the omission conspicuous rather than deliberate:

- The **direct methodological precedent exists in another domain** (Luca et al.,
  next-location prediction) and has been cited enough to be uncontroversial.
- The **general leakage critique has reached time-series forecasting** in the
  last twelve months (three separate 2025–26 papers below), including the exact
  distinction this project draws between sample-overlap and temporal-overlap.
- The **trajectory-prediction community is abandoning NGSIM** rather than fixing
  its protocol — and doing so for a *different* reason (tracking noise), which
  the D7 Savitzky–Golay analysis independently addresses.

That last point is the strongest framing available. The field walked away from
NGSIM over data quality, leaving thousands of published NGSIM numbers standing
and unaudited. This paper audits them, and the D7 arm shows the noise objection
does not explain the result.

---

## 2. Core citations

| # | Work | Verification | Why it matters here |
|---|---|---|---|
| 1 | Luca, Pappalardo, Lepri & Barlacchi, **Trajectory test-train overlap in next-location prediction datasets**, *Machine Learning* **112** (2023); arXiv:2203.03208 (7 Mar 2022) | **verified** (abstract + Springer listing) | The direct methodological precedent — same analysis, different domain. Stratifies test sets by overlap with training and shows predictors memorise. **Cite the journal version, not the preprint.** Their three measures (Jaccard, LCSS, overlap-from-the-end) are defined over *discrete location tokens* and do **not** transfer to continuous trajectories; `overlap_analysis.py` documents the continuous analogue it substitutes. Say so explicitly in the paper — a reviewer who knows this paper will check. |
| 2 | Westny, Olofsson & Frisk, **Toward Unified Practices in Trajectory Prediction Research on Bird's-Eye-View Datasets**, arXiv:2405.00604v4 (27 May 2025) | **verified** (full text fetched) | Unified-practices toolbox (`dronalize`) that **deliberately excludes NGSIM**, on the grounds that "some of these datasets suffer from high noise levels and tracking errors, which makes them less reliable for traffic studies", preferring highD/rounD/inD/exiD/uniD. **Note the title changed** from the "Drone Datasets" of earlier versions — the HANDOFF's title is stale. Their reason is data quality, **not** leakage, which leaves our contribution unclaimed and gives §8 (SG kinematics) its job. |
| 3 | **UniTraj: A Unified Framework for Scalable Vehicle Trajectory Prediction**, ECCV 2024; arXiv:2403.15098 | *snippet* | Established cross-dataset performance drops — but over Waymo / nuPlan / nuScenes / Argoverse2, **not NGSIM**. Precedent for §10 (cross-segment transfer) as a legitimate generalisation probe. |
| 4 | Punzo, Borzacchiello & Ciuffo, *Transportation Research Part C*, 2011 | *not re-checked this sweep* | NGSIM data-accuracy criticism, in a target journal. Citation lineage for the venue. |
| 5 | Coifman & Li, *Transportation Research Part B*, 2017 | *not re-checked this sweep* | NGSIM acceleration noise — the basis for the D7 sensitivity analysis. Every ITS reviewer knows it. |

---

## 3. New since the last sweep — the leakage literature caught up in 2025–26

These did not exist, or were not found, when HANDOFF §7 was written. They matter
because they let the paper say "this is a recognised and active methodological
problem" instead of "we noticed something".

| # | Work | Verification | Use |
|---|---|---|---|
| 6 | **Rethinking Evaluation in the Era of Time Series Foundation Models: (Un)known Information Leakage Challenges**, arXiv:2510.13654 | *snippet* | **The most useful new find.** Identifies two distinct leakage kinds — *train–test sample overlap* and *temporal overlap of correlated series*. That is exactly this paper's `random` vs `temporal` axis, named independently in another literature. Strong support for the claim that the two mechanisms are distinct and that fixing one does not fix the other. |
| 7 | Albelali & Ahmed, **Hidden Leaks in Time Series Forecasting: How Data Leakage Affects LSTM Evaluation Across Configurations and Validation Strategies**, arXiv:2512.06932 (7 Dec 2025) | *snippet* | Independently validates the buffer design: leakage arises when *sequence windows are generated before partitioning* — which is precisely defect D1. Compares 2-way / 3-way / 10-fold under leaky and clean conditions. Recommends post-split sequence generation. |
| 8 | **Bursting the bubble: data leakage and inflated deep learning accuracy in multivariate time-series frailty classification**, *Frontiers in Computer Science* (2026) | *snippet* | A same-year, same-shape result in a different applied domain. Useful for arguing the finding is a general methodological pattern rather than an NGSIM curiosity. |
| 9 | **Leakage-aware benchmarking of temporal data preparation for hourly energy forecasting**, *Energy & AI* / ScienceDirect (2026) | *snippet* | Another 2026 leakage-aware benchmark. Same argument as #8. |
| 10 | **Evolutionary Physics-Informed Temporal Fusion for Lane-Change Intention Prediction**, arXiv:2512.24075 | *snippet* | A vehicle-domain paper that **does** guard against leakage, by splitting at the *recording-location* level to enforce vehicle- and scenario-level separation. Cite as evidence that (a) the field is starting to take this seriously and (b) the fix being adopted is an identity/location split — which §2 and §9c show does **not** remove the penalty. This is the citation that makes the agent-disjoint result land. |

---

## 4. Baseline numbers — do not copy them from papers

AUDIT D5 is confirmed and reinforced by this sweep. The literature does not
agree with itself on CS-LSTM, because each author re-runs it under their own
protocol:

| source | CS-LSTM RMSE @ 1/2/3/4/5 s (m) | status |
|---|---|---|
| Deo & Trivedi 2018, their own Table 1 | 0.61 / 1.27 / 2.09 / 3.10 / **4.37** | **verified from the CVPR-W PDF, 08-18** |
| X-TRACK, arXiv:2511.00266, NGSIM RMSE table | 1.17 / 2.24 / 3.84 / 5.64 / **7.66** | **verified from the PDF, 08-18 — corrected** |
| various 2025 NGSIM papers (*snippet*) | 5 s baselines spread ≈ **4.05 – 4.40** | still unverified, not cited |

> **CORRECTED 2026-08-18.** This row previously read 0.68 / 1.78 / 3.25 / 4.80 /
> **6.67** for X-TRACK's CS-LSTM. That is wrong: **6.67 is X-TRACK's own model's
> NGSIM row**, not its CS-LSTM baseline, and the whole 1–5 s series had been read
> off the wrong line. CS-LSTM in X-TRACK is 7.66 m at 5 s. The paper had shipped
> the bad number into its Related work; it now quotes 4.37 vs 7.66.

A 4.37 vs 7.66 disagreement on the same model and the same dataset is a **75%
spread**, larger than the leakage penalty this paper reports. Two consequences:

1. **Never print a copied literature baseline as a comparison row.** Every
   baseline in the paper is re-run in-pipeline (`CV`, `CA`, `BL_lstm`) on
   identical test targets. Keep it that way.
2. **This disagreement is itself evidence for the paper's thesis** and should be
   quoted in the introduction. It is the cheapest possible demonstration that
   protocol choice, not architecture, drives reported NGSIM numbers.

For a sanity band only — not a comparison table — `F_full` mpRMSE@5 s = 4.47
(random) / 5.50 (temporal) sits inside the published spread, which is the right
regime: credible, not suspiciously good.

---

## 5. Framing rules

- **Do not claim deployment relevance for self-driving.** mpRMSE ≈ 4.5 m at 5 s
  is roughly a lane and a half of error; the architecture contributes nothing
  once K is fixed (§11, §12); and the temporal result says NGSIM numbers
  overstate on-road performance. The value is benchmark/methodology.
- **Do not frame this as a better predictor.** The evidence says the opposite.
- **Lead with the mechanism once §6.1 lands.** Until `OVERLAP_ANALYSIS.md`
  exists, the "temporal distribution shift, not memorisation" reading is an
  inference and must be worded as one.
- **State the adaptation of Luca et al. explicitly**, including that their
  discrete similarity measures do not apply and why.

**Target venue: TMLR, changed 2026-08-17.** The transportation venues listed
here previously (*Transportation Research Part C*, IEEE T-ITS reproducibility
track, *Journal of Advanced Transportation*) were chosen before the headline
result turned out to be partly null. See HANDOFF section 1 for the reasoning.

---

## 6. To verify before submission

**All clear as of 2026-08-18.** Every item on this list has been done:

- [x] Luca et al. — exact page range and DOI for the *Machine Learning* version.
      Crossref: vol. 112, no. 11, pp. 4597–4634, DOI 10.1007/s10994-023-06386-x.
- [x] Whether arXiv:2510.13654 has since appeared at a venue. Still a preprint;
      submitted 15 Oct 2025. Its sample-overlap / temporal-overlap distinction is
      confirmed verbatim from the abstract.
- [x] Punzo 2011 and Coifman & Li 2017 — full details confirmed via Crossref and
      they match what was already in `references.bib`.
- [x] X-TRACK's CS-LSTM table read from the PDF. **It did not survive the check.**
      See section 4.

---

## 7. Audit, 2026-08-18

All 24 entries in `citations/references.bib` were checked against the primary
record: arXiv abstract pages for preprints, Crossref for journal articles,
proceedings pages for conference papers. **Titles, author lists and years were
correct in every case**, including the six that HANDOFF flagged as written from
memory. What was wrong was in the claims made *about* the sources:

| # | claim | verdict |
|---|---|---|
| 1 | CS-LSTM quoted at 4.37 vs **6.67** m, a 52% spread | **WRONG** — it is 7.66 m, a 75% spread. Section 4 |
| 2 | UniTraj standardises **four** newer datasets | **WRONG** — three (WOMD, Argoverse 2, nuScenes). nuPlan is used only for the cross-city study |
| 3 | Westny et al. exclude NGSIM for tracking noise, not leakage | **CORRECT**, and they cite the same Coifman and Montanino papers we do |
| 4 | arXiv:2510.13654 names the sample-vs-temporal overlap distinction | **CORRECT**, verbatim |
| 5 | `lanechange2025split` splits so no vehicle spans partitions | **CORRECT** — its Sec. V-D splits by recording location and states that "no vehicle trajectory appears in more than one partition" |

Claim 5 is the load-bearing one: the paper's whole framing depends on the
vehicle-disjoint fix being something the field has actually adopted. It has.

Entries 8 and 9 of section 3 were unverified and uncited until 08-18. Both are
real and both are now in the bib and cited in Related work
(`hughes2026bursting`, `sesay2026leakage`). One correction: entry 9 is in
*Energy Conversion and Management: X* vol. 30, not *Energy & AI*. Entry 8 is
Hughes & Zhang, *Frontiers in Computer Science* 8 (2026), and it is the more
useful of the two — a re-audit of a published classifier whose accuracy fell
from ~98% to 58.8% under correct splitting, which is the outcome this project
looked for on NGSIM and did not find.

**Every entry in `references.bib` is now cited in `main.tex`, and every citation
in `main.tex` resolves to the bib.** Both directions checked; nothing orphaned.
