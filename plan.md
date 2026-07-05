# Research Plan: Clifford-Aware GNN Trajectory Prediction

## Objective
Build a publication-grade experimental package for NGSIM US-101 trajectory prediction with a multi-horizon evaluation protocol, rigorous baselines, multi-seed statistics, and a reproducible graph-interaction model.

## Current State
The project is already validated at smoke-test level:
- The raw NGSIM file has been copied to `trajectories-0750am-0805am.copy.txt` for isolated training.
- The notebook has a Clifford-aware social block and multi-horizon settings.
- A local smoke test completed successfully on the copied dataset.
- A100 activity was verified with a live synthetic GPU workload.

These results are sufficient for pipeline validation, but not yet sufficient for final paper claims.

## Primary Hypothesis
A graph-based trajectory predictor with a Clifford-aware interaction lift will improve interaction modeling for lane-change and congestion scenes, especially when evaluated across 1 s, 2 s, 3 s, 4 s, and 5 s horizons.

## Test Matrix

### Phase 1: Data Integrity and Reproducibility
Purpose: prove the training data and preprocessing pipeline are stable and reproducible.

Tests:
1. Confirm the copied dataset exists and is the file used by training.
2. Verify parsing, numeric conversion, and feature construction on the copied file.
3. Recompute normalization statistics only from the training split.
4. Confirm no accidental leakage between train and validation splits.
5. Verify horizon feasibility for 1 s through 5 s.

Pass criteria:
- The copied dataset is used consistently.
- All preprocessing steps run without errors.
- Horizon coverage is available for all five evaluation points.
- Train and validation splits are reproducible by seed.

Artifacts to log:
- File hash or size of the copied dataset.
- Number of filtered rows, vehicles, and frames.
- Seed values.
- Split counts.
- Horizon feasibility counts.

### Phase 2: Smoke Test Training
Purpose: verify that the model can train end to end on the copied dataset.

Tests:
1. Run a short training smoke test on the copied dataset.
2. Confirm the loss is finite.
3. Confirm at least a few optimizer steps complete.
4. Confirm model checkpoints can be saved and reloaded.
5. Confirm the synthetic or small-scale run is deterministic under fixed seed.

Pass criteria:
- Training completes without runtime errors.
- Loss remains finite.
- Checkpoint serialization works.
- Output logs are preserved in JSON and Markdown.

Artifacts to log:
- Number of scenes.
- Number of batches.
- Number of optimizer steps.
- Final sample loss.
- Runtime in seconds.

### Phase 3: Full Training Runs
Purpose: generate the actual experimental numbers for the paper.

Tests:
1. Train the baseline graph model with the current 3-layer GAT configuration.
2. Train the Clifford-aware variant.
3. Repeat each configuration across multiple seeds.
4. Evaluate on 1 s, 2 s, 3 s, 4 s, and 5 s horizons.
5. Save per-run checkpoints and metrics.

Pass criteria:
- Each run completes successfully.
- Mean and standard deviation are computed over seeds.
- The same evaluation protocol is applied to all models.

Artifacts to log:
- ADE and FDE per horizon.
- Mean ± std across seeds.
- Training time.
- GPU model.
- Batch size.
- Learning rate schedule.
- Early stopping trigger.

### Phase 4: Baseline Comparison Study
Purpose: establish whether the method is competitive with prior work.

Confirmed baseline references from the web:
- Social GAN, 2018, `arXiv:1803.10892`.
- LaneGCN, 2020, `arXiv:2007.13732`.

Baseline comparison requirements:
1. Compare against at least 5 baselines.
2. Prefer 5 to 8 baselines total.
3. Include both older and recent graph or transformer-style methods where the implementation and protocol are defensible for NGSIM.
4. Report all baselines under the same horizon schedule.

Pass criteria:
- Baseline table is complete.
- Missing values are eliminated.
- All models are reported with the same metrics and evaluation windows.

Artifacts to log:
- Baseline names and exact references.
- ADE/FDE table by horizon.
- Which baselines were reimplemented vs. sourced from prior results.

### Phase 5: Ablation Study
Purpose: verify the contribution of each architectural choice.

Required ablations:
1. Number of GAT layers: 1, 2, 3.
2. Number of attention heads.
3. Distance threshold for edge construction.
4. Maximum neighbors per node.
5. Residual connection on/off.
6. LayerNorm on/off.
7. Clifford-aware edge lift on/off.
8. Horizon-aware decoder on/off if implemented.

Pass criteria:
- Each ablation run completes.
- The table is complete with no missing cells.
- The strongest setting is clear and reproducible.

Artifacts to log:
- Metrics per ablation.
- Parameter count.
- Inference latency.
- Memory footprint.

### Phase 6: Efficiency and Deployment Metrics
Purpose: support practical adoption claims.

Tests:
1. Measure parameter count.
2. Measure inference speed on the target hardware.
3. Measure peak memory use.
4. Record training time.
5. Record hardware and software environment.

Pass criteria:
- Numbers are reported for every major model variant.
- Metrics are collected under a fixed batch size.

Artifacts to log:
- GPU model.
- CPU model if available.
- Batch size.
- Total parameters.
- Latency per batch or per sample.
- Peak memory.
- Training duration.

### Phase 7: Qualitative Validation
Purpose: make results interpretable to reviewers.

Tests:
1. Plot predicted vs ground-truth trajectories.
2. Show at least three scenario types:
   - free-flow
   - lane-change
   - congestion
3. Ensure visual overlays are clearly labeled.
4. Include at least one successful and one failure case if possible.

Pass criteria:
- Figures are publication-ready.
- Scenario selection is explicitly described.
- Visualizations correspond to the quantitative tables.

Artifacts to log:
- Saved figure files.
- Scenario labels.
- Short captions.

## Research Workflow

### Step A: Lock the protocol
- Freeze the copied dataset path.
- Freeze the random seeds.
- Freeze the split strategy.
- Freeze the horizon schedule.

### Step B: Run the baseline family
- Start with the current GAT baseline.
- Add the Clifford-aware variant.
- Add the confirmed literature baselines.

### Step C: Run the ablations
- Sweep depth, heads, threshold, and graph settings.
- Keep every ablation under the same horizon schedule.

### Step D: Consolidate results
- Export all outputs into JSON, Markdown, and figures.
- Compute mean ± std across seeds.
- Remove or annotate any incomplete cells.

## Accuracy and Reproducibility Rules
- Do not report single-run numbers as final results.
- Do not report only 2.5 s results.
- Do not mix train-time and inference-time settings across models.
- Do not leave missing values in summary tables.
- Do not compare against baselines under different preprocessing.
- Record exact package versions, GPU model, and batch size.

## Expected Deliverables
1. A complete results JSON log.
2. A paper-ready Markdown experiment log.
3. A baseline comparison table.
4. A full ablation table.
5. A metrics table with mean ± std over seeds.
6. Publication-quality trajectory overlay figures.
7. A reproducible method description for the graph construction.

## References
- Gupta, A., Johnson, J., Fei-Fei, L., Savarese, S., Alahi, A. Social GAN: Socially Acceptable Trajectories with Generative Adversarial Networks. arXiv:1803.10892, 2018.
- Liang, M., Yang, B., Hu, R., Chen, Y., Liao, R., Feng, S., Urtasun, R. Learning Lane Graph Representations for Motion Forecasting. arXiv:2007.13732, 2020.

## Status
- Current status: pipeline validated, final research results pending.
- Next required step: execute full multi-seed training and populate the tables.
