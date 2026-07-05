# GNN Trajectory Prediction Results Log

## ✅ VERIFIED A100 RESULTS (2026-07-05) — see `results_a100/REPORT.md`

Full multi-seed ablation actually trained to convergence on an A100-40GB
(PyTorch 2.4.1+cu124, PyG 2.8.0). Supersedes the earlier unverified smoke-test
claims (which were only 5 optimizer steps on CPU).

| Config | ADE@5s (m) | FDE@5s (m) | Δ ADE vs baseline |
|---|---|---|---|
| B0 baseline (LSTM-last + GAT + single-mode) | 1.359 ± 0.003 | 3.073 | — |
| E3 + Clifford edge lift (best single-mode) | 1.334 ± 0.035 | 2.962 | −1.8 % |
| **E6 multimodal K=6 (best overall)** | **0.592 ± 0.016** | **0.929** | **−56.4 %** |

- 21 runs total (7 configs × 3 seeds 42/43/44), 80 epochs, early stopping, 80/20 split.
- Pipeline rebuilt: vectorised preprocessing (1,880 scenes cached in 15 s vs the old
  O(N²) pandas path that only managed 380 scenes in 88 s).
- Key finding: **multi-modality is the dominant lever**; the per-step "integration"
  prior was a *negative* result (destabilised single-mode, hurt multimodal).
- Deliverables in `results_a100/`: code, raw metrics, aggregated tables, figures,
  best checkpoint, and full write-up (`REPORT.md`).

---

## Workspace State
- Repository: `d:\GNN`
- Raw dataset: `trajectories-0750am-0805am.txt`
- Working copy: `trajectories-0750am-0805am.copy.txt`

## Dataset Copy
- The original NGSIM file was copied to `trajectories-0750am-0805am.copy.txt` for training isolation.
- Copy size: 167,644,916 bytes.
- The notebook was updated to point at the copied file.

## Local Environment
- Python: 3.13.13 locally
- PyTorch: 2.8.0+cpu locally
- `torch_geometric`: installed locally, importable as `2.8.0`
- Notebook kernel imported `torch_geometric 2.7.0` with warnings about optional compiled extensions not loading.

## Data Checks
- Filtered rows used for modeling: 1,179,055
- Vehicles: 2,169
- Frames: 9,529
- Vehicles with at least one lane change: 27.66%
- Median lane changes among lane-changing vehicles: 2
- Mean lane changes among lane-changing vehicles: 2.05
- Max lane changes observed: 13
- Share of single-lane vehicles: 72.34%

## Horizon Feasibility
- 1.0 s: feasible anchors 9,520
- 2.0 s: feasible anchors 9,510
- 3.0 s: feasible anchors 9,500
- 4.0 s: feasible anchors 9,490
- 5.0 s: feasible anchors 9,480

## Notebook Validation
- All code cells passed syntax-only validation after stripping notebook magics.
- Multi-horizon configuration is present in the notebook.
- Clifford-aware interaction block is present in the notebook.

## Training Smoke Test
- Run used the copied dataset file.
- Dataset scenes built in the smoke test: 380
- Training batches in the smoke test: 19
- Smoke-test optimizer steps completed: 5
- Final sample loss in the smoke test: 5.797412872314453
- Smoke-test duration: 88.02 s on CPU

## A100 Activity Verification
- Remote host: `ssh.lightning.ai`
- GPU: NVIDIA A100-SXM4-40GB
- Driver: 570.148.08
- Active workload confirmed with `nvidia-smi`.
- Observed utilization during synthetic load: 100%
- Observed memory usage during synthetic load: 4627 MiB / 40960 MiB
- Sustained benchmark completed successfully on the A100 with repeated CUDA matmul steps.
- Benchmark log reached `step 195` and finished with `done`, confirming the job ran to completion rather than just showing a transient spike.
- The benchmark output consistently identified the device as `NVIDIA A100-SXM4-40GB`.

## Notes
- The remote Lightning shell exposes the A100 and the `/system/conda/miniconda3/bin/python` interpreter.
- The remote environment did not provide the full PyTorch stack in the default shell path, so the real training smoke test was run locally in this workspace environment.
- Notebook cell execution still needs attention if you want the UI execution trail to match the terminal smoke test exactly.
