# GNN-Car Experiment Runbook

---

# v3 — LAUNCHED 2026-08-12 12:38. READ THIS FIRST.

The v3 run is live as Windows Scheduled Task **`GNNCar_v3_matrix`**, running
`run_all.ps1` serially. It is independent of VS Code, Claude Code and any
terminal — closing them does not stop it.

**Check on it:** `powershell -ExecutionPolicy Bypass -File e:\GNN-Car\watch_v3.ps1`
**If it ever stops:** `Start-ScheduledTask -TaskName 'GNNCar_v3_matrix'` — every
stage and every job is resumable, so it picks up where it left off.

## Why v2 died, corrected

RUNBOOK §1 below blamed `--memfrac 0.28` plus fragmentation, and prescribed
`PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`. The first half was right;
the prescription does not work here:

- **`expandable_segments` is not supported on Windows.** Torch prints
  `expandable_segments not supported on this platform` and ignores it.
- **The deeper cause was batching by scene count.** Measured with
  `probe_mem.py`: peak VRAM is **574 KB per node**, linear. Scene density on
  US-101 ranges 2–176 vehicles (p50 = 103), so `--bs 64` meant *6,592 nodes
  typically but 11,264 worst case* — 3.8 GiB to 6.5 GiB allocated, ~11 GiB
  reserved, varying batch to batch. Against a 6.72 GiB cap, the OOM was
  arithmetic certainty.

**v3 batches to a fixed node budget (6,144) instead.** Peak memory becomes
constant and known — measured 3.33 GiB allocated / 5.12 GiB reserved against
22.6 GiB free, a 4.4× margin — and because every allocation is the same size,
the caching allocator reuses blocks rather than fragmenting. That is the
fragmentation fix that actually works on Windows.

## Other things that bite on this machine

- **Exit codes from torch processes are not trustworthy.** Every CUDA process
  here exits with `0xC0000409` (STATUS_STACK_BUFFER_OVERRUN) *after* completing
  its work and printing its results — an async fault on a driver thread as the
  process is reaped. `os._exit(0)` does **not** avoid it. `run_all.ps1`
  therefore decides success by a **sentinel string** each script prints on its
  success path, not by the exit code.
- **Windows PowerShell `>>` writes UTF-16.** Logs are written with
  `Out-File -Encoding utf8` so they are readable outside PowerShell.
- **Do not concatenate arrays inline in a PowerShell command call** —
  `Invoke-Stage @(...) + $SEEDS + @(...)` is parsed as separate positional
  arguments, silently shifting every parameter. Build the array in a variable
  first. This cost one failed launch.
- The venv `python.exe` launcher-stub issue (§5 below) is unchanged: match on
  the **command line**, never the interpreter path.

## What v3 runs, in order

| stage | what | where it lands |
|---|---|---|
| 0 | `verify_model.py` correctness gate — 12 checks | `logs/stage0_verify.log` |
| 1 | core matrix: 3 protocols × 14 configs × 10 seeds = **420 jobs** | `results_v3_core.jsonl` |
| 2 | Savitzky–Golay preprocessing (CPU, AUDIT D7) | `scenes_r50_sg.pt` |
| 3 | D7 sensitivity: 3 protocols × 5 configs × 5 seeds = **75 jobs** | `results_v3_sg.jsonl` |
| 4 | `aggregate_v3.py` → tables | `RESULTS_V3.md` |

Stage 0 is a hard gate: it refuses to spend a day of GPU time if equivariance,
node masking or split disjointness is broken. All 12 checks passed, including
**`F_canon` equivariant to 1.4e-5** while `F_full` is not (error 1.37), and
**100% of `random`-protocol validation frames also appear in training** — the
leakage, measured.

## New in v3, relative to v2

- **`F_canon`** — a genuinely SE(2)-equivariant cell (canonicalisation into the
  ego-velocity frame). This is the honest answer to AUDIT D4, and it is
  *simpler* than the fake Clifford block, not more complex. `F_canon` vs
  `LOO_clifford` isolates canonicalisation; `F_full` vs `LOO_clifford` isolates
  the Clifford block. Limitation, documented and measured: vehicles below
  0.5 m/s have no intrinsic frame and fall back to the highway axis — 2.15% of
  targets.
- **`BL_lstm` / `BL_lstm_K6`** — same encoder and decoder, interaction graph
  removed entirely (AUDIT D5). Separates "the model works" from "the graph
  works".
- **Per-job fault isolation** — an OOM retries at half budget twice, then
  records `failed` and continues. One bad job can no longer destroy the queue,
  which is what killed shard 2 in v2.
- **JSONL output, fsync'd per job**, tolerant of a torn final line.

## Still open after v3

- **One of six NGSIM segments.** US-101 0805–0820 / 0820–0835 and I-80 ×3 are
  not on disk. Ingesting them is a separate job and needs the raw files.
- **No standard 5 Hz single-target protocol** (AUDIT D5) — the literature
  baseline table remains non-comparable until that exists or the baselines are
  re-run in-pipeline. `BL_lstm` is a start, not a substitute.
- **No second dataset** (highD) for generalisation.

---

# v2 Runbook (historical — that run is dead)

Status as of 2026-08-12. Superseded by v3 above.

---

## 1. Current state: the run is DEAD

All three shards crashed. There are **zero** `train_v2.py` processes alive; the GPU
is idle (1% util, ~1 GB used — that residue is desktop apps, not us).

**Cause: `torch.OutOfMemoryError` in the LSTM forward pass** (`train_v2.py:193`,
`self.lstm(x)`), on all three shards.

The error text is the important part:

```
CUDA out of memory. Tried to allocate 2.30 GiB.
GPU 0 has a total capacity of 23.99 GiB of which 17.90 GiB is free.
6.72 GiB allowed;
Of the allocated memory 188.13 MiB is allocated by PyTorch,
and 4.58 GiB is reserved by PyTorch but unallocated.
```

The GPU had **17.9 GiB free** and we still OOM'd. Two reasons, both mine:

1. **`--memfrac 0.28` was the binding constraint.** I passed it in
   `run_experiment.ps1` so three shards could share the card. It calls
   `torch.cuda.set_per_process_memory_fraction(0.28)` → `6.72 GiB allowed`, which
   is the number in the error. The card was nowhere near full; my artificial cap
   was. This is a self-inflicted failure, not a hardware limit.
2. **Allocator fragmentation.** `4.58 GiB reserved but unallocated` against only
   `188 MiB actually allocated` — the caching allocator was holding fragmented
   reserved blocks it could not satisfy a 2.3 GiB contiguous request from.
   `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` was never set.

## 2. What survived

Results are checkpointed to JSON after **every** job (`train_v2.py:503`), so
completed work was not lost:

| shard | entries in `results_v2_shard*.json` |
|-------|-------------------------------------|
| 0     | 8                                   |
| 1     | 32                                  |
| 2     | 0 (died before finishing job 1)     |

Those entries include CV/CA baseline rows, so the count is not the same as the
number of trained models. **Do not delete these files** — the resume logic in
§4 depends on them.

## 3. Timing was never the problem

I spent the last session worried the matrix wouldn't fit in the 10 h window. From
an actual completion line:

```
[done 6/110] random E5_multimodal seed=42 ... ep=15/27 (120.6s)
```

**~120 s per job**, with early stopping typically firing around epoch 15–27 of 80.
110 jobs/shard × 2 min ≈ **3.7 h**. Comfortably inside budget. The earlier "no job
done after 10 minutes" reading was me looking at the wrong processes (see §5), not
a throughput problem. The 8.5 h wall-clock cap I added is harmless but was solving
a problem that did not exist.

**The real risk was never speed — it was that a single OOM kills 100+ queued jobs.**

## 4. The structural defect to fix before relaunching

`train_v2.py` has **no per-job exception handling**. The job loop calls `run(...)`
bare, so one OOM propagates out of the loop and takes down the entire shard —
every remaining job in that shard dies with it. That is why shard 2 produced
nothing at all: it OOM'd on its first job.

This is the single most important fix. Everything else is tuning.

## 5. Environment facts worth remembering

- **Torch**: `2.11.0+cu128`, torchvision `0.26.0+cu128`, Python 3.12.10.
  `torch.cuda.is_available()` → `True`, device `NVIDIA RTX 4500 Ada Generation`
  (24 GiB).
- **The venv `python.exe` is a launcher stub.** `.venv` is a uv venv
  (`uv = 0.12.1` in `pyvenv.cfg`). Its `Scripts\python.exe` immediately re-execs
  `C:\Users\Vinay\AppData\Local\Programs\Python\Python312\python.exe`. In process
  listings the stub shows **4 MB working set and 0 s CPU** while the real worker
  (base-interpreter path, ~2.5 GB) does the work. I misread this once as "the
  training is hung." When checking liveness, filter on the **command line**
  containing `train_v2.py`, never on the venv path.
- **The earlier DLL failure**: torch could not load its native libs on the
  original interpreter (MSVC-runtime dependent load failure). It was resolved by
  building a **clean uv venv and installing the CUDA `cu128` wheels** into it,
  rather than by patching DLLs in place. No DLLs were hand-copied into
  `torch/lib`; the Intel OpenMP runtime (`libiomp5md.dll`) ships inside the wheel.
  The base Python 3.12 `site-packages` has no torch at all, so `.venv` is the only
  working interpreter. *Caveat: my context from that session was compacted — the
  install outcome above is verified from disk, but I cannot reproduce the exact
  original error string from memory and have not invented one.*
- A separate earlier obstacle was **Windows Smart App Control** blocking the
  PyG/pandas installers.

## 6. Science caveats still open (unchanged)

- **D4 is NOT fixed.** The "Clifford" block is still a gated MLP with no
  equivariance property. It was left as-is deliberately so the leakage comparison
  stays like-for-like against the published cells. It must be made genuinely
  SE(2)-equivariant or renamed before submission.
- This is still **one of six NGSIM segments** (`trajectories-0750am-0805am.txt`).
  Ingesting the rest is a separate job.
- The v2 run fixes the *protocol* defects (D1, D2, D3, D5, D8), which is what
  makes the leakage finding publishable.

---

# NEXT PLAN — relaunch so the full matrix completes without errors

Ordered. Steps 1–4 are code changes to `train_v2.py`; step 5 is the launcher.

### Step 1 — Make a single job failure non-fatal (highest priority)

Wrap the `run(...)` call in the job loop in `try/except`:

- Catch `torch.OutOfMemoryError` specifically: call `torch.cuda.empty_cache()`,
  then **retry the same job once at half batch size**.
- If the retry also fails, append a `dict(cfg=..., failed='oom')` record, log it
  loudly, and **`continue` to the next job**.
- Catch broad `Exception` the same way (record + continue) so a bug in one config
  cannot destroy the queue.
- Print a `[FAIL]` line per failure and a failure tally in the `SHARD DONE` line,
  so a shard that "finished" with holes cannot be mistaken for a clean run.

### Step 2 — Remove the artificial memory cap

- Delete `--memfrac 0.28` from `run_experiment.ps1`. It caused the crash.
- Either drop the flag entirely or set it to `0.9`. With ≤2 concurrent shards on
  a 24 GiB card there is no reason to cap at all.

### Step 3 — Defragment the allocator

- Set `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` in the environment of
  each shard (set it in `run_experiment.ps1` before `Start-Process`, so it is
  inherited). This directly addresses the "reserved but unallocated" pattern.
- Add `torch.cuda.empty_cache()` between jobs, after the model is freed.

### Step 4 — Add resume-from-checkpoint

- On startup, if `--out` exists, load it and build a set of completed
  `(protocol, seed, name)` keys; skip those jobs.
- This makes relaunching **idempotent** and preserves the 8 + 32 entries already
  banked. It also means any future crash costs only the in-flight job.
- Keep the existing seed-outermost / protocol-innermost ordering — that property
  (every completed seed = a full balanced 3-protocol × 11-config matrix) is
  correct and worth keeping.

### Step 5 — Relaunch with lower concurrency

- Drop from **3 shards to 2**. At ~120 s/job, 2 shards × 165 jobs ≈ 5.5 h — still
  inside the window, with far more headroom per process. Three-way contention on
  one card is what pushed us into the fragmentation regime.
- Cap the eval `DataLoader` batch size (the kinematic-baseline loader is
  hardcoded to 256 at `train_v2.py:485`); a 2–3 GiB single LSTM allocation is the
  spike that triggered the OOM.

### Step 6 — Verify before walking away

Do not trust "it launched." Confirm all three:

1. `logs/shard*.err` are **0 bytes** after ~10 minutes.
2. At least one `[done ...]` line per shard.
3. Live worker count via **command-line match**, not venv path:
   ```powershell
   Get-CimInstance Win32_Process -Filter "Name='python.exe'" |
     Where-Object { $_.CommandLine -like '*train_v2.py*' } |
     Measure-Object | Select-Object -ExpandProperty Count
   ```

### Then

```
e:\GNN-Car\.venv\Scripts\python.exe e:\GNN-Car\aggregate_v2.py
```

Writes `RESULTS_V2.md`: protocol comparison, leakage penalty with Welch tests and
bootstrap CIs, per-protocol ablation rankings with Kendall τ, and the baseline
table. It tolerates partial input, so it can be run against whatever has landed.
