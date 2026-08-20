# Night 3 / weekend queue.  Closes the holes HANDOFF sec.6 lists as fatal at
# review, in descending order of how badly a reviewer would want them.
#
#   sec.6.1  THE MECHANISM.  We observe that the temporal protocol costs 14-39%
#            and the agent protocol costs nothing, and we infer temporal
#            distribution shift.  Stages A/B demonstrate it instead of inferring
#            it, by the Luca et al. (2023) overlap-stratification method: every
#            test target is binned by its distance to the nearest training
#            example, and by how close in time the same vehicle appears in
#            training, and the protocol gap is recomputed inside each bin.
#            Both outcomes are publishable, which is why it is stage A.
#   sec.6.2  NOTHING WAS EVER SAVED.  train_v3.py deleted every model.  Stage A
#            is the first run that writes checkpoints and predictions, which is
#            what unblocks 6.1, 6.5 and the transfer matrix.
#   sec.6.5  ARE THE SIX MODES SIX FUTURES?  Stage C answers it from the dumps.
#   sec.6.6  CROSS-SEGMENT TRANSFER, the strongest generalisation result
#            available and never run (stages D1/D2); SG kinematics on all six
#            segments instead of one (stage E); and n=3 -> n=5 seeds on the
#            cross-segment matrix (stage F).
#
# Ordering is by value-per-GPU-hour, so that if the weekend is cut short the
# things that were cut are the things that mattered least.  Stage F is last
# because it only sharpens error bars on a result stage 5 of night 2 already
# establishes.
#
# Everything is resumable.  Stages carry .done markers; trainers skip
# (protocol, seed, name) keys already in their JSONL; transfer_v3 skips
# (source, target, protocol, seed, name) keys already in its JSONL.  Re-running
# this script after any interruption is the correct recovery procedure.
$ErrorActionPreference = 'Continue'
$root = 'e:\GNN-Car'
$py   = "$root\.venv\Scripts\python.exe"
$logs = "$root\logs"
$art  = "$root\artefacts"
# aggregate_v3.py and make_figures.py glob results_v3_*.jsonl relative to the
# working directory and write figures/ there, so the scheduler must not inherit
# whatever directory it happened to be launched from.
Set-Location $root
New-Item -ItemType Directory -Force -Path $logs, "$art\main", "$art\transfer" | Out-Null

$BUDGET  = '6144'
$SEEDS3  = @('42','43','44')
$SEEDS5  = @('42','43','44','45','46')
$EXTRA2  = @('45','46')          # stage F: the two seeds night 2 did not run

function Write-Stamp($msg) {
    $line = "[{0}] {1}" -f (Get-Date -Format 'yyyy-MM-dd HH:mm:ss'), $msg
    Write-Host $line
    Add-Content -Path "$logs\scheduler3.log" -Value $line -Encoding utf8
}

# Success is a sentinel string, never the exit code: torch's CUDA teardown on
# this machine faults asynchronously with 0xC0000409 AFTER the work is done and
# the results are fsync'd (RUNBOOK / HANDOFF sec.5.2).
function Invoke-Stage {
    param([string]$id, [string]$desc, [string[]]$argv,
          [string]$logName, [string]$sentinel)
    $marker = "$logs\$id.done"
    if (Test-Path $marker) { Write-Stamp "SKIP  $id ($desc) - already complete"; return $true }
    Write-Stamp "START $id : $desc"
    $t0 = Get-Date
    & $py $argv 2>> "$logs\$logName.err" |
        Out-File -FilePath "$logs\$logName" -Append -Encoding utf8
    $code = $LASTEXITCODE
    $mins = [math]::Round(((Get-Date) - $t0).TotalMinutes, 1)
    $hit = $false
    if (Test-Path "$logs\$logName") {
        $hit = Select-String -Path "$logs\$logName" -Pattern $sentinel -SimpleMatch -Quiet
    }
    if ($hit) {
        Set-Content -Path $marker -Value (Get-Date -Format o) -Encoding utf8
        Write-Stamp "OK    $id in $mins min (sentinel found; exit=$code ignored)"
        return $true
    }
    Write-Stamp "ERROR $id after $mins min - sentinel '$sentinel' never printed, exit=$code"
    return $false
}

# --- gate: the GPU is serial, and train_v3 aborts below 12 GiB free ----------
# Night 2's stage 5 may still be running when this is launched.  Do not race it:
# a second trainer would abort every one of its stages with exit 2 and mark them
# ERROR, which looks exactly like a real failure in the log.  The interpreter
# path is useless for liveness because the venv python.exe is a uv launcher stub
# that re-execs (HANDOFF sec.5.3) -- match the command line instead.
function Wait-ForGpu {
    param([int]$timeoutMin = 1200)
    $t0 = Get-Date
    while ($true) {
        $busy = @(Get-CimInstance Win32_Process -Filter "Name like '%python%'" |
                  Where-Object { $_.CommandLine -match 'train_v3\.py|transfer_v3\.py' } |
                  Where-Object { $_.ProcessId -ne $PID })
        if ($busy.Count -eq 0) {
            # run_night3 is matched too, minus this process: the scheduled task
            # may fire a second copy of this very script, and two schedulers on
            # one card is the failure mode this gate exists to prevent.
            #
            # But two copies both matching each other would wait for each other
            # for ever, so the tie is broken by start time: an OLDER sibling wins
            # and this instance exits; a YOUNGER sibling is ignored because it
            # will exit on its own. Deterministic, no lock file, and it makes a
            # 15-minute self-healing trigger safe -- the surviving instance is
            # always the one that has been waiting longest.
            $sched = @(Get-CimInstance Win32_Process -Filter "Name like '%powershell%'" |
                       Where-Object { $_.CommandLine -match 'run_night2\.ps1|run_night3\.ps1' } |
                       Where-Object { $_.ProcessId -ne $PID })
            $mine = (Get-CimInstance Win32_Process -Filter "ProcessId = $PID").CreationDate
            $elder = @($sched | Where-Object {
                $_.CommandLine -match 'run_night3\.ps1' -and $_.CreationDate -lt $mine })
            if ($elder.Count -gt 0) {
                Write-Stamp ("YIELD an older night-3 scheduler is already waiting " +
                             "(pid $($elder[0].ProcessId)) - this instance exits")
                return $false
            }
            if ($sched.Count -eq 0) { return $true }
            Write-Stamp "WAIT  another scheduler still active (pid $($sched[0].ProcessId))"
        } else {
            Write-Stamp "WAIT  GPU busy: $($busy.Count) trainer process(es), pid $($busy[0].ProcessId)"
        }
        if (((Get-Date) - $t0).TotalMinutes -gt $timeoutMin) {
            Write-Stamp "ERROR gave up waiting for the GPU after $timeoutMin min"
            return $false
        }
        Start-Sleep -Seconds 120
    }
}

Write-Stamp '================ night 3 scheduler starting ================'
if (-not (Wait-ForGpu)) {
    # Either an older sibling owns the run (normal, benign -- the 15-minute
    # trigger fires this script repeatedly on purpose) or the GPU never freed.
    Write-Stamp 'EXIT  not proceeding (yielded to an older scheduler, or timed out)'
    exit 0
}
Write-Stamp 'GPU is free'

# --- night 2 completion pass --------------------------------------------------
# Idempotent: every completed stage is skipped by its .done marker.  Running it
# here means a night-2 stage that died leaves a hole for minutes, not for the
# weekend, and that night 3 never builds tables on a half-finished matrix.
Write-Stamp 'resuming run_night2.ps1 to completion (no-op if it already finished)'
& powershell -ExecutionPolicy Bypass -NonInteractive -File "$root\run_night2.ps1"
Write-Stamp 'night 2 complete'

# --- pre-flight: the correctness gate, re-run because train_v3.py changed ------
# build_datasets() gained a norm= path and per-node provenance fields, and run()
# gained artefact saving.  None of it should touch a number.  This proves it
# rather than asserting it, and it is 12 checks for one minute of GPU.
Remove-Item "$logs\n3_stage0_verify.done" -ErrorAction SilentlyContinue
$okGate = Invoke-Stage 'n3_stage0_verify' 'correctness gate after the train_v3.py changes' `
    @("$root\verify_model.py", '--data', "$root\scenes_r50.pt") `
    'n3_stage0_verify.log' '[verify] gate OPEN'
if (-not $okGate) {
    Write-Stamp 'ABORT - the correctness gate did not open. Nothing below is trustworthy.'
    exit 1
}

# --- Stage A: the flagship segment, WITH artefacts ---------------------------
# 5 configs x 3 protocols x 5 seeds on us101_0750.  Config choice is driven by
# what the mechanism analysis needs: F_full (headline), BL_lstm (largest leakage
# penalty, +39%, and the no-graph reference), B0_baseline (the K=1 rung with the
# +21.7% penalty), B0_baseline_K6 (its K-matched twin, which beats F_full -- the
# sec.4.2 result), F_canon (the equivariance-under-shift result).
# ~42 MB of predictions per job x 75 = ~3.2 GB.
$aA = @("$root\train_v3.py", '--data', "$root\scenes_r50.pt",
        '--epochs', '80', '--node-budget', $BUDGET, '--seeds')
$aA += $SEEDS5
$aA += @('--protocols', 'random,temporal,agent',
         '--configs', 'F_full,F_canon,B0_baseline,B0_baseline_K6,BL_lstm',
         '--tag', 'ckpt_seg_us101_0750', '--out', "$root\results_v3_ckpt.jsonl",
         '--save-dir', "$art\main", '--save-ckpt', '--save-preds')
Invoke-Stage 'n3_stageA_artefacts' 'us101_0750 with checkpoints + prediction dumps' `
    $aA 'n3_stageA_artefacts.log' '[v3] STAGE DONE' | Out-Null

# --- Stage B: the mechanism (sec.6.1) ----------------------------------------
Remove-Item "$logs\n3_stageB_overlap.done" -ErrorAction SilentlyContinue
Invoke-Stage 'n3_stageB_overlap' 'overlap stratification (Luca et al. method)' `
    @("$root\overlap_analysis.py", '--pred-dir', "$art\main",
      '--data', "$root\scenes_r50.pt", '--out', "$root\overlap_analysis.json",
      '--md', "$root\OVERLAP_ANALYSIS.md") `
    'n3_stageB_overlap.log' '[overlap] STAGE DONE' | Out-Null

# --- Stage C: mode diversity + calibration (sec.6.5) -------------------------
Remove-Item "$logs\n3_stageC_modes.done" -ErrorAction SilentlyContinue
Invoke-Stage 'n3_stageC_modes' 'mode diversity, calibration, miss rate' `
    @("$root\modes_analysis.py", '--pred-dir', "$art\main",
      '--out', "$root\modes_analysis.json", '--md', "$root\MODES_ANALYSIS.md") `
    'n3_stageC_modes.log' '[modes] STAGE DONE' | Out-Null

# --- Stage D1: source models for the transfer matrix -------------------------
# Four sources spanning both sites and both within-site period pairs, so the
# transfer table can separate "different quarter hour" from "different freeway".
# Checkpoints only -- transfer needs weights and scalers, not predictions, and
# omitting the dumps saves ~12 GB.
#
# ONE JSONL PER SOURCE, AND THIS IS NOT COSMETIC.  train_v3.load_done() keys the
# resume set on (protocol, seed, name) and DELIBERATELY IGNORES THE TAG
# (train_v3.py:703).  Pointing all four sources at one results file would
# therefore make source #1 record (random, 42, F_full), and sources #2-#4 would
# see that key as already done and skip every job -- producing no checkpoints,
# no error, and an empty transfer matrix that looks like a successful run.
# Night 2 avoids the same trap by giving each segment its own JSONL; so does
# this.  us101_0750 is trained again here rather than reusing stage A's
# checkpoints: 18 jobs is ~50 min out of an ~18 h queue, and it removes a
# dependency on stage A having succeeded.
$SOURCES = @(
    @{ name = 'us101_0750'; blob = "$root\scenes_r50.pt" },
    @{ name = 'us101_0805'; blob = "$root\scenes_us101_0805.pt" },
    @{ name = 'i80_0400';   blob = "$root\scenes_i80_0400.pt" },
    @{ name = 'i80_0500';   blob = "$root\scenes_i80_0500.pt" }
)
foreach ($s in $SOURCES) {
    if (-not (Test-Path $s.blob)) { Write-Stamp "SKIP  source $($s.name) - corpus missing"; continue }
    $aD = @("$root\train_v3.py", '--data', $s.blob,
            '--epochs', '80', '--node-budget', $BUDGET, '--seeds')
    $aD += $SEEDS3
    $aD += @('--protocols', 'random,temporal,agent',
             '--configs', 'F_full,BL_lstm',
             '--tag', "ckpt_seg_$($s.name)",
             '--out', "$root\results_v3_ckptsrc_$($s.name).jsonl",
             '--save-dir', "$art\transfer", '--save-ckpt')
    Invoke-Stage "n3_stageD1_src_$($s.name)" "transfer source models: $($s.name)" `
        $aD "n3_stageD1_src_$($s.name).log" '[v3] STAGE DONE' | Out-Null
}

# --- Stage D2: evaluate every source on every segment ------------------------
# Including source == target, which is the control: it must reproduce the
# in-domain JSONL row exactly, and if it does not then the scaler transport is
# wrong and the whole table is wrong with it.
$TARGETS = @(
    "us101_0750=$root\scenes_r50.pt",
    "us101_0805=$root\scenes_us101_0805.pt",
    "us101_0820=$root\scenes_us101_0820.pt",
    "i80_0400=$root\scenes_i80_0400.pt",
    "i80_0500=$root\scenes_i80_0500.pt",
    "i80_0515=$root\scenes_i80_0515.pt"
) | Where-Object { Test-Path ($_ -split '=', 2)[1] }
Remove-Item "$logs\n3_stageD2_transfer.done" -ErrorAction SilentlyContinue
Invoke-Stage 'n3_stageD2_transfer' 'cross-segment transfer matrix' `
    @("$root\transfer_v3.py", '--ckpt-dir', "$art\transfer",
      '--targets', ($TARGETS -join ','), '--node-budget', $BUDGET,
      '--out', "$root\results_v3_transfer.jsonl") `
    'n3_stageD2_transfer.log' '[transfer] STAGE DONE' | Out-Null

# --- Stage E: SG kinematics on the five segments that never had it -----------
# The D7 sensitivity analysis currently rests on one quarter hour, which makes
# it exactly as anecdotal as the headline was before night 2.  us101_0750 is
# already done at 5 configs x 5 seeds from night 1 and is not repeated.
$SGSEG = @(
    @{ name = 'us101_0805'; src = "$root\ngsim_raw\xy-trajectories\us101\trajectories-0805am-0820am.txt"; blob = "$root\scenes_us101_0805_sg.pt" },
    @{ name = 'us101_0820'; src = "$root\ngsim_raw\xy-trajectories\us101\trajectories-0820am-0835am.txt"; blob = "$root\scenes_us101_0820_sg.pt" },
    @{ name = 'i80_0400';   src = "$root\ngsim_raw\xy-trajectories\i80\trajectories-0400-0415.txt";       blob = "$root\scenes_i80_0400_sg.pt" },
    @{ name = 'i80_0500';   src = "$root\ngsim_raw\xy-trajectories\i80\trajectories-0500-0515.txt";       blob = "$root\scenes_i80_0500_sg.pt" },
    @{ name = 'i80_0515';   src = "$root\ngsim_raw\xy-trajectories\i80\trajectories-0515-0530.txt";       blob = "$root\scenes_i80_0515_sg.pt" }
)
foreach ($s in $SGSEG) {
    if (-not (Test-Path $s.src)) { Write-Stamp "ERROR sg prep $($s.name) - source missing: $($s.src)"; continue }
    if (-not (Test-Path $s.blob)) {
        Invoke-Stage "n3_stageE_prep_$($s.name)" "Savitzky-Golay corpus: $($s.name)" `
            @("$root\preprocess_v3.py", '--data', $s.src, '--out', $s.blob,
              '--radius', '50', '--kin', 'sg') `
            "n3_stageE_prep_$($s.name).log" '[build] saved ->' | Out-Null
    }
    if (-not (Test-Path $s.blob)) { continue }
    $aE = @("$root\train_v3.py", '--data', $s.blob,
            '--epochs', '80', '--node-budget', $BUDGET, '--seeds')
    $aE += $SEEDS3
    $aE += @('--protocols', 'random,temporal,agent',
             '--configs', 'F_full,BL_lstm',
             '--tag', 'sg', '--out', "$root\results_v3_sg_$($s.name).jsonl")
    Invoke-Stage "n3_stageE_train_$($s.name)" "SG leakage matrix: $($s.name)" `
        $aE "n3_stageE_train_$($s.name).log" '[v3] STAGE DONE' | Out-Null
}

# --- Stage F: seeds 45,46 on the cross-segment matrix ------------------------
# Lowest value per GPU-hour and therefore last: night 2 already establishes the
# direction at n=3; this only tightens the effect sizes to n=5.  Writes into the
# same per-segment JSONLs, whose resume logic makes this purely additive.
$SEGS = @(
    @{ name = 'us101_0750'; blob = "$root\scenes_r50.pt" },
    @{ name = 'us101_0805'; blob = "$root\scenes_us101_0805.pt" },
    @{ name = 'us101_0820'; blob = "$root\scenes_us101_0820.pt" },
    @{ name = 'i80_0400';   blob = "$root\scenes_i80_0400.pt" },
    @{ name = 'i80_0500';   blob = "$root\scenes_i80_0500.pt" },
    @{ name = 'i80_0515';   blob = "$root\scenes_i80_0515.pt" }
)
foreach ($s in $SEGS) {
    if (-not (Test-Path $s.blob)) { continue }
    $aF = @("$root\train_v3.py", '--data', $s.blob,
            '--epochs', '80', '--node-budget', $BUDGET, '--seeds')
    $aF += $EXTRA2
    $aF += @('--protocols', 'random,temporal,agent',
             '--configs', 'F_full,F_canon,LOO_clifford,BL_lstm',
             '--tag', "seg_$($s.name)", '--out', "$root\results_v3_seg_$($s.name).jsonl")
    Invoke-Stage "n3_stageF_seeds_$($s.name)" "seeds 45,46 on segment $($s.name)" `
        $aF "n3_stageF_seeds_$($s.name).log" '[v3] STAGE DONE' | Out-Null
}

# --- Stage G: rebuild every table --------------------------------------------
# Never gated on a marker: it is free, and it should re-run over whatever exists
# each time the scheduler is relaunched.
Remove-Item "$logs\n3_stageG_aggregate.done" -ErrorAction SilentlyContinue
Invoke-Stage 'n3_stageG_aggregate' 'aggregate into RESULTS_V3.md' `
    @("$root\aggregate_v3.py") 'n3_stageG_aggregate.log' '-> written to' | Out-Null

Remove-Item "$logs\n3_stageG_figures.done" -ErrorAction SilentlyContinue
Invoke-Stage 'n3_stageG_figures' 'regenerate figures' `
    @("$root\make_figures.py") 'n3_stageG_figures.log' 'FIGURES DONE' | Out-Null

Write-Stamp '================ night 3 scheduler finished ================'
