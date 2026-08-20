# Serial experiment scheduler for the leakage-controlled NGSIM benchmark.
#
# ONE process on the GPU at a time, by design.  The v1 launcher ran three
# concurrent shards on one card and capped each at 28% of VRAM; that cap, not
# the hardware, produced the OOM that killed the run (RUNBOOK sec.1).  Serial
# execution costs wall-clock and buys the thing that was actually missing:
# every job gets the whole card, so peak memory is bounded by the node budget
# alone and nothing can be starved by a neighbour.
#
# Each stage writes a .done marker.  Re-running this script skips completed
# stages and, within a stage, train_v3.py skips jobs already in its JSONL --
# so relaunching after any interruption is safe and resumes where it stopped.
$ErrorActionPreference = 'Continue'
$root = 'e:\GNN-Car'
$py   = "$root\.venv\Scripts\python.exe"
$logs = "$root\logs"
New-Item -ItemType Directory -Force -Path $logs | Out-Null

$SEEDS  = @('42','43','44','45','46','47','48','49','50','51')
$SEEDS5 = @('42','43','44','45','46')
$BUDGET = '6144'          # nodes/batch -> 3.3 GiB peak alloc, 5.1 GiB reserved,
                          # measured by probe_mem.py against 22.6 GiB free

function Write-Stamp($msg) {
    $line = "[{0}] {1}" -f (Get-Date -Format 'yyyy-MM-dd HH:mm:ss'), $msg
    Write-Host $line
    Add-Content -Path "$logs\scheduler.log" -Value $line -Encoding utf8
}

# Success is decided by a sentinel line in the stage's own output, NOT by the
# exit code.  Torch's CUDA teardown on this machine faults asynchronously with
# 0xC0000409 (STATUS_STACK_BUFFER_OVERRUN) after the script has finished its
# work and printed its result -- verified repeatedly, including with os._exit(0),
# which the fault survives because it happens on a driver thread as the process
# is reaped.  Trusting that exit code would abort a run that succeeded; ignoring
# exit codes entirely would hide real crashes.  A sentinel each script prints
# only on its success path distinguishes the two.
function Invoke-Stage {
    param([string]$id, [string]$desc, [string[]]$argv,
          [string]$logName, [string]$sentinel)
    $marker = "$logs\$id.done"
    if (Test-Path $marker) { Write-Stamp "SKIP  $id ($desc) - already complete"; return $true }
    Write-Stamp "START $id : $desc"
    $t0 = Get-Date
    # stdout and stderr to separate files: a non-empty .err is the fastest
    # signal that a stage finished dirty, and keeping them apart avoids
    # PowerShell wrapping native stderr lines as ErrorRecords. Out-File rather
    # than '>>' because Windows PowerShell's redirect operator writes UTF-16,
    # which makes the logs painful to tail with anything but PowerShell.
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
    Write-Stamp "ERROR $id after $mins min - sentinel '$sentinel' never printed, exit=$code - see $logs\$logName"
    return $false
}

Write-Stamp '================ scheduler starting ================'
Write-Stamp "node budget = $BUDGET nodes/batch"

# --- Stage 0: correctness gate ------------------------------------------------
# Refuses to spend a day of GPU time on a model whose equivariance claim, node
# masking or split disjointness is broken.
$a0 = @("$root\verify_model.py", '--data', "$root\scenes_r50.pt",
        '--node-budget', $BUDGET)
if (-not (Invoke-Stage 'stage0_verify' 'pre-flight correctness gate' `
          $a0 'stage0_verify.log' '[verify] gate OPEN')) {
    Write-Stamp 'ABORT: gate failed, nothing launched.'
    exit 1
}

# --- Stage 1: core matrix (the paper's headline) ------------------------------
# 3 protocols x 14 configs x 10 seeds = 420 jobs on the published (raw
# finite-difference) kinematics.  Seed-outermost ordering means any stopping
# point leaves a balanced protocol x config matrix.
$a1 = @("$root\train_v3.py", '--data', "$root\scenes_r50.pt",
        '--epochs', '80', '--node-budget', $BUDGET, '--seeds')
$a1 += $SEEDS
$a1 += @('--protocols', 'random,temporal,agent', '--configs', 'all',
         '--tag', 'raw', '--out', "$root\results_v3_core.jsonl")
Invoke-Stage 'stage1_core' 'core matrix: 3 protocols x 14 configs x 10 seeds (raw kinematics)' `
    $a1 'stage1_core.log' '[v3] STAGE DONE' | Out-Null

# --- Stage 2: smoothed-kinematics corpus (CPU only) ---------------------------
# AUDIT D7: NGSIM acceleration from twice-differenced raw position is largely
# tracking noise.  Build the Savitzky-Golay variant so the sensitivity analysis
# in stage 3 can be run.
$a2 = @("$root\preprocess_v3.py", '--data', "$root\trajectories-0750am-0805am.txt",
        '--out', "$root\scenes_r50_sg.pt", '--radius', '50', '--kin', 'sg')
Invoke-Stage 'stage2_preprocess_sg' 'preprocess with Savitzky-Golay differentiation' `
    $a2 'stage2_preprocess_sg.log' '[build] saved ->' | Out-Null

# --- Stage 3: D7 sensitivity --------------------------------------------------
# The same protocols and the informative subset of cells, on smoothed
# kinematics.  If the leakage penalty survives the change of differentiation
# scheme, the headline is robust to the standard NGSIM noise objection.
if (Test-Path "$root\scenes_r50_sg.pt") {
    $a3 = @("$root\train_v3.py", '--data', "$root\scenes_r50_sg.pt",
            '--epochs', '80', '--node-budget', $BUDGET, '--seeds')
    $a3 += $SEEDS5
    $a3 += @('--protocols', 'random,temporal,agent',
             '--configs', 'F_full,F_canon,LOO_clifford,LOO_multimodal,BL_lstm',
             '--tag', 'sg', '--out', "$root\results_v3_sg.jsonl")
    Invoke-Stage 'stage3_sg' 'D7 sensitivity: 3 protocols x 5 configs x 5 seeds (SG kinematics)' `
        $a3 'stage3_sg.log' '[v3] STAGE DONE' | Out-Null
} else {
    Write-Stamp 'SKIP  stage3_sg - scenes_r50_sg.pt was not produced'
}

# --- Stage 4: tables ----------------------------------------------------------
# Tolerates partial input, so it is also the right thing to run mid-flight.
Invoke-Stage 'stage4_aggregate' 'aggregate into RESULTS_V3.md' `
    @("$root\aggregate_v3.py") 'stage4_aggregate.log' '-> written to' | Out-Null

Write-Stamp '================ scheduler finished ================'
