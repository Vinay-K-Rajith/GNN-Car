# Night 2: close the two holes that would sink peer review.
#
#   HOLE 1  The ablation ladder mixes K=1 and K=6 cells but ranks them on
#           minADE_K, an oracle over K modes.  That is a metric artifact, not a
#           result: on most-probable RMSE the "multimodality is essential"
#           conclusion reverses sign.  Stage 1 re-runs the K=1 rungs at K=6 so
#           every architectural comparison holds K fixed.
#
#   HOLE 2  Everything so far is ONE 15-minute segment (US-101 07:50-08:05).
#           A leakage penalty measured on a single quarter hour is an anecdote.
#           Stages 2-5 fetch the full NGSIM release, cut it back into its six
#           original segments, and replicate the three-protocol comparison on
#           the five that have never been run.
#
# Ordering is deliberate.  Stage 1 needs no download, so the GPU starts working
# immediately and stays busy while the (slow, server-side-generated) CSV
# streams in.  Nothing downstream of the download can strand the card.
#
# Serial throughout, one process on the GPU, node-budget batching -- the same
# arrangement that ran 495 jobs last night with zero OOM.  Peak VRAM is a
# function of the node budget alone (574 KB/node measured), so it is invariant
# to how dense the new segments turn out to be: I-80 is heavier traffic than
# US-101, which changes how many scenes go in a batch, not how much memory a
# batch takes.
#
# Every stage writes a .done marker and every trainer resumes from its JSONL,
# so re-running this script after any interruption picks up where it stopped.
$ErrorActionPreference = 'Continue'
$root = 'e:\GNN-Car'
$py   = "$root\.venv\Scripts\python.exe"
$logs = "$root\logs"
$segs = "$root\segments"
$csv  = "$root\ngsim_all_raw.csv"
$URL  = 'https://data.transportation.gov/api/views/8ect-6jqj/rows.csv?accessType=DOWNLOAD'
New-Item -ItemType Directory -Force -Path $logs, $segs | Out-Null

$BUDGET = '6144'
$SEEDS10 = @('42','43','44','45','46','47','48','49','50','51')
$SEEDS3  = @('42','43','44')

function Write-Stamp($msg) {
    $line = "[{0}] {1}" -f (Get-Date -Format 'yyyy-MM-dd HH:mm:ss'), $msg
    Write-Host $line
    Add-Content -Path "$logs\scheduler2.log" -Value $line -Encoding utf8
}

# Success is a sentinel string in the stage's own stdout, never the exit code:
# torch's CUDA teardown on this machine faults asynchronously with 0xC0000409
# AFTER the work is done and the result printed.  Last night both training
# stages exited -1073740791 having completed every job correctly.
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

Write-Stamp '================ night 2 scheduler starting ================'

# No download stage: the raw .txt release is already on disk under ngsim_raw\,
# fetched from the PPUU mirror in 25 s after the government bulk export proved
# unusable (see the Stage 2/3 note below).  Nothing here touches the network.

# --- Stage 1: K-matched ladder ------------------------------------------------
# B0/E1/E4 at K=6.  E2 and E3 at K=6 are already in the catalogue as
# LOO_clifford and F_full respectively, so they are not re-run.
$a1 = @("$root\train_v3.py", '--data', "$root\scenes_r50.pt",
        '--epochs', '80', '--node-budget', $BUDGET, '--seeds')
$a1 += $SEEDS10
$a1 += @('--protocols', 'random,temporal,agent',
         '--configs', 'B0_baseline_K6,E1_attn_K6,E4_integrate_K6',
         '--tag', 'raw', '--out', "$root\results_v3_core.jsonl")
Invoke-Stage 'n2_stage1_kmatched' 'K-matched ladder: 3 configs x 3 protocols x 10 seeds' `
    $a1 'n2_stage1_kmatched.log' '[v3] STAGE DONE' | Out-Null

# --- Stage 2/3 superseded: segments come from the original .txt release -------
# The data.transportation.gov bulk export was abandoned after measuring it at
# 0.0076 MB/s -- and worse, that endpoint does not support byte ranges, so
# curl's -C - could not resume: every retry restarted from zero and the whole of
# stage 1's runtime bought 80 MB of a 1.5 GB file.
#
# The PPUU mirror (bit.ly/PPUU-data -> Google Drive) serves the ORIGINAL NGSIM
# per-period .txt files at 13 MB/s: the complete 332 MB archive transferred in
# 25 s.  Those files are what the per-segment release always was, so the
# combined CSV, the period-key inference and split_segments.py are all
# unnecessary -- the new segments now enter through exactly the same code path
# as the segment already published, with no reformatting step to get wrong.
#
# Provenance is verified rather than assumed: the archive's US-101 07:50 file is
# byte-identical (MD5 E4D3B392...) to the file the published results were
# trained on, which proves the mirror carries authentic release data.
$RAW = "$root\ngsim_raw\xy-trajectories"
$SEGMENTS = @(
    @{ name = 'us101_0750'; file = "$RAW\us101\trajectories-0750am-0805am.txt"; blob = "$root\scenes_r50.pt" },
    @{ name = 'us101_0805'; file = "$RAW\us101\trajectories-0805am-0820am.txt"; blob = "$root\scenes_us101_0805.pt" },
    @{ name = 'us101_0820'; file = "$RAW\us101\trajectories-0820am-0835am.txt"; blob = "$root\scenes_us101_0820.pt" },
    @{ name = 'i80_0400';   file = "$RAW\i80\trajectories-0400-0415.txt";       blob = "$root\scenes_i80_0400.pt" },
    @{ name = 'i80_0500';   file = "$RAW\i80\trajectories-0500-0515.txt";       blob = "$root\scenes_i80_0500.pt" },
    @{ name = 'i80_0515';   file = "$RAW\i80\trajectories-0515-0530.txt";       blob = "$root\scenes_i80_0515.pt" }
)

if ($true) {

    # --- Stage 4: preprocess each segment separately --------------------------
    # Separately, never pooled: Vehicle_ID and Frame_ID are unique only within a
    # segment, so a pooled corpus would fuse distinct vehicles sharing an ID and
    # place unrelated vehicles in the same frame.  us101_0750 reuses the corpus
    # the published results were built from rather than rebuilding it.
    $built = @()
    foreach ($seg in $SEGMENTS) {
        $name, $file, $out = $seg.name, $seg.file, $seg.blob
        if (Test-Path $out) {
            Write-Stamp "SKIP  preprocess $name - corpus already built"
            $built += ,@($name, $out); continue
        }
        if (-not (Test-Path $file)) {
            Write-Stamp "ERROR preprocess $name - source missing: $file"; continue
        }
        $ok = Invoke-Stage "n2_stage4_prep_$name" "preprocess segment $name" `
            @("$root\preprocess_v3.py", '--data', $file,
              '--out', $out, '--radius', '50', '--kin', 'raw') `
            "n2_stage4_prep_$name.log" '[build] saved ->'
        if ($ok) { $built += ,@($name, $out) }
    }
    Write-Stamp "segments available for training: $($built.Count) of $($SEGMENTS.Count)"

    # --- Stage 5: replicate the leakage penalty on every segment --------------
    # Four configs carry the paper's claims: F_full (headline), BL_lstm (largest
    # penalty and the no-graph reference), LOO_clifford (best non-canonical) and
    # F_canon (the equivariance-under-shift result).  Three seeds per cell across
    # six segments gives eighteen independent replications of the penalty over
    # two distinct sites, which is what answers "is this one quarter hour?".
    # us101_0750 is re-run at three seeds like the rest so the cross-segment
    # table is one consistent protocol rather than five cells plus a footnote.
    foreach ($pair in $built) {
        $name, $blob = $pair[0], $pair[1]
        $a5 = @("$root\train_v3.py", '--data', $blob,
                '--epochs', '80', '--node-budget', $BUDGET, '--seeds')
        $a5 += $SEEDS3
        $a5 += @('--protocols', 'random,temporal,agent',
                 '--configs', 'F_full,F_canon,LOO_clifford,BL_lstm',
                 '--tag', "seg_$name", '--out', "$root\results_v3_seg_$name.jsonl")
        Invoke-Stage "n2_stage5_train_$name" "leakage matrix on segment $name" `
            $a5 "n2_stage5_train_$name.log" '[v3] STAGE DONE' | Out-Null
    }
}

# --- Stage 6: tables ----------------------------------------------------------
# Deliberately not gated on a .done marker: it is cheap, and it should re-run
# over whatever exists every time the scheduler is relaunched.
Remove-Item "$logs\n2_stage6_aggregate.done" -ErrorAction SilentlyContinue
Invoke-Stage 'n2_stage6_aggregate' 'aggregate into RESULTS_V3.md' `
    @("$root\aggregate_v3.py") 'n2_stage6_aggregate.log' '-> written to' | Out-Null

Write-Stamp '================ night 2 scheduler finished ================'
