# Progress check for the night-3 / weekend run.  Read-only; safe to run any time.
#   powershell -ExecutionPolicy Bypass -File e:\GNN-Car\watch_night3.ps1
$root = 'e:\GNN-Car'
$logs = "$root\logs"

Write-Host '=== scheduler (night 3) ===' -ForegroundColor Cyan
if (Test-Path "$logs\scheduler3.log") { Get-Content "$logs\scheduler3.log" -Tail 14 }
else { Write-Host 'night 3 has not logged anything yet' -ForegroundColor Yellow }

Write-Host ''
Write-Host '=== scheduler (night 2, must finish first) ===' -ForegroundColor Cyan
if (Test-Path "$logs\scheduler2.log") { Get-Content "$logs\scheduler2.log" -Tail 4 }

Write-Host ''
Write-Host '=== is it alive? ===' -ForegroundColor Cyan
# Match on the COMMAND LINE, never the interpreter path: the venv python.exe is
# a uv launcher stub that re-execs the base interpreter (HANDOFF sec.5.3).
$w = Get-CimInstance Win32_Process -Filter "Name like '%python%'" |
     Where-Object { $_.CommandLine -match 'train_v3\.py|transfer_v3\.py|preprocess_v3\.py|overlap_analysis\.py|modes_analysis\.py' }
if ($w) {
    Write-Host "WORKER RUNNING - $(@($w).Count) process(es)" -ForegroundColor Green
    @($w) | ForEach-Object {
        if ($_.CommandLine -match '--tag\s+(\S+)') { Write-Host ("   tag: {0}" -f $Matches[1]) }
    }
} else { Write-Host 'NO WORKER RUNNING' -ForegroundColor Yellow }

$s3 = Get-CimInstance Win32_Process -Filter "Name like '%powershell%'" |
      Where-Object { $_.CommandLine -match 'run_night3\.ps1' }
if ($s3) { Write-Host "night-3 scheduler alive (pid $(@($s3)[0].ProcessId))" -ForegroundColor Green }
else     { Write-Host 'night-3 scheduler NOT running' -ForegroundColor Yellow }
nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv,noheader

Write-Host ''
Write-Host '=== stages complete ===' -ForegroundColor Cyan
# Expected order; anything missing is either running or was never reached.
$stages = @('n3_stage0_verify','n3_stageA_artefacts','n3_stageB_overlap',
            'n3_stageC_modes','n3_stageD1_src_us101_0750','n3_stageD1_src_us101_0805',
            'n3_stageD1_src_i80_0400','n3_stageD1_src_i80_0500','n3_stageD2_transfer',
            'n3_stageE_train_us101_0805','n3_stageE_train_us101_0820',
            'n3_stageE_train_i80_0400','n3_stageE_train_i80_0500','n3_stageE_train_i80_0515',
            'n3_stageF_seeds_us101_0750','n3_stageF_seeds_us101_0805',
            'n3_stageF_seeds_us101_0820','n3_stageF_seeds_i80_0400',
            'n3_stageF_seeds_i80_0500','n3_stageF_seeds_i80_0515',
            'n3_stageG_aggregate','n3_stageG_figures')
foreach ($s in $stages) {
    if (Test-Path "$logs\$s.done") { Write-Host ("  [x] {0}" -f $s) -ForegroundColor Green }
    else                           { Write-Host ("  [ ] {0}" -f $s) -ForegroundColor DarkGray }
}

Write-Host ''
Write-Host '=== artefacts on disk ===' -ForegroundColor Cyan
foreach ($d in @("$root\artefacts\main", "$root\artefacts\transfer")) {
    if (Test-Path $d) {
        $f = Get-ChildItem $d -File
        $gb = [math]::Round((($f | Measure-Object Length -Sum).Sum) / 1GB, 2)
        Write-Host ("{0,-32} {1,4} files  {2} GB" -f (Split-Path $d -Leaf), @($f).Count, $gb)
    }
}
Get-PSDrive E | ForEach-Object { Write-Host ("free disk: {0} GB" -f [math]::Round($_.Free/1GB,1)) }

Write-Host ''
Write-Host '=== results banked ===' -ForegroundColor Cyan
Get-ChildItem "$root\results_v3_*.jsonl" -ErrorAction SilentlyContinue | ForEach-Object {
    $n = (Get-Content $_.FullName | Measure-Object -Line).Lines
    Write-Host ("{0,-38} {1,5} records" -f $_.Name, $n)
}

Write-Host ''
Write-Host '=== reports generated ===' -ForegroundColor Cyan
foreach ($f in @('RESULTS_V3.md','OVERLAP_ANALYSIS.md','MODES_ANALYSIS.md')) {
    if (Test-Path "$root\$f") {
        Write-Host ("  [x] {0,-22} {1}" -f $f, (Get-Item "$root\$f").LastWriteTime) -ForegroundColor Green
    } else { Write-Host ("  [ ] {0}" -f $f) -ForegroundColor DarkGray }
}

Write-Host ''
Write-Host '=== last completed jobs ===' -ForegroundColor Cyan
Get-ChildItem "$logs\n3_stage*.log" -ErrorAction SilentlyContinue | Sort-Object LastWriteTime |
    Select-Object -Last 3 | ForEach-Object {
        $done = Select-String -Path $_.FullName -Pattern '^\[done' | Select-Object -Last 2
        if ($done) {
            Write-Host "-- $($_.Name)" -ForegroundColor DarkGray
            $done | ForEach-Object { Write-Host $_.Line }
        }
    }

Write-Host ''
Write-Host '=== failures (should be none) ===' -ForegroundColor Cyan
$bad = Get-ChildItem "$logs\n3_stage*.log" -ErrorAction SilentlyContinue |
       ForEach-Object { Select-String -Path $_.FullName -Pattern '^\[FAIL|^\[OOM|FATAL|gate CLOSED' }
$sched = Select-String -Path "$logs\scheduler3.log" -Pattern '^\[.*\] (ERROR|ABORT)' -ErrorAction SilentlyContinue
if ($bad -or $sched) {
    @($bad) + @($sched) | Where-Object { $_ } | ForEach-Object { Write-Host $_.Line -ForegroundColor Red }
} else { Write-Host 'none' -ForegroundColor Green }

Write-Host ''
Write-Host 'If the run is ever stopped (or the machine reboots), relaunch - it resumes:' -ForegroundColor Cyan
Write-Host '    powershell -ExecutionPolicy Bypass -File e:\GNN-Car\run_night3.ps1'
