# Progress check for the night-2 run.  Read-only; safe to run any time.
#   powershell -ExecutionPolicy Bypass -File e:\GNN-Car\watch_night2.ps1
$root = 'e:\GNN-Car'
$logs = "$root\logs"

Write-Host '=== scheduler ===' -ForegroundColor Cyan
if (Test-Path "$logs\scheduler2.log") { Get-Content "$logs\scheduler2.log" -Tail 12 }

Write-Host ''
Write-Host '=== is it alive? ===' -ForegroundColor Cyan
# Match on the COMMAND LINE, never the interpreter path: the venv python.exe is
# a uv launcher stub that re-execs the base interpreter (RUNBOOK sec.5).
$w = Get-CimInstance Win32_Process -Filter "Name='python.exe'" |
     Where-Object { $_.CommandLine -like '*train_v3.py*' -or
                    $_.CommandLine -like '*preprocess_v3.py*' -or
                    $_.CommandLine -like '*split_segments.py*' }
if ($w) { Write-Host "RUNNING - $($w.Count) worker(s)" -ForegroundColor Green }
else    { Write-Host 'NO WORKER RUNNING' -ForegroundColor Yellow }
$c = Get-Process curl -ErrorAction SilentlyContinue
if ($c) { Write-Host 'curl is downloading the NGSIM release' -ForegroundColor Green }
$task = Get-ScheduledTask -TaskName 'GNNCar_v3_matrix' -ErrorAction SilentlyContinue
if ($task) { Write-Host "scheduled task state: $($task.State)" }
nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv,noheader

Write-Host ''
Write-Host '=== NGSIM download ===' -ForegroundColor Cyan
$csv = "$root\ngsim_all_raw.csv"
if (Test-Path $csv) {
    $mb = [math]::Round((Get-Item $csv).Length / 1MB, 1)
    Write-Host ("ngsim_all_raw.csv  {0} MB  (need >800 MB; full file ~1.5 GB)" -f $mb)
} else { Write-Host 'not started yet' }
if (Test-Path "$root\segments\MANIFEST.txt") {
    Write-Host 'segments produced:' -ForegroundColor Green
    Get-Content "$root\segments\MANIFEST.txt"
}

Write-Host ''
Write-Host '=== results banked ===' -ForegroundColor Cyan
Get-ChildItem "$root\results_v3_*.jsonl" -ErrorAction SilentlyContinue | ForEach-Object {
    $n = (Get-Content $_.FullName | Measure-Object -Line).Lines
    Write-Host ("{0,-34} {1,5} records" -f $_.Name, $n)
}

Write-Host ''
Write-Host '=== last completed jobs ===' -ForegroundColor Cyan
Get-ChildItem "$logs\n2_stage*.log" -ErrorAction SilentlyContinue | Sort-Object Name | ForEach-Object {
    $done = Select-String -Path $_.FullName -Pattern '^\[done' | Select-Object -Last 2
    if ($done) {
        Write-Host "-- $($_.Name)" -ForegroundColor DarkGray
        $done | ForEach-Object { Write-Host $_.Line }
    }
}

Write-Host ''
Write-Host '=== failures (should be none) ===' -ForegroundColor Cyan
$bad = Get-ChildItem "$logs\n2_stage*.log" -ErrorAction SilentlyContinue |
       ForEach-Object { Select-String -Path $_.FullName -Pattern '^\[FAIL|^\[OOM|FATAL' }
if ($bad) { $bad | ForEach-Object { Write-Host $_.Line -ForegroundColor Red } }
else { Write-Host 'none' -ForegroundColor Green }

Write-Host ''
Write-Host 'If the run is ever stopped, relaunch - every stage resumes:' -ForegroundColor Cyan
Write-Host "    Start-ScheduledTask -TaskName 'GNNCar_v3_matrix'"
