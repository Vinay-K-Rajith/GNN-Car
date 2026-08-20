# Progress check for the serial v3 run.  Read-only; safe to run any time.
#   powershell -ExecutionPolicy Bypass -File e:\GNN-Car\watch_v3.ps1
$root = 'e:\GNN-Car'
$logs = "$root\logs"

Write-Host '=== scheduler ===' -ForegroundColor Cyan
if (Test-Path "$logs\scheduler.log") { Get-Content "$logs\scheduler.log" -Tail 8 }

Write-Host ''
Write-Host '=== is it alive? ===' -ForegroundColor Cyan
# Match on the COMMAND LINE, never the interpreter path: the venv python.exe is
# a uv launcher stub that re-execs the base interpreter, so it shows 4 MB and
# 0 s CPU while the real worker does the work (RUNBOOK sec.5).
$w = Get-CimInstance Win32_Process -Filter "Name='python.exe'" |
     Where-Object { $_.CommandLine -like '*train_v3.py*' -or
                    $_.CommandLine -like '*preprocess_v3.py*' }
if ($w) {
    Write-Host "RUNNING - $($w.Count) matching process(es)" -ForegroundColor Green
} else {
    Write-Host 'NO WORKER RUNNING' -ForegroundColor Yellow
}
$task = Get-ScheduledTask -TaskName 'GNNCar_v3_matrix' -ErrorAction SilentlyContinue
if ($task) { Write-Host "scheduled task state: $($task.State)" }
nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv,noheader

Write-Host ''
Write-Host '=== results banked ===' -ForegroundColor Cyan
foreach ($f in @('results_v3_core.jsonl', 'results_v3_sg.jsonl')) {
    $p = "$root\$f"
    if (Test-Path $p) {
        $n = (Get-Content $p | Measure-Object -Line).Lines
        Write-Host ("{0,-24} {1,5} records" -f $f, $n)
    }
}

Write-Host ''
Write-Host '=== last completed jobs ===' -ForegroundColor Cyan
foreach ($s in @('stage1_core', 'stage3_sg')) {
    $p = "$logs\$s.log"
    if (Test-Path $p) {
        $done = Select-String -Path $p -Pattern '^\[done' | Select-Object -Last 4
        if ($done) { $done | ForEach-Object { Write-Host $_.Line } }
    }
}

Write-Host ''
Write-Host '=== failures (should be none) ===' -ForegroundColor Cyan
$bad = Get-ChildItem "$logs\stage*.log" -ErrorAction SilentlyContinue |
       ForEach-Object { Select-String -Path $_.FullName -Pattern '^\[FAIL|^\[OOM' }
if ($bad) { $bad | ForEach-Object { Write-Host $_.Line -ForegroundColor Red } }
else { Write-Host 'none' -ForegroundColor Green }
Get-ChildItem "$logs\*.err" -ErrorAction SilentlyContinue |
    Where-Object { $_.Length -gt 0 } |
    ForEach-Object { Write-Host "non-empty: $($_.Name) ($($_.Length) bytes)" -ForegroundColor Red }

Write-Host ''
Write-Host 'Tables so far (safe to run mid-flight):' -ForegroundColor Cyan
Write-Host "    $root\.venv\Scripts\python.exe $root\aggregate_v3.py"
Write-Host 'If the run is ever stopped, just relaunch - it resumes:' -ForegroundColor Cyan
Write-Host "    Start-ScheduledTask -TaskName 'GNNCar_v3_matrix'"
