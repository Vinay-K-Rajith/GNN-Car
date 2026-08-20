# Launches the leakage-controlled NGSIM benchmark as 3 concurrent GPU shards.
# Each shard is an independent detached process: closing any terminal (or the
# Claude window) does not stop them.
$ErrorActionPreference = 'Stop'
$root = 'e:\GNN-Car'
$py   = "$root\.venv\Scripts\python.exe"
$logs = "$root\logs"
New-Item -ItemType Directory -Force -Path $logs | Out-Null

$NSHARDS = 3
$SEEDS   = '42 43 44 45 46 47 48 49 50 51'   # 10 seeds -> real significance tests

for ($i = 0; $i -lt $NSHARDS; $i++) {
    $out = "$root\results_v2_shard$i.json"
    $log = "$logs\shard$i.log"
    if (Test-Path $log) { Remove-Item $log -Force }
    $argline = "$root\train_v2.py --data $root\scenes_r50.pt --epochs 80 --bs 64 " +
               "--seeds $SEEDS --protocols random,temporal,agent --configs all " +
               "--out $out --shard $i --nshards $NSHARDS --memfrac 0.28 --max-hours 8.5"
    Start-Process -FilePath $py -ArgumentList $argline -WorkingDirectory $root `
        -RedirectStandardOutput $log -RedirectStandardError "$logs\shard$i.err" `
        -WindowStyle Hidden
    Write-Host "launched shard $i -> $log"
}
Write-Host ''
Write-Host 'Watch progress with:'
Write-Host '    powershell -ExecutionPolicy Bypass -File e:\GNN-Car\watch.ps1'
