# Live training log. Tails all shards at once, newest lines at the bottom.
# Safe to open, close, and reopen at any time -- it only reads.
# Ctrl+C to stop watching (training keeps running).
$logs = 'e:\GNN-Car\logs'
$pos  = @{}

Write-Host "watching $logs  (Ctrl+C stops watching, NOT training)" -ForegroundColor Cyan
Write-Host ''

while ($true) {
    $running = 0
    foreach ($f in Get-ChildItem "$logs\shard*.log" -ErrorAction SilentlyContinue | Sort-Object Name) {
        $n = $f.Name -replace '\.log$', ''
        if (-not $pos.ContainsKey($n)) { $pos[$n] = 0 }
        $lines = @(Get-Content $f.FullName -ErrorAction SilentlyContinue)
        if ($lines.Count -gt $pos[$n]) {
            foreach ($l in $lines[$pos[$n]..($lines.Count - 1)]) {
                if ($l -match 'SHARD DONE') { $c = 'Green' }
                elseif ($l -match 'Traceback|Error|error') { $c = 'Red' }
                elseif ($l -match '^\[split\]') { $c = 'Yellow' }
                else { $c = 'Gray' }
                Write-Host ("{0} | {1}" -f $n, $l) -ForegroundColor $c
            }
            $pos[$n] = $lines.Count
        }
    }
    $running = @(Get-Process python -ErrorAction SilentlyContinue |
                 Where-Object { $_.Path -like 'e:\GNN-Car\.venv\*' }).Count
    if ($running -eq 0 -and $pos.Count -gt 0) {
        Write-Host ''
        Write-Host 'all shards finished.' -ForegroundColor Green
        break
    }
    Start-Sleep -Seconds 5
}
