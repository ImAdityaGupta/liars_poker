# Read-only small report mirror. Never copies checkpoints or changes VM state.
param([double]$Hours = 8)
$ErrorActionPreference = 'Continue'
$taskRoot = Split-Path -Parent $PSScriptRoot
$taskDir = Join-Path $taskRoot 'artifacts/pbs_half_four_live_20261116'
New-Item -ItemType Directory -Force -Path $taskDir | Out-Null
$taskUntil = (Get-Date).AddHours($Hours)
$taskName = 'docs/experiments/showdown_rank6/2026-11-16_02-43-27_5v5_exact_half_four_ply_blocks.md'
while ((Get-Date) -lt $taskUntil) {
    $taskTmp = Join-Path $taskDir 'report.tmp'
    & scp -q -i "$HOME/.ssh/arena_key" -P 41237 -o BatchMode=yes -o ConnectTimeout=15 -o ServerAliveInterval=15 -o ServerAliveCountMax=2 ('root@179.255.127.236:/root/liars_poker/' + $taskName) $taskTmp 2>> (Join-Path $taskDir 'errors.log')
    if ($LASTEXITCODE -eq 0) {
        Move-Item -LiteralPath $taskTmp -Destination (Join-Path $taskRoot $taskName) -Force
        (Get-Date).ToUniversalTime().ToString('o') | Set-Content -LiteralPath (Join-Path $taskDir 'last_success.txt')
    }
    try {
        $taskState = Invoke-RestMethod -Uri 'http://localhost:18810/api/state' -TimeoutSec 15
        $taskState | ConvertTo-Json -Depth 12 | Set-Content -LiteralPath (Join-Path $taskDir 'state.json')
        if ($taskState.result.complete -and -not (Test-Path -LiteralPath (Join-Path $taskDir 'figure_done.txt'))) {
            $taskFigure = 'docs/figures/pbs_half_four_20261116.png'
            & scp -q -i "$HOME/.ssh/arena_key" -P 41237 -o BatchMode=yes -o ConnectTimeout=15 ('root@179.255.127.236:/root/liars_poker/' + $taskFigure) (Join-Path $taskRoot $taskFigure) 2>> (Join-Path $taskDir 'errors.log')
            if ($LASTEXITCODE -eq 0) { 'downloaded' | Set-Content -LiteralPath (Join-Path $taskDir 'figure_done.txt') }
        }
    } catch { $_ | Out-String | Add-Content -LiteralPath (Join-Path $taskDir 'errors.log') }
    Start-Sleep -Seconds 60
}
