# Small read-only report mirror; no datasets/checkpoints or control operations.
param([double]$Hours = 8)
$ErrorActionPreference = 'Continue'
$taskRoot = Split-Path -Parent $PSScriptRoot
$taskDir = Join-Path $taskRoot 'artifacts/pbs_call_teacher_live_20261115'
New-Item -ItemType Directory -Force -Path $taskDir | Out-Null
$taskUntil = (Get-Date).AddHours($Hours)
$taskName = 'docs/experiments/showdown_rank6/2026-11-15_23-21-58_5v5_call_teacher_learning.md'
while ((Get-Date) -lt $taskUntil) {
    $taskTmp = Join-Path $taskDir 'report.tmp'
    & scp -q -i "$HOME/.ssh/arena_key" -P 41237 -o BatchMode=yes -o ConnectTimeout=15 -o ServerAliveInterval=15 -o ServerAliveCountMax=2 ('root@179.255.127.236:/root/liars_poker/' + $taskName) $taskTmp 2>> (Join-Path $taskDir 'errors.log')
    if ($LASTEXITCODE -eq 0) {
        Move-Item -LiteralPath $taskTmp -Destination (Join-Path $taskRoot $taskName) -Force
        (Get-Date).ToUniversalTime().ToString('o') | Set-Content -LiteralPath (Join-Path $taskDir 'last_success.txt')
    }
    Start-Sleep -Seconds 60
}
