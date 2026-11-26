# Small report and JSON mirror; never transfers model/replay/opening tensors.
param([double]$Hours=72)
$ErrorActionPreference='Continue'
$taskRoot=Split-Path -Parent $PSScriptRoot
$taskDir=Join-Path $taskRoot 'artifacts/pbs_dense_live_20261116'
New-Item -ItemType Directory -Force -Path $taskDir | Out-Null
$taskUntil=(Get-Date).AddHours($Hours)
$taskReport='docs/experiments/showdown_rank6/2026-11-16_16-30-00_5v5_large_ordinary_dense_data.md'
while((Get-Date) -lt $taskUntil){
    $taskTmp=Join-Path $taskDir 'report.tmp'
    & scp -q -i "$HOME/.ssh/arena_key" -P 41237 -o BatchMode=yes -o ConnectTimeout=15 -o ServerAliveInterval=15 -o ServerAliveCountMax=2 ('root@179.255.127.236:/root/liars_poker/'+$taskReport) $taskTmp 2>> (Join-Path $taskDir 'errors.log')
    if($LASTEXITCODE -eq 0){Move-Item -LiteralPath $taskTmp -Destination (Join-Path $taskRoot $taskReport) -Force}
    try{Invoke-RestMethod -Uri 'http://localhost:18810/api/state' -TimeoutSec 15 | ConvertTo-Json -Depth 30 | Set-Content -LiteralPath (Join-Path $taskDir 'state.json')}
    catch{$_ | Out-String | Add-Content -LiteralPath (Join-Path $taskDir 'errors.log')}
    (Get-Date).ToUniversalTime().ToString('o') | Set-Content -LiteralPath (Join-Path $taskDir 'last_poll.txt')
    Start-Sleep -Seconds 120
}
