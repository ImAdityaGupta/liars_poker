# Small report/status mirror only; never fetches opening banks or checkpoints.
param([double]$Hours=24)
$ErrorActionPreference='Continue'
$taskRoot=Split-Path -Parent $PSScriptRoot
$taskDir=Join-Path $taskRoot 'artifacts/pbs_current_half_live_20261116'
New-Item -ItemType Directory -Force -Path $taskDir | Out-Null
$taskUntil=(Get-Date).AddHours($Hours)
$taskReports=@('docs/experiments/showdown_rank6/2026-11-16_04-50-00_5v5_current_half_correction_overnight.md','docs/experiments/showdown_rank6/2026-11-16_04-08-00_5v5_block_aware_d1.md')
while((Get-Date) -lt $taskUntil){
    foreach($taskName in $taskReports){
        $taskTmp=Join-Path $taskDir 'report.tmp'
        & scp -q -i "$HOME/.ssh/arena_key" -P 41237 -o BatchMode=yes -o ConnectTimeout=15 -o ServerAliveInterval=15 -o ServerAliveCountMax=2 ('root@179.255.127.236:/root/liars_poker/'+$taskName) $taskTmp 2>> (Join-Path $taskDir 'errors.log')
        if($LASTEXITCODE -eq 0){Move-Item -LiteralPath $taskTmp -Destination (Join-Path $taskRoot $taskName) -Force}
    }
    $taskFigure='docs/figures/pbs_current_half_20261116.png'
    $taskFigureTmp=Join-Path $taskDir 'figure.tmp'
    & scp -q -i "$HOME/.ssh/arena_key" -P 41237 -o BatchMode=yes -o ConnectTimeout=15 ('root@179.255.127.236:/root/liars_poker/'+$taskFigure) $taskFigureTmp 2>> (Join-Path $taskDir 'errors.log')
    if($LASTEXITCODE -eq 0){Move-Item -LiteralPath $taskFigureTmp -Destination (Join-Path $taskRoot $taskFigure) -Force}
    try{Invoke-RestMethod -Uri 'http://localhost:18810/api/state' -TimeoutSec 15 | ConvertTo-Json -Depth 30 | Set-Content -LiteralPath (Join-Path $taskDir 'state.json')}
    catch{$_ | Out-String | Add-Content -LiteralPath (Join-Path $taskDir 'errors.log')}
    (Get-Date).ToUniversalTime().ToString('o') | Set-Content -LiteralPath (Join-Path $taskDir 'last_poll.txt')
    Start-Sleep -Seconds 120
}
