param([double]$Hours=36)
$ErrorActionPreference='Continue'
$taskRoot=Split-Path -Parent $PSScriptRoot
$taskDir=Join-Path $taskRoot 'artifacts/pbs_matrix_extension_live_20261116'
New-Item -ItemType Directory -Force -Path $taskDir | Out-Null
$taskUntil=(Get-Date).AddHours($Hours)
$taskReport='docs/experiments/showdown_rank6/2026-11-16_20-45-00_5v5_baseline_neural_matrix_extension.md'
$taskFigure='docs/figures/pbs_matrix_extension_20261116.png'
while((Get-Date) -lt $taskUntil){
    foreach($taskRel in @($taskReport,$taskFigure,'docs/experiments/showdown_rank6/2026-11-16_21-50-00_5v5_n006_hidden_iteration_d1.md','docs/experiments/showdown_rank6/2026-11-17_18-10-00_n006_d1_precision_and_research_direction.md','docs/experiments/showdown_rank6/2026-11-16_16-30-00_5v5_large_ordinary_dense_data.md')){
        $taskTmp=Join-Path $taskDir ((Split-Path -Leaf $taskRel)+'.tmp')
        & scp -q -i "$HOME/.ssh/arena_key" -P 20579 -o BatchMode=yes -o ConnectTimeout=15 -o ServerAliveInterval=15 -o ServerAliveCountMax=2 ('root@154.64.230.67:/root/liars_poker/'+$taskRel) $taskTmp 2>> (Join-Path $taskDir 'errors.log')
        if($LASTEXITCODE -eq 0){Move-Item -LiteralPath $taskTmp -Destination (Join-Path $taskRoot $taskRel) -Force}
    }
    try{Invoke-RestMethod -Uri 'http://localhost:18810/api/state' -TimeoutSec 15 | ConvertTo-Json -Depth 30 | Set-Content -LiteralPath (Join-Path $taskDir 'state.json')}
    catch{$_ | Out-String | Add-Content -LiteralPath (Join-Path $taskDir 'errors.log')}
    (Get-Date).ToUniversalTime().ToString('o') | Set-Content -LiteralPath (Join-Path $taskDir 'last_poll.txt')
    Start-Sleep -Seconds 120
}
