# Read-only remote report mirror. No checkpoints/datasets are downloaded.
$ErrorActionPreference = 'Continue'
$taskRoot = Split-Path -Parent $PSScriptRoot
$taskLive = Join-Path $taskRoot 'artifacts/pbs_baseline_live_20261115'
New-Item -ItemType Directory -Force -Path $taskLive | Out-Null
$taskFiles = @(
    @('docs/experiments/showdown_rank6/2026-11-15_04-00-00_5v5_baseline_search_and_residual_learning.md', 'docs/experiments/showdown_rank6/2026-11-15_04-00-00_5v5_baseline_search_and_residual_learning.md'),
    @('docs/figures/pbs_baseline_learning_20261115.png', 'docs/figures/pbs_baseline_learning_20261115.png'),
    @('artifacts/pbs_half_learning_20261115/summary.json', 'artifacts/pbs_baseline_live_20261115/summary.json'),
    @('artifacts/pbs_half_learning_20261115/status.json', 'artifacts/pbs_baseline_live_20261115/status.json'),
    @('artifacts/pbs_half_learning_20261115/supervisor.json', 'artifacts/pbs_baseline_live_20261115/supervisor.json'),
    @('artifacts/pbs_baseline_search_20261115/results.json', 'artifacts/pbs_baseline_live_20261115/deterministic_results.json')
)
$taskDeadline = (Get-Date).AddHours(24)
while ((Get-Date) -lt $taskDeadline) {
    foreach ($taskPair in $taskFiles) {
        $taskDest = Join-Path $taskRoot $taskPair[1]
        $taskTemp = $taskDest + '.sync.tmp'
        $taskSource = 'root@ssh3.vast.ai:/root/liars_poker/' + $taskPair[0]
        & scp -q -i "$HOME/.ssh/arena_key" -P 29368 -o BatchMode=yes -o ConnectTimeout=15 -o ServerAliveInterval=20 -o ServerAliveCountMax=2 $taskSource $taskTemp 2>> (Join-Path $taskLive 'sync_errors.log')
        if ($LASTEXITCODE -eq 0) { Move-Item -LiteralPath $taskTemp -Destination $taskDest -Force }
    }
    (Get-Date).ToUniversalTime().ToString('o') | Set-Content -Path (Join-Path $taskLive 'last_sync.txt')
    Start-Sleep -Seconds 120
}
