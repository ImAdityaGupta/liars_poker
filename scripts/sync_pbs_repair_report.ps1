param([int]$Minutes = 720)
$ErrorActionPreference = 'Continue'
$repo = Split-Path -Parent $PSScriptRoot
$deadline = (Get-Date).AddMinutes($Minutes)
$key = Join-Path $HOME '.ssh/arena_key'
$report = 'docs/experiments/showdown_rank6/2026-11-20_04-20-00_gsg_handoff_repair.md'
$remoteRoot = 'root@ssh7.vast.ai:/root/liars_poker/'
while ((Get-Date) -lt $deadline) {
    & scp -q -i $key -P 25136 -o BatchMode=yes -o ConnectTimeout=15 ($remoteRoot + $report) (Join-Path $repo $report)
    & scp -q -i $key -P 25136 -o BatchMode=yes -o ConnectTimeout=15 ($remoteRoot + 'artifacts/pbs_repair_20261120/scores.json') (Join-Path $repo 'docs/data/pbs_repair_scores_20261120.json')
    Start-Sleep -Seconds 120
}
