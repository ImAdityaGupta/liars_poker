param([int]$PollSeconds = 180)
$ErrorActionPreference = 'Stop'
$taskRoot = Split-Path -Parent $PSScriptRoot
Set-Location $taskRoot
$taskState = Join-Path $taskRoot 'artifacts/pbs_recursive_matches_live_20261118'
$taskStaging = Join-Path $taskState 'staging'
New-Item -ItemType Directory -Force -Path $taskStaging | Out-Null
$taskKey = Join-Path $HOME '.ssh/arena_key'
$taskReportRelative = 'docs/experiments/showdown_rank6/2026-11-18_13-30-00_compact_recursive_whole_game_comparison.md'
$taskFigureRelative = 'docs/figures/pbs_recursive_matches_20261118.png'
$taskResultsRelative = 'artifacts/pbs_recursive_matches_20261118/results.json'
$taskUntil = (Get-Date).AddHours(24)
while ((Get-Date) -lt $taskUntil) {
    try {
        $taskArchive = Join-Path $taskState 'live_report.tar.gz'
        & scp -q -i $taskKey -P 25136 -o ConnectTimeout=15 root@ssh7.vast.ai:/root/liars_poker/artifacts/pbs_recursive_matches_20261118/live_report.tar.gz $taskArchive
        if ($LASTEXITCODE -ne 0) { throw 'Live report download failed; local report retained' }
        & tar -xzf $taskArchive -C $taskStaging $taskReportRelative $taskFigureRelative $taskResultsRelative
        if ($LASTEXITCODE -ne 0) { throw 'Live report extraction failed' }
        $taskReport = Join-Path $taskRoot $taskReportRelative
        $taskNewReport = Join-Path $taskStaging $taskReportRelative
        $taskOld = [IO.File]::ReadAllText($taskReport).Replace("`r`n","`n").Split(@('<!-- live-results -->'), [StringSplitOptions]::None)[0].TrimEnd()
        $taskNew = [IO.File]::ReadAllText($taskNewReport).Replace("`r`n","`n").Split(@('<!-- live-results -->'), [StringSplitOptions]::None)[0].TrimEnd()
        if ($taskOld -ne $taskNew) { throw 'Plan changed locally; remote report staged for manual reconciliation' }
        foreach ($taskRelative in @($taskReportRelative,$taskFigureRelative,$taskResultsRelative)) {
            $taskDestination = Join-Path $taskRoot $taskRelative
            New-Item -ItemType Directory -Force -Path (Split-Path -Parent $taskDestination) | Out-Null
            Copy-Item -LiteralPath (Join-Path $taskStaging $taskRelative) -Destination $taskDestination -Force
        }
        $taskResults = Get-Content -Raw (Join-Path $taskRoot $taskResultsRelative) | ConvertFrom-Json
        @{utc=[DateTime]::UtcNow.ToString('o');kind='synced';completed=$taskResults.completed;total=$taskResults.total} | ConvertTo-Json | Set-Content (Join-Path $taskState 'status.json')
        if ($taskResults.complete) { break }
    } catch {
        @{utc=[DateTime]::UtcNow.ToString('o');kind='sync_error';error=$_.Exception.Message} | ConvertTo-Json | Set-Content (Join-Path $taskState 'status.json')
    }
    Start-Sleep -Seconds $PollSeconds
}
