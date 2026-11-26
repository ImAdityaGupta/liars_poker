param([int]$PollSeconds = 300)
$ErrorActionPreference = 'Stop'
$taskRoot = Split-Path -Parent $PSScriptRoot
Set-Location $taskRoot
$taskState = Join-Path $taskRoot 'artifacts/pbs_handoff_live_20261118'
New-Item -ItemType Directory -Force -Path $taskState | Out-Null
$taskKey = Join-Path $HOME '.ssh/arena_key'
$taskRemote = 'root@154.64.230.67'
$taskReportName = '2026-11-18_04-15-00_handoff_depth_and_branch_selection.md'
$taskReport = Join-Path $taskRoot ('docs/experiments/showdown_rank6/' + $taskReportName)
$taskUntil = (Get-Date).AddHours(24)
while ((Get-Date) -lt $taskUntil) {
    try {
        $taskStaged = Join-Path $taskState 'report.md'
        & scp -q -i $taskKey -P 20579 -o ConnectTimeout=15 "${taskRemote}:/root/liars_poker/docs/experiments/showdown_rank6/$taskReportName" $taskStaged
        if ($LASTEXITCODE -ne 0) { throw 'Report download failed; original local report retained' }
        $taskOld = [IO.File]::ReadAllText($taskReport)
        $taskNew = [IO.File]::ReadAllText($taskStaged)
        if (-not $taskNew.StartsWith($taskOld)) { throw 'Report diverged from local edits; staged remote copy retained for manual merge' }
        [IO.File]::AppendAllText($taskReport, $taskNew.Substring($taskOld.Length))
        & scp -q -i $taskKey -P 20579 -o ConnectTimeout=15 "${taskRemote}:/root/liars_poker/docs/figures/pbs_*_20261118.png" (Join-Path $taskRoot 'docs/figures/')
        if ($LASTEXITCODE -ne 0) { throw 'Figure sync failed; downloaded report retained' }
        $taskQueuePath = Join-Path $taskState 'confirmation_queue.json'
        & scp -q -i $taskKey -P 20579 -o ConnectTimeout=15 "${taskRemote}:/root/liars_poker/artifacts/pbs_handoff_20261118/confirmation_queue.json" $taskQueuePath
        if ($LASTEXITCODE -ne 0) { throw 'Queue-state download failed' }
        $taskQueue = Get-Content -Raw $taskQueuePath | ConvertFrom-Json
        @{utc=[DateTime]::UtcNow.ToString('o');kind='synced';queue=$taskQueue.kind;report_bytes=(Get-Item $taskReport).Length} | ConvertTo-Json | Set-Content (Join-Path $taskState 'sync_status.json')
        if ($taskQueue.kind -eq 'precision_resumed') { break }
    } catch {
        @{utc=[DateTime]::UtcNow.ToString('o');kind='sync_error';error=$_.Exception.Message} | ConvertTo-Json | Set-Content (Join-Path $taskState 'sync_status.json')
    }
    Start-Sleep -Seconds $PollSeconds
}
