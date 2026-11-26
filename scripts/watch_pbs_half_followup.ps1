# A bounded unattended launcher for the existing authorized GPU B only.
# No rentals, deletions, CPU research fallback, or automatic learner resume.
param([double]$Hours = 8, [int]$IntervalSeconds = 180, [switch]$MonitorOnly)
$ErrorActionPreference = 'Stop'
$taskRoot = Split-Path -Parent $PSScriptRoot
Set-Location -LiteralPath $taskRoot
$taskOut = Join-Path $taskRoot 'artifacts/pbs_half_followup_watch_20261115'
New-Item -ItemType Directory -Force -Path $taskOut | Out-Null
$taskMutex = [System.Threading.Mutex]::new($false, 'Local\liars_poker_half_followup_58333403')
if (-not $taskMutex.WaitOne(0)) { throw 'Follow-up watcher already running' }
$taskUntil = (Get-Date).AddHours($Hours)
$taskVast = Join-Path $taskRoot '.venv/Scripts/vastai.exe'
$taskBundle = Join-Path $taskOut 'patch.tar.gz'
$taskKey = Join-Path $HOME '.ssh/arena_key'
$taskLaunched = [bool]$MonitorOnly
function Write-TaskStatus([string]$Kind, [string]$Detail) {
    $taskEvent = @{kind=$Kind;detail=$Detail;utc=(Get-Date).ToUniversalTime().ToString('o');deadline=$taskUntil.ToUniversalTime().ToString('o');instance=58333403}
    $taskLine = $taskEvent | ConvertTo-Json -Compress
    $taskTemp = Join-Path $taskOut 'status.tmp'
    [System.IO.File]::WriteAllText($taskTemp,$taskLine)
    Move-Item -LiteralPath $taskTemp -Destination (Join-Path $taskOut 'status.json') -Force
    Add-Content -LiteralPath (Join-Path $taskOut 'events.jsonl') -Value $taskLine
}
function Invoke-TaskSsh([string]$RemoteCommand) {
    $taskPreference = $ErrorActionPreference
    try {
        # Windows PowerShell treats an SSH greeting on stderr as an error
        # record. Only the process exit code determines command success.
        $ErrorActionPreference = 'Continue'
        $taskResult = & ssh -i $taskKey -p $script:taskPort -o BatchMode=yes -o ConnectTimeout=15 -o ServerAliveInterval=15 -o ServerAliveCountMax=2 $script:taskTarget $RemoteCommand 2>> (Join-Path $taskOut 'ssh_errors.log')
        $taskCode = $LASTEXITCODE
    } finally { $ErrorActionPreference = $taskPreference }
    if ($taskCode -ne 0) { throw 'SSH command failed; see ssh_errors.log' }
    return [string]($taskResult -join "`n")
}
function Invoke-TaskScp([string]$Source, [string]$Destination) {
    $taskPreference = $ErrorActionPreference
    try {
        $ErrorActionPreference = 'Continue'
        & scp -q -i $taskKey -P $script:taskPort -o BatchMode=yes -o ConnectTimeout=15 -o ServerAliveInterval=15 -o ServerAliveCountMax=2 $Source $Destination 2>> (Join-Path $taskOut 'ssh_errors.log')
        $taskCode = $LASTEXITCODE
    } finally { $ErrorActionPreference = $taskPreference }
    return $taskCode
}
try {
    if (-not (Test-Path -LiteralPath $taskBundle)) { throw 'Verified code bundle is missing' }
    $taskHash = (Get-FileHash -LiteralPath $taskBundle -Algorithm SHA256).Hash.ToLowerInvariant()
    while ((Get-Date) -lt $taskUntil) {
        try {
            $taskRaw = & $taskVast show instances --raw 2>> (Join-Path $taskOut 'vast_errors.log')
            if ($LASTEXITCODE -ne 0) { throw 'Vast instance query failed' }
            $taskVm = (($taskRaw -join "`n") | ConvertFrom-Json) | Where-Object { $_.id -eq 58333403 }
            if ($null -eq $taskVm) { throw 'Authorized instance is absent; no replacement will be rented' }
            if ($taskVm.actual_status -ne 'running') {
                $taskRaw = & $taskVast show user --raw 2>> (Join-Path $taskOut 'vast_errors.log')
                if ($LASTEXITCODE -ne 0) { throw 'Vast balance query failed' }
                $taskAccount = ($taskRaw -join "`n") | ConvertFrom-Json
                # Vast prepaid funds are `credit`; `balance` may stay zero
                # while usable credit is positive. Do not use it as a gate.
                if ($null -eq $taskAccount.credit) { throw 'Vast response has no credit field; refusing to infer available funds' }
                if ([double]$taskAccount.credit -le 0) {
                    Write-TaskStatus 'waiting_for_credit' 'Vast prepaid credit is zero; research has not started.'
                } else {
                    $taskStart = & $taskVast start instance 58333403 2>> (Join-Path $taskOut 'vast_errors.log')
                    Write-TaskStatus 'start_requested' ($taskStart -join ' ')
                }
                Start-Sleep -Seconds $IntervalSeconds
                continue
            }
            # ssh-url can cache an old public IP across a restart. Use live
            # instance address/port mappings, falling back to its live proxy.
            $taskMappings = @($taskVm.ports.'22/tcp')
            if ($taskVm.public_ipaddr -match '^[0-9.]+$' -and $taskMappings.Count -gt 0 -and $taskMappings[0].HostPort) {
                $script:taskTarget = 'root@' + $taskVm.public_ipaddr
                $script:taskPort = [int]$taskMappings[0].HostPort
            } else {
                if ($taskVm.ssh_host -notmatch '^ssh[0-9]+\.vast\.ai$') { throw 'Unexpected live proxy hostname' }
                $script:taskTarget = 'root@' + $taskVm.ssh_host
                $script:taskPort = [int]$taskVm.ssh_port
            }
            if (-not $taskLaunched) {
                # Inspect before copying any source. A busy GPU is left alone.
                $taskGpuPids = Invoke-TaskSsh 'nvidia-smi --query-compute-apps=pid --format=csv,noheader,nounits'
                if ([string]$taskGpuPids -and $taskGpuPids.Trim()) {
                    Write-TaskStatus 'gpu_busy' 'Existing GPU work detected; no files copied or jobs launched.'
                    Start-Sleep -Seconds $IntervalSeconds
                    continue
                }
                $taskProcesses = Invoke-TaskSsh 'ps -eo pid,args'
                $taskWorkers = $taskProcesses -split "`n" | Where-Object { $_ -match '(run_pbs_baseline_learning|queue_pbs_baseline_learning|run_pbs_half_followup)\.py' }
                if ($taskWorkers) {
                    Write-TaskStatus 'workers_present' 'Existing learner or diagnostic detected; leaving it untouched.'
                    Start-Sleep -Seconds $IntervalSeconds
                    continue
                }
                $taskCode = Invoke-TaskScp $taskBundle ($script:taskTarget + ':/root/pbs_half_followup_patch.tar.gz')
                if ($taskCode -ne 0) { throw 'Code upload failed' }
                $taskRemoteHash = Invoke-TaskSsh 'sha256sum /root/pbs_half_followup_patch.tar.gz'
                if (($taskRemoteHash -split '\s+')[0] -ne $taskHash) { throw 'Uploaded code hash mismatch' }
                $null = Invoke-TaskSsh 'tar -xzf /root/pbs_half_followup_patch.tar.gz -C /root/liars_poker'
                $taskLaunch = Invoke-TaskSsh 'cd /root/liars_poker && /venv/main/bin/python scripts/launch_pbs_half_followup.py'
                Write-TaskStatus 'launched' $taskLaunch
                $taskLaunched = $true
            }
            # Mirror small results and the new report only, never model/data files.
            $taskRemoteDir = '/root/liars_poker/'
            $taskItems = @(
                @('artifacts/pbs_half_followup_20261115/status.json','remote_status.json'),
                @('artifacts/pbs_half_followup_20261115/results.json','results.json'),
                @('artifacts/pbs_half_followup_20261115/evaluation_progress.json','evaluation_progress.json'),
                @('docs/experiments/showdown_rank6/2026-11-15_12-14-35_5v5_half_mixture_matched_followup.md','report.md'),
                @('docs/figures/pbs_half_matched_followup_20261115.png','figure.png')
            )
            foreach ($taskItem in $taskItems) {
                $taskDest = Join-Path $taskOut $taskItem[1]
                $taskTemp = $taskDest + '.sync.tmp'
                $taskCode = Invoke-TaskScp ($script:taskTarget + ':' + $taskRemoteDir + $taskItem[0]) $taskTemp
                if ($taskCode -eq 0) {
                    Move-Item -LiteralPath $taskTemp -Destination $taskDest -Force
                    if ($taskItem[1] -eq 'report.md' -or $taskItem[1] -eq 'figure.png') {
                        Copy-Item -LiteralPath $taskDest -Destination (Join-Path $taskRoot $taskItem[0]) -Force
                    }
                }
            }
            $taskStatusPath = Join-Path $taskOut 'remote_status.json'
            if (Test-Path -LiteralPath $taskStatusPath) {
                $taskRemoteStatus = Get-Content -Raw -LiteralPath $taskStatusPath | ConvertFrom-Json
                Write-TaskStatus 'monitoring' ('Worker stage: ' + $taskRemoteStatus.kind)
                if ($taskRemoteStatus.kind -in @('complete','failed')) {
                    Write-TaskStatus $taskRemoteStatus.kind 'Finite diagnostic ended; no learner automatically resumed.'
                    break
                }
            }
        } catch {
            Write-TaskStatus 'retry_wait' $_.Exception.Message
        }
        Start-Sleep -Seconds $IntervalSeconds
    }
    if ((Get-Date) -ge $taskUntil) { Write-TaskStatus 'watch_expired' 'Local watcher ended; it did not stop or destroy the VM.' }
} finally {
    $taskMutex.ReleaseMutex();$taskMutex.Dispose()
}
