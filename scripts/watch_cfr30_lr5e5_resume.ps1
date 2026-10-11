param(
    [int]$TrainerId = 54992134,
    [string]$TrainerHost = '78.44.170.162',
    [int]$TrainerPort = 52402,
    [int]$EvaluatorId = 54992125,
    [string]$EvaluatorHost = '77.104.167.149',
    [int]$EvaluatorPort = 45409,
    [int]$DeadlineHours = 16
)

$ErrorActionPreference = 'Stop'
$repo = Split-Path -Parent (Split-Path -Parent $PSCommandPath)
$out = Join-Path $repo 'artifacts/cfr30_lr5e5_resume_20261009'
$key = Join-Path $HOME '.ssh/arena_key'
$vastai = Join-Path $repo '.venv/Scripts/vastai.exe'
$log = Join-Path $out 'watchdog.log'
$deadline = (Get-Date).AddHours($DeadlineHours)
$trainerRun = '/root/liars_poker/artifacts/cfr30_5090_lr5e5_fork_0960_20261007'
$evaluatorRun = '/root/liars_poker/artifacts/cfr30_lr5e5_evaluations'
$trainerStopped = $false
$evaluatorStopped = $false

function Log-Status([string]$message) {
    Add-Content -LiteralPath $log -Value "$(Get-Date -Format o) $message"
}

function Remote([string]$hostName, [int]$port, [string]$command) {
    $result = & ssh -o BatchMode=yes -o ConnectTimeout=15 -i $key -p $port "root@$hostName" $command
    if ($LASTEXITCODE -ne 0) { throw "Remote command failed on $hostName`: $command" }
    return $result
}

function Download-Checked([string]$hostName, [int]$port, [string]$remoteFile, [string]$localName) {
    $remoteHash = (Remote $hostName $port "sha256sum $remoteFile").Split(' ')[0].ToLowerInvariant()
    $localFile = Join-Path $out $localName
    & scp -q -o BatchMode=yes -i $key -P $port "root@${hostName}:$remoteFile" $localFile
    if ($LASTEXITCODE -ne 0) { throw "Download failed: $remoteFile" }
    $localHash = (Get-FileHash -LiteralPath $localFile -Algorithm SHA256).Hash.ToLowerInvariant()
    if ($localHash -ne $remoteHash) { throw "Checksum mismatch: $localName" }
    Log-Status "Verified $localName ($localHash)"
}

function Backup-Trainer {
    Log-Status 'Backing up trainer policies, logs and final checkpoint'
    Remote $TrainerHost $TrainerPort "tar -czf /root/cfr30_train_results.tar.gz --exclude='*.pt' -C /root/liars_poker/artifacts cfr30_5090_lr5e5_fork_0960_20261007" | Out-Null
    Remote $TrainerHost $TrainerPort "zstd -q -T4 -3 -f $trainerRun/latest_checkpoint.pt -o /root/cfr30_final_checkpoint.pt.zst" | Out-Null
    Download-Checked $TrainerHost $TrainerPort '/root/cfr30_train_results.tar.gz' 'train_results.tar.gz'
    Download-Checked $TrainerHost $TrainerPort '/root/cfr30_final_checkpoint.pt.zst' 'final_checkpoint.pt.zst'
}

function Backup-Evaluator {
    Log-Status 'Backing up paired evaluation shards and summary'
    Remote $EvaluatorHost $EvaluatorPort 'tar -czf /root/cfr30_eval_results.tar.gz -C /root/liars_poker/artifacts cfr30_lr5e5_evaluations' | Out-Null
    Download-Checked $EvaluatorHost $EvaluatorPort '/root/cfr30_eval_results.tar.gz' 'eval_results.tar.gz'
}

function Stop-Rental([int]$instanceId) {
    & $vastai stop instance $instanceId | Out-Null
    if ($LASTEXITCODE -ne 0) { throw "Could not stop instance $instanceId" }
    Log-Status "Stopped Vast instance $instanceId"
}

try {
    Log-Status "Watchdog started; deadline $($deadline.ToString('o'))"
    while ((Get-Date) -lt $deadline) {
        if (-not $trainerStopped) {
            $summary = (Remote $TrainerHost $TrainerPort "cat $trainerRun/summary.json") | ConvertFrom-Json
            $deliveryDone = (Remote $TrainerHost $TrainerPort 'if tmux has-session -t cfr30_lr5e5_delivery 2>/dev/null; then echo no; else echo yes; fi') -eq 'yes'
            $trainAlive = (Remote $TrainerHost $TrainerPort 'if tmux has-session -t cfr30_lr5e5_train 2>/dev/null; then echo yes; else echo no; fi') -eq 'yes'
            if (-not $trainAlive -and $summary.status -ne 'max_training_minutes') {
                throw "Trainer exited unexpectedly at status $($summary.status)"
            }
            if ($summary.status -eq 'max_training_minutes' -and $deliveryDone) {
                Backup-Trainer
                Stop-Rental $TrainerId
                $trainerStopped = $true
            }
        }
        if (-not $evaluatorStopped) {
            $evalDone = (Remote $EvaluatorHost $EvaluatorPort "if test -e $evaluatorRun/ALL_DONE && ! tmux has-session -t cfr30_lr5e5_eval 2>/dev/null; then echo yes; else echo no; fi") -eq 'yes'
            if ($evalDone) {
                Backup-Evaluator
                Stop-Rental $EvaluatorId
                $evaluatorStopped = $true
            }
        }
        if ($trainerStopped -and $evaluatorStopped) {
            Log-Status 'Both backups verified and rentals stopped'
            exit 0
        }
        Start-Sleep -Seconds 120
    }
    throw 'Deadline reached before both jobs completed'
}
catch {
    Log-Status "Watchdog stopping early: $_"
    if (-not $trainerStopped) {
        try {
            Remote $TrainerHost $TrainerPort "touch $trainerRun/PAUSE" | Out-Null
            Start-Sleep -Seconds 120
            Backup-Trainer
        } catch { Log-Status "Trainer backup incomplete: $_" }
        try { Stop-Rental $TrainerId } catch { Log-Status "Trainer stop failed: $_" }
    }
    if (-not $evaluatorStopped) {
        try {
            Remote $EvaluatorHost $EvaluatorPort "touch $evaluatorRun/PAUSE_EVAL" | Out-Null
            Start-Sleep -Seconds 120
            Backup-Evaluator
        } catch { Log-Status "Evaluator backup incomplete: $_" }
        try { Stop-Rental $EvaluatorId } catch { Log-Status "Evaluator stop failed: $_" }
    }
    exit 1
}
