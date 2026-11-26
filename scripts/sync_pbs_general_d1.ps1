$ErrorActionPreference = 'Continue'
$workspace = 'C:\Users\adidh\Documents\liars_poker'
Set-Location -LiteralPath $workspace
while ($true) {
    & ssh -i "$HOME/.ssh/arena_key" -p 25136 -o BatchMode=yes -o ConnectTimeout=15 root@ssh7.vast.ai 'cd /root/liars_poker && /venv/main/bin/python scripts/publish_pbs_general_d1.py'
    if ($LASTEXITCODE -eq 0) {
        & scp -i "$HOME/.ssh/arena_key" -P 25136 -o BatchMode=yes -o ConnectTimeout=15 'root@ssh7.vast.ai:/root/liars_poker/artifacts/pbs_own_d1_20261119/live_report.tar.gz' 'artifacts/pbs_own_d1_live_20261119.tar.gz'
        if ($LASTEXITCODE -eq 0) {
            & tar -xzf 'artifacts/pbs_own_d1_live_20261119.tar.gz'
            try {
                $state = Get-Content 'artifacts/pbs_own_d1_20261119/status.json' -Raw | ConvertFrom-Json
                if ($state.kind -in @('complete','queue_failed')) { break }
            } catch { Write-Output $_.Exception.Message }
        }
    }
    Start-Sleep -Seconds 180
}
