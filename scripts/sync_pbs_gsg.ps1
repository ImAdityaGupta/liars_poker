$ErrorActionPreference = 'Continue'
$repo = 'C:\Users\adidh\Documents\liars_poker'
Set-Location -LiteralPath $repo
New-Item -ItemType Directory -Force -Path 'artifacts/pbs_gsg_live_20261118' | Out-Null
while ($true) {
    & scp -i "$HOME/.ssh/arena_key" -P 25136 -o BatchMode=yes -o ConnectTimeout=20 root@ssh7.vast.ai:/root/liars_poker/artifacts/pbs_gsg_20261118/live_report.tar.gz artifacts/pbs_gsg_live_20261118/report.tmp.tar.gz 2>> artifacts/pbs_gsg_live_20261118/sync.log
    if ($LASTEXITCODE -eq 0) {
        & tar -tzf artifacts/pbs_gsg_live_20261118/report.tmp.tar.gz *> $null
        if ($LASTEXITCODE -eq 0) {
            & tar -xzf artifacts/pbs_gsg_live_20261118/report.tmp.tar.gz
            if ($LASTEXITCODE -eq 0) {
                $state = Get-Content artifacts/pbs_gsg_20261118/status.json -Raw | ConvertFrom-Json
                @{ synced_utc = [DateTime]::UtcNow.ToString('o'); stage=$state.kind } | ConvertTo-Json | Set-Content artifacts/pbs_gsg_live_20261118/status.json
                if ($state.kind -eq 'complete') { break }
            }
        }
    }
    Start-Sleep -Seconds 180
}
