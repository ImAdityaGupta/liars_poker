# Reconnect only the existing uniform-six dashboard. No VM/job mutations.
$ErrorActionPreference = 'Continue'
$repoRoot = Split-Path $PSScriptRoot -Parent
$logDir = Join-Path $repoRoot 'artifacts/pbs_uniform_six_20261129/pipeline_results'
New-Item -ItemType Directory -Force -Path $logDir | Out-Null
while ($true) {
    & ssh -F NUL -i "$HOME/.ssh/arena_key" -o IdentitiesOnly=yes -o BatchMode=yes -o ConnectTimeout=15 -o ExitOnForwardFailure=yes -o ServerAliveInterval=20 -o ServerAliveCountMax=3 -N -L 18114:127.0.0.1:18814 -p 42208 root@113.150.232.222 2>> (Join-Path $logDir 'dashboard_tunnel.log')
    Start-Sleep -Seconds 5
}
