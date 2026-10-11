param(
    [string]$SshTarget = 'liars-vast-cpu',
    [int]$SshPort = 0,
    [string]$IdentityFile = '',
    [int]$LocalOverviewPort = 18765,
    [int]$Local30ClaimPort = 18774
)

# Keep this script running locally. SSH keepalives restore both retained pages.
$ErrorActionPreference = 'Continue'
Write-Host "Local dashboards: http://127.0.0.1:$LocalOverviewPort and http://127.0.0.1:$Local30ClaimPort"
while ($true) {
    Write-Host "Opening dashboard tunnel to $SshTarget ..."
    $sshArgs = @(
        '-N', '-T',
        '-o', 'ExitOnForwardFailure=yes',
        '-o', 'ServerAliveInterval=20',
        '-o', 'ServerAliveCountMax=3',
        '-L', "127.0.0.1:${LocalOverviewPort}:127.0.0.1:8765",
        '-L', "127.0.0.1:${Local30ClaimPort}:127.0.0.1:8774"
    )
    if ($SshPort -gt 0) {
        $sshArgs += @('-p', [string]$SshPort)
    }
    if ($IdentityFile) {
        $sshArgs += @('-i', $IdentityFile, '-o', 'IdentitiesOnly=yes')
    }
    $sshArgs += $SshTarget
    & ssh @sshArgs
    Write-Host "Tunnel ended (exit $LASTEXITCODE). Retrying in 5 seconds..."
    Start-Sleep -Seconds 5
}
