param(
    [string]$SshHost = '71.104.167.38',
    [int]$SshPort = 52407,
    [string]$IdentityFile = "$HOME\.ssh\arena_key",
    [int]$LocalPort = 18776
)

Write-Host "Adaptive dashboard: http://127.0.0.1:$LocalPort/ (keep this window open)"
while ($true) {
    & ssh -N -T -i $IdentityFile -p $SshPort `
        -o ExitOnForwardFailure=yes -o ServerAliveInterval=20 -o ServerAliveCountMax=3 `
        -L "127.0.0.1:${LocalPort}:127.0.0.1:8776" "root@$SshHost"
    Write-Host 'Adaptive tunnel disconnected; retrying in five seconds.'
    Start-Sleep -Seconds 5
}
