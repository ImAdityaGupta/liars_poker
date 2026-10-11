param(
    [string]$SshHost = '77.104.167.149',
    [int]$SshPort = 45409,
    [string]$IdentityFile = "$HOME\.ssh\arena_key",
    [int]$LocalPort = 18779
)

Write-Host "Dashboard: http://127.0.0.1:$LocalPort/ (keep this window open)"
while ($true) {
    & ssh -N -T -i $IdentityFile -p $SshPort `
        -o ExitOnForwardFailure=yes -o ServerAliveInterval=20 -o ServerAliveCountMax=3 `
        -L "127.0.0.1:${LocalPort}:127.0.0.1:8779" "root@$SshHost"
    Write-Host "Tunnel disconnected; retrying in five seconds."
    Start-Sleep -Seconds 5
}
