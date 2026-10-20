param(
    [int]$LocalPort = 18783,
    [string]$SshHost = '175.155.64.241',
    [int]$SshPort = 19239
)

$key = Join-Path $HOME '.ssh/arena_key'
if (-not (Test-Path -LiteralPath $key)) {
    throw "SSH key not found: $key"
}
Write-Host "Dashboard: http://127.0.0.1:$LocalPort/"
while ($true) {
    ssh -i $key -o BatchMode=yes -o ExitOnForwardFailure=yes `
        -o ServerAliveInterval=20 -o ServerAliveCountMax=3 -p $SshPort `
        -L "127.0.0.1:${LocalPort}:127.0.0.1:18783" -N "root@$SshHost"
    Write-Host 'Dashboard tunnel disconnected; retrying in five seconds.'
    Start-Sleep -Seconds 5
}
