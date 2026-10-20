param(
    [Parameter(Mandatory=$true)][string]$SshHost,
    [Parameter(Mandatory=$true)][int]$SshPort,
    [int]$LocalPort = 18782,
    [int]$RemotePort = 18782
)

$key = Join-Path $HOME '.ssh/arena_key'
if (-not (Test-Path -LiteralPath $key)) {
    throw "SSH key not found: $key"
}

Write-Host "Dashboard: http://127.0.0.1:$LocalPort/"
while ($true) {
    ssh -i $key -o BatchMode=yes -o ExitOnForwardFailure=yes `
        -o ConnectTimeout=10 -o ConnectionAttempts=1 -o TCPKeepAlive=yes `
        -o ServerAliveInterval=10 -o ServerAliveCountMax=2 -o IPQoS=none -p $SshPort `
        -L "127.0.0.1:${LocalPort}:127.0.0.1:${RemotePort}" -N -T "root@$SshHost"
    Write-Host 'Dashboard tunnel disconnected; retrying in five seconds.'
    Start-Sleep -Seconds 5
}
