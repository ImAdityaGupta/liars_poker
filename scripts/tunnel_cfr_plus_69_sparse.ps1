param(
    [string]$SshHost = 'ssh2.vast.ai',
    [int]$SshPort = 27972
)

$key = Join-Path $HOME '.ssh/arena_key'
if (-not (Test-Path -LiteralPath $key)) {
    throw "SSH key not found: $key"
}

Write-Host 'Open http://127.0.0.1:18781/ while this tunnel is running.'
while ($true) {
    ssh -i $key -o BatchMode=yes -o ExitOnForwardFailure=yes `
        -o ServerAliveInterval=20 -o ServerAliveCountMax=3 -p $SshPort `
        -L '18781:127.0.0.1:18781' -N "root@$SshHost"
    Write-Host 'Dashboard tunnel disconnected; retrying in five seconds.'
    Start-Sleep -Seconds 5
}
