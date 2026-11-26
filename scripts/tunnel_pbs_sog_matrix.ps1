param([int]$LocalPort = 18113)

$ErrorActionPreference = 'Continue'
while ($true) {
    & ssh -i "$HOME/.ssh/arena_key" -o BatchMode=yes -o ConnectTimeout=15 -o ExitOnForwardFailure=yes -o ServerAliveInterval=20 -o ServerAliveCountMax=3 -p 20579 -N -L "${LocalPort}:127.0.0.1:18813" root@154.64.230.67
    Start-Sleep -Seconds 5
}
