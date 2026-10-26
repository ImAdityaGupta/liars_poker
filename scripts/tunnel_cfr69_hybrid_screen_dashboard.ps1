$ErrorActionPreference = 'Stop'
while ($true) {
    & ssh -i "$HOME/.ssh/arena_key" -p 19239 -o BatchMode=yes -o ConnectTimeout=10 -o ExitOnForwardFailure=yes -o ServerAliveInterval=30 -o ServerAliveCountMax=3 -N -L 127.0.0.1:18798:127.0.0.1:18798 root@175.155.64.241
    Start-Sleep -Seconds 5
}
