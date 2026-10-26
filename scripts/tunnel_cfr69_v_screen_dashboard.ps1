$ErrorActionPreference = 'Continue'
while ($true) {
    & ssh -i "$HOME/.ssh/arena_key" -p 19239 -o BatchMode=yes -o ExitOnForwardFailure=yes -o ServerAliveInterval=30 -o ServerAliveCountMax=3 -N -L 18799:127.0.0.1:18799 root@175.155.64.241
    Start-Sleep -Seconds 5
}
