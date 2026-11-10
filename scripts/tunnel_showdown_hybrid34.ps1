$ErrorActionPreference = 'Continue'
while ($true) {
    & ssh -i "$HOME/.ssh/arena_key" -o BatchMode=yes -o ConnectTimeout=15 -o ExitOnForwardFailure=yes -o ServerAliveInterval=20 -o ServerAliveCountMax=3 -p 39150 -N -L 18805:127.0.0.1:18805 root@ssh7.vast.ai
    Start-Sleep -Seconds 5
}
