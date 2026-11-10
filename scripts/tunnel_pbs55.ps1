$ErrorActionPreference = 'Continue'
while ($true) {
    & ssh -i "$HOME/.ssh/arena_key" -o BatchMode=yes -o ConnectTimeout=15 -o ExitOnForwardFailure=yes -o ServerAliveInterval=20 -o ServerAliveCountMax=3 -p 41237 -N -L 18810:127.0.0.1:18810 root@179.255.115.6
    Start-Sleep -Seconds 5
}
