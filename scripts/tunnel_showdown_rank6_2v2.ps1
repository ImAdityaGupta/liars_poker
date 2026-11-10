$ErrorActionPreference = 'Continue'
while ($true) {
    & ssh -i "$HOME/.ssh/arena_key" -p 29368 -o BatchMode=yes -o ExitOnForwardFailure=yes -o ServerAliveInterval=30 -o ServerAliveCountMax=3 -N -L 18804:127.0.0.1:18804 root@ssh3.vast.ai
    Start-Sleep -Seconds 5
}
