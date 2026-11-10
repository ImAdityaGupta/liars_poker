$ErrorActionPreference = 'Continue'
while ($true) {
    & ssh -i "$HOME/.ssh/arena_key" -o BatchMode=yes -o ExitOnForwardFailure=yes -o ServerAliveInterval=20 -o ServerAliveCountMax=3 -p 29368 -N -L 18809:127.0.0.1:18809 root@ssh3.vast.ai
    Start-Sleep -Seconds 5
}
