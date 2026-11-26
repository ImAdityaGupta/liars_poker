$ErrorActionPreference = 'Continue'
while ($true) {
    # VM 61054688: proxy works after direct SSH began closing on 18 November.
    & ssh -i "$HOME/.ssh/arena_key" -o BatchMode=yes -o ConnectTimeout=15 -o ExitOnForwardFailure=yes -o ServerAliveInterval=20 -o ServerAliveCountMax=3 -p 25136 -N -L 18810:127.0.0.1:18810 root@ssh7.vast.ai
    Start-Sleep -Seconds 5
}
