# Open http://127.0.0.1:18793/ while the tunnel is running.
# Refresh the direct endpoint with `vastai ssh-url 55757575` if it changes.
ssh -i "$HOME/.ssh/arena_key" -o BatchMode=yes -o ExitOnForwardFailure=yes -o ServerAliveInterval=30 -o ServerAliveCountMax=3 -N -L 18793:127.0.0.1:18793 -p 19239 root@175.155.64.241
