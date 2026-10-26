# Open http://127.0.0.1:18790/ while this command is running.
ssh -i "$HOME/.ssh/arena_key" -o BatchMode=yes -o ExitOnForwardFailure=yes -o ServerAliveInterval=30 -o ServerAliveCountMax=3 -N -L 18790:127.0.0.1:18790 -p 19239 root@175.155.64.241
