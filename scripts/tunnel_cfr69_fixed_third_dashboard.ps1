# Open http://127.0.0.1:18792/ while this command is running.
# If the VM's direct endpoint changes, obtain the current one with
# `vastai ssh-url 55757575` and update the host and port below.
ssh -i "$HOME/.ssh/arena_key" -o BatchMode=yes -o ExitOnForwardFailure=yes -o ServerAliveInterval=30 -o ServerAliveCountMax=3 -N -L 18792:127.0.0.1:18792 -p 19239 root@175.155.64.241
