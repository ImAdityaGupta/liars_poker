#!/usr/bin/env bash
set -euo pipefail

eval_host=${1:?Usage: start_cfr30_lr5e5_resume_train.sh EVAL_HOST EVAL_SSH_PORT}
eval_port=${2:?Usage: start_cfr30_lr5e5_resume_train.sh EVAL_HOST EVAL_SSH_PORT}
repo=/root/liars_poker
run="$repo/artifacts/cfr30_5090_lr5e5_fork_0960_20261007"

test -x "$repo/.venv/bin/python"
test -s "$run/latest_checkpoint.pt"
test -f "$run/manifest.json"
test -f /root/.ssh/liars_policy_sync_ed25519
test ! -e "$run/PAUSE"

if ! tmux has-session -t cfr30_lr5e5_train 2>/dev/null; then
    tmux new-session -d -s cfr30_lr5e5_train \
        "cd '$repo' && .venv/bin/python -u scripts/run_cfr_plus_30_5090.py --run-dir '$run' --regret-lr-constant 5e-5 --stop-training-minutes 1350 --archive-checkpoint-minutes 60 --keep-recent-checkpoints 4 >> '$run/train.log' 2>&1"
fi
if ! tmux has-session -t cfr30_lr5e5_delivery 2>/dev/null; then
    tmux new-session -d -s cfr30_lr5e5_delivery \
        "cd '$repo' && .venv/bin/python -u scripts/publish_cfr_plus_30_snapshots.py --run-dir '$run' --host '$eval_host' --port '$eval_port' --user root --destination-path /srv/liars_poker_eval_inbox --stop-when-training-complete >> '$run/policy_delivery.log' 2>&1 && ssh -i /root/.ssh/liars_policy_sync_ed25519 -p '$eval_port' -o BatchMode=yes -o StrictHostKeyChecking=yes root@'$eval_host' 'touch /root/liars_poker/artifacts/cfr30_lr5e5_evaluations/ALL_DONE' >> '$run/policy_delivery.log' 2>&1"
fi
tmux list-sessions
