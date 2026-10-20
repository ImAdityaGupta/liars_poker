#!/usr/bin/env bash
set -euo pipefail

cd /root/liars_poker
run=/root/liars_poker/artifacts/cfr30_full_recursive_20261011/full_recursive
host=${1:?Usage: start_cfr_plus_30_full_recursive_publisher.sh SSH_HOST SSH_PORT}
port=${2:?Usage: start_cfr_plus_30_full_recursive_publisher.sh SSH_HOST SSH_PORT}
mkdir -p "$run"
tmux has-session -t cfr30_full_publish 2>/dev/null && exit 0
tmux new-session -d -s cfr30_full_publish \
  "cd /root/liars_poker && /venv/main/bin/python -u scripts/publish_cfr_plus_30_snapshots.py --run-dir '$run' --host '$host' --port '$port' --key /root/.ssh/liars_policy_sync_ed25519 --user policy-sync --destination-path /srv/cfr30_full_recursive_inbox --interval 60 --stop-when-training-complete >> '$run/publisher.log' 2>&1"
