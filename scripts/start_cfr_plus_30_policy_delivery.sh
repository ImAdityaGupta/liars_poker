#!/usr/bin/env bash
set -euo pipefail

repo=/root/liars_poker
run_dir=${1:?Usage: start_cfr_plus_30_policy_delivery.sh RUN_DIR}
session=cfr30_policy_delivery

test -d "$run_dir"
test -x "$repo/.venv/bin/python"
test -f /root/.ssh/liars_policy_sync_ed25519
if tmux has-session -t "$session" 2>/dev/null; then
  echo "$session is already running"
  exit 0
fi

tmux new-session -d -s "$session" \
  "cd '$repo' && .venv/bin/python -u scripts/publish_cfr_plus_30_snapshots.py --run-dir '$run_dir' >> '$run_dir/policy_delivery.log' 2>&1"
echo "Started $session; log: $run_dir/policy_delivery.log"
