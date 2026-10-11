#!/usr/bin/env bash
set -euo pipefail

repo=/root/liars_poker
run_dir="$repo/artifacts/cfr30_5090_inverse_rebalanced_20261006"
session=cfr30_5090_train

test -x "$repo/.venv/bin/python"
test -f "$run_dir/latest_checkpoint.pt"
if test -e "$run_dir/PAUSE"; then
  echo "Training is paused: remove $run_dir/PAUSE before starting" >&2
  exit 1
fi
if tmux has-session -t "$session" 2>/dev/null; then
  echo "$session is already running"
else
  tmux new-session -d -s "$session" \
    "cd '$repo' && .venv/bin/python -u scripts/run_cfr_plus_30_5090.py --run-dir '$run_dir' >> '$run_dir/train.log' 2>&1"
  echo "Started $session; log: $run_dir/train.log"
fi
bash "$repo/scripts/start_cfr_plus_30_policy_delivery.sh" "$run_dir"
