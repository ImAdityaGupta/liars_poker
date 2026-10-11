#!/usr/bin/env bash
set -euo pipefail

cd /root/liars_poker
root=${1:?Usage: launch_cfr_plus_30_action_value_fork.sh RUN_ROOT}
fork_stop_minutes=${2:-60}
mkdir -p "$root/prefix" "$root/c0" "$root/cq"
python=/root/liars_poker/.venv/bin/python
script=scripts/run_cfr_plus_30_action_value_fork.py

"$python" -u "$script" --arm prefix --run-dir "$root/prefix" \
  --stop-training-minutes 30 >> "$root/prefix/train.log" 2>&1
"$python" -u "$script" --arm c0 --run-dir "$root/c0" \
  --source-checkpoint "$root/prefix/latest_checkpoint.pt" \
  --stop-training-minutes "$fork_stop_minutes" >> "$root/c0/train.log" 2>&1
"$python" -u "$script" --arm cq --run-dir "$root/cq" \
  --source-checkpoint "$root/prefix/latest_checkpoint.pt" \
  --stop-training-minutes "$fork_stop_minutes" >> "$root/cq/train.log" 2>&1
