#!/usr/bin/env bash
set -euo pipefail

cd /root/liars_poker
root=${1:?Usage: launch_cfr_plus_30_recursive_q.sh RUN_ROOT}
stop_minutes=${2:-120}
python=/root/liars_poker/.venv/bin/python
script=scripts/run_cfr_plus_30_action_value_fork.py
mkdir -p "$root/prefix" "$root/own" "$root/recursive"

"$python" -u "$script" --arm prefix --run-dir "$root/prefix" \
  --fork-training-minutes 5 --snapshot-minutes 30 \
  --stop-training-minutes 5 >> "$root/prefix/train.log" 2>&1

for arm in own recursive; do
  "$python" -u "$script" --arm "$arm" --run-dir "$root/$arm" \
    --source-checkpoint "$root/prefix/latest_checkpoint.pt" \
    --fork-training-minutes 5 --snapshot-minutes 30 \
    --stop-training-minutes "$stop_minutes" >> "$root/$arm/train.log" 2>&1
done
