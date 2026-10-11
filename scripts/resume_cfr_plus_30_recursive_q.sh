#!/usr/bin/env bash
set -euo pipefail

cd /root/liars_poker
root=${1:-/root/liars_poker/artifacts/cfr30_recursive_q_20261010}
python=/root/liars_poker/.venv/bin/python
script=scripts/run_cfr_plus_30_action_value_fork.py

rm -f "$root/own/PAUSE" "$root/recursive/PAUSE"

"$python" -u "$script" --arm own --run-dir "$root/own" \
  --source-checkpoint "$root/prefix/latest_checkpoint.pt" \
  --fork-training-minutes 5 --snapshot-minutes 30 \
  --stop-training-minutes 120 >> "$root/own/train.log" 2>&1

"$python" -u "$script" --arm recursive --run-dir "$root/recursive" \
  --source-checkpoint "$root/prefix/latest_checkpoint.pt" \
  --fork-training-minutes 5 --snapshot-minutes 30 \
  --stop-training-minutes 120 >> "$root/recursive/train.log" 2>&1
