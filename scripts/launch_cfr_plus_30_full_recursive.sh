#!/usr/bin/env bash
set -euo pipefail

cd /root/liars_poker
root=${1:-/root/liars_poker/artifacts/cfr30_full_recursive_20261011}
python=/venv/main/bin/python
mkdir -p "$root/prefix" "$root/full_recursive"

"$python" -u scripts/run_cfr_plus_30_action_value_fork.py \
  --arm prefix --full-expansion --run-dir "$root/prefix" \
  --fork-training-minutes 5 --snapshot-minutes 30 \
  --stop-training-minutes 5 >> "$root/prefix/train.log" 2>&1

"$python" -u scripts/run_cfr_plus_30_action_value_fork.py \
  --arm full_recursive --full-expansion --run-dir "$root/full_recursive" \
  --source-checkpoint "$root/prefix/latest_checkpoint.pt" \
  --fork-training-minutes 5 --snapshot-minutes 30 \
  --stop-training-minutes 1200 >> "$root/full_recursive/train.log" 2>&1
