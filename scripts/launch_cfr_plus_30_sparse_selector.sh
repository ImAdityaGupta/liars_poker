#!/usr/bin/env bash
set -euo pipefail

cd /root/liars_poker
root=${1:-/root/liars_poker/artifacts/cfr30_sparse_selector_20261013}
python=${PYTHON:-/root/liars_poker/.venv/bin/python}
stop_minutes=${STOP_MINUTES:-65}
mkdir -p "$root/prefix" "$root/sparse_uniform" "$root/sparse_guided"

common=(--fork-training-minutes 5 --snapshot-minutes 15 --roots-by-iteration)

"$python" -u scripts/run_cfr_plus_30_action_value_fork.py \
  --arm prefix --full-expansion --run-dir "$root/prefix" \
  "${common[@]}" --stop-training-minutes 5 \
  >> "$root/prefix/train.log" 2>&1

for arm in sparse_uniform sparse_guided; do
  "$python" -u scripts/run_cfr_plus_30_action_value_fork.py \
    --arm "$arm" --run-dir "$root/$arm" \
    --source-checkpoint "$root/prefix/latest_checkpoint.pt" \
    "${common[@]}" --stop-training-minutes "$stop_minutes" \
    >> "$root/$arm/train.log" 2>&1
done

touch "$root/ALL_DONE"
"$python" -u scripts/evaluate_cfr_plus_30_precise.py queue \
  --output-root "$root" --device cuda --workers 2 --shards 20 --sweeps 58 \
  >> "$root/evaluate.log" 2>&1
