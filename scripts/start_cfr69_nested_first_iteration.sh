#!/usr/bin/env bash
set -euo pipefail
cd /root/liars_poker
root=artifacts/cfr69_nested_meta_20261021
table=$root/leaf_table_bj_16
solve=$root/solve
evaluation=$root/evaluation
blueprint=artifacts/cfr69_opening_rollout_bench_20261020/base_policy
j_policy=artifacts/cfr69_opening_rollout_bench_20261020/j_policy
mkdir -p "$solve" "$evaluation"

while ! grep -q '"status": "complete"' "$table/progress.json" 2>/dev/null ||
      [[ ! -f "$table/metrics.json" ]]; do
  sleep 20
done

set +e
/venv/main/bin/python -u scripts/run_cfr69_nested_table_first.py \
  --blueprint "$blueprint" --table "$table" --output "$solve" \
  --roots-per-player 32768000 --batch 32768 --value-batch 500000 \
  --seed 731 --checkpoint-every 50 --log-every 5 --snapshot-every 100 \
  2>&1 | tee "$solve/run.log"
code=${PIPESTATUS[0]}
set -e
if [[ $code -ne 0 ]]; then
  printf '{"stage":"solve","status":"failed","message":"See solve/run.log","exit_code":%s}\n' "$code" > "$solve/progress.json"
  exit "$code"
fi

set +e
/venv/main/bin/python -u scripts/evaluate_cfr69_nested_first.py \
  --blueprint "$blueprint" --j-policy "$j_policy" \
  --snapshot "$solve/snapshot_01000" --output "$evaluation" \
  --games 262144 --batch 2048 --seed 20261021 \
  --d1-replicates 8 --d1-games 8192 \
  2>&1 | tee "$evaluation/run.log"
code=${PIPESTATUS[0]}
set -e
if [[ $code -ne 0 ]]; then
  printf '{"stage":"evaluation","status":"failed","message":"See evaluation/run.log","exit_code":%s}\n' "$code" > "$evaluation/progress.json"
  exit "$code"
fi
