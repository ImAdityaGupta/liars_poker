#!/usr/bin/env bash
set -euo pipefail
cd /root/liars_poker
export PYTHONPATH=/root/liars_poker

root=artifacts/cfr69_q_worker_sweep_20261023
blueprint=artifacts/cfr69_opening_rollout_bench_20261020/base_policy
snapshot=artifacts/cfr69_p2_nested_meta_20261023/solve_q01/snapshot_02000
base_table=artifacts/cfr69_nested_meta_20261021/leaf_table_bj_16
mkdir -p "$root"
indices=()
for ((i=198; i<208; i++)); do indices+=("$i"); done

run_case() {
  local mode=$1 workers=$2 cap=$3 group=$4
  local tag="${mode}_w${workers}_c${cap}_g${group}"
  local out="$root/$tag"
  if [[ -e "$out" ]]; then
    echo "Refusing to overwrite $out" >&2
    exit 1
  fi
  echo "START $tag $(date -u +%FT%TZ)"
  /venv/main/bin/python -u scripts/build_cfr69_p2_p1_d1_column.py \
    --blueprint "$blueprint" --snapshot "$snapshot" \
    --base-table "$base_table" --output "$out" \
    --indices "${indices[@]}" --reps 1 --workers "$workers" \
    --checkpoint-every 1 --fetch-mode "$mode" \
    --max-batch-histories "$cap" --responder-history-batch "$group" \
    > "$root/$tag.log" 2>&1
  echo "DONE $tag $(date -u +%FT%TZ)"
  cat "$out/metrics.json"
}

for workers in 1 2 4 6 8 10; do
  run_case original "$workers" 32 32
done
for workers in 1 4 8; do
  run_case vectorized "$workers" 512 32
done
for workers in 4 8; do
  run_case vectorized "$workers" 4096 32
done
