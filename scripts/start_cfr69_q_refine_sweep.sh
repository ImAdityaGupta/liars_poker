#!/usr/bin/env bash
set -euo pipefail
cd /root/liars_poker
export PYTHONPATH=/root/liars_poker

root=artifacts/cfr69_q_refine_sweep_20261023
blueprint=artifacts/cfr69_opening_rollout_bench_20261020/base_policy
snapshot=artifacts/cfr69_p2_nested_meta_20261023/solve_q01/snapshot_02000
base_table=artifacts/cfr69_nested_meta_20261021/leaf_table_bj_16
mkdir -p "$root"
indices=()
for ((i=198; i<208; i++)); do indices+=("$i"); done

run_case() {
  local workers=$1 cap=$2 group=$3
  local tag="w${workers}_c${cap}_g${group}"
  local out="$root/$tag"
  echo "START $tag $(date -u +%FT%TZ)"
  if /venv/main/bin/python -u scripts/build_cfr69_p2_p1_d1_column.py \
    --blueprint "$blueprint" --snapshot "$snapshot" \
    --base-table "$base_table" --output "$out" \
    --indices "${indices[@]}" --reps 1 --workers "$workers" \
    --checkpoint-every 1 --fetch-mode vectorized \
    --max-batch-histories "$cap" --responder-history-batch "$group" \
    > "$root/$tag.log" 2>&1; then
    echo "DONE $tag $(date -u +%FT%TZ)"
    cat "$out/metrics.json"
  else
    echo "FAILED $tag $(date -u +%FT%TZ)"
    tail -n 8 "$root/$tag.log"
  fi
}

# Bracket the measured best cap on both sides, then test larger choice groups.
for cap in 128 256 1024 2048; do run_case 8 "$cap" 32; done
for group in 64 128 256; do run_case 8 512 "$group"; done

# Explicit high-side probes. Timeout bounds the cost of a pathological case.
for spec in '128 8192' '256 16384'; do
  read -r group cap <<< "$spec"
  tag="high_g${group}_c${cap}"
  echo "START $tag $(date -u +%FT%TZ)"
  if timeout 180s /venv/main/bin/python -u scripts/build_cfr69_p2_p1_d1_column.py \
    --blueprint "$blueprint" --snapshot "$snapshot" \
    --base-table "$base_table" --output "$root/$tag" \
    --indices 198 --reps 1 --workers 1 --worker-id 0 \
    --checkpoint-every 1 --fetch-mode vectorized \
    --max-batch-histories "$cap" --responder-history-batch "$group" \
    > "$root/$tag.log" 2>&1; then
    echo "DONE $tag $(date -u +%FT%TZ)"
    cat "$root/$tag/worker_0.json"
  else
    echo "FAILED_OR_TIMED_OUT $tag $(date -u +%FT%TZ)"
    tail -n 8 "$root/$tag.log"
  fi
done
