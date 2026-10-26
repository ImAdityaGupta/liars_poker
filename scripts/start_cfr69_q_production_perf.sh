#!/usr/bin/env bash
set -euo pipefail
cd /root/liars_poker
export PYTHONPATH=/root/liars_poker

cap=${1:?network history cap required}
group=${2:?responder group size required}
workers=${3:-8}
root="artifacts/cfr69_q_production_perf_20261023_c${cap}_g${group}_w${workers}"
blueprint=artifacts/cfr69_opening_rollout_bench_20261020/base_policy
q_snapshot=artifacts/cfr69_p2_nested_meta_20261023/solve_q01/snapshot_02000
m_snapshot=artifacts/cfr69_nested_meta_20261021/solve_m08/snapshot_04000
base_table=artifacts/cfr69_nested_meta_20261021/leaf_table_bj_16
mkdir -p "$root"
indices=()
for ((i=198; i<206; i++)); do indices+=("$i"); done

for mode in original vectorized; do
  out="$root/$mode"
  echo "START Q $mode $(date -u +%FT%TZ)"
  /venv/main/bin/python -u scripts/build_cfr69_p2_p1_d1_column.py \
    --blueprint "$blueprint" --snapshot "$q_snapshot" \
    --base-table "$base_table" --output "$out" \
    --indices "${indices[@]}" --reps 16 --workers "$workers" \
    --checkpoint-every 1 --fetch-mode "$mode" \
    --max-batch-histories "$cap" --responder-history-batch "$group" \
    > "$root/$mode.log" 2>&1
  echo "DONE Q $mode $(date -u +%FT%TZ)"
  cat "$out/metrics.json"
done
/venv/main/bin/python scripts/compare_cfr69_q_fetch_modes.py \
  "$root/original" "$root/vectorized" | tee "$root/correctness.log"

echo "START M root198 $(date -u +%FT%TZ)"
/venv/main/bin/python -u scripts/build_cfr69_nested_full_d1_column.py \
  --blueprint "$blueprint" --snapshot "$m_snapshot" \
  --base-table "$base_table" --output "$root/m_root198" \
  --indices 198 --reps 16 --workers 1 --checkpoint-every 1 \
  > "$root/m_root198.log" 2>&1
echo "DONE M root198 $(date -u +%FT%TZ)"
cat "$root/m_root198/metrics.json"
