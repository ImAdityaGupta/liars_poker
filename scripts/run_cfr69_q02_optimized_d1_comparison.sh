#!/usr/bin/env bash
set -euo pipefail
cd /root/liars_poker
export PYTHONPATH=/root/liars_poker
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export NUMPY_MADVISE_HUGEPAGE=0

root=artifacts/cfr69_p2_nested_meta_20261023
blueprint=artifacts/cfr69_opening_rollout_bench_20261020/base_policy
base_table=artifacts/cfr69_nested_meta_20261021/leaf_table_bj_16
q02=$root/solve_q02/snapshot_02000
column=$root/leaf_table_p1_d1_q02
audit=$root/q02_d1q02_restricted_audit.json

if [[ ! -f "$column/metrics.json" ]]; then
  echo 'stage: complete D1(Q02) continuation column'
  time /venv/main/bin/python -u scripts/build_cfr69_p2_p1_d1_column.py \
    --blueprint "$blueprint" --snapshot "$q02" \
    --base-table "$base_table" --output "$column" \
    --reps 16 --workers 8 --checkpoint-every 5 \
    --max-new-items-per-worker 256 \
    --fetch-mode gpu_features --choice-kernel native \
    --draw-buffer reuse --group-kernel native \
    --cache-mode reset --max-batch-histories 512
fi

echo 'stage: optimize P1 early moves against Q02 and frozen D1(Q02)'
time /venv/main/bin/python -u scripts/audit_cfr69_q_restricted_value.py \
  --blueprint "$blueprint" --base-table "$base_table" \
  --p2-table "$root/leaf_table_p1_base_16" \
  --d1-column "$column/values.npy" --snapshot "$q02" \
  --d1-only --output "$audit"

echo 'stage: replay optimized attacker in complete games'
time /venv/main/bin/python -u scripts/audit_cfr69_q_d1_leaf_policy.py \
  --blueprint "$blueprint" --responder-snapshot "$q02" \
  --defender-snapshot "$q02" \
  --early-policy "$root/q02_d1q02_restricted_audit_policy_0.npz" \
  --games 65536 --batch 2048 --seed 20261124 \
  --output "$root/q02_d1q02_optimized_early_wholegame.json"
