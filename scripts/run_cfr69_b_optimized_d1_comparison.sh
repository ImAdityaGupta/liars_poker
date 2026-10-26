#!/usr/bin/env bash
set -euo pipefail
cd /root/liars_poker
export PYTHONPATH=/root/liars_poker
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export NUMPY_MADVISE_HUGEPAGE=0

root=artifacts/cfr69_p2_nested_meta_20261023
blueprint=artifacts/cfr69_opening_rollout_bench_20261020/base_policy
base_table=artifacts/cfr69_nested_meta_20261021/leaf_table_bj_16
b_snapshot=$root/pure_b_first_reply
column=$root/leaf_table_p1_d1_b
audit=$root/b_d1b_restricted_audit.json
whole_game=$root/b_d1b_optimized_early_wholegame.json

if [[ ! -f "$column/metrics.json" ]]; then
  echo 'stage: build complete D1(B) continuation column'
  time /venv/main/bin/python -u scripts/build_cfr69_p2_p1_d1_column.py \
    --blueprint "$blueprint" --snapshot "$b_snapshot" \
    --base-table "$base_table" --output "$column" \
    --reps 16 --workers 8 --checkpoint-every 5 \
    --max-new-items-per-worker 256 \
    --fetch-mode gpu_features --choice-kernel native \
    --draw-buffer reuse --group-kernel native \
    --cache-mode reset --max-batch-histories 512
fi

echo 'stage: optimize P1 opening and first response against B and frozen D1(B)'
time /venv/main/bin/python -u scripts/audit_cfr69_q_restricted_value.py \
  --blueprint "$blueprint" --base-table "$base_table" \
  --p2-table "$root/leaf_table_p1_base_16" \
  --d1-column "$column/values.npy" --snapshot "$b_snapshot" \
  --d1-only --output "$audit"

echo 'stage: replay optimized attacker against B in complete games'
time /venv/main/bin/python -u scripts/audit_cfr69_q_d1_leaf_policy.py \
  --blueprint "$blueprint" --responder-snapshot "$b_snapshot" \
  --defender-snapshot "$b_snapshot" \
  --early-policy "$root/b_d1b_restricted_audit_policy_0.npz" \
  --games 262144 --batch 2048 --seed 20261124 \
  --output "$whole_game"
