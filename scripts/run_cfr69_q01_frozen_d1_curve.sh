#!/usr/bin/env bash
set -euo pipefail
cd /root/liars_poker
export PYTHONPATH=/root/liars_poker
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1

root=artifacts/cfr69_p2_nested_meta_20261023
out=$root/q01_frozen_d1_early_curve_20261024
blueprint=artifacts/cfr69_opening_rollout_bench_20261020/base_policy
base=artifacts/cfr69_nested_meta_20261021/leaf_table_bj_16
column=$root/leaf_table_p1_d1_q01/values.npy
final=$root/solve_q01/snapshot_02000
mkdir -p "$out"

snapshots=()
for iteration in 00200 00400 00600 00800 01000 01200 01400 01600 01800 02000; do
  snapshots+=(--snapshot "$root/solve_q01/snapshot_$iteration")
done

if [[ ! -f "$out/restricted.json" ]]; then
  /venv/main/bin/python -u scripts/audit_cfr69_q_restricted_value.py \
    --blueprint "$blueprint" --base-table "$base" \
    --p2-table "$root/leaf_table_p1_base_16" \
    --d1-column "$column" --d1-only \
    "${snapshots[@]}" --output "$out/restricted.json"
fi

/venv/main/bin/python -u scripts/evaluate_cfr69_q01_frozen_d1_curve.py \
  --blueprint "$blueprint" --responder-snapshot "$final" \
  --defender-root "$root/solve_q01" \
  --early-root "$out" --output "$out"
