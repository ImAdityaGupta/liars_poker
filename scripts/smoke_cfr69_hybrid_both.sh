#!/usr/bin/env bash
set -euo pipefail
cd /root/liars_poker
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 CFR69_FORK_TMPDIR=/dev/shm
args=(--run /dev/shm/cfr69_hybrid_both_runner_smoke_20261026 --prefix-mode p1 --hybrid-both
 --b artifacts/cfr69_opening_rollout_bench_20261020/base_policy
 --j artifacts/cfr69_opening_rollout_bench_20261020/j_policy
 --m artifacts/cfr69_nested_meta_20261021/solve_m10/snapshot_06000
 --r artifacts/cfr69_r_meta_20261024/solve_r06/snapshot_02000
 --batch 128 --p2-batch 128 --batch-ceilings 2048 4096 --eval-games 256 --eval-batch 256 --snapshot-interval 500 --smoke)
/venv/main/bin/python -u scripts/run_cfr69_neural_suffix.py "${args[@]}" --max-iterations 2
/venv/main/bin/python -u scripts/run_cfr69_neural_suffix.py "${args[@]}" --max-iterations 3
