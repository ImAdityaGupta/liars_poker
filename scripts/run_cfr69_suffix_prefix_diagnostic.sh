#!/usr/bin/env bash
set -euo pipefail
cd /root/liars_poker
if tmux has-session -t =cfr69_neural_suffix 2>/dev/null; then
  echo 'Training must finish its checkpointed pause first.' >&2
  exit 1
fi
resume_training() {
  if ! tmux has-session -t =cfr69_neural_suffix 2>/dev/null; then
    tmux new-session -d -s cfr69_neural_suffix 'bash scripts/start_cfr69_neural_suffix.sh >> artifacts/cfr69_neural_suffix_20261025/train.log 2>&1'
  fi
}
trap resume_training EXIT
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
/venv/main/bin/python -u scripts/diagnose_cfr69_suffix_fixed_prefix.py \
  --b artifacts/cfr69_opening_rollout_bench_20261020/base_policy \
  --suffix artifacts/cfr69_neural_suffix_20261025/snapshots/00001100i/average_policy \
  --m artifacts/cfr69_nested_meta_20261021/solve_m10/snapshot_06000 \
  --r artifacts/cfr69_r_meta_20261024/solve_r06/snapshot_02000 \
  --out artifacts/cfr69_suffix_prefix_diagnostic_20261025 --games 65536 --batch 4096
