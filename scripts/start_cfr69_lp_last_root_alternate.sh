#!/usr/bin/env bash
set -euo pipefail
cd /root/liars_poker

run=artifacts/cfr69_guarded_lp_from_p22_20261021
if tmux has-session -t cfr69_lp_p23_root63_ds 2>/dev/null; then
  echo "Alternate root-63 solve already running"
  exit 0
fi

# Write to a separate _ds file; never race the main IPM worker for P23.npy.
tmux new-session -d -s cfr69_lp_p23_root63_ds \
  "cd /root/liars_poker; CFR69_RUN='$run' CFR69_FIRST_ONLY_FROM=1 CFR69_LP_METHOD=highs-ds CFR69_LP_TIME_LIMIT=7200 CFR69_LP_OUTPUT_SUFFIX=_ds OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 CUDA_VISIBLE_DEVICES= /venv/main/bin/python -u scripts/solve_cfr69_guarded_lp_worker.py 23 63 100 from_previous >> '$run/lp_workers/P23/alternate_root63_ds.log' 2>&1"
echo "Alternate highs-ds solve started for root (0,4)"
