#!/bin/bash
set -euo pipefail
cd /root/liars_poker
export CUBLAS_WORKSPACE_CONFIG=:4096:8
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
out=artifacts/pbs55_refresh4_learning_20261107
mkdir -p "$out"
for attempt in 1 2 3; do
  if /venv/main/bin/python -u scripts/run_pbs55_refresh_learning.py >> "$out/runner.log" 2>&1; then
    exit 0
  fi
  if [ "$attempt" -lt 3 ]; then sleep 15; fi
done
exit 1
