#!/bin/bash
set -euo pipefail
cd /root/liars_poker
export CUBLAS_WORKSPACE_CONFIG=:4096:8
out=artifacts/pbs55_search_budget_round49_precision_20261107
mkdir -p "$out"
for attempt in 1 2 3; do
  if /venv/main/bin/python -u scripts/run_pbs55_search_budget_precision.py >> "$out/runner.log" 2>&1; then
    exit 0
  fi
  if [ "$attempt" -lt 3 ]; then sleep 15; fi
done
exit 1
