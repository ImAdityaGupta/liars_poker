#!/bin/bash
set -euo pipefail
cd /root/liars_poker
export CUBLAS_WORKSPACE_CONFIG=:4096:8
out=artifacts/pbs55_search_budget_round49_extended_20261107
mkdir -p "$out"
exec /venv/main/bin/python -u scripts/run_pbs55_search_budget_comparison.py \
  --out "$out" --budgets 128 256 512 1024 2048 4096 \
  --reuse-from artifacts/pbs55_search_budget_round49_20261107 >> "$out/runner.log" 2>&1
