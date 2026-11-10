#!/bin/bash
set -euo pipefail
cd /root/liars_poker
export CUBLAS_WORKSPACE_CONFIG=:4096:8
out=artifacts/pbs55_search_budget_round49_20261107
mkdir -p "$out"
# The runner waits on the same GPU owner lock as training. The PAUSE marker
# makes training save and release that lock at the next round boundary.
/venv/main/bin/python -u scripts/run_pbs55_search_budget_comparison.py --smoke --games 4 --budgets 8 16 32 --out "${out}/smoke" >> "$out/smoke.log" 2>&1
exec /venv/main/bin/python -u scripts/run_pbs55_search_budget_comparison.py >> "$out/runner.log" 2>&1
