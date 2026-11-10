#!/usr/bin/env bash
set -euo pipefail
cd /root/liars_poker
if tmux has-session -t pbs69_eval_optimization 2>/dev/null; then exit 1; fi
tmux new-session -d -s pbs69_eval_optimization 'cd /root/liars_poker && /venv/main/bin/python -m pytest -q tests/test_pbs_match_controls.py tests/test_pbs69.py tests/test_pbs69_eval_budget.py > artifacts/pbs69_20261105/eval_optimization/claim_order.log 2>&1 && /venv/main/bin/python -u scripts/check_pbs69_claim_order.py >> artifacts/pbs69_20261105/eval_optimization/claim_order.log 2>&1 && /venv/main/bin/python -u scripts/benchmark_pbs69_pool.py --confirm --claim-order >> artifacts/pbs69_20261105/eval_optimization/claim_order.log 2>&1'
