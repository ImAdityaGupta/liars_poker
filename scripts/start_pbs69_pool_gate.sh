#!/usr/bin/env bash
set -euo pipefail
cd /root/liars_poker
if tmux has-session -t pbs69_eval_optimization 2>/dev/null; then exit 1; fi
tmux new-session -d -s pbs69_eval_optimization 'cd /root/liars_poker && /venv/main/bin/python -m pytest -q tests/test_pbs_match_controls.py tests/test_pbs30_range_eval.py tests/test_pbs69.py > artifacts/pbs69_20261105/eval_optimization/pool_gate.log 2>&1 && /venv/main/bin/python -u scripts/check_pbs69_dispatch.py >> artifacts/pbs69_20261105/eval_optimization/pool_gate.log 2>&1 && /venv/main/bin/python -u scripts/benchmark_pbs69_pool.py >> artifacts/pbs69_20261105/eval_optimization/pool_gate.log 2>&1 && /venv/main/bin/python -u scripts/benchmark_pbs69_pool.py --confirm >> artifacts/pbs69_20261105/eval_optimization/pool_gate.log 2>&1'
