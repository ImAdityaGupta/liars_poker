#!/usr/bin/env bash
set -euo pipefail
cd /root/liars_poker
export PYTHONPATH=/root/liars_poker
export CUBLAS_WORKSPACE_CONFIG=:4096:8
OUT=artifacts/pbs69_20261105
test -s "$OUT/eval_optimization/pool_confirmation.json"
if tmux has-session -t pbs69_main 2>/dev/null; then exit 1; fi
if tmux has-session -t pbs69_eval_optimization 2>/dev/null; then
  echo 'Confirmation still running; do not contend for the GPU.'
  exit 1
fi
/venv/main/bin/python -m py_compile scripts/run_pbs69.py scripts/pbs69_precision_eval.py scripts/pbs69_eval_budget.py
if test -e "$OUT/main/PAUSE"; then
  mv "$OUT/main/PAUSE" "$OUT/main/PAUSE.before_precision_eval"
fi
tmux new-session -d -s pbs69_main "/venv/main/bin/python -u scripts/run_pbs69.py --hours 10 --precision-eval --continuous >> $OUT/main/run.log 2>&1"
