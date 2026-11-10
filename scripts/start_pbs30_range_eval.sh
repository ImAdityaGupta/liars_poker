#!/usr/bin/env bash
set -euo pipefail
cd /root/liars_poker
/venv/main/bin/python -m pytest -q -p no:cacheprovider tests/test_pbs30_range_eval.py tests/test_pbs30.py
if tmux has-session -t pbs30_range_eval 2>/dev/null; then
  echo 'Range benchmark already running'; exit 1
fi
if [ -e artifacts/pbs30_20261104/main/PAUSE_PRECISION ]; then
  echo 'Existing pause flag; refusing to override'; exit 1
fi
printf '%s\n' range_eval_benchmark > artifacts/pbs30_20261104/main/PAUSE_PRECISION
tmux new-session -d -s pbs30_range_eval 'cd /root/liars_poker; /venv/main/bin/python -u scripts/benchmark_pbs30_range_eval.py >> artifacts/pbs30_20261104/main/range_eval.log 2>&1; exec /venv/main/bin/python -u scripts/run_pbs30_eval_precision.py >> artifacts/pbs30_20261104/main/precision_eval.log 2>&1'
tmux ls
