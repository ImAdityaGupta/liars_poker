#!/usr/bin/env bash
set -euo pipefail
cd /root/liars_poker
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
run=artifacts/showdown_rank6_2v2_20261027
mkdir -p "$run"
if tmux has-session -t showdown_r6_2v2 2>/dev/null; then
  echo 'Showdown training session already exists; refusing duplicate.'
  exit 1
fi
tmux new-session -d -s showdown_r6_2v2 "/venv/main/bin/python -u scripts/run_showdown_publication_loop.py --config configs/neural_cfr_plus/showdown_rank6_2v2.json --run-dir $run --games 1048576 --final-games 1048576 >> $run/run.log 2>&1"
if ! tmux has-session -t showdown_r6_monitor 2>/dev/null; then
  tmux new-session -d -s showdown_r6_monitor "/venv/main/bin/python -u -m liars_poker.eval.neural_run_monitor --run-dir $run --port 18804 >> $run/monitor.log 2>&1"
fi
echo 'Started Showdown 2v2 publication loop and monitor on 18804.'
