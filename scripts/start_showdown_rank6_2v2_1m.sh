#!/usr/bin/env bash
set -euo pipefail
cd /root/liars_poker
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
source_run=artifacts/showdown_rank6_2v2_20261027
run=artifacts/showdown_rank6_2v2_1m_20261028
test -f "$source_run/latest_checkpoint.pt.zst"
if tmux has-session -t showdown_r6_2v2_1m 2>/dev/null; then
  echo 'Continuation session already exists; refusing duplicate.'
  exit 1
fi
mkdir -p "$run"
tmux new-session -d -s showdown_r6_2v2_1m "/venv/main/bin/python -u scripts/run_showdown_publication_loop.py --config configs/neural_cfr_plus/showdown_rank6_2v2_1m.json --run-dir $run --fork-from $source_run --boundaries 2500 3000 3500 4000 --games 1048576 --final-games 1048576 >> $run/run.log 2>&1"
echo 'Started saved-policy continuation with 1m intended edges/update and 500-update publication intervals.'
