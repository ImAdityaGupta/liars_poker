#!/usr/bin/env bash
set -euo pipefail
cd /root/liars_poker
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
batch=${1:?Supply the selected benchmark batch size}
case "$batch" in 512|1024|2048|4096|8192) ;; *) exit 2;; esac
source_run=artifacts/showdown_rank6_2v2_1m_20261028
run=artifacts/showdown_rank6_2v2_2m_20261028
test -f "$source_run/latest_checkpoint.pt.zst"
if tmux has-session -t showdown_r6_2v2_2m 2>/dev/null; then
  echo 'Continuation session already exists; refusing duplicate.'
  exit 1
fi
mkdir -p "$run"
tmux new-session -d -s showdown_r6_2v2_2m "/venv/main/bin/python -u scripts/run_showdown_publication_loop.py --config configs/neural_cfr_plus/showdown_rank6_2v2_2m.json --run-dir $run --fork-from $source_run --traversal-batch-override $batch --boundaries 4250 --continuous --games 1048576 --final-games 1048576 >> $run/run.log 2>&1"
echo 'Started 2M-edge continuation; O4 and evaluation every 250 updates, continuing until paused.'
