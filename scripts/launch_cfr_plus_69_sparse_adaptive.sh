#!/usr/bin/env bash
set -euo pipefail

cd /root/liars_poker
run_dir=${RUN_DIR:-/root/liars_poker/artifacts/cfr_plus_69_sparse_adaptive/$(date -u +%Y%m%d-%H%M%S)}
python=${PYTHON:-/venv/main/bin/python}
run_hours=${RUN_HOURS:-12}
mkdir -p "$run_dir"
echo "run_dir: $run_dir"
echo "pause with: touch $run_dir/PAUSE"
set -o pipefail
timeout --signal=TERM --kill-after=30m "${run_hours}h" \
  "$python" -u scripts/run_cfr_plus_69_sparse_adaptive.py --run-dir "$run_dir" \
  2>&1 | tee -a "$run_dir/train.log"
