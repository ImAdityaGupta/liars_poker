#!/usr/bin/env bash
set -euo pipefail
cd /root/liars_poker

run=artifacts/cfr69_headroom_top25_20261021
mkdir -p "$run"
if tmux has-session -t cfr69_headroom_top25_eval 2>/dev/null; then
  echo "Headroom evaluation already running"
  exit 0
fi
tmux new-session -d -s cfr69_headroom_top25_eval \
  "cd /root/liars_poker; CFR69_FIRST_ONLY_FROM=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 /venv/main/bin/python -u scripts/evaluate_cfr69_headroom_top25.py --source artifacts/cfr69_guarded_lp_from_p22_20261021 --target '$run' --roots 25 --timeout-hours 8 >> '$run/evaluation.log' 2>&1"
echo "Waiting for target roots and P23 baseline, then evaluating in $run"
