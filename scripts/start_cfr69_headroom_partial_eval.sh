#!/usr/bin/env bash
set -euo pipefail
cd /root/liars_poker
run=artifacts/cfr69_headroom_partial6_20261021
mkdir -p "$run"
if tmux has-session -t cfr69_headroom_partial6_eval 2>/dev/null; then
  echo "Partial evaluation already running"
  exit 0
fi
tmux new-session -d -s cfr69_headroom_partial6_eval \
  "cd /root/liars_poker; CFR69_FIRST_ONLY_FROM=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 /venv/main/bin/python -u scripts/evaluate_cfr69_headroom_partial.py --source artifacts/cfr69_guarded_lp_from_p22_20261021 --target artifacts/cfr69_headroom_top25_20261021 --out '$run' --indices 0 2 3 5 6 8 >> '$run/run.log' 2>&1"
echo "Partial six-root whole-game evaluation started in $run"
