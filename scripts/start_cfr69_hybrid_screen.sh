#!/usr/bin/env bash
set -euo pipefail
cd /root/liars_poker
RUN=artifacts/cfr69_hybrid_screen_20261026
mkdir -p "$RUN"
exec 9>"$RUN/runner.lock"
flock -n 9 || { echo 'Screen runner already holds the lock'; exit 1; }
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 CFR69_FORK_TMPDIR=/dev/shm
if ! tmux has-session -t =cfr69_hybrid_screen_dashboard 2>/dev/null; then
 tmux new-session -d -s cfr69_hybrid_screen_dashboard "/venv/main/bin/python -u scripts/monitor_cfr69_hybrid_screen.py --root $RUN --port 18798 >> $RUN/dashboard.log 2>&1"
fi
exec /venv/main/bin/python -u scripts/run_cfr69_hybrid_screen.py --root "$RUN" >> "$RUN/runner.log" 2>&1
