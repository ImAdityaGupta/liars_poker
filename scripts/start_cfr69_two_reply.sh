#!/usr/bin/env bash
set -euo pipefail
cd /root/liars_poker
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMPY_MADVISE_HUGEPAGE=0
root=artifacts/cfr69_two_reply_attack_20261026
py=/venv/main/bin/python
test -f "$root/checks.json"
if ! tmux has-session -t =cfr69_two_reply_dashboard 2>/dev/null; then
 tmux new-session -d -s cfr69_two_reply_dashboard "$py -u scripts/monitor_cfr69_two_reply.py --root $root --port 18803 > $root/dashboard.log 2>&1"
fi
if ! tmux has-session -t =cfr69_two_reply 2>/dev/null; then
 tmux new-session -d -s cfr69_two_reply "$py -u scripts/run_cfr69_two_reply_queue.py --root $root > $root/run.log 2>&1"
fi
