#!/usr/bin/env bash
set -euo pipefail
cd /root/liars_poker
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMPY_MADVISE_HUGEPAGE=0
py=/venv/main/bin/python
root=artifacts/cfr69_mu_meta_20261026
test -f "$root/smoke_passed.json"
if ! tmux has-session -t =cfr69_mu_dashboard 2>/dev/null; then
  tmux new-session -d -s cfr69_mu_dashboard "$py -u scripts/monitor_cfr69_mu.py --root $root --port 18802 > $root/dashboard.log 2>&1"
fi
if ! tmux has-session -t =cfr69_mu 2>/dev/null; then
  tmux new-session -d -s cfr69_mu "$py -u scripts/run_cfr69_mu_meta.py --root $root > $root/run.log 2>&1"
fi
