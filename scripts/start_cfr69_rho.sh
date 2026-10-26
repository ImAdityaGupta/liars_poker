#!/usr/bin/env bash
set -euo pipefail
cd /root/liars_poker
root=artifacts/cfr69_rho_meta_20261026
mkdir -p "$root"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMPY_MADVISE_HUGEPAGE=0
if ! tmux has-session -t =cfr69_rho_dashboard 2>/dev/null; then
    tmux new-session -d -s cfr69_rho_dashboard "/venv/main/bin/python -u scripts/monitor_cfr69_rho.py --root $root --port 18801 >> $root/dashboard.log 2>&1"
fi
if [[ ${1:-} == dashboard ]]; then exit 0; fi
if ! tmux has-session -t =cfr69_rho_meta 2>/dev/null; then
    tmux new-session -d -s cfr69_rho_meta "/venv/main/bin/python -u scripts/run_cfr69_rho_meta.py --root $root >> $root/train.log 2>&1"
fi
