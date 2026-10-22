#!/usr/bin/env bash
set -euo pipefail
cd /root/liars_poker
run=artifacts/cfr69_guarded_lp_from_p22_20261021
out="$run/gpu_root63"
mkdir -p "$out"
if tmux has-session -t cfr69_gpu_root63 2>/dev/null; then
  echo "GPU root-63 pilot already running"
  exit 0
fi
tmux new-session -d -s cfr69_gpu_root63 \
  "cd /root/liars_poker; CFR69_FIRST_ONLY_FROM=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 /venv/main/bin/python -u scripts/pilot_cfr69_gpu_root63.py --source '$run' --out '$out' --iterations 500 --device cuda > '$out/run.log' 2>&1"
echo "GPU CFR+ root-63 pilot started"

