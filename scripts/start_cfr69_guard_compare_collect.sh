#!/usr/bin/env bash
set -euo pipefail
cd /root/liars_poker
name=cfr69_guard_compare_collect
if tmux has-session -t "$name" 2>/dev/null; then
  echo "$name already running"
  exit 1
fi
out=artifacts/cfr69_guard_compare_responder_20261020
mkdir -p "$out"
tmux new-session -d -s "$name" \
  "cd /root/liars_poker && OPENBLAS_NUM_THREADS=1 /venv/main/bin/python -u -m scripts.collect_cfr69_lp_responder_values --candidate artifacts/cfr69_guard_objective_20261020_full --out $out --start-index 1 --end-index 100 > $out/collect.log 2>&1"
tmux has-session -t "$name"
echo "Started $name"
