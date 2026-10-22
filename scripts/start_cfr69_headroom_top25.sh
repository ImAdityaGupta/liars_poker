#!/usr/bin/env bash
set -euo pipefail
cd /root/liars_poker

run=artifacts/cfr69_headroom_top25_20261021
mkdir -p "$run"

# The earlier one-root pilot is independent of the training run.
if tmux has-session -t cfr69_headroom_50 2>/dev/null; then
  tmux kill-session -t cfr69_headroom_50
fi

for shard in 0 1 2; do
  session="cfr69_headroom_top25_${shard}"
  if tmux has-session -t "$session" 2>/dev/null; then
    continue
  fi
  tmux new-session -d -s "$session" \
    "cd /root/liars_poker; CFR69_FIRST_ONLY_FROM=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 CUDA_VISIBLE_DEVICES= /venv/main/bin/python -u scripts/run_cfr69_headroom_top_panel.py --source artifacts/cfr69_guarded_lp_from_p22_20261021 --out '$run' --roots 25 --shard '$shard' --shards 3 --tau 0.02 --beta 0.5 --method highs-ipm --time-limit 3600 >> '$run/shard_${shard}.log' 2>&1"
done

tmux ls | grep cfr69_headroom_top25
