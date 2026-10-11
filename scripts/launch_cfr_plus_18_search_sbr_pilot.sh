#!/usr/bin/env bash
set -euo pipefail

repo=/root/liars_poker_20261001
out=/root/liars_poker/artifacts/cfr_plus_18_search_at_play_time/pilot_20261005/sbr_b2_corrected
policy=/root/liars_poker/artifacts/cfr_plus_18_neural_o4_cpu/main_20261001/neural_o4_k4096/policy_snapshots/0015m/average_policy
mkdir -p "$out"
test -f "$policy/metadata.json"
if tmux has-session -t cfr18sbrb2fixed 2>/dev/null; then
    echo 'cfr18sbrb2fixed already running'
    exit 0
fi
tmux new-session -d -s cfr18sbrb2fixed \
  "cd '$repo' && OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 .venv/bin/python -u scripts/pilot_cfr_plus_18_search_at_play_time.py --policy '$policy' --output '$out/results.json' --gadget sbr --full-search --iterations 500 --batch 512 > '$out/run.log' 2>&1"
echo "B2 SBR pilot started: $out/run.log"
