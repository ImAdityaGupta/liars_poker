#!/usr/bin/env bash
set -euo pipefail

repo=/root/liars_poker_20261001
out=/root/liars_poker/artifacts/cfr_plus_18_search_at_play_time/pilot_20261005
policy=/root/liars_poker/artifacts/cfr_plus_18_neural_o4_cpu/main_20261001/neural_o4_k4096/policy_snapshots/0015m/average_policy
batch=${1:-8}
session="cfr18searchpilot${batch}"
mkdir -p "$out"
test -f "$policy/metadata.json"
if tmux has-session -t "$session" 2>/dev/null; then
    echo "$session already running"
    exit 0
fi
tmux new-session -d -s "$session" \
  "cd '$repo' && OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 .venv/bin/python -u scripts/pilot_cfr_plus_18_search_at_play_time.py --policy '$policy' --output '$out/results_${batch}.json' --iterations 100 500 2000 --batch '$batch' > '$out/pilot_${batch}.log' 2>&1"
echo "Pilot started: $out/pilot_${batch}.log"
