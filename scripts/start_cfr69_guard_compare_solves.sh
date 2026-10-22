#!/usr/bin/env bash
set -euo pipefail
cd /root/liars_poker
out=artifacts/cfr69_guard_compare_solve_20261020
mkdir -p "$out"
boundaries=(1 13 25 37 49 61 73 85 100)
for ((i=0; i<8; i++)); do
  start=${boundaries[$i]}
  end=${boundaries[$((i+1))]}
  name="cfr69_guard_solve_${start}_${end}"
  if tmux has-session -t "$name" 2>/dev/null; then
    echo "$name already running"
    continue
  fi
  tmux new-session -d -s "$name" \
    "cd /root/liars_poker && OPENBLAS_NUM_THREADS=1 /venv/main/bin/python -u -m scripts.solve_cfr69_guard_compare --source artifacts/cfr69_guarded_first_response_v2_20261020 --new-option artifacts/cfr69_guard_compare_responder_20261020 --candidate artifacts/cfr69_guard_objective_20261020_full --out $out --start-index $start --end-index $end --wait-for-columns > $out/solve_${start}_${end}.log 2>&1"
  tmux has-session -t "$name"
  echo "Started $name"
done
