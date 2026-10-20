#!/usr/bin/env bash
set -euo pipefail
cd /root/liars_poker
snapshot=${1:?Usage: benchmark_cfr69_depth1_queue.sh SNAPSHOT_DIRECTORY}
root=artifacts/cfr69_depth1_worker_sweep_20261016
for workers in 1 2 4 8; do
  output="$root/w$workers"
  mkdir -p "$output/incoming/D2M"
  if [[ ! -e "$output/incoming/D2M/00033500i" ]]; then
    ln -s "$(realpath "$snapshot")" "$output/incoming/D2M/00033500i"
  fi
  echo "workers=$workers"
  started=$(date +%s%N)
  /venv/main/bin/python -u \
    scripts/evaluate_cfr_plus_69_depth1_call_queue.py \
    --root "$output" --arm D2M --device cuda --workers "$workers" \
    --initial-games 1000 --final-games 5000 --batch-games 1000 --max-batches 5
  finished=$(date +%s%N)
  echo "total_wall_ms=$(((finished-started)/1000000))"
  sha256sum "$output/depth1_call/D2M/00033500i/games.jsonl"
done
