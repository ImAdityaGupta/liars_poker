#!/usr/bin/env bash
set -euo pipefail
cd /root/liars_poker
export PYTHONPATH=/root/liars_poker
for target in p04 mix25 mix50; do
  out="artifacts/cfr69_corrected_d1_${target}_20261021"
  mkdir -p "$out"
  if [[ -f "$out/score.json" ]]; then
    echo "Skipping completed $target"
    continue
  fi
  echo "Starting $target at $(date -u +%Y-%m-%dT%H:%M:%SZ)"
  /venv/main/bin/python -u scripts/rescore_cfr69_overlay_d1.py \
    --target "$target" --out "$out" --replicates 64 --games 16384 \
    > "$out/run.log" 2>&1
  echo "Completed $target at $(date -u +%Y-%m-%dT%H:%M:%SZ)"
done
