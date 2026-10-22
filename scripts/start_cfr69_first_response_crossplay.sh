#!/usr/bin/env bash
set -euo pipefail
cd /root/liars_poker
export PYTHONPATH=/root/liars_poker
root=artifacts/cfr69_first_response_crossplay_20261021
mkdir -p "$root"
for attacker in p22_b p01 p04 guarded100; do
  out="$root/$attacker"
  mkdir -p "$out"
  if [[ -f "$out/result.json" ]]; then
    echo "Skipping completed $attacker"
    continue
  fi
  echo "Starting $attacker at $(date -u +%Y-%m-%dT%H:%M:%SZ)"
  if [[ "$attacker" == p22_b ]]; then
    targets=(p22_b p01 p04 guarded100)
  else
    targets=(p22_b "$attacker")
  fi
  /venv/main/bin/python -u scripts/diagnose_cfr69_first_response_crossplay.py \
    --attacker "$attacker" --targets "${targets[@]}" \
    --replicates 16 --games 16384 --out "$out" > "$out/run.log" 2>&1
  echo "Completed $attacker at $(date -u +%Y-%m-%dT%H:%M:%SZ)"
done
