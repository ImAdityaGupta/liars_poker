#!/usr/bin/env bash
set -euo pipefail
cd /root/liars_poker

root=artifacts/cfr69_nested_meta_20261021
out=artifacts/cfr69_selective_two_step_20261022
mkdir -p "$out"

# The final M08 solve, sweep, and evaluation own the 5090 until they finish.
while tmux has-session -t cfr69_nested_meta_auto 2>/dev/null; do
  sleep 30
done
if [[ ! -f "$root/evaluation_m08/metrics.json" ]]; then
  echo "M08 ended without final evaluation; refusing to start the attacker run" >&2
  exit 1
fi

for target in pure_b p22_b m02 m07; do
  echo "Starting selective two-step evaluation: $target"
  /venv/main/bin/python -u scripts/evaluate_cfr69_selective_two_step.py \
    --blueprint artifacts/cfr69_opening_rollout_bench_20261020/base_policy \
    --p22 artifacts/cfr69_meta_20261020/iteration_21/opening_policy.npy \
    --run-root "$root" --target "$target" --output "$out/$target" \
    --replicates 16 --games 8192 --batch 1024 \
    --top-raises 2 --epsilon 0.005 --min-opening-mass 0.02 \
    >> "$out/$target.log" 2>&1
  echo "Completed selective two-step evaluation: $target"
done
echo "All four policies evaluated"
