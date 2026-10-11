#!/usr/bin/env bash
set -euo pipefail

cd /root/liars_poker
mkdir -p artifacts/cfr_plus_18_action_baseline_pilot
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

for arm in none call; do
    /venv/main/bin/python -u scripts/run_cfr_plus_18_action_baseline_pilot.py \
        --arm "$arm" \
        --output-root artifacts/cfr_plus_18_action_baseline_pilot \
        --minutes 20 \
        --snapshot-minutes 10 \
        --roots 512 \
        --batch 512 \
        --fit-steps 2000 \
        --fit-batch 8192 \
        --seed 17 \
        2>&1 | tee -a "artifacts/cfr_plus_18_action_baseline_pilot/${arm}.log"
done
