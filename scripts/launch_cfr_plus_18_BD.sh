#!/usr/bin/env bash
set -euo pipefail

cd /root/liars_poker
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
output_root=artifacts/cfr_plus_18_action_baseline_followup
mkdir -p "$output_root"

for arm in B D; do
    /venv/main/bin/python -u scripts/run_cfr_plus_18_action_baseline_pilot.py \
        --arm "$arm" --output-root "$output_root" \
        --minutes 20 --snapshot-minutes 10 \
        --roots 512 --batch 512 --fit-steps 2000 --fit-batch 8192 \
        --seed 17 2>&1 | tee -a "$output_root/$arm.log"
done
