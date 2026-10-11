#!/usr/bin/env bash
set -euo pipefail

cd /root/liars_poker
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
output_root=artifacts/cfr_plus_18_action_baseline_followup
mkdir -p "$output_root"

run_arm() {
    local arm="$1"
    local minutes="$2"
    shift 2
    /venv/main/bin/python -u scripts/run_cfr_plus_18_action_baseline_pilot.py \
        --arm "$arm" --output-root "$output_root" \
        --minutes "$minutes" --snapshot-minutes 10 \
        --roots 512 --batch 512 --fit-steps 2000 --fit-batch 8192 \
        --seed 17 "$@" 2>&1 | tee -a "$output_root/$arm.log"
}

run_arm none 20

/venv/main/bin/python -u scripts/audit_cfr_plus_18_action_value_baseline.py \
    "$output_root/none/snapshots/0020m/current_policy" \
    "$output_root/learned_q_audit.json" \
    --train-deals 8000 --test-deals 3000 --steps 1000 \
    > "$output_root/learned_q_audit.log" 2>&1 &
audit_pid=$!

wait "$audit_pid"

checkpoint="$output_root/none/latest_checkpoint.pt"
run_arm control_resume 40 --fork-checkpoint "$checkpoint"
run_arm learned 40 --fork-checkpoint "$checkpoint" \
    --baseline-model "$output_root/learned_q_audit.pt"
