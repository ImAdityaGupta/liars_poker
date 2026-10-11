#!/usr/bin/env bash
set -euo pipefail

repo=/root/liars_poker
run=$repo/artifacts/cfr30_risk_opponent_two_20261011
source_checkpoint=${1:-$run/latest_checkpoint.pt}
if test -f "$run/latest_checkpoint.pt"; then
    source_checkpoint=$run/latest_checkpoint.pt
fi
key=/root/.ssh/liars_policy_sync_ed25519

test -f "$source_checkpoint"
test -f "$key"
mkdir -p "$run"

if ! tmux has-session -t cfr30_risk_opp2_train 2>/dev/null; then
    tmux new-session -d -s cfr30_risk_opp2_train \
        "cd '$repo' && export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True && OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 '$repo/.venv/bin/python' -u scripts/run_cfr_plus_30_action_value_fork.py --arm risk2 --run-dir '$run' --source-checkpoint '$source_checkpoint' --fork-training-minutes 5 --snapshot-minutes 30 --runtime-traversal-batch-size 768 >> '$run/train.log' 2>&1"
fi

if ! tmux has-session -t cfr30_risk_opp2_publish 2>/dev/null; then
    tmux new-session -d -s cfr30_risk_opp2_publish \
        "cd '$repo' && '$repo/.venv/bin/python' -u scripts/publish_cfr_plus_30_snapshots.py --run-dir '$run' --host 77.104.167.149 --port 45409 --key '$key' --user root --destination-path /srv/cfr30_action_value_inbox --interval 60 --stop-when-training-complete >> '$run/publish.log' 2>&1"
fi

tmux list-sessions | grep -E 'cfr30_risk_opp2_(train|publish)'
