#!/usr/bin/env bash
set -euo pipefail

cd /root/liars_poker
run=/root/liars_poker/artifacts/cfr30_recursive_q_20261010/recursive512
mkdir -p "$run"

if ! tmux has-session -t cfr30_recursive_q512 2>/dev/null; then
    tmux new-session -d -s cfr30_recursive_q512 \
        "cd /root/liars_poker && export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True && /root/liars_poker/.venv/bin/python -u scripts/run_cfr_plus_30_action_value_fork.py --arm recursive512 --q-hidden-size 512 --run-dir $run --source-checkpoint /root/liars_poker/artifacts/cfr30_recursive_q_20261010/prefix/latest_checkpoint.pt --fork-training-minutes 5 --snapshot-minutes 30 --stop-training-minutes 540 >> $run/train.log 2>&1"
fi

if ! tmux has-session -t cfr30_recursive_pub_512 2>/dev/null; then
    tmux new-session -d -s cfr30_recursive_pub_512 \
        "cd /root/liars_poker && /root/liars_poker/.venv/bin/python -u scripts/publish_cfr_plus_30_snapshots.py --run-dir $run --host 77.104.167.149 --port 45409 --key /root/.ssh/liars_policy_sync_ed25519 --user root --destination-path /srv/cfr30_action_value_inbox --interval 60 --stop-when-training-complete >> $run/publisher.log 2>&1"
fi

tmux list-sessions | grep -E 'cfr30_recursive_(q512|pub_512)'
