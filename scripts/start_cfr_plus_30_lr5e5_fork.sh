#!/usr/bin/env bash
set -euo pipefail

repo=/root/liars_poker
source_run="$repo/artifacts/cfr30_5090_lr1e4_fork_0210_20261006"
source_checkpoint="$source_run/checkpoints/0960m.pt"
run="$repo/artifacts/cfr30_5090_lr5e5_fork_0960_20261007"
train_session=cfr30_lr5e5_fork
delivery_session=cfr30_lr5e5_delivery

test -f "$source_checkpoint"
test -f "$source_run/snapshots/0960m/READY.json"
test -f /root/.ssh/liars_policy_sync_ed25519
if tmux has-session -t cfr30_lr1e4_fork 2>/dev/null; then
  echo "The source trainer is still running" >&2
  exit 1
fi

mkdir -p "$run"
if ! tmux has-session -t "$train_session" 2>/dev/null; then
  tmux new-session -d -s "$train_session" \
    "cd '$repo' && .venv/bin/python -u scripts/run_cfr_plus_30_5090.py --run-dir '$run' --fork-from-checkpoint '$source_checkpoint' --regret-lr-constant 5e-5 --stop-training-minutes 1620 --archive-checkpoint-minutes 60 >> '$run/train.log' 2>&1"
fi
if ! tmux has-session -t "$delivery_session" 2>/dev/null; then
  tmux new-session -d -s "$delivery_session" \
    "cd '$repo' && .venv/bin/python -u scripts/publish_cfr_plus_30_snapshots.py --run-dir '$run' >> '$run/policy_delivery.log' 2>&1"
fi
echo "Fork training: $train_session; policy delivery: $delivery_session; run: $run"
