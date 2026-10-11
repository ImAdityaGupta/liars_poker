#!/usr/bin/env bash
set -euo pipefail

repo=/root/liars_poker
main_run="$repo/artifacts/cfr30_5090_inverse_rebalanced_20261006"
fork_run="$repo/artifacts/cfr30_5090_lr1e4_fork_0210_20261006"
source_checkpoint="$main_run/fork_sources/0210m_checkpoint.pt"
train_session=cfr30_lr1e4_fork
delivery_session=cfr30_lr1e4_delivery

test -f "$main_run/snapshots/0240m/READY.json"
test -f "$main_run/fork_sources/0240m_checkpoint.pt"
test -f "$main_run/PAUSE"
test -f "$source_checkpoint"
test -f /root/.ssh/liars_policy_sync_ed25519
if tmux has-session -t cfr30_5090_train 2>/dev/null; then
  echo "Main trainer has not finished pausing" >&2
  exit 1
fi

mkdir -p "$fork_run"
if ! tmux has-session -t "$train_session" 2>/dev/null; then
  tmux new-session -d -s "$train_session" \
    "cd '$repo' && .venv/bin/python -u scripts/run_cfr_plus_30_5090.py --run-dir '$fork_run' --fork-from-checkpoint '$source_checkpoint' --regret-lr-constant 1e-4 --stop-training-minutes 1620 --archive-checkpoint-minutes 60 >> '$fork_run/train.log' 2>&1"
fi
if ! tmux has-session -t "$delivery_session" 2>/dev/null; then
  tmux new-session -d -s "$delivery_session" \
    "cd '$repo' && .venv/bin/python -u scripts/publish_cfr_plus_30_snapshots.py --run-dir '$fork_run' >> '$fork_run/policy_delivery.log' 2>&1"
fi
echo "Fork training: $train_session; policy delivery: $delivery_session; run: $fork_run"
