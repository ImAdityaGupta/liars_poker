#!/usr/bin/env bash
set -euo pipefail

run=/root/liars_poker/artifacts/cfr30_5090_inverse_rebalanced_20261006
session=cfr30_5090_train

while test ! -f "$run/snapshots/0240m/READY.json"; do
  if ! tmux has-session -t "$session" 2>/dev/null; then
    echo "Training stopped before the 240m snapshot was ready" >&2
    exit 1
  fi
  sleep 5
done

touch "$run/PAUSE"
while tmux has-session -t "$session" 2>/dev/null; do
  sleep 5
done

test -f "$run/latest_checkpoint.pt"
mkdir -p "$run/fork_sources"
if test ! -e "$run/fork_sources/0240m_checkpoint.pt"; then
  ln "$run/latest_checkpoint.pt" "$run/fork_sources/0240m_checkpoint.pt"
fi
echo "Paused at 240m; preserved $run/fork_sources/0240m_checkpoint.pt"
