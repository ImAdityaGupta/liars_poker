#!/usr/bin/env bash
set -euo pipefail

REPO=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
ARTIFACTS=/root/liars_poker/artifacts
RUN_ROOT=${1:-$ARTIFACTS/cfr_plus_18_combined_recipe/main_20261006}
QUEUE_LOG="$ARTIFACTS/cfr_plus_18_combined_recipe/queue_20261005.log"

if tmux has-session -t combined_recipe_18_queue 2>/dev/null; then
  echo "tmux session combined_recipe_18_queue is already active" >&2
  exit 1
fi
mkdir -p "$(dirname "$QUEUE_LOG")"
tmux new-session -d -s combined_recipe_18_queue \
  "cd '$REPO' && bash scripts/queue_cfr_plus_18_combined_recipe.sh '$RUN_ROOT' >> '$QUEUE_LOG' 2>&1"
echo "Queue: tmux attach -t combined_recipe_18_queue"
echo "Queue log: $QUEUE_LOG"
echo "Queued run: $RUN_ROOT"
