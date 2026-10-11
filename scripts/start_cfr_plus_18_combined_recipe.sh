#!/usr/bin/env bash
set -euo pipefail

REPO=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
PYTHON="$REPO/.venv/bin/python"
RUN_ROOT=${1:-/root/liars_poker/artifacts/cfr_plus_18_combined_recipe/main_20261005}
CONTROL=${2:-/root/liars_poker/artifacts/cfr_plus_18_regret_schedules/main_20261005/O_inverse}
SHARED_LOCK_ROOT=${3:-/root/liars_poker/artifacts/cfr_plus_18_neural_recipe_ablations/r4_s4_h2_hp2pt_ss_20261005-051513}
BATCH=${4:-}
if [[ -z "$BATCH" ]]; then
  if [[ -f "$RUN_ROOT/O_inverse_P/manifest.json" ]]; then
    BATCH=$(jq -r '.traversal_batch_size // 512' "$RUN_ROOT/O_inverse_P/manifest.json")
  else
    BATCH=512
  fi
fi
if [[ ! "$BATCH" =~ ^[0-9]+$ ]] || (( BATCH == 0 )); then
  echo "Invalid traversal batch size: $BATCH" >&2
  exit 1
fi

if tmux has-session -t '=combined_recipe_18' 2>/dev/null; then
  echo "tmux session combined_recipe_18 is already active" >&2
  exit 1
fi
if [[ ! -f "$CONTROL/evaluations_o4.jsonl" ]]; then
  echo "Missing O-inverse control evaluations: $CONTROL" >&2
  exit 1
fi
mkdir -p "$RUN_ROOT"
tmux new-session -d -s combined_recipe_18 \
  "cd '$REPO' && PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True '$PYTHON' -u scripts/supervise_cfr_plus_18_combined_recipe.py --output-root '$RUN_ROOT' --control-dir '$CONTROL' --shared-lock-root '$SHARED_LOCK_ROOT' --traversal-batch-size '$BATCH' 2>&1 | tee -a '$RUN_ROOT/supervisor.log'"
echo "Run: $RUN_ROOT"
echo "Traversal batch: $BATCH"
echo "Watch: tmux attach -t combined_recipe_18"
echo "Pause: touch '$RUN_ROOT/PAUSE'"
echo "Resume: rm -f '$RUN_ROOT/PAUSE'; bash scripts/start_cfr_plus_18_combined_recipe.sh '$RUN_ROOT' '$CONTROL' '$SHARED_LOCK_ROOT'"
echo "Dashboard: VM port 8778 (tunnel to local port 18778)"
