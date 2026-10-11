#!/usr/bin/env bash
set -euo pipefail

cd /root/liars_poker_20261001
PYTHON=/root/liars_poker_20261001/.venv/bin/python
RUN_ROOT=${1:-/root/liars_poker/artifacts/cfr_plus_18_neural_recipe_ablations/r4_s4_h2_hp2pt_ss_$(date -u +%Y%m%d-%H%M%S)}
if tmux has-session -t neural_recipe_18 2>/dev/null; then
  echo "tmux session neural_recipe_18 is already active; attach to it first" >&2
  exit 1
fi
mkdir -p "$RUN_ROOT"
printf '%s\n' "$RUN_ROOT" > /root/liars_poker/artifacts/latest_18_neural_recipe_run.txt
tmux new-session -d -s neural_recipe_18 \
  "cd /root/liars_poker_20261001 && PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True $PYTHON -u scripts/supervise_cfr_plus_18_neural_recipe_ablations.py --output-root '$RUN_ROOT' 2>&1 | tee -a '$RUN_ROOT/supervisor.log'"
echo "Run: $RUN_ROOT"
echo "Watch: tmux attach -t neural_recipe_18"
echo "Pause: touch '$RUN_ROOT/PAUSE'"
echo "Resume: rm -f '$RUN_ROOT/PAUSE'; bash scripts/start_cfr_plus_18_neural_recipe_ablations.sh '$RUN_ROOT'"
echo "Dashboard: http://127.0.0.1:18775/ after starting scripts/tunnel_vm_dashboards.ps1"
