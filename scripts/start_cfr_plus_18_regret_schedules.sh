#!/usr/bin/env bash
set -euo pipefail

cd /root/liars_poker_20261001
PYTHON=/root/liars_poker_20261001/.venv/bin/python
ORIGINAL=/root/liars_poker/artifacts/cfr_plus_18_neural_recipe_ablations/r4_s4_h2_hp2pt_ss_20261005-051513
RUN_ROOT=${1:-/root/liars_poker/artifacts/cfr_plus_18_regret_schedules/main_20261005}
if tmux has-session -t regret_schedule_18 2>/dev/null; then
  echo "tmux session regret_schedule_18 is already active" >&2
  exit 1
fi
mkdir -p "$RUN_ROOT"
if [ ! -e "$RUN_ROOT/O_control" ] && [ ! -L "$RUN_ROOT/O_control" ]; then
  ln -s "$ORIGINAL/O" "$RUN_ROOT/O_control"
fi
tmux new-session -d -s regret_schedule_18 \
  "cd /root/liars_poker_20261001 && RECIPE_SHARED_LOCK_ROOT='$ORIGINAL' PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True $PYTHON -u scripts/supervise_cfr_plus_18_regret_schedules.py --output-root '$RUN_ROOT' --shared-lock-root '$ORIGINAL' 2>&1 | tee -a '$RUN_ROOT/supervisor.log'"
echo "Run: $RUN_ROOT"
echo "Watch: tmux attach -t regret_schedule_18"
echo "Pause: touch '$RUN_ROOT/PAUSE'"
echo "Resume: rm -f '$RUN_ROOT/PAUSE'; bash scripts/start_cfr_plus_18_regret_schedules.sh '$RUN_ROOT'"
echo "Dashboard: http://127.0.0.1:18777/ after restarting scripts/tunnel_vm_dashboards.ps1"
