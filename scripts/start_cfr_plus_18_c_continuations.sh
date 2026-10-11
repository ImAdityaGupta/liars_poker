#!/usr/bin/env bash
set -euo pipefail

cd /root/liars_poker_20261001
PYTHON=/root/liars_poker_20261001/.venv/bin/python
BASE=/root/liars_poker/artifacts/cfr_plus_18_neural_recipe_ablations
ORIGINAL=$BASE/r4_s4_h2_hp2pt_ss_20261005-051513
RUN_ROOT=${1:-$BASE/r4_s4_h2_hp2pt_ss_20261005-051513_continuations}
SOURCE=$RUN_ROOT/source_C_20000_checkpoint.pt
test -f "$SOURCE"
if tmux has-session -t c_regret_lr_18 2>/dev/null; then
  echo "tmux session c_regret_lr_18 is already active" >&2
  exit 1
fi
mkdir -p "$RUN_ROOT"
tmux new-session -d -s c_regret_lr_18 \
  "cd /root/liars_poker_20261001 && RECIPE_SHARED_LOCK_ROOT='$ORIGINAL' PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True $PYTHON -u scripts/supervise_cfr_plus_18_c_continuations.py --output-root '$RUN_ROOT' --source '$SOURCE' --shared-lock-root '$ORIGINAL' 2>&1 | tee -a '$RUN_ROOT/supervisor.log'"
echo "Run: $RUN_ROOT"
echo "Watch: tmux attach -t c_regret_lr_18"
echo "Pause: touch '$RUN_ROOT/PAUSE'"
echo "Resume: rm -f '$RUN_ROOT/PAUSE'; bash scripts/start_cfr_plus_18_c_continuations.sh '$RUN_ROOT'"
echo "Dashboard: http://127.0.0.1:18776/ after restarting scripts/tunnel_vm_dashboards.ps1"
