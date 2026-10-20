#!/usr/bin/env bash
set -euo pipefail

root=${1:?Usage: start_cfr_plus_69_depth1_call_queue.sh EVAL_ROOT}
python_bin=${PYTHON:-/venv/main/bin/python}
shift
if (($# == 0)); then
  set -- D24 D10 D2M D
fi
mkdir -p "$root/depth1_call"
arm_args=()
for arm in "$@"; do
  arm_args+=(--arm "$arm")
done
if ! tmux has-session -t cfr69_call_queue 2>/dev/null; then
  tmux new-session -d -s cfr69_call_queue \
    "cd /root/liars_poker && exec '$python_bin' -u scripts/evaluate_cfr_plus_69_depth1_call_queue.py --root '$root' --continuous --batch-games 1000 --workers 8 --solver-cache-size 4 --continuous-block-games 5000 ${arm_args[*]} >> '$root/depth1_call/queue.log' 2>&1"
fi
echo 'Depth-one CALL queue: tmux attach -t cfr69_call_queue'
echo "Pause gracefully: touch '$root/PAUSE_CALL_EVALUATOR'"
