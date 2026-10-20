#!/usr/bin/env bash
set -euo pipefail

if [[ $# -ne 4 ]]; then
  echo "Usage: $0 EVAL_ROOT J_POLICY S_POLICY H_POLICY" >&2
  exit 2
fi

eval_root=$1
j_policy=$2
s_policy=$3
h_policy=$4
python_bin=${PYTHON:-python}
workers=${EVAL_WORKERS:-4}
threads=${EVAL_THREADS_PER_WORKER:-4}
mkdir -p "$eval_root"
printf '%q ' "$eval_root" "$j_policy" "$s_policy" "$h_policy" > "$eval_root/launch_args.sh"
printf '\n' >> "$eval_root/launch_args.sh"

if ! tmux has-session -t cfr69_match_queue 2>/dev/null; then
  tmux new-session -d -s cfr69_match_queue \
    "'$python_bin' -u scripts/evaluate_cfr_plus_69_match_queue.py --root '$eval_root' --opponent 'J=$j_policy' --opponent 'S=$s_policy' --opponent 'H=$h_policy' --workers '$workers' --threads-per-worker '$threads' >> '$eval_root/evaluator.log' 2>&1"
fi
if ! tmux has-session -t cfr69_lr_dashboard 2>/dev/null; then
  tmux new-session -d -s cfr69_lr_dashboard \
    "'$python_bin' -u scripts/monitor_cfr_plus_69_lr_screen.py --root '$eval_root' --port 18782 >> '$eval_root/dashboard.log' 2>&1"
fi

echo 'Evaluator: tmux attach -t cfr69_match_queue'
echo 'Dashboard: http://127.0.0.1:18782/ via SSH tunnel'
echo "Pause evaluator with: touch '$eval_root/PAUSE_EVALUATOR'"
