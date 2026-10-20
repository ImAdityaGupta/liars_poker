#!/usr/bin/env bash
set -euo pipefail

if [[ $# -ne 4 ]]; then
  echo "Usage: $0 RUN_ROOT EVAL_HOST EVAL_PORT EVAL_ROOT" >&2
  exit 2
fi

run_root=$1
eval_host=$2
eval_port=$3
eval_root=$4
repo=$(cd "$(dirname "$0")/.." && pwd)
cd "$repo"
mkdir -p "$run_root"

for arm in prefix L1 L3 L10; do
  if ! tmux has-session -t "cfr69_publish_$arm" 2>/dev/null; then
    tmux new-session -d -s "cfr69_publish_$arm" \
      "cd '$repo' && bash scripts/publish_cfr_plus_69_eval.sh '$run_root/$arm' '$arm' '$eval_host' '$eval_port' /root/.ssh/cfr69_lr_eval '$eval_root' >> '$run_root/publish_$arm.log' 2>&1"
  fi
done

if ! tmux has-session -t cfr69_lr_train 2>/dev/null; then
  tmux new-session -d -s cfr69_lr_train \
    "cd '$repo' && export PYTHON=/venv/main/bin/python && bash scripts/launch_cfr_plus_69_lr_screen.sh '$run_root' prefix && for arm in L1 L3 L10; do bash scripts/launch_cfr_plus_69_lr_screen.sh '$run_root' \"\$arm\" '$run_root/prefix' 65 || exit; done >> '$run_root/orchestrator.log' 2>&1"
fi

echo "Training: tmux attach -t cfr69_lr_train"
echo "Run root: $run_root"
echo "Pause the current arm with: touch $run_root/ARM/PAUSE"
