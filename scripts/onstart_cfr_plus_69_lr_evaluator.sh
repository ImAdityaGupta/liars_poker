#!/usr/bin/env bash
set -euo pipefail

if [[ $# -ne 1 ]]; then
  echo "Usage: $0 EVAL_ROOT" >&2
  exit 2
fi

eval_root=$1
if [[ ! -f $eval_root/launch_args.sh ]]; then
  echo "No saved evaluator launch arguments: $eval_root/launch_args.sh" >&2
  exit 1
fi
read -r -a launch_args < "$eval_root/launch_args.sh"
if [[ ${#launch_args[@]} -ne 4 ]]; then
  echo 'Invalid evaluator launch arguments' >&2
  exit 1
fi
cd "$(dirname "$0")/.."
export PYTHON=${PYTHON:-/venv/main/bin/python}
export EVAL_WORKERS=${EVAL_WORKERS:-4}
export EVAL_THREADS_PER_WORKER=${EVAL_THREADS_PER_WORKER:-4}
bash scripts/start_cfr_plus_69_lr_evaluator.sh "${launch_args[@]}"
if [[ -f $eval_root/depth1_call/settings.json && ! -f $eval_root/PAUSE_CALL_EVALUATOR ]]; then
  bash scripts/start_cfr_plus_69_depth1_call_queue.sh "$eval_root"
fi
