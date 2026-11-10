#!/usr/bin/env bash
set -euo pipefail
cd /root/liars_poker
mkdir -p artifacts/pbs69_20261105/eval_optimization
if tmux has-session -t pbs69_eval_optimization 2>/dev/null; then exit 1; fi
tmux new-session -d -s pbs69_eval_optimization '/venv/main/bin/python -u scripts/check_pbs69_dispatch.py > artifacts/pbs69_20261105/eval_optimization/dispatch.log 2>&1'
