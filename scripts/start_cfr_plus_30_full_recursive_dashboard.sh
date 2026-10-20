#!/usr/bin/env bash
set -euo pipefail

cd /root/liars_poker
mkdir -p artifacts/cfr30_full_recursive_eval_20261011
tmux has-session -t cfr30_full_dashboard 2>/dev/null && exit 0
tmux new-session -d -s cfr30_full_dashboard \
  "cd /root/liars_poker && /venv/main/bin/python -u scripts/monitor_cfr_plus_30_full_recursive.py --inbox /srv/cfr30_full_recursive_inbox --evaluation-root /root/liars_poker/artifacts/cfr30_full_recursive_eval_20261011 --reference-root /root/liars_poker/docs/data/cfr_plus_30_claim_first_run_20261003 --run-name full_recursive --port 8779 >> artifacts/cfr30_full_recursive_eval_20261011/dashboard.log 2>&1"
