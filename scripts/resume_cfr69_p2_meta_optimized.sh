#!/usr/bin/env bash
set -euo pipefail
cd /root/liars_poker

session=cfr69_p2_meta
run_root=artifacts/cfr69_p2_nested_meta_20261023
if tmux has-session -t "$session" 2>/dev/null; then
  echo "Session $session already exists; inspect it before starting another job"
  exit 1
fi

tmux new-session -d -s "$session" \
  "bash scripts/start_cfr69_p2_nested_meta.sh 3 >> $run_root/meta_runner.log 2>&1"
tmux has-session -t "$session"
echo "Resumed Q03 meta loop in tmux session $session"
