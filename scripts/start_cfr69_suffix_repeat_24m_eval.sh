#!/usr/bin/env bash
set -euo pipefail

cd /root/liars_poker
root=artifacts/cfr69_lr_screen_eval
session=cfr69_call_queue
mkdir -p "$root"
if tmux has-session -t "$session" 2>/dev/null; then
  echo "Evaluator session already running: $session" >&2
  exit 1
fi

tmux new-session -d -s "$session" \
  "/venv/main/bin/python -u scripts/evaluate_cfr_plus_69_depth1_call_queue.py --root '$root' --continuous --batch-games 1000 --workers 8 --solver-cache-size 4 --continuous-block-games 5000 --arm S8X2_K24 --arm S8X2_K24_B16 --arm S8X2_K24_L1 --arm S8X2_K24_B16_L1 >> '$root/depth1_call_queue.log' 2>&1"
