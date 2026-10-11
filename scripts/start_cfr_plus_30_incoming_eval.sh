#!/usr/bin/env bash
set -euo pipefail

repo=/root/liars_poker_20261001
inbox=/srv/liars_poker_eval_inbox
output=/root/liars_poker/artifacts/cfr_plus_30_incoming_evaluations
fallback=/root/liars_poker/artifacts/cfr_plus_30_claim_first_run/main_20261003
session=cfr30_incoming_eval

test -x "$repo/.venv/bin/python"
test -d "$inbox"
mkdir -p "$output/precise_evaluations"
if test -e "$output/PAUSE_EVAL"; then
  echo "Evaluator is paused: remove $output/PAUSE_EVAL before starting"
  exit 1
fi
if tmux has-session -t "$session" 2>/dev/null; then
  echo "$session is already running"
  exit 0
fi

tmux new-session -d -s "$session" \
  "cd '$repo' && OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 .venv/bin/python -u scripts/evaluate_cfr_plus_30_precise.py queue --incoming-root '$inbox' --fallback-root '$fallback' --output-root '$output' --device cuda --workers 6 --cpu-workers 24 --cpu-fallback-max-minute 1440 --shards 90 --extra-shards -1 --extra-round-shards 10 --extra-arm cfr30_5090_lr1e4_fork_0210_20261006 --extra-control-id cfr30_5090_inverse_rebalanced_20261006_0240m_average_policy --sweeps 58 --timeout-s 3600 >> '$output/precise_evaluations/queue.log' 2>&1"
echo "Started $session: incoming O4 policies receive 90 priority GPU shards; idle GPU time adds uncapped 10-shard rounds to fork and 240m control; W2048 uses CPU; log: $output/precise_evaluations/queue.log"
