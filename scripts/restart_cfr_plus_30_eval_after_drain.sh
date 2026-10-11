#!/usr/bin/env bash
set -euo pipefail

session=cfr30_incoming_eval
output=/root/liars_poker/artifacts/cfr_plus_30_incoming_evaluations
repo=/root/liars_poker_20261001

while tmux has-session -t "$session" 2>/dev/null; do
  sleep 10
done
find "$output/precise_evaluations/failures" \
  -path '*cfr30_5090_inverse_rebalanced_20261006*average_policy*' \
  -name '*.json' -delete 2>/dev/null || true
rm -f "$output/PAUSE_EVAL"
exec bash "$repo/scripts/start_cfr_plus_30_incoming_eval.sh"
