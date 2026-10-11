#!/usr/bin/env bash
set -euo pipefail

repo=/root/liars_poker
inbox=/srv/liars_poker_eval_inbox
run="$repo/artifacts/cfr30_lr5e5_evaluations"
session=cfr30_lr5e5_eval

test -x "$repo/.venv/bin/python"
test -d "$inbox"
mkdir -p "$run/precise_evaluations"
test ! -e "$run/PAUSE_EVAL"
if ! tmux has-session -t "$session" 2>/dev/null; then
    tmux new-session -d -s "$session" \
        "cd '$repo' && OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 .venv/bin/python -u scripts/evaluate_cfr_plus_30_precise.py queue --incoming-root '$inbox' --output-root '$run' --device cuda --workers 6 --shards 90 --extra-shards -1 --extra-round-shards 10 --extra-arm cfr30_5090_lr5e5_fork_0960_20261007 --sweeps 58 --timeout-s 3600 >> '$run/precise_evaluations/queue.log' 2>&1"
fi
tmux list-sessions
