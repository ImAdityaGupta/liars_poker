#!/usr/bin/env bash
set -euo pipefail

repo=/root/liars_poker
run=$repo/artifacts/cfr30_action_value_eval_20261009
pause=$run/PAUSE_EVAL
session=cfr30_av_eval

if tmux has-session -t "$session" 2>/dev/null; then
    touch "$pause"
    for _ in $(seq 1 360); do
        if ! tmux has-session -t "$session" 2>/dev/null; then
            break
        fi
        sleep 5
    done
    if tmux has-session -t "$session" 2>/dev/null; then
        echo "Evaluator did not pause within 30 minutes; leaving existing queue running" >&2
        exit 1
    fi
fi

rm -f "$pause"
tmux new-session -d -s "$session" \
    "cd '$repo' && OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 '$repo/.venv/bin/python' -u scripts/evaluate_cfr_plus_30_precise.py queue --incoming-root /srv/cfr30_action_value_inbox --output-root '$run' --device cuda --workers 4 --shards 90 --sweeps 58 --priority-arm risk_decision --priority-arm risk_control --priority-arm 'cfr30_risk_guided_*' --extra-shards -1 --extra-round-shards 10 --extra-arm risk_decision --extra-arm risk_control >> '$run/precise_evaluations/queue.log' 2>&1"

tmux has-session -t "$session"
