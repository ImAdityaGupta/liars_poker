#!/usr/bin/env bash
set -euo pipefail

cd /root/liars_poker
root=artifacts/cfr69_current_recent_20261018
policies="$root/policies"
historical=artifacts/cfr69_lr_screen_eval/incoming/D8M/00043520i/average_policy
historical_games=artifacts/cfr69_lr_screen_eval/depth1_call/D8M/00043520i/games.jsonl
for attempt in $(seq 1 180); do
    ready=true
    for iteration in 43392 43424 43456 43488 43520; do
        label=$(printf '%08di' "$iteration")
        test -f "$policies/current_$label/metadata.json" || ready=false
    done
    test -f "$historical/metadata.json" || ready=false
    if test -f "$historical_games"; then
        test "$(wc -l < "$historical_games")" -ge 10000 || ready=false
    else
        ready=false
    fi
    if test "$ready" = true; then
        break
    fi
    sleep 10
done
test "$ready" = true

/venv/main/bin/python -u scripts/evaluate_cfr69_current_recent.py \
    --historical "$historical" \
    --current "$policies/current_00043520i" \
    --recent "$policies/current_00043392i" "$policies/current_00043424i" \
             "$policies/current_00043456i" "$policies/current_00043488i" \
             "$policies/current_00043520i" \
    --historical-games "$historical_games" \
    --output "$root/main" --seed 417 --games 10000 --device cuda
