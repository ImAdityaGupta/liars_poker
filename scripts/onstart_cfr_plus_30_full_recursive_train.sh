#!/usr/bin/env bash
set -euo pipefail

repo=/root/liars_poker
run=$repo/artifacts/cfr30_full_recursive_20261011/full_recursive
mkdir -p "$run"
if [[ ! -f "$run/PAUSE" ]] && ! grep -q '"status": "complete"' "$run/summary.json" 2>/dev/null; then
    if ! tmux has-session -t cfr30_full_train 2>/dev/null; then
        tmux new-session -d -s cfr30_full_train \
            "cd '$repo' && bash scripts/launch_cfr_plus_30_full_recursive.sh '$repo/artifacts/cfr30_full_recursive_20261011' >> '$repo/artifacts/cfr30_full_recursive_20261011/launcher.log' 2>&1"
    fi
fi
if [[ ! -f "$run/PAUSE" ]]; then
    bash "$repo/scripts/start_cfr_plus_30_full_recursive_publisher.sh" ssh9.vast.ai 25940
fi
