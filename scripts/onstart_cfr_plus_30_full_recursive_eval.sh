#!/usr/bin/env bash
set -euo pipefail

repo=/root/liars_poker
run=$repo/artifacts/cfr30_full_recursive_eval_20261011
mkdir -p "$run"
if [[ ! -f "$run/PAUSE_EVAL" ]]; then
    bash "$repo/scripts/start_cfr_plus_30_full_recursive_eval.sh"
fi
bash "$repo/scripts/start_cfr_plus_30_full_recursive_dashboard.sh"
