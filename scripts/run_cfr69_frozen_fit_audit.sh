#!/usr/bin/env bash
set -euo pipefail
cd /root/liars_poker
output=${1:-artifacts/cfr69_frozen_fit_audit_20261018_v2}
seed_offset=${2:-0}
mkdir -p "$output"
exec /venv/main/bin/python -u scripts/audit_cfr69_regret_fit.py \
  --early artifacts/cfr69_plateau_D8M_40576_source \
  --late artifacts/cfr69_plateau_forks_20261016/D8M \
  --output "$output" \
  --max-eval-rows 30000 \
  --max-traversal-batch 512 \
  --seed-offset "$seed_offset" \
  > "$output/audit.log" 2>&1
