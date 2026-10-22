#!/usr/bin/env bash
set -euo pipefail
cd /root/liars_poker
run=artifacts/cfr69_range_mixture_guarded_20261021
mkdir -p "$run"
export OPENBLAS_NUM_THREADS=1
export OMP_NUM_THREADS=1
exec /venv/main/bin/python -u scripts/run_cfr69_range_mix_guarded_lp.py \
  --out "$run" \
  --first-source artifacts/cfr69_guarded_first_response_v2_20261020 \
  --second-source artifacts/cfr69_panel200_first_only_20261021 \
  --first-policy artifacts/cfr69_guard_objective_20261020_full \
  --second-policy artifacts/cfr69_panel200_first_only_20261021 \
  --mix-b 0.5 \
  >> "$run/run.log" 2>&1
