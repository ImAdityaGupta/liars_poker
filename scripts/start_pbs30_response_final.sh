#!/usr/bin/env bash
set -euo pipefail
cd /root/liars_poker
OUT=artifacts/pbs30_20261104/response_service_v5
mkdir -p "$OUT"
/venv/main/bin/python -u scripts/check_pbs30_belief_arithmetic.py > "$OUT/belief_validation.log" 2>&1
/venv/main/bin/python -u scripts/check_pbs30_canonical.py > "$OUT/canonical_validation.log" 2>&1
/venv/main/bin/python -u scripts/benchmark_pbs30_response_service.py --phase panel --canonical-batch 64 --budgets 64 --claims 0 4 10 --out "$OUT" > "$OUT/panel.log" 2>&1
/venv/main/bin/python -u scripts/benchmark_pbs30_response_service.py --phase score --canonical-batch 64 --particles 64 --games 8 --blocks 1 --out "$OUT" > "$OUT/score.log" 2>&1
