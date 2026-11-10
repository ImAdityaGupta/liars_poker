#!/usr/bin/env bash
set -euo pipefail
cd /root/liars_poker
OUT=artifacts/pbs30_20261104/response_service_v3
mkdir -p "$OUT"
/venv/main/bin/python -u scripts/check_pbs30_query_numerics.py > "$OUT/numerics.log" 2>&1
/venv/main/bin/python -u scripts/benchmark_pbs30_response_service.py --phase kernels --out "$OUT" > "$OUT/kernels.log" 2>&1
/venv/main/bin/python -u scripts/benchmark_pbs30_response_service.py --phase panel --out "$OUT" > "$OUT/panel.log" 2>&1
