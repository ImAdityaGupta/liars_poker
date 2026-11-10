#!/usr/bin/env bash
set -euo pipefail
cd /root/liars_poker
export PYTHONPATH=/root/liars_poker
export CUBLAS_WORKSPACE_CONFIG=:4096:8
mkdir -p artifacts/pbs55_round_speed_20261107
/venv/main/bin/python -m pytest tests/test_pbs_compact_runtime.py -q -p no:cacheprovider
exec /venv/main/bin/python -u scripts/run_pbs55_round_speed.py >> artifacts/pbs55_round_speed_20261107/runner.log 2>&1
