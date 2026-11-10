#!/usr/bin/env bash
set -euo pipefail
cd /root/liars_poker
export PYTHONPATH=/root/liars_poker
export CUBLAS_WORKSPACE_CONFIG=:4096:8
mkdir -p artifacts/pbs55_two_action_20261107
/venv/main/bin/python -m pytest tests/test_pbs_two_action.py -q -p no:cacheprovider > artifacts/pbs55_two_action_20261107/tests.log 2>&1
exec /venv/main/bin/python scripts/run_pbs55_two_action.py "$@" > artifacts/pbs55_two_action_20261107/runner.log 2>&1
