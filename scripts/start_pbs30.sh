#!/usr/bin/env bash
set -euo pipefail
cd /root/liars_poker
mkdir -p artifacts/pbs30_20261104/main
exec >> artifacts/pbs30_20261104/main/run.log 2>&1
exec 9> artifacts/pbs18_20261103/owner.lock
flock -n 9
export CUBLAS_WORKSPACE_CONFIG=:4096:8 PYTHONPATH=. PYTHONUNBUFFERED=1
/venv/main/bin/python -m pytest -q -p no:cacheprovider tests/test_pbs30.py
/venv/main/bin/python scripts/check_pbs30_final.py
exec /venv/main/bin/python scripts/run_pbs30.py
