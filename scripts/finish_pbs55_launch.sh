#!/usr/bin/env bash
set -euo pipefail
cd /root/liars_poker
export PYTHONPATH=/root/liars_poker
export CUBLAS_WORKSPACE_CONFIG=:4096:8
/venv/main/bin/python scripts/verify_pbs55_reference.py
/venv/main/bin/python -u scripts/tune_pbs55.py
bash scripts/start_pbs55.sh
