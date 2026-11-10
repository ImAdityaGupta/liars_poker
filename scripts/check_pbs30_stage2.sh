#!/usr/bin/env bash
set -euo pipefail
cd /root/liars_poker
export CUBLAS_WORKSPACE_CONFIG=:4096:8 PYTHONPATH=. PYTHONUNBUFFERED=1
exec >> artifacts/pbs30_20261104/stage2.log 2>&1
/venv/main/bin/python -m pytest -q -p no:cacheprovider tests/test_pbs30.py
/venv/main/bin/python scripts/check_pbs30_high.py
/venv/main/bin/python scripts/run_pbs30.py --out artifacts/pbs30_20261104/smoke --training-hours .0001 --max-rounds 1 --episodes 128 --updates 8 --fit-steps 8 --fit-batch 64 --particles 4 --eval-games 16 --final-games 16 --eval-seconds 120 --final-eval-seconds 120 --eval-batch 8
