#!/usr/bin/env bash
set -euo pipefail
cd /root/liars_poker
mkdir -p artifacts/showdown_rank6_rotation_20261028/precision_3v2
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
exec /venv/main/bin/python -u scripts/run_showdown_3v2_precision.py >> artifacts/showdown_rank6_rotation_20261028/precision_3v2/run.log 2>&1
