#!/usr/bin/env bash
set -euo pipefail
cd /root/liars_poker
exec >> artifacts/pbs18_20261104/block_learning.log 2>&1
exec 9> artifacts/pbs18_20261103/owner.lock
flock 9
export PYTHONUNBUFFERED=1 PYTHONPATH=. CUBLAS_WORKSPACE_CONFIG=:4096:8
# Smoke the resume/skip-evaluation path in its separate existing smoke directory.
/venv/main/bin/python scripts/run_pbs18_block_learning.py --out artifacts/pbs18_20261104/block_learning_smoke --rounds 2 --episodes 512 --updates 8 --fit-steps 20 --eval-seeds 2 --seed-batch 2 --final-seeds 2 --skip-report --no-round-eval --final-selection last --final-subdir final_round02
/venv/main/bin/python scripts/check_pbs18_extension.py
# Existing rounds 0..6 resume read-only, including their recent replay data.
/venv/main/bin/python scripts/run_pbs18_block_learning.py --rounds 16 --no-round-eval --final-selection last --final-subdir final_round16 --final-seeds 32
