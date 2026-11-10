#!/usr/bin/env bash
set -euo pipefail
cd /root/liars_poker
export PBS_TERMINAL_BACKEND=fused
# New small end-to-end artifact set, never mixed into real training.
/venv/main/bin/python -u scripts/run_pbs18_iterative.py --out artifacts/pbs18_20261103/fused_smoke --rounds 1 --train-per-group 2 --validation-per-group 2 --add-per-group 2 --collect-roots 4 --teacher-updates 64 --teacher-tolerance .2 --fit-updates 2 --refit-updates 2 --fit-batch 32 --width 32 --search-updates 4 --eval-seeds 1 > artifacts/pbs18_20261103/fused_smoke.log 2>&1
bash scripts/start_pbs18_iterative.sh
bash scripts/start_pbs18_overnight.sh
