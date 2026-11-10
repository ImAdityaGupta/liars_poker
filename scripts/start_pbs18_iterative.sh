#!/usr/bin/env bash
set -euo pipefail
cd /root/liars_poker
export PBS_TERMINAL_BACKEND=${PBS_TERMINAL_BACKEND:-fused}
mkdir -p artifacts/pbs18_20261103/iterative
exec >> artifacts/pbs18_20261103/iterative/run.log 2>&1
exec 9> artifacts/pbs18_20261103/owner.lock
flock -n 9
/venv/main/bin/python -m pytest tests/test_pbs18.py tests/test_pbs18_hidden.py tests/test_pbs18_training.py tests/test_pbs18_terminal_gpu.py -q -p no:cacheprovider
# Full end-to-end path: labels -> fit -> hidden BR -> collection -> relabel -> fit.
# Separate artifacts and relaxed teacher tolerance; never mixed into real data.
/venv/main/bin/python -u scripts/run_pbs18_iterative.py --out artifacts/pbs18_20261103/iterative_smoke --rounds 1 --train-per-group 2 --validation-per-group 2 --add-per-group 2 --collect-roots 4 --teacher-updates 64 --teacher-tolerance .2 --fit-updates 2 --refit-updates 2 --fit-batch 32 --width 32 --search-updates 4 --eval-seeds 1
exec /venv/main/bin/python -u scripts/run_pbs18_iterative.py --out artifacts/pbs18_20261103/iterative
