#!/usr/bin/env bash
set -euo pipefail
cd /root/liars_poker
export NUMPY_MADVISE_HUGEPAGE=0 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
root=artifacts/cfr69_q_four_solver_20261024
/venv/main/bin/python -u scripts/benchmark_cfr69_p2_four_solver.py \
  --output "$root/uniform_second_stress" --batch 32768 --microbatches 3 --parent-batch 524288 \
  --value-batch 2000000 --extra 8 --updates 4 --cached-opponent --threads 32 \
  --uniform-second --reset-regrets > "$root/uniform_second_stress.log" 2>&1
/venv/main/bin/python -u scripts/check_cfr69_four_storage_solver.py \
  --library artifacts/cfr69_four_store.so --output "$root/checks_private_menu" --cached-opponent \
  > "$root/checks_private_menu.log" 2>&1
