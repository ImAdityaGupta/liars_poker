#!/usr/bin/env bash
set -euo pipefail
cd /root/liars_poker
export NUMPY_MADVISE_HUGEPAGE=0 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
root=artifacts/cfr69_q_four_solver_20261024
/venv/main/bin/python -u scripts/check_cfr69_four_storage_solver.py \
  --library artifacts/cfr69_four_store.so --output "$root/checks_cached" --cached-opponent \
  > "$root/checks_cached.log" 2>&1
for extra in 1 8; do
  tag=cached_menu_$((extra+3))
  echo "Starting $tag"
  /venv/main/bin/python -u scripts/benchmark_cfr69_p2_four_solver.py \
    --output "$root/$tag" --batch 32768 --extra "$extra" --updates 6 --cached-opponent \
    > "$root/$tag.log" 2>&1
done
echo 'Starting direct compressed output check'
/venv/main/bin/python -u scripts/benchmark_cfr69_p2_four_claim.py \
  --output "$root/streamed_column" --count 32 --workers 2 --root-batch 8 \
  --reps 4 --verify --compact-output > "$root/streamed_column.log" 2>&1
