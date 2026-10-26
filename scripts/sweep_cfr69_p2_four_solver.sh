#!/usr/bin/env bash
set -euo pipefail
cd /root/liars_poker
export NUMPY_MADVISE_HUGEPAGE=0 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
root=artifacts/cfr69_q_four_solver_20261024
for batch in 8192 32768 65536; do
  tag=roots_${batch}
  echo "Starting $tag"
  /venv/main/bin/python -u scripts/benchmark_cfr69_p2_four_solver.py \
    --output "$root/$tag" --batch "$batch" --extra 1 --updates 4 \
    > "$root/$tag.log" 2>&1
done
for parent in 8192 131072; do
  tag=parents_${parent}
  echo "Starting $tag"
  /venv/main/bin/python -u scripts/benchmark_cfr69_p2_four_solver.py \
    --output "$root/$tag" --batch 32768 --parent-batch "$parent" --extra 1 --updates 4 \
    > "$root/$tag.log" 2>&1
done
echo 'Starting larger menu'
/venv/main/bin/python -u scripts/benchmark_cfr69_p2_four_solver.py \
  --output "$root/menu11" --batch 32768 --extra 8 --updates 4 --export \
  > "$root/menu11.log" 2>&1
