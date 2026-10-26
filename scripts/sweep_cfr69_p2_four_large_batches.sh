#!/usr/bin/env bash
set -euo pipefail
cd /root/liars_poker
export NUMPY_MADVISE_HUGEPAGE=0 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
root=artifacts/cfr69_q_four_solver_20261024
for parent in 131072 524288 1048576; do
  tag=cached_parent_${parent}
  echo "Starting $tag"
  /venv/main/bin/python -u scripts/benchmark_cfr69_p2_four_solver.py \
    --output "$root/$tag" --batch 32768 --parent-batch "$parent" --value-batch 2000000 \
    --extra 8 --updates 6 --cached-opponent > "$root/$tag.log" 2>&1
done
echo 'Starting large reference batch'
/venv/main/bin/python -u scripts/benchmark_cfr69_p2_four_solver.py \
  --output "$root/reference_parent_524288" --batch 32768 --parent-batch 524288 --value-batch 2000000 \
  --extra 8 --updates 6 > "$root/reference_parent_524288.log" 2>&1
